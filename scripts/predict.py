"""Geolocate any single image with the full PIGEOT model.

Runs the same steps as evaluation, on one image:
  StreetCLIP features -> frozen geocell head (an MLP, or PIGEON's linear head)
  multi-script OCR -> overlay filter -> text features -> text-to-country classifier
  place names in the text -> GeoNames gazetteer
  -> combined geocell scores -> retrieval refinement among similar training images
with the weights chosen on validation by text_country_fusion.py. If the file name is
an OSV-5M test image id, the true location is looked up too.

    python scripts/predict.py path\\to\\photo.jpg
    python scripts/app.py          # the same model behind a drag-and-drop web page

Needs the run made by
    text_country_fusion.py --vision-run v_mlp2048_d5_e20 --gazetteer --refine --name pigeot_final
(and the vision run it names), the training embeddings, and data/geonames/cities500.txt.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pigeot import DATA, OUTPUTS  # noqa: E402
from pigeot.gazetteer import Gazetteer, cell_log_density, haversine_np  # noqa: E402
from pigeot.geocells import Geocells  # noqa: E402
from pigeot.text import classify_box  # noqa: E402
from build_text_features import ENCODER, image_features  # noqa: E402
from embed_streetclip import MODEL  # noqa: E402
from ocr_extract import load_readers, ocr_image  # noqa: E402
from train_fusion import TEXT_PARTS, FusionHead  # noqa: E402

OCR_HEIGHT = 512  # OSV-5M images are 512 px tall; OCR's minimum box height assumes that scale


class Predictor:
    def __init__(self, fusion_run: str = "pigeot_final", cells_file: str = "geocells_50_500.npz", log=print):
        t0 = time.time()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        runs = OUTPUTS / "runs"
        self.cells = Geocells.load(OUTPUTS / cells_file)
        fusion = json.loads((runs / fusion_run / "metrics.json").read_text(encoding="utf-8"))
        self.p = fusion["chosen"]
        self.refine = fusion.get("refine") or {}
        vision_run = fusion["args"]["vision_run"]
        v_args = json.loads((runs / vision_run / "metrics.json").read_text(encoding="utf-8"))["args"]
        b = np.load(runs / fusion_run / "predict_bundle.npz")
        self.img_mean, self.img_std = b["img_mean"], b["img_std"]
        self.txt_mean, self.txt_std = b["txt_mean"], b["txt_std"]
        self.countries, self.log_prior = list(b["countries"]), b["log_prior"]
        cidx = {c: i for i, c in enumerate(self.countries)}
        self.cell_c = np.array([cidx[c] for c in self.cells.country])

        log("loading StreetCLIP")
        from transformers import CLIPModel, CLIPProcessor
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.clip = CLIPModel.from_pretrained(MODEL, torch_dtype=dtype).eval().to(self.device)
        self.processor = CLIPProcessor.from_pretrained(MODEL)
        self.head = FusionHead("vision", len(self.img_mean), 1, self.cells.k, dropout=v_args.get("dropout", 0.2),
                               img_hidden=v_args.get("img_hidden", 0)).to(self.device)
        self.head.load_state_dict(torch.load(runs / vision_run / "head.pt", map_location=self.device,
                                             weights_only=True))
        self.head.eval()

        log("loading OCR (detector and ten script recognisers)")
        self.detector, self.readers = load_readers()
        self.frequent = set(json.loads((OUTPUTS / "text" / "clean" / "frequent_overlays.json")
                                       .read_text(encoding="utf-8")))
        log("loading language ID and the multilingual text encoder")
        from langid.langid import LanguageIdentifier, model as lid_model
        from sentence_transformers import SentenceTransformer
        self.identifier = LanguageIdentifier.from_modelstring(lid_model, norm_probs=True)
        self.langs = list(self.identifier.nb_classes)
        self.encoder = SentenceTransformer(ENCODER, device=self.device)
        hidden = int(b["hidden"])
        self.clf = nn.Sequential(nn.Dropout(0.1), nn.Linear(len(self.txt_mean), hidden), nn.GELU(), nn.Dropout(0.5),
                                 nn.Linear(hidden, len(self.countries))).to(self.device)
        self.clf.load_state_dict(torch.load(runs / fusion_run / "text_country.pt", map_location=self.device,
                                            weights_only=True))
        self.clf.eval()

        log("loading the GeoNames gazetteer")
        self.gaz = Gazetteer(DATA / "geonames" / "cities500.txt")
        self.stop = set(json.loads((runs / fusion_run / "stop_names.json").read_text(encoding="utf-8")))

        self.ret = None
        if self.refine:
            log("loading the 200k training images for retrieval")
            from pigeot.refine import Retriever
            from train_geocell import load_split
            x_tr, m_tr = load_split("train", "pooled")
            self.ret = Retriever(x_tr, self.cells.labels, m_tr.latitude.values, m_tr.longitude.values, self.device)
            self.train_id, self.train_country = m_tr["id"].to_numpy(), m_tr["country"].to_numpy()
            del x_tr

        truth = pd.read_parquet(DATA / "osv5m" / "test.parquet", columns=["id", "latitude", "longitude", "country"])
        self.truth = truth.set_index("id")
        log(f"ready in {time.time() - t0:.0f} s")

    def locate(self, scores: np.ndarray, pooled: np.ndarray) -> dict:
        """Final location from geocell scores: the top cell's centre, or retrieval refinement inside the top cells."""
        k = int(scores.argmax())
        if self.ret is None:
            return {"lat": float(self.cells.lat[k]), "lon": float(self.cells.lon[k]),
                    "country": str(self.cells.country[k])}
        la, lo, bi = self.ret.refine(scores[None], pooled, self.refine["K"], self.refine["T"], self.refine["m"])
        return {"lat": float(la[0]), "lon": float(lo[0]), "country": str(self.train_country[bi[0]]),
                "match_id": str(self.train_id[bi[0]])}

    @torch.no_grad()
    def predict(self, img: Image.Image, image_id: str = "") -> dict:
        t0 = time.time()
        img = img.convert("RGB")

        # vision
        pix = self.processor(images=img, return_tensors="pt")["pixel_values"].to(self.device, self.clip.dtype)
        pooled = self.clip.vision_model(pixel_values=pix).pooler_output.half().float().cpu().numpy()
        x = torch.from_numpy((pooled - self.img_mean) / self.img_std).float().to(self.device)
        L = self.head.img(x).cpu().numpy()[0]

        # OCR at the training scale
        ocr_img = img
        if img.height > OCR_HEIGHT:
            ocr_img = img.resize((round(img.width * OCR_HEIGHT / img.height), OCR_HEIGHT), Image.BILINEAR)
        rec = ocr_image(np.array(ocr_img), self.detector, self.readers)
        boxes = [{"xyxy": b["xyxy"], "text": b["text"], "conf": b["conf"], "reader": b["reader"],
                  "kind": classify_box(b, self.frequent)} for b in rec["boxes"]]
        f = image_features(rec, self.frequent, self.identifier, self.langs)

        out = {"boxes": boxes, "scene_text": f["text"], "has_text": bool(f["mask"])}
        score = L.copy()
        if f["mask"]:
            emb = self.encoder.encode([f["text"]], normalize_embeddings=True)[0].astype(np.float32)
            parts = {"emb": emb, **{k: f[k] for k in TEXT_PARTS if k != "emb"}}
            t = np.concatenate([parts[k] for k in TEXT_PARTS])
            t = torch.from_numpy(((t - self.txt_mean) / self.txt_std).astype(np.float32))[None].to(self.device)
            P = F.log_softmax(self.clf(t), 1).cpu().numpy()[0]
            top = np.argsort(-P)[:3]
            out["text_country"] = [{"country": self.countries[i], "prob": float(np.exp(P[i]))} for i in top]
            out["language"] = self.langs[int(f["lang"].argmax())] if f["lang"].any() else ""
            if np.exp(P.max()) >= self.p["t"]:
                score += self.p["w"] * (P - self.p["b"] * self.log_prior)[self.cell_c]

            cands = {n: r[self.gaz.pop[r] >= self.p["minpop"]] for n, r in self.gaz.candidates(f["text"]).items()
                     if n not in self.stop}
            cands = {n: r for n, r in cands.items() if len(r)}
            out["places"] = []
            for n, r in cands.items():
                big = r[np.argsort(-self.gaz.pop[r])[:3]]
                out["places"].append({"matched": n, "homonyms": int(len(r)), "largest": [
                    {"name": str(self.gaz.name[i]), "country": str(self.gaz.country[i]), "lat": float(self.gaz.lat[i]),
                     "lon": float(self.gaz.lon[i]), "population": int(self.gaz.pop[i])} for i in big]})
            if cands and self.p["g"] > 0:
                score += self.p["g"] * cell_log_density(self.gaz, cands, self.cells.lat, self.cells.lon,
                                                        self.p["sigma"])

        prob = np.exp(score - score.max())
        prob /= prob.sum()
        top = np.argsort(-prob)[:5]
        cell = lambda k: {"lat": float(self.cells.lat[k]), "lon": float(self.cells.lon[k]),  # noqa: E731
                          "country": str(self.cells.country[k])}
        out["guesses"] = [{**cell(k), "prob": float(prob[k])} for k in top]
        out["best"] = self.locate(score, pooled)       # the final answer
        out["vision_guess"] = self.locate(L, pooled)   # the same, without any text evidence
        out["refined"] = self.ret is not None
        out["text_changed_guess"] = (abs(out["best"]["lat"] - out["vision_guess"]["lat"]) > 1e-4
                                     or abs(out["best"]["lon"] - out["vision_guess"]["lon"]) > 1e-4)

        if image_id in self.truth.index:
            tr = self.truth.loc[image_id]
            out["truth"] = {"lat": float(tr.latitude), "lon": float(tr.longitude), "country": str(tr.country)}
            for key, g in (("error_km", out["best"]), ("vision_error_km", out["vision_guess"])):
                out[key] = float(haversine_np(tr.latitude, tr.longitude, g["lat"], g["lon"]))
        out["seconds"] = round(time.time() - t0, 2)
        return out


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    pred = Predictor()
    for path in sys.argv[1:]:
        p = Path(path)
        r = pred.predict(Image.open(p), p.stem)
        g = r["best"]
        print(f"\n{p.name}: {g['lat']:.3f}, {g['lon']:.3f} ({g['country']}), top cell p={r['guesses'][0]['prob']:.2f}"
              f"  [{r['seconds']} s]")
        if r["scene_text"]:
            print(f"  scene text: {r['scene_text']}")
        for b in r["boxes"]:
            if b["kind"] != "scene":
                print(f"  dropped ({b['kind']}): {b['text']}")
        for c in r.get("text_country", []):
            print(f"  text says {c['country']} ({c['prob']:.0%})")
        for m in r.get("places", []):
            print(f"  place name '{m['matched']}': {m['largest'][0]['name']}, {m['largest'][0]['country']}")
        if "truth" in r:
            print(f"  truth {r['truth']['country']}: off by {r['error_km']:.0f} km (vision alone {r['vision_error_km']:.0f} km)")


if __name__ == "__main__":
    main()
