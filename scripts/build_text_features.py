"""Turn raw OCR output into per-image text features for the fusion model.

Steps:
  1. learn frequent overlay strings from the training split's OCR (pigeot/text.py);
  2. keep each image's scene text, dropping overlays and recogniser noise;
  3. build features for every image, aligned with the StreetCLIP embedding order:
       emb     multilingual sentence embedding of the scene text (zeros if none)
       script  share of letters in each Unicode script
       readers highest confidence of each script recogniser over the scene boxes
       lang    langid probabilities over its 97 languages
       stats   number of scene boxes, mean confidence, log character count
       mask    1 if the image has scene text
Writes outputs/text/<variant>/<split>.npz and <split>.parquet (the text itself),
plus summary.json with how much text survives each filter.

    python scripts/build_text_features.py
    python scripts/build_text_features.py --no-filter   # ablation: overlays left in
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pigeot import DATA, OUTPUTS  # noqa: E402
from pigeot.text import SCRIPTS, clean_record, learn_frequent_overlays, load_ocr, script_histogram  # noqa: E402

ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def reading_order(boxes):
    """Top-to-bottom, then left-to-right, in rough rows."""
    return sorted(boxes, key=lambda b: (round(b["xyxy"][1] * 20), b["xyxy"][0]))


def image_features(rec: dict, frequent: set, identifier, langs: list, no_filter: bool = False,
                   min_conf: float = 0.3) -> dict:
    """Scene text and every text feature except the sentence embedding, for one OCR record."""
    if no_filter:
        kept = [b for b in rec["boxes"] if b["text"].strip()]
        c = {"scene": kept, "n_overlay": 0, "n_noise": len(rec["boxes"]) - len(kept)}
    else:
        c = clean_record(rec, frequent, min_conf=min_conf)
    scene = reading_order(c["scene"])
    text = " ; ".join(b["text"].strip() for b in scene)
    f = {"text": text, "scene": scene, "n_boxes": len(rec["boxes"]), "n_overlay": c["n_overlay"],
         "n_noise": c["n_noise"], "mask": float(bool(scene)),
         "script": np.zeros(len(SCRIPTS), np.float32), "readers": np.zeros(10, np.float32),
         "lang": np.zeros(len(langs), np.float32), "stats": np.zeros(3, np.float32)}
    if scene:
        f["script"] = script_histogram(text)
        f["readers"] = np.max([b["confs"] for b in scene], axis=0).astype(np.float32)
        f["stats"] = np.array([len(scene), np.mean([b["conf"] for b in scene]), np.log1p(len(text))], np.float32)
        if sum(ch.isalpha() for ch in text) >= 3:  # language ID needs a few letters
            ranked = dict(identifier.rank(text))
            f["lang"] = np.array([ranked[name] for name in langs], np.float32)
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-filter", action="store_true", help="keep overlays (only drop empty boxes)")
    ap.add_argument("--min-conf", type=float, default=0.3)
    ap.add_argument("--encoder", default=ENCODER)
    args = ap.parse_args()

    import langid
    from langid.langid import LanguageIdentifier, model as lid_model
    from sentence_transformers import SentenceTransformer

    variant = "raw" if args.no_filter else "clean"
    out_dir = OUTPUTS / "text" / variant
    out_dir.mkdir(parents=True, exist_ok=True)

    metas, ocr = {}, {}
    for split in ("train", "test"):
        ids = np.load(OUTPUTS / "embeddings" / split / "ids.npy", allow_pickle=True)
        meta = pd.read_parquet(DATA / "osv5m" / f"{split}.parquet", columns=["id", "sequence", "country"])
        metas[split] = meta.set_index("id").loc[ids].reset_index()
        ocr[split] = {r["id"]: r for r in load_ocr(OUTPUTS / "ocr" / split)}
        missing = len(set(ids) - set(ocr[split]))
        print(f"{split}: {len(ocr[split])} OCR records, {missing} images not OCR'd yet (treated as no text)")

    if args.no_filter:
        frequent = set()
    else:
        seq_of = dict(zip(metas["train"]["id"], metas["train"]["sequence"].fillna(metas["train"]["id"])))
        frequent = learn_frequent_overlays(ocr["train"].values(), seq_of)
        (out_dir / "frequent_overlays.json").write_text(json.dumps(sorted(frequent), ensure_ascii=False, indent=1),
                                                        encoding="utf-8")
        print(f"{len(frequent)} frequent overlay strings learned from train")

    identifier = LanguageIdentifier.from_modelstring(lid_model, norm_probs=True)
    langs = list(identifier.nb_classes)
    encoder = SentenceTransformer(args.encoder, device="cuda")
    summary = {"variant": variant, "encoder": args.encoder, "n_frequent_overlays": len(frequent),
               "languages": langs, "scripts": SCRIPTS}

    for split in ("train", "test"):
        meta, recs = metas[split], ocr[split]
        texts, rows = [], []
        script = np.zeros((len(meta), len(SCRIPTS)), np.float32)
        readers = np.zeros((len(meta), 10), np.float32)
        lang = np.zeros((len(meta), len(langs)), np.float32)
        stats = np.zeros((len(meta), 3), np.float32)
        mask = np.zeros(len(meta), np.float32)
        for i, img_id in enumerate(meta["id"]):
            rec = recs.get(img_id, {"id": img_id, "boxes": []})
            f = image_features(rec, frequent, identifier, langs, args.no_filter, args.min_conf)
            texts.append(f["text"])
            rows.append({"id": img_id, "text": f["text"], "n_boxes": f["n_boxes"], "n_scene": len(f["scene"]),
                         "n_overlay": f["n_overlay"], "n_noise": f["n_noise"]})
            mask[i], script[i], readers[i], lang[i], stats[i] = (f[k] for k in
                                                                ("mask", "script", "readers", "lang", "stats"))

        has = np.flatnonzero(mask)
        emb = np.zeros((len(meta), encoder.get_sentence_embedding_dimension()), np.float32)
        if len(has):
            emb[has] = encoder.encode([texts[i] for i in has], batch_size=256, show_progress_bar=False,
                                      normalize_embeddings=True)
        np.savez(out_dir / f"{split}.npz", ids=meta["id"].to_numpy(), emb=emb, script=script, readers=readers,
                 lang=lang, stats=stats, mask=mask)
        df = pd.DataFrame(rows)
        df["lang"] = [langs[int(lang[i].argmax())] if lang[i].any() else "" for i in range(len(meta))]
        df.to_parquet(out_dir / f"{split}.parquet", index=False)

        by_country = pd.DataFrame({"country": meta["country"], "scene": mask}).groupby("country")["scene"]
        summary[split] = {
            "n_images": len(meta),
            "pct_any_box": float((df.n_boxes > 0).mean() * 100),
            "pct_overlay_box": float((df.n_overlay > 0).mean() * 100),
            "pct_scene_text": float(mask.mean() * 100),
            "top_countries_by_scene_text": (by_country.mean() * 100)[by_country.size() >= 100]
                .sort_values(ascending=False).head(15).round(1).to_dict(),
        }
        print(f"{split}: {summary[split]['pct_any_box']:.1f}% any box, "
              f"{summary[split]['pct_overlay_box']:.1f}% with an overlay, "
              f"{summary[split]['pct_scene_text']:.1f}% with scene text", flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
