"""Embed OSV-5M images with StreetCLIP (frozen) and save the features.

StreetCLIP (geolocal/StreetCLIP) is CLIP ViT-L/14-336 with continued
pretraining for geolocation by the PIGEON authors, so it replaces PIGEON's
own contrastive pretraining step, whose weights were never released.

Writes to outputs/embeddings/<split>/:
  pooled.npy  vision pooler output (N, 1024), the features PIGEON puts its geocell head on
  proj.npy    CLIP image embedding (N, 768), in the same space as the CLIP text encoder
  ids.npy     image ids in the same order as the rows

    python scripts/embed_streetclip.py --split train --batch-size 64
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pigeot import DATA, OUTPUTS  # noqa: E402

MODEL = "geolocal/StreetCLIP"


class Images(Dataset):
    def __init__(self, root: Path, paths, processor):
        self.root, self.paths, self.processor = root, list(paths), processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.root / self.paths[i]).convert("RGB")
        return self.processor(images=img, return_tensors="pt")["pixel_values"][0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="embed only the first N images (for testing)")
    args = ap.parse_args()

    from transformers import CLIPModel, CLIPProcessor

    root = DATA / "osv5m"
    df = pd.read_parquet(root / f"{args.split}.parquet")
    if args.limit:
        df = df.head(args.limit)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    model.eval().to(device)
    processor = CLIPProcessor.from_pretrained(MODEL)

    loader = DataLoader(Images(root, df["path"], processor), batch_size=args.batch_size,
                        num_workers=args.workers, pin_memory=device == "cuda")
    pooled, proj = [], []
    with torch.inference_mode():
        for b, pix in enumerate(loader):
            out = model.vision_model(pixel_values=pix.to(device, model.dtype))
            pooled.append(out.pooler_output.half().cpu().numpy())
            proj.append(model.visual_projection(out.pooler_output).half().cpu().numpy())
            if (b + 1) % 50 == 0:
                print(f"{(b + 1) * args.batch_size}/{len(df)}", flush=True)

    out_dir = OUTPUTS / "embeddings" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "pooled.npy", np.concatenate(pooled))
    np.save(out_dir / "proj.npy", np.concatenate(proj))
    np.save(out_dir / "ids.npy", df["id"].to_numpy())
    print(f"saved {len(df)} embeddings to {out_dir}")


if __name__ == "__main__":
    main()
