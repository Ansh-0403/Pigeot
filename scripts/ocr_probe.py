"""Measure how many OSV-5M images contain text, to size the text branch of PIGEOT.

For each sampled image it runs EasyOCR's text detector (works for any script)
and its Latin-script recogniser. It reports two numbers:
  * has_text_region: the detector found at least one text box
  * has_readable_text: Latin recognition found a word of 3+ letters or digits
    with confidence >= --min-conf
Per-image results go to outputs/ocr_probe/<split>_<n>.jsonl, the summary to
outputs/ocr_probe/<split>_<n>_summary.json.

    python scripts/ocr_probe.py --split test --n 2000
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pigeot import DATA, OUTPUTS  # noqa: E402

WORD = re.compile(r"[\w]{3,}", re.UNICODE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--min-conf", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import easyocr  # imported late so --help works without loading torch

    root = DATA / "osv5m"
    df = pd.read_parquet(root / f"{args.split}.parquet")
    df = df.sample(n=min(args.n, len(df)), random_state=args.seed)
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)

    out_dir = OUTPUTS / "ocr_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.split}_{len(df)}"
    rows, t0 = [], time.time()
    with open(out_dir / f"{stem}.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(df.itertuples(index=False)):
            img = np.array(Image.open(root / r.path).convert("RGB"))
            results = reader.readtext(img)
            words = [(t, float(c)) for _, t, c in results if c >= args.min_conf and WORD.search(t)]
            rec = {"id": r.id, "country": r.country, "n_boxes": len(results),
                   "has_text_region": len(results) > 0, "has_readable_text": len(words) > 0,
                   "words": words}
            rows.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(df)} images, {(time.time() - t0) / (i + 1):.2f} s/image", flush=True)

    res = pd.DataFrame(rows)
    by_country = (res.groupby("country")[["has_text_region", "has_readable_text"]].mean() * 100)
    by_country["n"] = res.groupby("country").size()
    summary = {
        "split": args.split, "n_images": len(res), "min_conf": args.min_conf,
        "pct_has_text_region": float(res.has_text_region.mean() * 100),
        "pct_has_readable_text": float(res.has_readable_text.mean() * 100),
        "seconds_per_image": (time.time() - t0) / max(len(res), 1),
        "top_countries_by_readable_text": by_country[by_country.n >= 20]
            .sort_values("has_readable_text", ascending=False).head(15).round(1).reset_index().to_dict("records"),
    }
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "top_countries_by_readable_text"}, indent=2))


if __name__ == "__main__":
    main()
