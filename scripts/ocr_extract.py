"""Read all text in OSV-5M images with multi-script OCR.

EasyOCR's CRAFT detector finds text boxes once per image (it is script-agnostic).
Every box is then read by one recogniser per script group (Latin, Cyrillic,
Arabic, Devanagari, Bengali, Simplified and Traditional Chinese, Japanese,
Korean, Thai). The Latin reading is kept unless a non-Latin recogniser reads
mostly its own script with higher confidence. Each recogniser's confidence is
saved too, as a script feature.

Nothing is filtered here. Each box keeps its position (normalised to 0-1), so
camera overlays such as timestamps, speeds and GPS stamps can be removed in a
separate, measurable step (pigeot/text.py).

Output: outputs/ocr/<split>/shard<k>of<n>.jsonl, one line per image, including
images without text. Re-running resumes where it stopped, skipping images
found in any shard file of the split.

    python scripts/ocr_extract.py --split test
    # one process is fastest on a 6 GB GPU: two processes with eleven models each
    # run out of GPU memory, spill into shared memory and run 4x slower
"""
import argparse
import json
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import unicodedata

import cv2
import numpy as np
import pandas as pd
from bidi import get_display
from easyocr.recognition import get_text
from easyocr.utils import get_image_list
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pigeot import DATA, OUTPUTS  # noqa: E402

# One recogniser per script group. 'en' is added to non-Latin groups so mixed signs still read.
SCRIPT_GROUPS = {
    "latin": ["en", "fr", "de", "es", "pt", "it", "nl", "pl", "tr", "id", "sv", "cs", "ro"],
    "cyrillic": ["ru", "uk", "be", "bg", "mn", "en"],
    "arabic": ["ar", "fa", "ur", "en"],
    "devanagari": ["hi", "mr", "ne", "en"],
    "bengali": ["bn", "en"],
    "ch_sim": ["ch_sim", "en"],
    "ch_tra": ["ch_tra", "en"],
    "japanese": ["ja", "en"],
    "korean": ["ko", "en"],
    "thai": ["th", "en"],
}


# Unicode script names (first word of unicodedata.name) that count as each group's own script.
NATIVE = {
    "cyrillic": ("CYRILLIC",), "arabic": ("ARABIC",), "devanagari": ("DEVANAGARI",),
    "bengali": ("BENGALI",), "ch_sim": ("CJK",), "ch_tra": ("CJK",),
    "japanese": ("CJK", "HIRAGANA", "KATAKANA"), "korean": ("HANGUL",), "thai": ("THAI",),
}


def native_share(text: str, group: str) -> float:
    """Share of the letters in text that belong to the group's own script."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    own = sum(unicodedata.name(c, "").startswith(NATIVE[group]) for c in letters)
    return own / len(letters)


def pick_reading(reads: dict, j: int, min_native: float = 0.5) -> str:
    """Latin by default; a non-Latin reader wins only if it mostly outputs its own
    script and is more confident. Every non-Latin model also knows English letters,
    so comparing raw confidence alone lets them claim Latin text."""
    best, best_conf = "latin", float(reads["latin"][j][2])
    for name, r in reads.items():
        if name == "latin":
            continue
        conf = float(r[j][2])
        if conf > best_conf and native_share(r[j][1], name) >= min_native:
            best, best_conf = name, conf
    return best


def load_image(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def prefetch(pool: ThreadPoolExecutor, fn, items, ahead: int = 32):
    """Like pool.map, but only keeps `ahead` results in flight. pool.map submits
    everything at once, which decodes a whole shard into RAM (~1 MB per image)."""
    items = iter(items)
    queue = deque(pool.submit(fn, x) for _, x in zip(range(ahead), items))
    while queue:
        yield queue.popleft().result()
        nxt = next(items, None)
        if nxt is not None:
            queue.append(pool.submit(fn, nxt))


def crops_for(img: np.ndarray, hor: list, free: list, min_height: int) -> list:
    """Greyscale crops (resized to the recognisers' 64 px height) of boxes at least min_height tall,
    as EasyOCR's (corner points, crop) pairs."""
    hor = [b for b in hor if b[3] - b[2] >= min_height]
    free = [b for b in free if np.ptp(np.asarray(b)[:, 1]) >= min_height]
    if not hor and not free:
        return []
    crops, _ = get_image_list(hor, free, cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), model_height=64)
    return crops


def recognise_all(reader, crops: list, batch_size: int = 16) -> list:
    """Run one recogniser over crops from many images at once. Crops are sorted by
    width and batched with similar widths: each batch is padded to its widest crop,
    and a mixed batch makes the older (gen-1) models many times slower."""
    ignore = "".join(set(reader.character) - set(reader.lang_char))
    out = [None] * len(crops)
    order = np.argsort([c[1].shape[1] for c in crops], kind="stable")
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        chunk = [crops[j] for j in idx]
        width = max(c[1].shape[1] for c in chunk)
        res = get_text(reader.character, 64, int(width), reader.recognizer, reader.converter, chunk, ignore,
                       "greedy", 5, batch_size, 0.1, 0.5, 0.003, 0, reader.device)
        for j, r in zip(idx, res):
            text = get_display(r[1]) if reader.model_lang == "arabic" else r[1]  # right-to-left, as recognize() does
            out[j] = (r[0], text, float(r[2]))
    return out


def make_box(reads: dict, j: int, w: int, h: int) -> dict:
    """One output box from every recogniser's reading of crop j."""
    pts = np.asarray(reads["latin"][j][0], dtype=float)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    best = pick_reading(reads, j)
    return {
        "xyxy": [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)],
        "text": reads[best][j][1],
        "conf": round(reads[best][j][2], 4),
        "reader": best,
        "confs": [round(reads[n][j][2], 4) for n in reads],
    }


def load_readers():
    """The CRAFT detector and one recogniser per script group, all on the GPU."""
    import easyocr
    detector = easyocr.Reader(["en"], gpu=True, recognizer=False, verbose=False)
    readers = {name: easyocr.Reader(langs, gpu=True, detector=False, verbose=False)
               for name, langs in SCRIPT_GROUPS.items()}
    return detector, readers


def ocr_image(img: np.ndarray, detector, readers: dict, min_height: int = 10) -> dict:
    """OCR record for a single image, in the same format as the .jsonl output."""
    h, w = img.shape[:2]
    hor, free = detector.detect(img)
    crops = crops_for(img, hor[0], free[0], min_height)
    rec = {"w": w, "h": h, "boxes": []}
    if crops:
        reads = {name: recognise_all(r, crops) for name, r in readers.items()}
        rec["boxes"] = [make_box(reads, j, w, h) for j in range(len(crops))]
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="only the first N images of this shard (for testing)")
    ap.add_argument("--min-box-height", type=int, default=10,
                    help="skip text boxes shorter than this in pixels (unreadable at 512 px image height)")
    ap.add_argument("--text-batch", type=int, default=64, help="images with text to collect per recognition pass")
    args = ap.parse_args()

    root = DATA / "osv5m"
    df = pd.read_parquet(root / f"{args.split}.parquet", columns=["id", "path"])
    df = df.iloc[args.shard::args.num_shards]
    if args.limit:
        df = df.iloc[:args.limit]

    out_dir = OUTPUTS / "ocr" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"shard{args.shard}of{args.num_shards}.jsonl"
    done = set()  # ids already in any shard file of this split, so the shard count can change between runs
    for part in out_dir.glob("*.jsonl"):
        with open(part, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except json.JSONDecodeError:  # a line cut off by an interrupted run
                    pass
    df = df[~df["id"].isin(done)]
    print(f"{args.split} shard {args.shard}/{args.num_shards}: {len(done)} done, {len(df)} to go", flush=True)
    if df.empty:
        return

    detector, readers = load_readers()
    names = list(readers)

    pending, pending_crops = [], []  # images with text waiting for a batched recognition pass

    def flush_pending(f) -> None:
        if not pending:
            return
        reads = {name: recognise_all(readers[name], pending_crops) for name in names}
        for rec, lo, hi in pending:
            rec["boxes"] = [make_box(reads, j, rec["w"], rec["h"]) for j in range(lo, hi)]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        pending.clear()
        pending_crops.clear()

    t0 = time.time()
    pool = ThreadPoolExecutor(max_workers=4)
    paths = [root / p for p in df["path"]]
    images = prefetch(pool, load_image, paths)  # decodes a few images ahead of the GPU
    with open(out_file, "a", encoding="utf-8") as f:
        for i, (img_id, img) in enumerate(zip(df["id"], images)):
            h, w = img.shape[:2]
            hor, free = detector.detect(img)
            crops = crops_for(img, hor[0], free[0], args.min_box_height)
            rec = {"id": img_id, "w": w, "h": h, "boxes": []}
            if crops:
                pending.append((rec, len(pending_crops), len(pending_crops) + len(crops)))
                pending_crops.extend(crops)
                if len(pending) >= args.text_batch:
                    flush_pending(f)
            else:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (i + 1) % 500 == 0:
                f.flush()
                rate = (time.time() - t0) / (i + 1)
                print(f"{i + 1}/{len(df)}  {rate:.3f} s/image  ~{rate * (len(df) - i - 1) / 60:.0f} min left",
                      flush=True)
        flush_pending(f)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
