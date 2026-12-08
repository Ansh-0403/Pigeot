"""Download a subset of OpenStreetView-5M (osv5m/osv5m on Hugging Face).

Each image shard is a ~2.5 GB zip with roughly 50k images. The script downloads
the chosen shards plus the metadata CSVs, extracts the images, and writes
data/osv5m/<split>.parquet with metadata only for the images on disk.

Example (about 12 GB of zips for ~200k train + ~45k test images):
    python scripts/download_osv5m.py --train-shards 0 1 2 3 --test-shards 0
"""
import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pigeot import DATA  # noqa: E402

REPO = "osv5m/osv5m"
COLUMNS = ["id", "latitude", "longitude", "country", "region", "sub-region", "city",
           "unique_region", "unique_sub-region", "unique_city", "unique_country",
           "land_cover", "road_index", "drive_side", "climate", "soil", "dist_sea", "sequence"]


def fetch(filename: str, out: Path) -> Path:
    print(f"downloading {filename} ...", flush=True)
    return Path(hf_hub_download(REPO, filename, repo_type="dataset", local_dir=out))


def extract(zip_path: Path, dest: Path, keep_zip: bool) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for member in z.infolist():
            if member.is_dir() or not member.filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            target = dest / Path(member.filename).name  # flatten any folders inside the zip
            if not target.exists():
                with z.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())
    if not keep_zip:
        zip_path.unlink()


def build_index(split: str, out: Path) -> None:
    img_dir = out / "images" / split
    paths = {p.stem: p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    print(f"{split}: {len(paths)} images on disk; filtering {split}.csv ...", flush=True)
    header = pd.read_csv(out / f"{split}.csv", nrows=0).columns
    usecols = [c for c in COLUMNS if c in header]
    # Read every column as text: OSV-5M's CSVs mix types within columns, and
    # pandas 3 crashes on mixed-type warnings when reading in chunks.
    keep = []
    for chunk in pd.read_csv(out / f"{split}.csv", usecols=usecols, dtype=str, chunksize=500_000):
        keep.append(chunk[chunk["id"].isin(paths.keys())])
    df = pd.concat(keep, ignore_index=True)
    numeric = ["latitude", "longitude", "land_cover", "road_index", "drive_side", "climate", "soil", "dist_sea"]
    for c in numeric:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["path"] = df["id"].map(lambda i: str(paths[i].relative_to(out)))
    df.to_parquet(out / f"{split}.parquet", index=False)
    print(f"{split}: wrote {len(df)} rows to {out / f'{split}.parquet'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-shards", type=int, nargs="*", default=[0, 1, 2, 3])
    ap.add_argument("--test-shards", type=int, nargs="*", default=[0])
    ap.add_argument("--out", type=Path, default=DATA / "osv5m")
    ap.add_argument("--keep-zips", action="store_true")
    ap.add_argument("--index-only", nargs="*", metavar="SPLIT",
                    help="skip downloading; rebuild <split>.parquet from images already on disk")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.index_only is not None:
        for split in args.index_only or ["test", "train"]:
            build_index(split, args.out)
        return
    for split, shards in (("test", args.test_shards), ("train", args.train_shards)):
        if not shards:
            continue
        fetch(f"{split}.csv", args.out)
        for s in shards:
            z = fetch(f"images/{split}/{s:02d}.zip", args.out)
            print(f"extracting {z.name} ...", flush=True)
            extract(z, args.out / "images" / split, args.keep_zips)
        build_index(split, args.out)


if __name__ == "__main__":
    main()
