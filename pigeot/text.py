"""Clean OCR output into usable text, and turn it into features.

Most text that OCR finds in OSV-5M is not scene text but overlays burned in by
the capture device: timestamps, speeds, camera brands, contributor watermarks
and sometimes GPS coordinates. Coordinates give the answer away, and
watermarks tie an image to one contributor (and so one country), so both are
shortcuts, not visual or textual evidence. This module drops them:

  1. pattern rules: coordinates, dates, times, speeds, altitudes and known
     device names;
  2. a frequency rule, learned from the training split only: a normalised
     string seen in many different sequences, nearly always near the top or
     bottom edge of the frame, is an overlay;
  3. a confidence floor and a minimum length, to drop recogniser noise.

What is left is the image's scene text.
"""
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# --- rule 1: overlay patterns ------------------------------------------------
_NUM = r"\d{1,3}[.,]\d{3,}"
OVERLAY_PATTERNS = [
    re.compile(rf"[NSEW]\s*{_NUM}", re.I),                              # N49.6050, E40.5510
    re.compile(rf"{_NUM}\s*[NSEW]\b", re.I),                            # 49.6050N
    re.compile(rf"-?{_NUM}\s*[,;\s]\s*-?{_NUM}"),                       # 43.22935 28.00177
    re.compile(r"\d{1,3}\s*[°*ºª]\s*\d{1,2}\s*['’]"),                  # 3°26' (degrees, minutes)
    re.compile(r"(?:19|20)\d{2}\s*[/\-.]\s*(?:0?[1-9]|1[0-2])\s*[/\-.]\s*\d{1,2}"),  # 2016/11/04
    re.compile(r"\d{1,2}\s*[/\-.]\s*\d{1,2}\s*[/\-.]\s*(?:19|20)\d{2}"),           # 19-10-2017
    re.compile(r"(?:19|20)\d{2}\s*[/\-]\s*(?:0?[1-9]|1[0-2])\b"),                   # 2019-09
    re.compile(r"\b-?\d{1,3}[.,]\d{4,}"),                               # 3.555683 on its own
    re.compile(r"\b(?:lat|lng|lon|long|latitude|longitude|gps|alt)\b\s*[:=]?", re.I),
    re.compile(r"(?<!\d)(?:[01]?\d|2[0-3])\s*[:.*]\s*[0-5]\d\s*[:.*]\s*[0-5]\d"),  # 08:29:23, 08.29.23
    re.compile(r"[\dOoZzSs]{2,3}\s*(?:km\s*[/l|i1]?\s*[hn]|kmh|mph|k/h)", re.I),  # 114km/h, OZZMPH, 078 kmin
    re.compile(r"@|www|\.com\b|https?:", re.I),                         # contributor emails and URLs
    re.compile(r"\d+(?:[.,]\d+)?\s*m\s*,\s*\d+", re.I),                 # 253.2m, 318 (altitude, heading)
]
DEVICE_PATTERNS = [
    re.compile(r"[bp]lack\s*[vu]u?e", re.I),        # BlackVue and misreadings (BLACKUUE, PLACKUUE)
    re.compile(r"cyc.{1,2}oscope", re.I),            # cycloscope, cycioscope, cycıoscope
    re.compile(r"\b[1il]?\s*ch\s*[fu]hd\b", re.I),   # 1CH FHD, ICH UHD
]
DEVICE_WORDS = {
    "garmin", "blackvue", "blackuue", "advocam", "mivue", "transcend", "roadroid", "roadroids",
    "motormannen", "cycioscope", "cycloscope", "zomai", "fhd", "1chfhd", "ichfhd", "ichuhd", "hdr",
    "gopro", "viofo", "nextbase", "xiaomi", "70mai", "mapillary", "fotot", "insamlat",
}
EDGE = 0.12  # boxes within this fraction of the top or bottom edge are in the overlay band


def norm_key(text: str) -> str:
    """Lowercased letters only, for counting repeated strings across images."""
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalpha())


def in_edge_band(xyxy) -> bool:
    return xyxy[3] <= EDGE or xyxy[1] >= 1 - EDGE


# Cyrillic letters that look like Latin ones: a Cyrillic recogniser reads "034MPH" as "ОЗ4МРН".
_CYR_TO_LATIN = str.maketrans("АВЕКМНОРСТХакмнорстхЗ", "ABEKMHOPCTXakmhopctx3")


def fold_lookalikes(text: str) -> str:
    """Map Cyrillic lookalikes to Latin, and a letter O next to a digit to zero."""
    t = unicodedata.normalize("NFKC", text).translate(_CYR_TO_LATIN)
    return re.sub(r"(?<=\d)[Oo]|[Oo](?=\d)", "0", t)


def matches_overlay_pattern(text: str) -> bool:
    folded = fold_lookalikes(text)
    if any(p.search(t) for p in OVERLAY_PATTERNS for t in (text, folded)):
        return True
    if any(p.search(folded) for p in DEVICE_PATTERNS):
        return True
    words = re.findall(r"\w+", folded.lower())
    return any(w in DEVICE_WORDS for w in words)


def digit_share(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    return sum(c.isdigit() for c in chars) / len(chars) if chars else 0.0


# --- rule 2: frequent overlay strings, learned on train ----------------------
def learn_frequent_overlays(records, sequence_of: dict, min_sequences: int = 20,
                            min_edge_share: float = 0.8, min_len: int = 3) -> set:
    """Normalised strings seen in >= min_sequences different sequences, at least
    min_edge_share of the time in the edge band. Real signs rarely repeat
    verbatim across that many unrelated drives, and almost never at the frame edge."""
    seqs, edge, total = defaultdict(set), Counter(), Counter()
    for rec in records:
        for b in rec["boxes"]:
            k = norm_key(b["text"])
            if len(k) < min_len:
                continue
            seqs[k].add(sequence_of.get(rec["id"], rec["id"]))
            total[k] += 1
            edge[k] += in_edge_band(b["xyxy"])
    return {k for k in seqs if len(seqs[k]) >= min_sequences and edge[k] / total[k] >= min_edge_share}


# --- rule 3 and the full filter -----------------------------------------------
def classify_box(b: dict, frequent: set, min_conf: float = 0.3, min_alnum: int = 2) -> str:
    """'overlay', 'noise' or 'scene'."""
    text = b["text"]
    if matches_overlay_pattern(text) or norm_key(text) in frequent:
        return "overlay"
    if in_edge_band(b["xyxy"]) and (digit_share(text) >= 0.5 or re.search(r"(?:19|20)\d{2}", text)):
        return "overlay"  # numbers or a year at the frame edge: counters, stamps, watermarks
    if b["conf"] < min_conf or sum(c.isalnum() for c in text) < min_alnum:
        return "noise"
    return "scene"


def clean_record(rec: dict, frequent: set, **kw) -> dict:
    """Split an OCR record's boxes into scene text, overlays and noise."""
    out = {"id": rec.get("id"), "scene": [], "n_overlay": 0, "n_noise": 0}
    for b in rec["boxes"]:
        kind = classify_box(b, frequent, **kw)
        if kind == "scene":
            out["scene"].append(b)
        else:
            out[f"n_{kind}"] += 1
    return out


def load_ocr(split_dir: Path) -> list:
    """All OCR records of a split, one per image id (later lines win)."""
    recs = {}
    for part in sorted(Path(split_dir).glob("*.jsonl")):
        with open(part, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                recs[r["id"]] = r
    return list(recs.values())


# --- script features -----------------------------------------------------------
SCRIPTS = ["LATIN", "CYRILLIC", "GREEK", "ARABIC", "HEBREW", "DEVANAGARI", "BENGALI", "THAI",
           "CJK", "HIRAGANA", "KATAKANA", "HANGUL", "GEORGIAN", "ARMENIAN", "OTHER"]


def script_histogram(text: str) -> np.ndarray:
    """Share of letters in each Unicode script."""
    h = np.zeros(len(SCRIPTS), dtype=np.float32)
    for c in text:
        if not c.isalpha():
            continue
        name = unicodedata.name(c, "")
        for i, s in enumerate(SCRIPTS[:-1]):
            if name.startswith(s):
                h[i] += 1
                break
        else:
            h[-1] += 1
    return h / h.sum() if h.sum() else h
