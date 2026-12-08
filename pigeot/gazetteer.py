"""Match place names in OCR text against the GeoNames gazetteer (cities500).

A place name on a sign points to a location directly, so unlike a learned text
model it does not depend on having seen that text in training. Every name and
alternate name of the ~240k GeoNames places with 500+ people is indexed after
normalisation (lowercase, Latin accents stripped). OCR text is matched exactly
on word n-grams (1-4 words) and, for scripts written without spaces (CJK, Thai,
Japanese), on substrings of 2-8 characters.

Many place names are also ordinary words (Centro, Park, Vila). Names whose
matches are rarely near the image on the training split are learned as stop
names (see learn_stop_names); everything else is kept.
"""
import math
import pickle
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["geonameid", "name", "asciiname", "alternatenames", "latitude", "longitude", "feature_class",
        "feature_code", "country", "cc2", "admin1", "admin2", "admin3", "admin4", "population", "elevation",
        "dem", "timezone", "modified"]
NO_SPACE = ("CJK", "HIRAGANA", "KATAKANA", "THAI")  # scripts written without spaces between words


def normalise(text: str) -> str:
    """Lowercase, strip accents from Latin letters, turn everything but letters and digits into spaces."""
    out = []
    for c in unicodedata.normalize("NFKC", text):
        if "LATIN" in unicodedata.name(c, ""):
            c = "".join(x for x in unicodedata.normalize("NFKD", c) if not unicodedata.combining(x))
        out.append(c.lower() if c.isalnum() else " ")
    return " ".join("".join(out).split())


def no_space_script(token: str) -> bool:
    return any(unicodedata.name(c, "").startswith(NO_SPACE) for c in token)


def name_ok(n: str) -> bool:
    if not n or n.isdigit():
        return False
    return len(n) >= 2 if no_space_script(n) else len(n) >= 4


class Gazetteer:
    """Building the index from the 240k-line text file takes 30+ s, so the result is cached
    next to it (<name>.index.pkl) and rebuilt only when the text file changes."""

    def __init__(self, path: Path, cache: bool = True):
        path = Path(path)
        cache_file = path.with_suffix(".index.pkl")
        stamp = (path.stat().st_size, path.stat().st_mtime_ns)
        if cache and cache_file.exists():
            try:
                with open(cache_file, "rb") as f:
                    c = pickle.load(f)
                if c["stamp"] == stamp:
                    self._from_cache(c)
                    return
            except Exception:  # unreadable or from an older version: rebuild it
                pass
        self._build(path)
        if cache:
            keys = list(self.index)
            lengths = np.array([len(self.index[k]) for k in keys], np.int64)
            c = {"stamp": stamp, "lat": self.lat, "lon": self.lon, "country": self.country, "name": self.name,
                 "pop": self.pop, "keys": keys, "offsets": np.concatenate([[0], np.cumsum(lengths)]),
                 "rows": np.concatenate([self.index[k] for k in keys]).astype(np.int32)}
            tmp = cache_file.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump(c, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(cache_file)

    def _from_cache(self, c: dict) -> None:
        self.lat, self.lon, self.country, self.name, self.pop = c["lat"], c["lon"], c["country"], c["name"], c["pop"]
        rows, off = c["rows"].astype(np.int64), c["offsets"]
        self.index = {k: rows[off[i]:off[i + 1]] for i, k in enumerate(c["keys"])}

    def _build(self, path: Path) -> None:
        df = pd.read_csv(path, sep="\t", header=None, names=COLS, usecols=range(19), quoting=3,
                         keep_default_na=False, dtype={"alternatenames": str, "country": str},
                         low_memory=False)
        self.lat = df.latitude.to_numpy(np.float32)
        self.lon = df.longitude.to_numpy(np.float32)
        self.country = df.country.to_numpy()
        self.name = df.name.to_numpy()
        self.pop = pd.to_numeric(df.population, errors="coerce").fillna(0).to_numpy(np.float64)
        index = defaultdict(set)
        for i, (a, b, alts) in enumerate(zip(df.name, df.asciiname, df.alternatenames)):
            for raw in [a, b, *alts.split(",")]:
                n = normalise(raw)
                if name_ok(n):
                    index[n].add(i)
        self.index = {k: np.fromiter(v, np.int64) for k, v in index.items()}

    def candidates(self, text: str, max_words: int = 4) -> dict:
        """Gazetteer names found in text -> array of matching place rows. Boxes are separated by ' ; '."""
        found = {}
        for box in text.split(" ; "):
            words = normalise(box).split()
            for i in range(len(words)):
                for j in range(i + 1, min(i + max_words, len(words)) + 1):
                    n = " ".join(words[i:j])
                    if n in self.index:
                        found[n] = self.index[n]
                if no_space_script(words[i]):
                    w = words[i]
                    for a in range(len(w)):
                        for b in range(a + 2, min(a + 8, len(w)) + 1):
                            if w[a:b] in self.index:
                                found[w[a:b]] = self.index[w[a:b]]
        # drop a name contained in a longer matched name ("york" inside "new york")
        return {n: r for n, r in found.items() if not any(n != m and n in m for m in found)}


def haversine_np(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def learn_stop_names(gaz: Gazetteer, texts, lats, lons, radius_km: float = 300, min_hits: int = 5,
                     min_precision: float = 0.25) -> set:
    """Names matched in >= min_hits training images whose nearest candidate place is within
    radius_km of the image less than min_precision of the time: ordinary words, not evidence."""
    hits, near = defaultdict(int), defaultdict(int)
    for text, la, lo in zip(texts, lats, lons):
        for n, rows in gaz.candidates(text).items():
            hits[n] += 1
            near[n] += haversine_np(la, lo, gaz.lat[rows], gaz.lon[rows]).min() <= radius_km
    return {n for n in hits if hits[n] >= min_hits and near[n] / hits[n] < min_precision}


def cell_log_density(gaz: Gazetteer, cands: dict, cell_lat, cell_lon, sigma_km: float, alpha: float = 0.5,
                     eps: float = 1e-3) -> np.ndarray:
    """log p(cell | matched names): each name spreads one unit of mass over its homonyms
    (weighted by population ** alpha), each homonym over nearby cells with an exp(-d/sigma) kernel."""
    dens = np.zeros(len(cell_lat))
    for rows in cands.values():
        w = (gaz.pop[rows] + 1000.0) ** alpha
        w = w / w.sum()
        d = haversine_np(gaz.lat[rows][:, None], gaz.lon[rows][:, None], cell_lat[None, :], cell_lon[None, :])
        k = np.exp(-d / sigma_km)
        k = k / (k.sum(1, keepdims=True) + 1e-12)
        dens += (w[:, None] * k).sum(0)
    dens = dens / max(len(cands), 1)
    return np.log(dens + eps / len(cell_lat)) - math.log(1 + eps)
