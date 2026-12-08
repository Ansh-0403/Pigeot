"""Semantic geocells built from OSV-5M's administrative labels.

PIGEON builds geocells from GADM admin boundaries, merges cells that are too
small, and splits large ones with OPTICS clustering plus a Voronoi
tessellation. OSV-5M already labels every image with its country and
admin-1 region, so this version starts from those labels and:
  1. merges regions with fewer than `min_size` images into the nearest region
     of the same country (or into the nearest cell anywhere if the whole
     country is too small);
  2. splits regions with more than `max_size` images with k-means on their
     coordinates (in place of OPTICS + Voronoi).
Each cell is represented by the mean location of its training images.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .geo import haversine_matrix


@dataclass
class Geocells:
    lat: np.ndarray       # (K,) centroid latitude
    lon: np.ndarray       # (K,) centroid longitude
    country: np.ndarray   # (K,) majority country code
    labels: np.ndarray    # (N,) cell index of each training image

    @property
    def k(self) -> int:
        return len(self.lat)

    def save(self, path) -> None:
        np.savez(path, lat=self.lat, lon=self.lon, country=self.country, labels=self.labels)

    @classmethod
    def load(cls, path) -> "Geocells":
        z = np.load(path, allow_pickle=True)
        return cls(z["lat"], z["lon"], z["country"], z["labels"])


def _centroids(df: pd.DataFrame, key: str) -> pd.DataFrame:
    return df.groupby(key).agg(lat=("latitude", "mean"), lon=("longitude", "mean"),
                               n=("latitude", "size"), country=("country", lambda s: s.mode().iat[0]))


def build_geocells(df: pd.DataFrame, min_size: int = 50, max_size: int = 500, seed: int = 0) -> Geocells:
    """df needs latitude, longitude, country and unique_region columns."""
    df = df.reset_index(drop=True).copy()
    region = df["unique_region"].fillna(df["country"].fillna("??") + "_unknown")
    df["unit"] = region

    # 1. merge small regions, smallest first, until every unit has >= min_size images.
    # Centroids are updated incrementally (size-weighted), then the merges are applied once.
    cents = _centroids(df, "unit")
    merged_into = {}
    while len(cents) > 1:
        small = cents[cents.n < min_size]
        if small.empty:
            break
        name = small.n.idxmin()
        row = cents.loc[name]
        others = cents.drop(index=name)
        same = others[others.country == row.country]
        pool = same if not same.empty else others
        d = haversine_matrix([row.lat], [row.lon], pool.lat.values, pool.lon.values)[0]
        target = pool.index[int(d.argmin())]
        t = cents.loc[target]
        n = t.n + row.n
        cents.loc[target, ["lat", "lon", "n"]] = [(t.lat * t.n + row.lat * row.n) / n,
                                                  (t.lon * t.n + row.lon * row.n) / n, n]
        cents = cents.drop(index=name)
        merged_into[name] = target

    def resolve(u):
        while u in merged_into:
            u = merged_into[u]
        return u

    df["unit"] = df["unit"].map(resolve)

    # 2. split large units with k-means on coordinates
    labels = np.empty(len(df), dtype=np.int64)
    lat_c, lon_c, country_c = [], [], []
    for _, idx in df.groupby("unit").indices.items():
        sub = df.iloc[idx]
        parts = int(np.ceil(len(sub) / max_size))
        if parts > 1:
            xyz = _to_xyz(sub.latitude.values, sub.longitude.values)
            assign = KMeans(n_clusters=parts, n_init=3, random_state=seed).fit_predict(xyz)
        else:
            assign = np.zeros(len(sub), dtype=int)
        for p in range(parts):
            members = idx[assign == p]
            if len(members) == 0:
                continue
            labels[members] = len(lat_c)
            lat_c.append(df.latitude.values[members].mean())
            lon_c.append(_mean_lon(df.longitude.values[members]))
            country_c.append(df.country.iloc[members].mode().iat[0])

    return Geocells(np.array(lat_c), np.array(lon_c), np.array(country_c, dtype=object), labels)


def _to_xyz(lat, lon) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)


def _mean_lon(lon) -> float:
    """Circular mean, so cells crossing the antimeridian get a sensible centre."""
    r = np.radians(lon)
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())))


def haversine_smoothed_targets(lat, lon, cells: Geocells, true_cell, tau_km: float = 75.0) -> np.ndarray:
    """PIGEON's label smoothing: y_k ∝ exp(-(d(x, c_k) - d(x, c_true)) / tau)."""
    d = haversine_matrix(lat, lon, cells.lat, cells.lon)
    d_true = d[np.arange(len(d)), true_cell][:, None]
    y = np.exp(-(d - d_true) / tau_km)
    return y / y.sum(axis=1, keepdims=True)
