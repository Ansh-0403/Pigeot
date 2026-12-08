"""Distance helpers and the standard geolocation metrics used by PIGEON and OSV-5M."""
import numpy as np

EARTH_RADIUS_KM = 6371.0

# Radii used in the PIGEON paper (street, city, region, country, continent).
THRESHOLDS_KM = (1, 25, 200, 750, 2500)


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Inputs in degrees; arrays broadcast."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def haversine_matrix(lat, lon, lat_c, lon_c):
    """Distances (km) between N points and K points, shape (N, K)."""
    return haversine(np.asarray(lat)[:, None], np.asarray(lon)[:, None],
                     np.asarray(lat_c)[None, :], np.asarray(lon_c)[None, :])


def geo_metrics(pred_lat, pred_lon, true_lat, true_lon, pred_country=None, true_country=None):
    """Return % within each threshold, mean/median error and (optionally) country accuracy."""
    d = haversine(np.asarray(pred_lat), np.asarray(pred_lon), np.asarray(true_lat), np.asarray(true_lon))
    out = {f"acc@{t}km": float((d <= t).mean() * 100) for t in THRESHOLDS_KM}
    out["mean_km"] = float(d.mean())
    out["median_km"] = float(np.median(d))
    if pred_country is not None and true_country is not None:
        out["country_acc"] = float((np.asarray(pred_country) == np.asarray(true_country)).mean() * 100)
    out["n"] = int(len(d))
    return out
