import numpy as np
from src.metrics import haversine_km

def best_single_point(lat, lon, n=20000, seed=42):
    rng = np.random.default_rng(seed)
    i = rng.choice(len(lat), min(n, len(lat)), replace=False)
    lat, lon = lat[i], lon[i]
    cands = np.unique(np.round(np.c_[lat, lon] / 2) * 2, axis=0)
    scores = [np.median(haversine_km(a, o, lat, lon)) for a, o in cands]
    return cands[int(np.argmin(scores))]