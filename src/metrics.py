import numpy as np

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def summarize(dist_km):
    d = np.asarray(dist_km)
    out = {"median_km": np.median(d), "mean_km": d.mean(),
           "geoscore": (5000 * np.exp(-d / 1492.7)).mean()}
    for r in (25, 200, 750, 2500):
        out[f"within_{r}km_pct"] = 100 * (d <= r).mean()
    return {k: round(float(v), 1) for k, v in out.items()}