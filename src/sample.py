import numpy as np

def balanced_sample(df, n, power=0.5, seed=42):
    """Pick n rows, favouring photos from less crowded 5-degree cells."""
    cell = (np.floor(df.latitude / 5) * 1000 + np.floor(df.longitude / 5))
    weight = cell.map(cell.value_counts()).to_numpy() ** -power
    key = np.random.default_rng(seed).exponential(size=len(df)) / weight
    return df.iloc[np.argsort(key)[:n]]