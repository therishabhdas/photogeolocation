import pandas as pd
import numpy as np
from sklearn.neighbors import BallTree

def is_val(sequence, percent=5):
    """Same sequence always lands on the same side."""
    h = pd.util.hash_pandas_object(sequence.astype(str), index=False)
    return (h % 100) < percent

def drop_near(train, valid, km=1.0):
    """Remove training photos within km of any validation photo."""
    tree = BallTree(np.radians(valid[["latitude", "longitude"]].to_numpy()), metric="haversine")
    dist, _ = tree.query(np.radians(train[["latitude", "longitude"]].to_numpy()), k=1)
    return train[dist[:, 0] * 6371.0088 > km]