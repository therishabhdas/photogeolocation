import pandas as pd

def is_val(sequence, percent=5):
    """Same sequence always lands on the same side."""
    h = pd.util.hash_pandas_object(sequence.astype(str), index=False)
    return (h % 100) < percent