import glob
import numpy as np, pandas as pd, torch
from src.metrics import haversine_km, summarize

def evaluate(folder, train, valid):
    data = [np.load(f) for f in sorted(glob.glob(f"{folder}/*.npz"))]
    ids = np.concatenate([d["ids"] for d in data])
    vecs = torch.from_numpy(np.concatenate([d["vecs"] for d in data])).float().cuda()
    pos = pd.Series(np.arange(len(ids)), index=ids)

    def part(df):
        df = df[df.id.astype(str).isin(pos.index)]
        rows = torch.from_numpy(pos[df.id.astype(str)].to_numpy()).cuda()
        return df, vecs[rows]

    tr, t = part(train)
    va, v = part(valid)
    best = torch.cat([(v[i:i+1000] @ t.T).argmax(1) for i in range(0, len(v), 1000)])
    hit = tr.iloc[best.cpu().numpy()]
    d = haversine_km(va.latitude.to_numpy(), va.longitude.to_numpy(),
                     hit.latitude.to_numpy(), hit.longitude.to_numpy())
    return len(tr), len(va), summarize(d)