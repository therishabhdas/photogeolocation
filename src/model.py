import numpy as np
import torch
import torch.nn as nn
from src.geo import to_xyz

def build_head(k):
    return nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 1024), nn.GELU(),
                         nn.Dropout(0.3), nn.Linear(1024, k))

class Locator:
    def __init__(self, saved, ref_emb, ref_latlon, device="cpu"):
        self.rows, self.w = saved["fit"], saved["w"]
        self.bank = torch.as_tensor(ref_emb[self.rows], dtype=torch.float32, device=device)
        self.points = torch.as_tensor(to_xyz(ref_latlon[self.rows]), dtype=torch.float32, device=device)
        self.cells = saved["cells"].to(device)
        self.centres = saved["centres"].to(device)
        self.head = build_head(saved["k"]).to(device)
        self.head.load_state_dict(saved["state"])
        self.head.eval()

    @torch.no_grad()
    def predict(self, q):
        logp = self.head(q).log_softmax(1)
        best = (self.w * (q @ self.bank.T) + logp[:, self.cells]).argmax(1)
        near = self.points[best] @ self.centres.T > np.cos(200 / 6371)
        conf = (logp.exp() * near).sum(1)
        return self.rows[best.cpu().numpy()], conf.cpu().numpy()