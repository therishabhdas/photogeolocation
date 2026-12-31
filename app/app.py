import argparse
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from transformers import CLIPModel, CLIPProcessor

from src.model import Locator

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data", help="folder with final.pt, emb.npy, subset.csv")
parser.add_argument("--share", action="store_true", help="create a public link")
args = parser.parse_args()
find = lambda name: next(Path(args.data).rglob(name))
device = "cuda" if torch.cuda.is_available() else "cpu"

saved = torch.load(find("final.pt"), map_location=device, weights_only=False)
radius50 = saved.get("radius50")
if radius50 is None:  # older model files don't store the 50% radii
    assert np.allclose(saved["radius"], [8967, 7658, 5343, 3239, 1546], atol=5), \
        "Different model: recalculate the 50% radii"
    radius50 = [927, 618, 410, 248, 105]

emb = np.load(find("emb.npy")).astype("float32")
ref = pd.read_csv(find("subset.csv"), dtype={"id": str}, low_memory=False)
locator = Locator(saved, emb, ref[["latitude", "longitude"]].to_numpy(), device)
clip = CLIPModel.from_pretrained("geolocal/StreetCLIP").eval().to(device)
proc = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")

def circle(lat, lon, radius):
    b, d = np.linspace(0, 2 * np.pi, 200), radius / 6371
    p, l = np.radians(lat), np.radians(lon)
    p2 = np.arcsin(np.sin(p) * np.cos(d) + np.cos(p) * np.sin(d) * np.cos(b))
    l2 = l + np.arctan2(np.sin(b) * np.sin(d) * np.cos(p), np.cos(d) - np.sin(p) * np.sin(p2))
    return np.degrees(p2), (np.degrees(l2) + 180) % 360 - 180

@torch.no_grad()
def locate(image):
    if image is None:
        return "Upload a street photo first.", None
    x = proc(images=image.convert("RGB"), return_tensors="pt")["pixel_values"].to(device)
    f = clip.visual_projection(clip.vision_model(pixel_values=x).pooler_output)
    f = torch.nn.functional.normalize(f.float(), dim=1)
    rows, conf = locator.predict(f)
    g = np.searchsorted(saved["edges"], conf[0])
    half, wide = radius50[g], saved["radius"][g]
    guess = ref.iloc[rows[0]]

    text = (f"**Best guess:** {guess.latitude:.3f}, {guess.longitude:.3f} ({guess.country})\n\n"
            f"**Confidence group:** {g + 1} of 5 (5 is most confident)\n\n"
            f"**50% radius (44–52% in testing):** {half:.0f} km\n\n"
            f"**90% radius (91.9% in testing):** {wide:.0f} km\n\n**Most similar photos:**\n")
    for i in (f @ locator.bank.T)[0].topk(5).indices.tolist():
        r = ref.iloc[locator.rows[i]]
        text += f"- [{r.country}](https://www.mapillary.com/app/?pKey={r.id})\n"

    fig = go.Figure()
    for label, radius in (("50% radius", half), ("90% radius", wide)):
        lat, lon = circle(guess.latitude, guess.longitude, radius)
        fig.add_trace(go.Scattergeo(lat=lat, lon=lon, mode="lines", name=label))
    fig.add_trace(go.Scattergeo(lat=[guess.latitude], lon=[guess.longitude],
                                mode="markers", marker_size=12, name="guess"))
    fig.update_geos(showcountries=True)
    return text, fig

gr.Interface(locate, gr.Image(type="pil"), [gr.Markdown(), gr.Plot()],
             title="photogeolocation").launch(share=args.share)