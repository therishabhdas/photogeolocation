import io, os, zipfile
import numpy as np, torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from huggingface_hub import hf_hub_download
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

class ZipImages(Dataset):
    def __init__(self, path, wanted, processor):
        self.path, self.processor, self.zip = path, processor, None
        with zipfile.ZipFile(path) as z:
            pairs = [(n, os.path.splitext(os.path.basename(n))[0]) for n in z.namelist()]
        self.items = [p for p in pairs if p[1] in wanted]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        self.zip = self.zip or zipfile.ZipFile(self.path)
        name, image_id = self.items[i]
        img = Image.open(io.BytesIO(self.zip.read(name))).convert("RGB")
        return self.processor(images=img, return_tensors="pt")["pixel_values"][0], image_id

def embed_shards(model_name, shards, wanted, folder):
    os.makedirs(folder, exist_ok=True)
    processor = CLIPImageProcessor.from_pretrained(model_name)
    model = CLIPVisionModelWithProjection.from_pretrained(model_name).eval().cuda()
    for s in shards:
        out = f"{folder}/{s}.npz"
        if os.path.exists(out):
            continue  # already done, so reruns resume
        path = hf_hub_download("osv5m/osv5m", f"images/train/{s}.zip",
                               repo_type="dataset", local_dir="/tmp/osv")
        ids, vecs = [], []
        loader = DataLoader(ZipImages(path, wanted, processor), batch_size=64, num_workers=4)
        with torch.inference_mode(), torch.autocast("cuda"):
            for pixels, batch_ids in loader:
                v = model(pixel_values=pixels.cuda()).image_embeds.float()
                vecs.append(torch.nn.functional.normalize(v, dim=1).half().cpu().numpy())
                ids += list(batch_ids)
        np.savez(out, ids=np.array(ids), vecs=np.concatenate(vecs))
        os.remove(path)
        print(s, len(ids))