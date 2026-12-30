from zipfile import ZipFile
from huggingface_hub import hf_hub_download

def get(name):
    return hf_hub_download("osv5m/osv5m", name, repo_type="dataset", local_dir="data")

get("train.csv")
ZipFile(get("images/train/00.zip")).extractall("data/images/train")