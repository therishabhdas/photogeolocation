# photogeolocation

A forensic machine learning project that predicts where a street view photo was taken — estimating GPS coordinates from the image alone, without relying on metadata.

Built on the free [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) dataset, the model reports its best location guess, a confidence radius, and similar reference photos as evidence, scored by distance error in km.

## Setup

```bash
pip install -r requirements.txt
```

## Project structure

- `src/download.py` — downloads the OpenStreetView-5M dataset from Hugging Face Hub into `data/`
- `src/geo.py` — haversine distance utility for scoring predictions in km
- `data/` — dataset downloads (gitignored)
- `results/` — output artifacts (gitignored)

## License

MIT
