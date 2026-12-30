# photogeolocation

A forensic machine learning project that predicts where a street view photo was taken — estimating GPS coordinates from the image alone, without relying on metadata.

Built on the free [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) dataset, the model reports its best location guess, a confidence radius, and similar reference photos as evidence, scored by distance error in km.

## Results so far

50,000 OpenStreetView-5M photos; validation split by creator.

| Method                     | Median error | Mean error | Within 750 km |
| -------------------------- | ------------ | ---------- | ------------- |
| Nearest photo (StreetCLIP) | 417 km       | 1383 km    | 69.7%         |
| Map cells + re-ranking     | 280 km       | 919 km     | 80.2%         |

Splitting by sequence instead gave a 216 km median for nearest photo.
This was leakage: the same creators appeared on both sides.

## Project structure

- `src/download.py` — downloads the OpenStreetView-5M dataset from Hugging Face Hub into `data/`
- `src/geo.py` — haversine distance utility for scoring predictions in km
- `notebooks/pipeline.ipynb` — end-to-end training and evaluation pipeline
- `data/` — dataset downloads (gitignored)
- `results/` — output artifacts (gitignored)

## License

MIT
