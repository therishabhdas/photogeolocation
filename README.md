# photogeolocation

A forensic machine learning project that predicts where a street view photo was taken — estimating GPS coordinates from the image alone, without relying on metadata.

Built on the free [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) dataset, the model reports its best location guess, a confidence radius, and similar reference photos as evidence, scored by distance error in km.

## Results

Official OpenStreetView-5M test set (210,122 photos).

| Method                         | Median | Mean    | Country | Geoscore |
| ------------------------------ | ------ | ------- | ------- | -------- |
| Nearest photo, 50k references  | 641 km | 2195 km | 57.5%   | 2832     |
| Nearest photo, 200k references | 454 km | 1877 km | 63.5%   | 3114     |
| Map cells + re-ranking         | 391 km | 1639 km | 65.3%   | 3236     |

## Limitations

- The confidence radius targets 90% but covered 76–89% on the test set.
- Re-ranking is worse than nearest photo within 25 km (9.4% vs 12.3%).
- Tested on street view photos only.

## Project structure

- `src/download.py` — downloads the OpenStreetView-5M dataset from Hugging Face Hub into `data/`
- `src/geo.py` — haversine distance utility for scoring predictions in km
- `notebooks/pipeline.ipynb` — end-to-end training and evaluation pipeline
- `data/` — dataset downloads (gitignored)
- `results/` — output artifacts (gitignored)

## License

MIT
