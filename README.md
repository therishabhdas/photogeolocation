# photogeolocation

A forensic machine learning project that predicts where a street view photo was taken, estimating GPS coordinates from the image alone, without relying on metadata.

Built on the free [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) dataset, it reports its best location guess, confidence radii and similar reference photos as evidence, and is scored by distance error in km.

## How it works

1. [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP) turns each photo into a vector.
2. A small network scores 2,000 map cells.
3. The reference photo that is both visually similar and in a likely cell gives the location.

## Results

Official OpenStreetView-5M test set (210,122 photos). The final model uses all 200,000 reference photos.

| Method                           | Median     | Mean        | Country   | Geoscore |
| -------------------------------- | ---------- | ----------- | --------- | -------- |
| Nearest photo, 50k references    | 641 km     | 2195 km     | 57.5%     | 2832     |
| Nearest photo, 200k references   | 454 km     | 1877 km     | 63.5%     | 3114     |
| Map cells + re-ranking           | 391 km     | 1639 km     | 65.3%     | 3236     |
| **Final model (all references)** | **387 km** | **1629 km** | **65.6%** | **3247** |

## Confidence

Each guess gets one of five confidence groups. Radii were set on half of the test creators and checked on the other half.

| Group               | 50% radius | Held  | 90% radius |
| ------------------- | ---------- | ----- | ---------- |
| 1 (least confident) | 927 km     | 52.3% | 8967 km    |
| 2                   | 618 km     | 50.9% | 7658 km    |
| 3                   | 410 km     | 48.6% | 5343 km    |
| 4                   | 248 km     | 46.3% | 3239 km    |
| 5 (most confident)  | 105 km     | 44.3% | 1546 km    |

The 90% radius held 91.9% overall.

## A leak worth knowing about

In an early test with 50,000 photos, splitting by sequence gave a 216 km median error for nearest photo. Splitting by creator gave 417 km, because the same people had photographed the same roads on both sides of the first split.

## Run it

1. On Kaggle (GPU), run `notebooks/pipeline.ipynb`.
2. Run `notebooks/evaluate.ipynb` with the pipeline output as input.
3. Put `final.pt` (from evaluate), `emb.npy` and `subset.csv` (from pipeline) in `data/`.
4. Install and start the demo:

```bash
pip install -r requirements.txt
python -m app.app --data data
```

Run the tests with `python -m pytest`.

## Project structure

- `app/app.py`: web demo
- `src/model.py`: map cell network and location search
- `src/geo.py`: distance and coordinate helpers
- `src/download.py`: downloads one shard of the dataset into `data/`
- `tests/`: unit tests
- `notebooks/pipeline.ipynb`: embedding and training
- `notebooks/evaluate.ipynb`: official test and radius calibration
- `notebooks/radius50.ipynb`: calculates the 50% radii
- `notebooks/demo.ipynb`: Kaggle demo
- `data/`: datasets and model files (gitignored)
- `results/`: output artifacts (gitignored)

## Limitations

- The 90% radius is wide, from 1546 to 8967 km.
- Within 25 km, the final model is worse than plain nearest photo (10.0% vs 12.3%).
- Tested on street view photos only; not reliable for indoor shots or close-ups.
- A guess is not proof of location. Treat it as a lead to verify.

## License and credits

Code: MIT. Data: OpenStreetView-5M (CC-BY-SA). Encoder: StreetCLIP, which has its own usage terms on its model card.
