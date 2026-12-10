# Detecting blue-green algae in the IJsselmeer

Proof of concept (2025): Sentinel-3 OLCI satellite data + an Isolation Forest
(unsupervised anomaly detection) to estimate which part of the IJsselmeer is
bloom-like (cyanobacteria) on each day.

See `PROJECT_LOG.md` for all steps, tests, results and decisions.

## Files

| File | What it does |
|---|---|
| `preprocessing.py` | **Step 1.** Downloads Sentinel-3 OLCI L1B data, removes no-data and cloudy pixels, skips cloudy days, removes the shore buffer and makes the features. Output: `features/ijsselmeer_features.csv` |
| `isolation_forest_model.py` | **Step 2.** Runs the Isolation Forest on the features and makes the results. Output: `model_results/` |
| `vrouwezand_check.py` | **Step 3.** Compares the model results around station Vrouwezand (3 × 3 and 5 × 5 pixels) with the Rijkswaterstaat water samples. Output: `vrouwezand_samples.csv`, `vrouwezand_per_date.csv` and a figure in `model_results/` |
| `vrouwezand_rws_samples.csv` | Rijkswaterstaat cyanobacteria counts (cells/ml) at Vrouwezand, used in step 3 |
| `ijsselmeer.geojson` | Outline of the lake, drawn in the Copernicus Browser |
| `credentials_example.py` | Template for your Copernicus login |

## How to run (Windows)

1. Install the packages:
   ```
   py -m pip install sentinelhub pandas numpy scikit-learn matplotlib
   ```
2. Copy `credentials_example.py` to `credentials.py` and paste your own
   Copernicus Data Space OAuth client ID and secret in it.
   `credentials.py` is in `.gitignore`, so it is never uploaded.
3. Run the preprocessing:
   ```
   py preprocessing.py
   ```
   At the top of `preprocessing.py` you can set:
   - `DOWNLOAD = True` to download new dates (slow, only needed once).
     Every day with at least 10% clear water is saved (`DOWNLOAD_MIN_CLEAR`).
     After the first download, set it back to `False`.
   - `DOWNLOAD = False` to skip the download and only use the CSVs already in
     `ijsselmeer_s3_tables/`.
   - `MIN_CLEAR_FRACTION` for the share of the whole lake that has to be clear
     for a day to be used (tested with 0.1 / 0.3 / 0.5 / 0.7 / 0.9).
4. Run the model:
   ```
   py isolation_forest_model.py
   ```
5. Compare the results with the Rijkswaterstaat samples at Vrouwezand:
   ```
   py vrouwezand_check.py
   ```

The data and results folders are not on GitHub (too big); the scripts make them again.
