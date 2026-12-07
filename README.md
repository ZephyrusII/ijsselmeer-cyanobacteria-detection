# Detecting blue-green algae in the IJsselmeer

Proof of concept (2025): Sentinel-3 OLCI satellite data + an Isolation Forest
(unsupervised anomaly detection) to estimate which part of the IJsselmeer is
bloom-like (cyanobacteria) on each day.

## Files

| File | What it does |
|---|---|
| `preprocessing.py` | **Step 1.** Downloads Sentinel-3 OLCI L1B data, removes no-data and cloudy pixels, skips cloudy days, removes the shore buffer and makes the features. Output: `features/ijsselmeer_features.csv` |
| `isolation_forest_model.py` | **Step 2.** Runs the Isolation Forest on the features and makes the results. Output: `model_results/` |
| `vrouwezand_check.py` | **Step 3 (test).** Looks at the model results in the 3 x 3 pixels around station Vrouwezand and compares them with the Rijkswaterstaat cell counts (model score, 620 nm dip and % bloom-like). Output: `model_results/vrouwezand_*` |
| `vrouwezand_rws_samples.csv` | Rijkswaterstaat water samples at Vrouwezand (2019-2024): total cyanobacteria cells per ml, added up from the MWTL lab tables |
| `make_preprocessing_flowchart.py` | Draws `preprocessing_flowchart.png` (the preprocessing steps) |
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
3. Run the preprocessing (downloads only dates you do not have yet):
   ```
   py preprocessing.py
   ```
4. Run the model:
   ```
   py isolation_forest_model.py
   ```

5. Optional, look at station Vrouwezand:
   ```
   py vrouwezand_check.py
   ```

Without `credentials.py`, `preprocessing.py` skips the download and uses the CSVs
already in `ijsselmeer_s3_tables/`.

The data and results folders are not on GitHub (too big); the scripts make them again.
