"""
Proof of concept: Isolation Forest on Sentinel-3 OLCI data of the IJsselmeer (2025).

What it does:
  1. Reads all CSVs from the download script (one per date) into one table.
  2. Makes the features:
       - dip_pct      : how deep the 620 nm dip is, as a % of the expected value
       - dip_vs_normal: the dip compared to that same pixel's normal (its median
                        over the whole year), so every pixel is compared with itself
       - peak709_pct  : the 709 nm peak (B11), which rises when there is a lot of algae
  3. Trains an Isolation Forest on all pixels of all dates.
  4. Marks a pixel as "bloom-like" when it is an anomaly AND its dip is deeper than
     normal (an anomaly can also be "too shallow", which is not a bloom).
  5. Saves:
       - results_per_pixel.csv : every pixel with its score and flag
       - results_per_date.csv  : % of the lake flagged per date
       - percent_flagged_2025.png : that % over the year
       - maps_top_dates.png       : maps of the dates with the most flagged lake

Before running:
  py -m pip install pandas numpy scikit-learn matplotlib
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------
INPUT_FOLDER = "ijsselmeer_s3_tables"
OUTPUT_FOLDER = "model_results"
CONTAMINATION = 0.05      # expected share of anomalies (5%); change to test
SHORE_BUFFER = 1          # pixels removed along the shore (mixed land/water) 1 stands for 300
RANDOM_STATE = 42         # same result every run random number chosen between 1-123
N_MAPS = 6                # how many dates to show as maps no effect on results just for showing of results

FEATURES = ["dip_pct", "dip_vs_normal", "peak709_pct"]


def load_data():
    """Read all date CSVs into one table."""
    files = sorted(glob.glob(os.path.join(INPUT_FOLDER, "ijsselmeer_*.csv")))
    if not files:
        raise SystemExit(f"No CSV files found in '{INPUT_FOLDER}'")
    data = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    print(f"Loaded {len(files)} dates, {len(data):,} pixels")
    return data


def add_pixel_id(data):
    """Give every lake pixel a fixed row/column, so it can be followed over time."""
    lons = np.sort(data["longitude"].round(6).unique())
    lats = np.sort(data["latitude"].round(6).unique())[::-1]
    data["col"] = np.searchsorted(lons, data["longitude"].round(6))
    data["row"] = np.searchsorted(-lats, -data["latitude"].round(6))
    data["pixel"] = data["row"] * len(lons) + data["col"]
    return data, len(lats), len(lons)


def remove_shore(data, n_rows, n_cols):
    """Remove pixels next to land: they mix land and water."""
    lake = np.zeros((n_rows, n_cols), bool)
    lake[data["row"], data["col"]] = True
    inner = lake.copy()
    for _ in range(SHORE_BUFFER):
        shrunk = inner.copy()
        shrunk[1:, :] &= inner[:-1, :]
        shrunk[:-1, :] &= inner[1:, :]
        shrunk[:, 1:] &= inner[:, :-1]
        shrunk[:, :-1] &= inner[:, 1:]
        inner = shrunk
    keep = inner[data["row"], data["col"]]
    print(f"Shore buffer removed {(~keep).sum():,} pixels")
    return data[keep].copy()


def make_features(data):
    """Turn the bands into the features the model uses."""
    # 620 nm dip as a % of the expected value (line between 560 and 665 nm)
    expected_620 = data["B06"] + (data["B08"] - data["B06"]) * (620 - 560) / (665 - 560)
    data["dip_pct"] = (expected_620 - data["B07"]) / expected_620 * 100

    # same dip compared to this pixel's own normal over the year
    data["dip_vs_normal"] = data["dip_pct"] - data.groupby("pixel")["dip_pct"].transform("median")

    # 709 nm peak above the line between 665 (B08) and 754 nm (B12), as a %
    expected_709 = data["B08"] + (data["B12"] - data["B08"]) * (709 - 665) / (754 - 665)
    data["peak709_pct"] = (data["B11"] - expected_709) / expected_709 * 100
    return data


def run_model(data):
    """Train the Isolation Forest and flag the anomalies."""
    model = IsolationForest(n_estimators=200, contamination=CONTAMINATION,
                            random_state=RANDOM_STATE, n_jobs=-1)
    data["anomaly"] = model.fit_predict(data[FEATURES]) == -1
    data["score"] = -model.score_samples(data[FEATURES])     # higher = more unusual makes it easier to read taken from a paper Liu et al. (2008) he used 0to 1 where 1 was an anomaly
    # bloom-like = unusual AND deeper 620 dip than normal for that pixel
    data["bloom_like"] = data["anomaly"] & (data["dip_vs_normal"] > 0)
    return data


def summarise(data):
    """% of the lake that is flagged per date."""
    per_date = data.groupby("date").agg(
        pixels=("pixel", "size"),
        anomalies=("anomaly", "sum"),
        bloom_like=("bloom_like", "sum"),
        median_dip_pct=("dip_pct", "median"),
    ).reset_index()
    per_date["pct_anomaly"] = per_date["anomalies"] / per_date["pixels"] * 100
    per_date["pct_bloom_like"] = per_date["bloom_like"] / per_date["pixels"] * 100
    return per_date.round(3)


def plot_percent(per_date):
    dates = pd.to_datetime(per_date["date"])
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(dates, per_date["pct_bloom_like"], width=2.5, color="#2a9d8f",
           label="Bloom-like (anomaly + deeper 620 nm dip)")
    ax.plot(dates, per_date["pct_anomaly"], "o", ms=3, color="#888888",
            label="All anomalies")
    ax.set_ylabel("% of clear lake flagged")
    ax.set_title("IJsselmeer 2025: share of the lake flagged by the Isolation Forest")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "percent_flagged_2025.png"), dpi=150)
    plt.close(fig)


def plot_maps(data, per_date, n_rows, n_cols):
    top = per_date.nlargest(N_MAPS, "pct_bloom_like")["date"].sort_values()
    fig, axes = plt.subplots(1, len(top), figsize=(3.2 * len(top), 4.6))
    for ax, day in zip(np.atleast_1d(axes), top):
        d = data[data["date"] == day]
        grid = np.full((n_rows, n_cols), np.nan)
        grid[d["row"], d["col"]] = d["bloom_like"].astype(float) + 1   # 1 normal, 2 flagged
        ax.imshow(grid, cmap=plt.matplotlib.colors.ListedColormap(["#cfe3ef", "#1b7f3a"]),
                  vmin=1, vmax=2, interpolation="nearest")
        pct = per_date.loc[per_date["date"] == day, "pct_bloom_like"].iloc[0]
        ax.set_title(f"{day}\n{pct:.1f}% flagged", fontsize=10)
        ax.axis("off")
    fig.suptitle("Dates with the most bloom-like pixels (green = flagged, blue = normal)")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(OUTPUT_FOLDER, "maps_top_dates.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    data = load_data()
    data, n_rows, n_cols = add_pixel_id(data)
    data = remove_shore(data, n_rows, n_cols)
    data = make_features(data)
    data = run_model(data)
    per_date = summarise(data)

    keep = ["date", "longitude", "latitude", "B07", "B17"] + FEATURES + \
           ["score", "anomaly", "bloom_like"]
    data[keep].to_csv(os.path.join(OUTPUT_FOLDER, "results_per_pixel.csv"), index=False)
    per_date.to_csv(os.path.join(OUTPUT_FOLDER, "results_per_date.csv"), index=False)
    plot_percent(per_date)
    plot_maps(data, per_date, n_rows, n_cols)

    print(f"Anomalies: {data['anomaly'].mean():.1%} of all pixels, "
          f"bloom-like: {data['bloom_like'].mean():.1%}")
    print("Top dates (% of lake bloom-like):")
    print(per_date.nlargest(10, "pct_bloom_like")[["date", "pct_bloom_like"]].to_string(index=False))
    print(f"Results saved in '{OUTPUT_FOLDER}'")


if __name__ == "__main__":
    main()
