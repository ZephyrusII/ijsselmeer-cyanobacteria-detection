"""
Step 2 of 2: the model.
Proof of concept: Isolation Forest on Sentinel-3 OLCI data of the IJsselmeer (2025).

Run preprocessing.py first: this script reads its output,
features/ijsselmeer_features.csv.

What it does:
  1. Reads the features (dip_pct, dip_vs_normal, peak709_pct) of every pixel
     on every date.
  2. Trains an Isolation Forest on all pixels of all dates.
  3. Marks a pixel as "bloom-like" when it is an anomaly AND its 620nm dip is deeper than
     normal
  4. Saves in model_results/:
       - results_per_pixel.csv    : every pixel with its score and flag
       - results_per_date.csv     : % of the lake flagged per date
       - percent_flagged_2025.png : that % over the year
       - maps_top_dates.png       : maps of the dates with the most flagged lake

"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------
FEATURES_FILE = os.path.join("features", "ijsselmeer_features.csv")
OUTPUT_FOLDER = "model_results"
CONTAMINATION = 0.05      # expected share of anomalies (5%); change to test
RANDOM_STATE = 42         # same result every run random number chosen between 1-123
N_MAPS = 6                # how many dates to show as maps no effect on results just for showing of results

FEATURES = ["dip_pct", "peak709_pct", "ci"]# using this combo gives better results 


def load_features():
    """Read the features made by preprocessing.py."""
    if not os.path.exists(FEATURES_FILE):
        raise SystemExit(f"'{FEATURES_FILE}' not found: run preprocessing.py first")
    data = pd.read_csv(FEATURES_FILE)
    n_rows, n_cols = data["row"].max() + 1, data["col"].max() + 1
    print(f"Loaded {data['date'].nunique()} dates, {len(data):,} pixel measurements")
    return data, n_rows, n_cols


def run_model(data):
    """Train the Isolation Forest and flag the anomalies."""
    model = IsolationForest(n_estimators=200, contamination=CONTAMINATION,
                            random_state=RANDOM_STATE, n_jobs=-1)
    data["anomaly"] = model.fit_predict(data[FEATURES]) == -1
    data["score"] = -model.score_samples(data[FEATURES])     # higher = more unusual makes it easier to read taken from a paper Liu et al. (2008) he used 0to 1 where 1 was an anomaly
    # bloom-like = unusual AND deeper 620 dip than normal for that pixel
    data.loc[data["dip_vs_normal"] <= 0, "score"] = 0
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
    ax.set_title("IJsselmeer 2017_2025: share of the lake flagged by the Isolation Forest")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "percent_flagged_2017_2025.png"), dpi=150)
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
    data, n_rows, n_cols = load_features()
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
