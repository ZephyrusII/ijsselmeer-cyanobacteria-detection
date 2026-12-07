"""
Step 3 (test): look at the model results at station Vrouwezand.

Run isolation_forest_model.py first: this script reads its output,
model_results/results_per_pixel.csv. The model itself is NOT run again:
every pixel is still judged against the whole lake, this script only
zooms in on the pixels around Vrouwezand.

What it does:
  1. Finds the pixel closest to Vrouwezand (Rijkswaterstaat station,
     RD X 155.400, Y 535.900 = longitude 5.39314, latitude 52.81035).
  2. Takes the 3 x 3 pixels (900 x 900 m) around it as the main result,
     and 5 x 5 pixels (1.5 x 1.5 km) as a check.
     Why not only one pixel: water and algae move, the pixel position of the
     satellite is not exact, and the centre pixel can be removed as cloud.
  3. Per date it works out:
       - how many of the pixels are bloom-like, as a %
       - whether the centre pixel itself is bloom-like
       - the average dip_pct (a number, so you also see smaller changes)
  4. For every water sample date, finds the nearest date with satellite data
     and how many days apart they are.
  5. Saves in model_results/:
       - vrouwezand_per_date.csv : the results per date
       - vrouwezand_samples.csv  : the sample dates next to the nearest satellite date
       - vrouwezand.png          : % bloom-like around Vrouwezand over time

Before running:
  py -m pip install pandas numpy matplotlib
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------
RESULTS_FILE = os.path.join("model_results", "results_per_pixel.csv")
OUTPUT_FOLDER = "model_results"

# Station Vrouwezand. Rijkswaterstaat gives RD coordinates (X 155.400, Y 535.900),
# the data uses longitude/latitude, so these are the converted values.
STATION_LON = 5.39314
STATION_LAT = 52.81035

MAIN_SIZE = 3             # 3 x 3 pixels = 900 x 900 m (main result)
CHECK_SIZE = 5            # 5 x 5 pixels = 1.5 x 1.5 km (check)

# Dates of the Rijkswaterstaat water samples at Vrouwezand (YYYY-MM-DD).
# Add the other sample dates from the MWTL report here.
SAMPLE_DATES = [
    "2025-09-24",
]


def load_results():
    """Read only the columns this script needs (the file can be very big)."""
    if not os.path.exists(RESULTS_FILE):
        raise SystemExit(f"'{RESULTS_FILE}' not found: run isolation_forest_model.py first")
    data = pd.read_csv(RESULTS_FILE,
                       usecols=["date", "longitude", "latitude", "dip_pct", "bloom_like"])
    print(f"Loaded {data['date'].nunique()} dates, {len(data):,} pixel measurements")
    return data


def add_grid_position(data):
    """Give every pixel a row/column, same way as preprocessing.py does."""
    lons = np.sort(data["longitude"].round(6).unique())
    lats = np.sort(data["latitude"].round(6).unique())[::-1]
    data["col"] = np.searchsorted(lons, data["longitude"].round(6))
    data["row"] = np.searchsorted(-lats, -data["latitude"].round(6))
    return data, lons, lats


def find_station_pixel(lons, lats):
    """Row and column of the pixel closest to the station."""
    col = int(np.abs(lons - STATION_LON).argmin())
    row = int(np.abs(lats - STATION_LAT).argmin())
    print(f"Closest pixel to Vrouwezand: longitude {lons[col]:.5f}, latitude {lats[row]:.5f}")
    return row, col


def summarise_window(data, row, col, size, all_dates):
    """Per date: % bloom-like in the size x size pixels around the station."""
    half = size // 2
    near = data[(data["row"] - row).abs().le(half) & (data["col"] - col).abs().le(half)]
    per_date = near.groupby("date").agg(
        pixels=("bloom_like", "size"),
        bloom_like=("bloom_like", "sum"),
        mean_dip_pct=("dip_pct", "mean"),
    )
    # dates where all pixels here were cloud are kept, with 0 pixels
    per_date = per_date.reindex(all_dates)
    per_date["pixels"] = per_date["pixels"].fillna(0).astype(int)
    per_date["pct_bloom_like"] = per_date["bloom_like"] / per_date["pixels"] * 100
    return per_date.add_prefix(f"{size}x{size}_")


def centre_pixel(data, row, col, all_dates):
    """Per date: is the centre pixel itself bloom-like? (empty if it was cloud)"""
    centre = data[(data["row"] == row) & (data["col"] == col)]
    return centre.set_index("date")["bloom_like"].reindex(all_dates).rename("centre_bloom_like")


def match_samples(per_date):
    """For every sample date, the nearest date with satellite data around the station."""
    has_data = per_date[per_date[f"{MAIN_SIZE}x{MAIN_SIZE}_pixels"] > 0].copy()
    sat_dates = pd.to_datetime(has_data.index)
    rows = []
    for sample in SAMPLE_DATES:
        sample_day = pd.Timestamp(sample)
        nearest = int(np.abs(sat_dates - sample_day).argmin())
        sat_day = sat_dates[nearest]
        result = has_data.iloc[nearest]
        rows.append({
            "sample_date": sample,
            "satellite_date": sat_day.strftime("%Y-%m-%d"),
            "days_apart": abs((sat_day - sample_day).days),
            f"{MAIN_SIZE}x{MAIN_SIZE}_pct_bloom_like": result[f"{MAIN_SIZE}x{MAIN_SIZE}_pct_bloom_like"],
            "centre_bloom_like": result["centre_bloom_like"],
            f"{MAIN_SIZE}x{MAIN_SIZE}_mean_dip_pct": result[f"{MAIN_SIZE}x{MAIN_SIZE}_mean_dip_pct"],
        })
    return pd.DataFrame(rows)


def plot_station(per_date):
    dates = pd.to_datetime(per_date.index)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(dates, per_date[f"{MAIN_SIZE}x{MAIN_SIZE}_pct_bloom_like"], width=2.5,
           color="#2a9d8f", label=f"{MAIN_SIZE} x {MAIN_SIZE} pixels around Vrouwezand")
    ax.plot(dates, per_date[f"{CHECK_SIZE}x{CHECK_SIZE}_pct_bloom_like"], "o", ms=3,
            color="#888888", label=f"{CHECK_SIZE} x {CHECK_SIZE} pixels (check)")
    for i, sample in enumerate(SAMPLE_DATES):
        ax.axvline(pd.Timestamp(sample), color="#c0392b", ls="--", lw=1,
                   label="Water sample date" if i == 0 else None)
    ax.set_ylabel("% of pixels bloom-like")
    ax.set_title("Station Vrouwezand: bloom-like pixels around the station")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "vrouwezand.png"), dpi=150)
    plt.close(fig)


def main():
    data = load_results()
    data, lons, lats = add_grid_position(data)
    row, col = find_station_pixel(lons, lats)
    all_dates = sorted(data["date"].unique())

    per_date = pd.concat([
        summarise_window(data, row, col, MAIN_SIZE, all_dates),
        centre_pixel(data, row, col, all_dates),
        summarise_window(data, row, col, CHECK_SIZE, all_dates),
    ], axis=1)
    per_date.index.name = "date"
    per_date.round(3).to_csv(os.path.join(OUTPUT_FOLDER, "vrouwezand_per_date.csv"))

    samples = match_samples(per_date)
    samples.round(3).to_csv(os.path.join(OUTPUT_FOLDER, "vrouwezand_samples.csv"), index=False)
    plot_station(per_date)

    main_pct = f"{MAIN_SIZE}x{MAIN_SIZE}_pct_bloom_like"
    print(f"Dates with data at Vrouwezand: {(per_date[f'{MAIN_SIZE}x{MAIN_SIZE}_pixels'] > 0).sum()} "
          f"of {len(per_date)}")
    print("Top dates (% of pixels around Vrouwezand bloom-like):")
    print(per_date.nlargest(10, main_pct)[[main_pct, "centre_bloom_like"]].round(1).to_string())
    print("\nWater samples next to the nearest satellite date:")
    print(samples.round(1).to_string(index=False))
    print(f"\nResults saved in '{OUTPUT_FOLDER}'")


if __name__ == "__main__":
    main()
