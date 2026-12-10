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
       - the average Isolation Forest score (how unusual, higher = more unusual).
         The score does not depend on the contamination setting, so it tests the
         model itself and not the cut-off.
  4. For every Rijkswaterstaat water sample, finds the nearest date with
     satellite data and how many days apart they are.
  5. For the samples with satellite data close enough (MAX_DAYS_APART), checks
     whether more cyanobacteria cells go with a higher score, deeper dip and
     more bloom-like pixels (Spearman rank correlation: -1 to 1, 0 = no relation).
  6. Saves in model_results/:
       - vrouwezand_per_date.csv : the results per date
       - vrouwezand_samples.csv  : the samples next to the nearest satellite date
       - vrouwezand.png          : % bloom-like around Vrouwezand over time

The water samples are in vrouwezand_rws_samples.csv: the total number of
cyanobacteria cells per ml per sample at station Vrouwezand (2019-2024), added up
from the Rijkswaterstaat MWTL lab tables. 2025 is not in it because the report
only gives a chart per month; add the 2025 dates and counts if you have them.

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

# Rijkswaterstaat water samples at Vrouwezand: sample_date, cyano_cells_per_ml
SAMPLES_FILE = "vrouwezand_rws_samples.csv"
MAX_DAYS_APART = 3        # only compare samples with satellite data this close


def load_results():
    """Read only the columns this script needs (the file can be very big)."""
    if not os.path.exists(RESULTS_FILE):
        raise SystemExit(f"'{RESULTS_FILE}' not found: run isolation_forest_model.py first")
    data = pd.read_csv(RESULTS_FILE,
                       usecols=["date", "longitude", "latitude", "dip_pct",
                                "score", "bloom_like"])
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
        mean_score=("score", "mean"),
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


def load_samples():
    """Read the Rijkswaterstaat water samples."""
    samples = pd.read_csv(SAMPLES_FILE)
    # accept both 2019-03-18 and 18/03/2019 (Excel changes the date format when it saves)
    dates = samples["sample_date"].astype(str)
    iso = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
    dutch = pd.to_datetime(dates, format="%d/%m/%Y", errors="coerce")
    samples["sample_date"] = iso.fillna(dutch).dt.strftime("%Y-%m-%d")
    print(f"Loaded {len(samples)} water samples from '{SAMPLES_FILE}'")
    return samples


def match_samples(per_date, samples):
    """For every sample, the nearest date with satellite data around the station."""
    main = f"{MAIN_SIZE}x{MAIN_SIZE}_"
    has_data = per_date[per_date[main + "pixels"] > 0]
    sat_dates = pd.to_datetime(has_data.index)
    rows = []
    for _, sample in samples.iterrows():
        sample_day = pd.Timestamp(sample["sample_date"])
        nearest = int(np.abs(sat_dates - sample_day).argmin())
        sat_day = sat_dates[nearest]
        result = has_data.iloc[nearest]
        rows.append({
            "sample_date": sample["sample_date"],
            "cyano_cells_per_ml": sample["cyano_cells_per_ml"],
            "satellite_date": sat_day.strftime("%Y-%m-%d"),
            "days_apart": abs((sat_day - sample_day).days),
            main + "mean_score": result[main + "mean_score"],
            main + "mean_dip_pct": result[main + "mean_dip_pct"],
            main + "pct_bloom_like": result[main + "pct_bloom_like"],
            "centre_bloom_like": result["centre_bloom_like"],
        })
    return pd.DataFrame(rows)


def compare_with_samples(matched):
    """Spearman correlation between the cell counts and the satellite results."""
    main = f"{MAIN_SIZE}x{MAIN_SIZE}_"
    close = matched[matched["days_apart"] <= MAX_DAYS_APART]
    summer = close[pd.to_datetime(close["sample_date"]).dt.month.between(6, 9)]
    print(f"\nDo more cyanobacteria cells go with ...? (Spearman, -1 to 1, 0 = no relation)")
    print(f"Only samples with satellite data within {MAX_DAYS_APART} days.")
    for label, part in [("all months", close), ("June-September only", summer)]:
        print(f"  {label} ({len(part)} samples):")
        for column, text in [(main + "mean_score", "higher score"),
                             (main + "mean_dip_pct", "deeper 620 nm dip"),
                             (main + "pct_bloom_like", "more bloom-like pixels")]:
            rho = part["cyano_cells_per_ml"].corr(part[column], method="spearman")
            print(f"    {text:<24} {rho:5.2f}")


def plot_station(per_date, samples):
    dates = pd.to_datetime(per_date.index)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(dates, per_date[f"{MAIN_SIZE}x{MAIN_SIZE}_pct_bloom_like"], width=2.5,
           color="#2a9d8f", label=f"{MAIN_SIZE} x {MAIN_SIZE} pixels around Vrouwezand")
    ax.plot(dates, per_date[f"{CHECK_SIZE}x{CHECK_SIZE}_pct_bloom_like"], "o", ms=3,
            color="#888888", label=f"{CHECK_SIZE} x {CHECK_SIZE} pixels (check)")
    for i, sample in enumerate(samples["sample_date"]):
        ax.axvline(pd.Timestamp(sample), color="#c0392b", ls="--", lw=0.6,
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
    samples = load_samples()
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

    matched = match_samples(per_date, samples)
    matched.round(3).to_csv(os.path.join(OUTPUT_FOLDER, "vrouwezand_samples.csv"), index=False)
    plot_station(per_date, samples)

    main_pct = f"{MAIN_SIZE}x{MAIN_SIZE}_pct_bloom_like"
    print(f"Dates with data at Vrouwezand: {(per_date[f'{MAIN_SIZE}x{MAIN_SIZE}_pixels'] > 0).sum()} "
          f"of {len(per_date)}")
    print("Top dates (% of pixels around Vrouwezand bloom-like):")
    print(per_date.nlargest(10, main_pct)[[main_pct, "centre_bloom_like"]].round(1).to_string())
    print("\nWater samples next to the nearest satellite date:")
    print(matched.round(2).to_string(index=False))
    compare_with_samples(matched)
    print(f"\nResults saved in '{OUTPUT_FOLDER}'")


if __name__ == "__main__":
    main()
