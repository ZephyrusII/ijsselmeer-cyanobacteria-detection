"""Figure for step 4: which pixels of one day were kept after the B17 cloud filter.
Kept pixels = blue, removed pixels (cloud or haze, B17 >= 0.05) = grey.

The saved CSVs only contain the pixels that were kept, so a very clear day is used
as the 'whole lake': every lake pixel that is missing on DAY was removed."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DAY = "2024-07-17"          # the partly cloudy day you want to show
CLEAR_DAY = "2022-03-03"    # an almost cloud-free day, used as the outline of the whole lake
FOLDER = "ijsselmeer_s3_tables"


def load(day):
    table = pd.read_csv(os.path.join(FOLDER, f"ijsselmeer_{day}.csv"), usecols=["longitude", "latitude"])
    return set(zip(table["longitude"].round(5), table["latitude"].round(5)))


lake = load(CLEAR_DAY)
kept = load(DAY)
removed = lake - kept
share = len(kept & lake) / len(lake)

fig, ax = plt.subplots(figsize=(5.5, 6))
if removed:
    x, y = zip(*removed)
    ax.scatter(x, y, s=3, marker="s", color="#BDBDBD", lw=0, label="removed (B17 of 0.05 or higher)")
x, y = zip(*kept)
ax.scatter(x, y, s=3, marker="s", color="#2B7BB9", lw=0, label="kept (clear water)")
ax.set_aspect(1 / 0.6)      # roughly correct shape at 53 degrees north
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title(f"{DAY}: {share:.0%} of the lake kept", loc="left", fontsize=11)
ax.legend(loc="lower left", frameon=False, fontsize=9, markerscale=4)
ax.spines[["top", "right"]].set_visible(False)

fig.savefig(f"cloud_filter_{DAY}.png", dpi=300, bbox_inches="tight", facecolor="white")
print(f"Saved cloud_filter_{DAY}.png ({len(kept):,} kept, {len(removed):,} removed)")
