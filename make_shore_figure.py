"""Figure for step 7: which lake pixels the shore buffer removes.
Uses the same functions as preprocessing.py, so the figure matches what really happens.
Kept pixels = blue, removed shore pixels = orange."""
import glob
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from preprocessing import DOWNLOAD_FOLDER, SHORE_BUFFER, add_pixel_id, remove_shore

# every pixel position that was clear on at least one day (only the position columns, so it loads fast)
files = sorted(glob.glob(os.path.join(DOWNLOAD_FOLDER, "ijsselmeer_*.csv")))
positions = pd.concat((pd.read_csv(f, usecols=["longitude", "latitude"]) for f in files), ignore_index=True)
positions = positions.round(6).drop_duplicates().reset_index(drop=True)
print(f"{len(files)} days read, {len(positions):,} different pixel positions")

positions, n_rows, n_cols = add_pixel_id(positions)
kept = remove_shore(positions, n_rows, n_cols)
removed = positions[~positions["pixel"].isin(kept["pixel"])]

fig, ax = plt.subplots(figsize=(5.5, 6))
ax.scatter(kept["longitude"], kept["latitude"], s=3, marker="s", color="#2B7BB9", lw=0,
           label=f"kept ({len(kept):,} pixels)")
ax.scatter(removed["longitude"], removed["latitude"], s=3, marker="s", color="#E07A1F", lw=0,
           label=f"removed by the shore buffer ({len(removed):,} pixels)")
ax.set_aspect(1 / 0.6)      # roughly correct shape at 53 degrees north
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title(f"Shore buffer: {SHORE_BUFFER} pixel ({SHORE_BUFFER * 300} m) along the edge", loc="left", fontsize=11)
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), frameon=False, fontsize=9, markerscale=4)
ax.spines[["top", "right"]].set_visible(False)

fig.savefig("shore_buffer.png", dpi=300, bbox_inches="tight", facecolor="white")
print("Saved shore_buffer.png")
