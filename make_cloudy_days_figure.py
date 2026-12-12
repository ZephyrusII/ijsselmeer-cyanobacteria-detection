"""Figure for step 8: days per month that were saved (at least 10% clear) and kept (at least 50% of the lake clear).
Uses the 10% run of the cloud % test, because that run contains every saved day and its number of clear pixels."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_10 = os.path.join("model_results_10", "results_per_date_10.csv")
LAKE_PIXELS = 9610            # all lake pixels after the shore buffer
MIN_CLEAR_FRACTION = 0.5

data = pd.read_csv(RESULTS_10)
data["month"] = data["date"].str[5:7].astype(int)
data["kept"] = data["pixels"] / LAKE_PIXELS >= MIN_CLEAR_FRACTION

saved = data.groupby("month").size().reindex(range(1, 13), fill_value=0)
kept = data[data["kept"]].groupby("month").size().reindex(range(1, 13), fill_value=0)
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
x = np.arange(12)

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(x - 0.2, saved, width=0.4, color="#A9CCE3", label=f"saved: at least 10% clear ({saved.sum():,} days)")
ax.bar(x + 0.2, kept, width=0.4, color="#2B7BB9", label=f"kept: at least 50% of the lake clear ({kept.sum():,} days)")
for i in x:
    ax.text(i + 0.2, kept.iloc[i] + 2, f"{kept.iloc[i] / saved.iloc[i]:.0%}", ha="center", fontsize=8, color="#2B7BB9")

ax.set_xticks(x, months)
ax.set_ylabel("Number of days (2017-2025)")
ax.set_title("Days per month, all years together (% = share of saved days that was kept)", loc="left", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=9)
ax.set_ylim(0, saved.max() * 1.25)

fig.savefig("cloudy_days_per_month.png", dpi=300, bbox_inches="tight", facecolor="white")
print(pd.DataFrame({"saved": saved, "kept": kept}, index=range(1, 13)).T)
print("Saved cloudy_days_per_month.png")
