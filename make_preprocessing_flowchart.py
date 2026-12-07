import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

steps = [
    ("1. Choosing the area", "Outline drawn in Copernicus Browser", None),
    ("2. Downloading the data", "OLCI L1B, 2025, 21 bands, 300 m", None),
    ("3. Removing no-data pixels", "dataMask = 0 removed", None),
    ("4. Removing clouds", "B17 of 0.05 and above removed", None),
    ("5. Removing cloudy days", "Days under 50% clear water skipped", "122 of 365 days kept"),
    ("6. One table per day", "CSV: date, lon, lat, B01-B21", "122 CSV files"),
    ("7. Combining and lining up pixels", "Every pixel gets a fixed position", "1,041,293 pixel measurements"),
    ("8. Shore buffer", "1 pixel (300 m) along the edge removed", "994,952 pixel measurements left"),
    ("9. Making the features", "620 nm dip, dip vs normal, 709 nm peak", None),
]
teal, dark, green, light = "#2A9D8F", "#0E3B46", "#1B7F3A", "#EAF3F1"
n = len(steps); bh, gap = 1.05, 0.45
H = n*bh + (n+1)*gap + 1.4
fig, ax = plt.subplots(figsize=(9, H*0.62))
ax.set_xlim(0, 10); ax.set_ylim(0, H); ax.axis("off")

def block(y, title, sub, fc, tc, ec):
    ax.add_patch(FancyBboxPatch((0.6, y), 5.6, bh, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=fc, ec=ec, lw=1.5))
    ax.text(0.85, y+bh*0.67, title, fontsize=12, fontweight="bold", color=tc, va="center")
    ax.text(0.85, y+bh*0.29, sub, fontsize=9.5, color=tc, va="center", linespacing=1.15)

y = H - 0.5 - 0.8
ax.add_patch(FancyBboxPatch((0.6, y), 5.6, 0.8, boxstyle="round,pad=0.02,rounding_size=0.15", fc=dark, ec=dark))
ax.text(3.4, y+0.4, "Raw Sentinel-3 data", fontsize=12, fontweight="bold", color="white", ha="center", va="center")
prev = y
for i, (t, s, res) in enumerate(steps):
    y = prev - gap - bh
    ax.annotate("", xy=(3.4, y+bh+0.02), xytext=(3.4, prev-0.02),
                arrowprops=dict(arrowstyle="-|>", color=teal, lw=1.6))
    block(y, t, s, light, dark, teal)
    if res:
        ax.annotate("", xy=(6.8, y+bh/2), xytext=(6.25, y+bh/2), arrowprops=dict(arrowstyle="-", color=green, lw=1.2, ls=":"))
        ax.text(6.9, y+bh/2, res, fontsize=10, color=green, fontweight="bold", va="center")
    prev = y
y = prev - gap - 0.8
ax.annotate("", xy=(3.4, y+0.82), xytext=(3.4, prev-0.02), arrowprops=dict(arrowstyle="-|>", color=teal, lw=1.6))
ax.add_patch(FancyBboxPatch((0.6, y), 5.6, 0.8, boxstyle="round,pad=0.02,rounding_size=0.15", fc=green, ec=green))
ax.text(3.4, y+0.4, "Isolation Forest model", fontsize=12, fontweight="bold", color="white", ha="center", va="center")
ax.set_ylim(y-0.3, H)
fig.savefig("preprocessing_flowchart.png", dpi=200, bbox_inches="tight", facecolor="white")
