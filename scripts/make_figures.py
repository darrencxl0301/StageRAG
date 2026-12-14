"""Generate the README charts.

Values are the ones reported in the README (average latency and confidence per mode,
RTX 3090, 4-bit) and the thresholds in stagerag/confidence.py. Nothing is re-measured here.

Run from the repository root:  python3 scripts/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "assets"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
})

# ---- 1. Speed vs precision (two small panels, one measure each) -------------
modes = ["Speed", "Precision"]
latency = [3.3, 7.8]
conf = [0.72, 0.83]
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), dpi=160)
for ax, vals, title, fmt, ymax in (
    (axes[0], latency, "Average latency (s)", "{:.1f} s", 9.5),
    (axes[1], conf, "Average confidence (0-1)", "{:.2f}", 1.0),
):
    bars = ax.bar(modes, vals, width=0.5, color=[BLUE, ORANGE], zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.02, fmt.format(v), ha="center", fontsize=10, color=INK)
    ax.set_ylim(0, ymax * 1.08)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
fig.text(0.01, 0.975, "Speed mode vs Precision mode", fontsize=12, fontweight="bold", color=INK, va="top")
fig.text(0.01, 0.925, "Averages as reported in the README; NVIDIA RTX 3090, 4-bit quantization.", fontsize=8.5, color=MUTED, va="top")
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig(OUT / "fig_speed_vs_precision.png", facecolor="white")
plt.close(fig)

# ---- 2. Confidence score -> response strategy ------------------------------
fig, ax = plt.subplots(figsize=(8.4, 3.2), dpi=160)
bands = [(0.0, 0.4, "#f6d5cf", "apologize_and_refuse\n(score < 0.4)"),
         (0.4, 0.6, "#fbe9c0", "provide_with_warning\n(0.4 to < 0.6)"),
         (0.6, 1.0, "#d3ead8", "provide_answer\n(score >= 0.6)")]
for lo, hi, c, label in bands:
    ax.barh([0], [hi - lo], left=lo, height=0.5, color=c, edgecolor="white", linewidth=2, zorder=2)
    ax.text((lo + hi) / 2, 0.3, label, ha="center", va="bottom", fontsize=9, color=INK, zorder=3)
for x, name, col, low in ((0.72, "Speed avg 0.72", BLUE, -0.32), (0.83, "Precision avg 0.83", ORANGE, -0.56)):
    ax.plot([x, x], [low + 0.02, 0.25], color=col, lw=3, zorder=4)
    ax.text(x, low, name, ha="center", va="top", fontsize=9, color=INK)
ax.set_xlim(0, 1)
ax.set_ylim(-0.95, 0.85)
ax.set_yticks([])
ax.set_xlabel("Final confidence score (weighted sum of four components)")
for s in ("left", "bottom"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=0)
fig.text(0.01, 0.97, "How the confidence score gates the response", fontsize=12, fontweight="bold", color=INK, va="top")
fig.text(0.01, 0.9, "Thresholds from stagerag/confidence.py; markers show the README's average scores per mode.", fontsize=8.5, color=MUTED, va="top")
fig.tight_layout(rect=(0, 0, 1, 0.84))
fig.savefig(OUT / "fig_confidence_gating.png", facecolor="white")
plt.close(fig)
print("ok")
