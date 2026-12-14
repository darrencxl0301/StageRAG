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

# ---- 3. Hero banner shown at the top of the README --------------------------
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

fig, ax = plt.subplots(figsize=(13.2, 6.0), dpi=160)
ax.set_xlim(0, 13.2)
ax.set_ylim(0, 6.0)
ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            linespacing=1.4, zorder=3)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                 color=MUTED, linewidth=1.4, zorder=1))


ax.text(0.2, 5.65, "StageRAG", fontsize=26, fontweight="bold", color=INK, va="center")
ax.text(3.2, 5.62, "staged small-model RAG with confidence-gated answers", fontsize=13, color=MUTED, va="center")

steps = ["User query", "Normalize\n(1B)", "Retrieve\nFAISS top-k", "Filter / synthesize\ncontext (3B)",
         "Generate answer\n(1B or 3B)", "Confidence\nscore"]
W, STEP = 1.85, 2.15
xs = [0.2 + i * STEP for i in range(6)]
for i, (x, t) in enumerate(zip(xs, steps)):
    last = i == 5
    box(x, 3.75, W, 1.15, t, "#fff4ea" if last else "#eef4fc", ORANGE if last else BLUE)
    if i:
        arrow(xs[i - 1] + W + 0.03, 4.32, x - 0.03, 4.32)

cx = xs[5] + W / 2
outcomes = [("score >= 0.6", "answer returned", "#d3ead8"),
            ("0.4 to < 0.6", "answer + verify note", "#fbe9c0"),
            ("score < 0.4", "declines to answer", "#f6d5cf")]
OW = 1.85
for k, (a, b, c) in enumerate(outcomes):
    x = 7.3 + k * 1.95
    box(x, 2.05, OW, 0.95, f"{a}\n{b}", c, "white", fs=10)
    arrow(cx, 3.72, x + OW / 2, 3.03)

for x0, name, n, lat, cf, col in ((0.2, "Speed mode", "3 steps", "3.3 s", "0.72", BLUE),
                                   (3.65, "Precision mode", "4 steps", "7.8 s", "0.83", ORANGE)):
    ax.add_patch(FancyBboxPatch((x0, 0.4), 3.3, 2.6, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor="white", edgecolor=col, linewidth=2.4, zorder=2))
    ax.text(x0 + 0.25, 2.65, f"{name}  |  {n}", fontsize=10.5, fontweight="bold", color=INK, va="center")
    ax.text(x0 + 0.25, 1.85, lat, fontsize=30, fontweight="bold", color=INK, va="center")
    ax.text(x0 + 0.25, 1.2, "average latency", fontsize=9.5, color=MUTED, va="center")
    ax.text(x0 + 0.25, 0.75, f"average confidence  {cf}", fontsize=11.5, color=INK, va="center")

ax.text(7.3, 1.2, "Averages on an NVIDIA RTX 3090, 4-bit quantization,\n"
        "Llama 3.2 1B and 3B Instruct.\n"
        "Confidence is a weighted heuristic; no factuality\nbenchmark is published yet.",
        fontsize=10, color=MUTED, va="center", linespacing=1.6)
fig.savefig(OUT / "hero.png", facecolor="white", bbox_inches="tight", pad_inches=0.2)
plt.close(fig)
print("hero ok")
