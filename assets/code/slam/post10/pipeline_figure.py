"""Post 10: the stages of LoopClosing::Run and the gates between them (the numbers are those of LoopClosing.cc).

Run:  python3 pipeline_figure.py <figure_dir>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BLUE, ORANGE, GREEN, GREY, RED = "#1f77b4", "#ff7f0e", "#2ca02c", "#7f7f7f", "#d62728"

fig, ax = plt.subplots(figsize=(11.5, 5.0))
ax.set_xlim(0, 12)
ax.set_ylim(0, 5.4)
ax.axis("off")


def box(x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12", fc=color, ec=color, alpha=0.15))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12", fc="none", ec=color, lw=1.6))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color="black")
    ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=8, color="black", linespacing=1.35)


def arrow(x0, y0, x1, y1, color=GREY, text=None, dx=0.0, dy=0.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4))
    if text:
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, text, ha="center", va="center", fontsize=7.5, color=color)


W, H = 2.55, 1.9
top, bottom = 3.25, 0.35
box(0.1, top, W, H, "1. Candidates", "keyframe database (BoW)\nscore >= minScore, groups\nkeep > 0.75 x the best", BLUE)
box(3.05, top, W, H, "2. Consistency", "the same place in\n3 keyframes in a row\n(10 keyframes after a loop)", BLUE)
box(6.0, top, W, H, "3. Sim3", ">= 20 BoW matches, RANSAC\nguided search, OptimizeSim3\n>= 20 inliers, >= 40 matches", ORANGE)
box(8.95, top, W + 0.3, H, "4. Correct the loop", "neighbours move with the\ncurrent keyframe, their points\nfollow, duplicates are fused", GREEN)
box(8.95, bottom, W + 0.3, H, "5. Essential graph", "spanning tree + strong links\n+ loop edges, 20 iterations,\npoints follow their keyframe", GREEN)
box(5.0, bottom, 3.2, H, "6. Global bundle adjustment", "all keyframes, all points,\n10 iterations, in its own thread\nthen the map is updated", GREEN)
box(0.1, bottom, 4.3, H, "Meanwhile", "local mapping is stopped for steps 4 and 5\nand released before step 6 starts;\nthe tracker carries on with the corrected map", GREY)
for x0, x1 in ((0.1 + W, 3.05), (3.05 + W, 6.0), (6.0 + W, 8.95)):
    arrow(x0 + 0.05, top + H / 2, x1 - 0.05, top + H / 2)
arrow(8.95 + (W + 0.3) / 2, top - 0.05, 8.95 + (W + 0.3) / 2, bottom + H + 0.08)
arrow(8.95 - 0.05, bottom + H / 2, 8.2 + 0.05, bottom + H / 2)
for x, label in ((0.1 + W / 2, "no candidate"), (3.05 + W / 2, "not consistent"), (6.0 + W / 2, "Sim3 refused")):
    ax.annotate("", xy=(x, top - 0.55), xytext=(x, top - 0.05), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.2))
    ax.text(x, top - 0.78, label + "\n= no loop", ha="center", va="center", fontsize=7.5, color=RED)
fig.tight_layout()
Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
fig.savefig(Path(sys.argv[1]) / "loop_pipeline.png", dpi=140)
