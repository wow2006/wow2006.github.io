"""Post 07: a drawing of a vocabulary tree (k = 3, L = 3) and of the descent of one descriptor.

Run:  python3 tree_figure.py <output_dir>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY = "#1f77b4", "#ff7f0e", "#b0b0b0"
K, L = 3, 3
PATH = [1, 0, 2]                                               # the child taken at each level (0-based)

fig, ax = plt.subplots(figsize=(10, 4.4))
ax.axis("off")
n_leaves = K ** L
x_of = lambda level, i: (i + 0.5) * n_leaves / K ** level      # a node sits above the middle of its leaves
y_of = lambda level: L - level
node_on_path = lambda level, i: i == sum(c * K ** (level - 1 - j) for j, c in enumerate(PATH[:level]))
for level in range(L + 1):
    for i in range(K ** level):
        if level > 0:
            parent = i // K
            on = node_on_path(level, i)
            ax.plot([x_of(level - 1, parent), x_of(level, i)], [y_of(level - 1), y_of(level)],
                    color=ORANGE if on else GREY, lw=2.2 if on else 1, zorder=1)
        on = node_on_path(level, i)
        ax.scatter([x_of(level, i)], [y_of(level)], s=140 if level < L else 90, zorder=2,
                   color=ORANGE if on else (BLUE if level < L else "white"), edgecolor=ORANGE if on else BLUE, lw=1.5)
leaf = sum(c * K ** (L - 1 - j) for j, c in enumerate(PATH))
ax.annotate("this descriptor's word (one of %d)" % n_leaves, (x_of(L, leaf), 0), (x_of(L, leaf), -0.55), ha="center", color=ORANGE, fontsize=11,
            arrowprops=dict(arrowstyle="-", color=ORANGE))
for level in range(L):
    ax.text(-0.3, y_of(level) - 0.5, f"level {level + 1}: compare with {K} centres", ha="right", va="center", fontsize=9)
ax.text(x_of(0, 0) + 0.4, L + 0.15, "root", fontsize=9, color="#555555")
ax.set_xlim(-8, n_leaves + 0.5)
ax.set_ylim(-0.9, L + 0.45)
ax.set_title("A descriptor goes down the tree: at every level, to the closest of the k children.\n"
             f"k = {K}, L = {L}: {K ** L} words, but only {K} x {L} = {K * L} comparisons.", fontsize=10)
fig.tight_layout()
fig.savefig(Path(sys.argv[1]) / "vocab_tree.png", dpi=130)
