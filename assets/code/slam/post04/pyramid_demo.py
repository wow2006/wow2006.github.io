"""Post 04a: the 8 pyramid levels of one frame, drawn side by side at their true relative sizes.
On every level, an orange square of 31 x 31 level pixels (the descriptor patch) around the same scene point.

Run:  python3 pyramid_demo.py <sequence>/mav0 <timestamp> <EuRoC.yaml> [output_dir]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import orb_common as orb

MAV0, STAMP, SETTINGS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
OUT = Path(sys.argv[4] if len(sys.argv) > 4 else ".")
image = orb.load_rectified_left(MAV0, STAMP, SETTINGS)
pyramid = orb.build_pyramid(image)

ROWS = [[0, 1, 2], [3, 4, 5, 6, 7]]          # levels per row of the picture
GAP, LABEL = 30, 80                          # pixels between images, and below each row for the labels
POINT, PATCH = (359, 96), 31                 # a scene point in level-0 pixels (the corner of the FAST figure)
fig, ax = plt.subplots(figsize=(15, 7.2))
top = 0
for row in ROWS:
    row_h = pyramid[row[0]].shape[0]          # the first level of the row is the tallest
    x = 0
    for level in row:
        img = pyramid[level]
        lh, lw = img.shape
        y0 = top + row_h - lh                 # bottom-align the levels of a row
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, extent=(x, x + lw, y0 + lh, y0))
        scale = orb.SCALE_FACTOR ** level
        px, py = POINT[0] / scale, POINT[1] / scale  # the same scene point in this level's pixels
        ax.add_patch(Rectangle((x + px - PATCH / 2, y0 + py - PATCH / 2), PATCH, PATCH, fill=False,
                               color="#ff7f0e", lw=1.5))
        print(f"level {level}: {lw} x {lh} px, scale 1.2^{level} = {scale:.3f}, "
              f"the {PATCH} px square covers {PATCH * scale:.0f} level-0 px")
        ax.text(x + lw / 2, top + row_h + 12, f"level {level}: {lw} × {lh} px\nscale 1.2$^{level}$ = {scale:.3f}",
                ha="center", va="top", fontsize=10)
        x += lw + GAP
    top += row_h + LABEL
ax.set_xlim(-5, 752 + 627 + 522 + 2 * GAP + 5)
ax.set_ylim(top, -5)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout(pad=0.5)
fig.savefig(OUT / "pyramid.png", dpi=130)
