"""Post 04: why FAST runs cell by cell. One global FAST call against the per-cell search with a fallback threshold.

Run:  python3 grid_vs_global.py <sequence>/mav0 <timestamp> <EuRoC.yaml> [output_dir]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import orb_common as orb

MAV0, STAMP, SETTINGS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
OUT = Path(sys.argv[4] if len(sys.argv) > 4 else ".")
image = orb.load_rectified_left(MAV0, STAMP, SETTINGS)
h, w = image.shape
b = orb.BORDER


# #region global
def detect_global(image, threshold):
    """One FAST call on the whole image, with the same border margin."""
    detector = cv2.FastFeatureDetector_create(threshold, True, cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
    return [(k.pt[0], k.pt[1], k.response) for k in detector.detect(image)
            if b <= k.pt[0] < w - b and b <= k.pt[1] < h - b]
# #endregion global


# #region occupancy
def empty_cells(corners, cell=orb.CELL):
    """How many of the 30 x 30 px cells of the valid area hold no corner at all."""
    nx, ny = -(-(w - 2 * b) // cell), -(-(h - 2 * b) // cell)
    count = np.zeros((ny, nx), int)
    for x, y, _ in corners:
        count[int((y - b) // cell), int((x - b) // cell)] += 1
    return int((count == 0).sum()), count.size
# #endregion occupancy


runs = [("one global call, threshold 20", detect_global(image, orb.INI_TH_FAST)),
        ("one global call, threshold 7", detect_global(image, orb.MIN_TH_FAST)),
        ("per cell, 20 then 7 (ORB-SLAM2)", orb.detect_fast_per_cell(image))]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (name, corners) in zip(axes, runs):
    empty, total = empty_cells(corners)
    print(f"{name:34s} {len(corners):5d} corners, {empty:3d} of {total} cells empty ({100 * empty / total:.0f} %)")
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.scatter([c[0] for c in corners], [c[1] for c in corners], s=5, c="#ff7f0e", linewidths=0)
    ax.set_title(f"{name}\n{len(corners)} corners, {empty} of {total} cells empty", fontsize=10)
    ax.axis("off")
fig.tight_layout(pad=1.2)
fig.savefig(OUT / "grid_vs_global.png", dpi=130)
