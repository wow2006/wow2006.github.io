"""Post 04: the quadtree against the naive choice, "keep the N strongest corners", on pyramid level 0.

Run:  python3 quadtree_demo.py <sequence>/mav0 <timestamp> <EuRoC.yaml> [output_dir]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import orb_common as orb

MAV0, STAMP, SETTINGS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
OUT = Path(sys.argv[4] if len(sys.argv) > 4 else ".")
image = orb.load_rectified_left(MAV0, STAMP, SETTINGS)
h, w = image.shape
budget = orb.features_per_level()[0]

corners, by_quadtree = orb.detect_level(image, budget)
# #region naive
strongest = sorted(corners, key=lambda c: -c[2])[:budget]       # the naive choice: the N highest responses
# #endregion naive


# #region spread
def spread(points, cell=60):
    """Occupied 60 x 60 px cells of the valid area, and the median distance to the nearest other keypoint."""
    b = orb.BORDER
    nx, ny = -(-(w - 2 * b) // cell), -(-(h - 2 * b) // cell)
    occupied = {(int((y - b) // cell), int((x - b) // cell)) for x, y, _ in points}
    xy = np.array([(x, y) for x, y, _ in points])
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    np.fill_diagonal(dist, np.inf)
    return len(occupied), nx * ny, float(np.median(dist.min(axis=1)))
# #endregion spread


fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (name, pts) in zip(axes, [(f"all FAST corners", corners), (f"{budget} strongest", strongest),
                                  (f"quadtree, {budget} kept", by_quadtree)]):
    occupied, total, nn = spread(pts)
    print(f"{name:22s} {len(pts):4d} keypoints, {occupied:2d} of {total} 60-px cells occupied, "
          f"median nearest-neighbour distance {nn:5.1f} px")
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=7, c="#ff7f0e", linewidths=0)
    ax.set_title(f"{name}\n{occupied} of {total} cells occupied, median spacing {nn:.1f} px", fontsize=10)
    ax.axis("off")
fig.tight_layout(pad=1.2)
fig.savefig(OUT / "quadtree_vs_strongest.png", dpi=130)
