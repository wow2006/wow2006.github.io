"""Post 02: what radial and tangential distortion do to a grid of straight lines.

Three cases, all in normalized coordinates over about the field of view of an EuRoC camera:
barrel (k1 < 0), pincushion (k1 > 0) and tangential only (p1, p2, made large on purpose).
Run:  python3 grid_distortion.py [output_dir]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from radtan import distort

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
IDEAL_COLOR = "#BBBBBB"
DIST_COLOR = "#0072B2"
X_MAX, Y_MAX = 0.8, 0.54          # roughly the corners of a 752 x 480 EuRoC image, in normalized units

# #region cases
cases = [
    ("barrel: k1 = -0.28", (-0.28, 0.0, 0.0, 0.0)),
    ("pincushion: k1 = +0.28", (+0.28, 0.0, 0.0, 0.0)),
    ("tangential: p1 = p2 = 0.03", (0.0, 0.0, 0.03, 0.03)),
]
# #endregion cases

corner = np.array([X_MAX, Y_MAX])
r2 = corner @ corner
print(f"corner (x, y) = ({X_MAX}, {Y_MAX}), r^2 = {r2:.4f}")
for name, D in cases:
    xd, yd = distort(corner[0], corner[1], D)
    k1 = D[0]
    print(f"  {name:28s} -> ({xd:+.4f}, {yd:+.4f}), radial factor 1 + k1 r^2 = {1 + k1 * r2:.4f}, "
          f"moved {np.hypot(xd - corner[0], yd - corner[1]):.4f}")

plt.rcParams.update({"font.size": 11})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
t = np.linspace(-1.0, 1.0, 200)
for ax, (name, D) in zip(axes, cases):
    for c in np.linspace(-1.0, 1.0, 9):
        for x, y in [(c * X_MAX + 0 * t, t * Y_MAX), (t * X_MAX, c * Y_MAX + 0 * t)]:
            ax.plot(x, y, color=IDEAL_COLOR, lw=1)
            ax.plot(*distort(x, y, D), color=DIST_COLOR, lw=1.6)
    ax.set(title=name, xlim=(-1.05, 1.05), ylim=(0.75, -0.75), aspect="equal", xlabel="x (normalized)")
    ax.set_xticks([-0.8, 0, 0.8])
    ax.set_yticks([-0.5, 0, 0.5])
axes[0].set_ylabel("y (normalized, down)")
axes[0].plot([], [], color=IDEAL_COLOR, lw=1, label="ideal (pinhole)")
axes[0].plot([], [], color=DIST_COLOR, lw=1.6, label="after distortion")
axes[0].legend(loc="lower left", frameon=False, fontsize=9, bbox_to_anchor=(0.0, -0.02))
fig.tight_layout()
fig.savefig(OUT / "grid_distortion.png", dpi=150)
print("\nsaved grid_distortion.png")
