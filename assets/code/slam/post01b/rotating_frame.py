"""Post 01b: draw a camera frame rotating about one axis, in the post 01 convention.

The camera axes are x right (orange), y down (green), z forward (blue). The frame is shown at four
angles about the world y axis. The stored pose is T_cw = [R_cw | t], so the rows of R_cw are the
camera axes written in world coordinates.
Run:  python3 rotating_frame.py [output_dir]      (default: static/images/slam/post01b/)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lie import exp_so3

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[4] / "static/images/slam/post01b"
OUT.mkdir(parents=True, exist_ok=True)
COLORS = {"x right": "#D55E00", "y down": "#009E73", "z forward": "#0072B2"}

# #region rotate
AXIS = np.array([0.0, 1.0, 0.0])                  # world y axis
ANGLES_DEG = [0, 30, 60, 90]

frames = []
for angle in ANGLES_DEG:
    R_wc = exp_so3(np.radians(angle) * AXIS)      # camera rotation in the world, about the world y axis
    R_cw = R_wc.T                                 # stored pose T_cw: its rows are the camera axes
    frames.append((angle, R_cw))
# #endregion rotate

fig = plt.figure(figsize=(7.5, 6.0), dpi=110)
ax = fig.add_subplot(projection="3d")
for angle, R in frames:
    for row, color in enumerate(COLORS.values()):
        axis_world = R[row, :]                    # row `row` of R_cw: the camera axis, in world coordinates
        ax.quiver(0, 0, 0, *axis_world, color=color, linewidth=1.8 if angle else 2.6,
                  alpha=0.35 + 0.65 * (angle == ANGLES_DEG[-1]), arrow_length_ratio=0.15)
    ax.text(*(R[2, :] * 1.12), f"{angle} deg", fontsize=9)

for label, color in COLORS.items():
    ax.plot([], [], color=color, label=label)
ax.plot(*np.array([R[2, :] for _, R in frames]).T, "--", color="#555555", linewidth=1.0)
ax.set_xlim(-1.2, 1.2)
ax.set_ylim(-1.2, 1.2)
ax.set_zlim(-1.2, 1.2)
ax.set_xlabel("world x")
ax.set_ylabel("world y")
ax.set_zlabel("world z")
ax.set_title("Camera frame rotating about the world y axis\n(dashed: the path of the forward axis z)")
ax.legend(loc="upper left", fontsize=8)
ax.view_init(elev=22, azim=-55)
fig.tight_layout()
fig.savefig(OUT / "rotating_frame.png")
print("saved rotating_frame.png")
for angle, R in frames:
    print(f"angle {angle:3d} deg: z axis in world = {np.round(R[2, :], 4)}")
