"""Post 00a: what SLAM estimates, in one picture.

Four robot poses (position + heading) and five landmarks. Solid lines: odometry
between consecutive poses. Dashed lines: "I see landmark j from pose i".
The picture is drawn by hand: there is no noise and no solver here.
Run:  python slam_state.py [output_dir]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[3] / "static/images/slam/post00"
POSE_COLOR, LM_COLOR, OBS_COLOR = "#0072B2", "#D55E00", "#999999"

# #region state
poses = np.array([[0.0, 0.0, 0.0],            # x [m], y [m], heading [rad]
                  [2.0, 0.3, 0.3],
                  [4.0, 1.2, 0.6],
                  [5.5, 2.8, 1.1]])
landmarks = np.array([[1.0, 2.0], [2.8, -1.2], [3.5, 3.2], [5.8, 0.2], [7.0, 4.0]])
observations = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 2), (2, 3), (3, 2), (3, 3), (3, 4)]
# #endregion state


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(figsize=(6.6, 5))
    for i, j in observations:
        ax.plot(*np.stack([poses[i, :2], landmarks[j]]).T, "--", color=OBS_COLOR, lw=1.0, zorder=1)
    ax.plot(poses[:, 0], poses[:, 1], "-", color=POSE_COLOR, lw=2.0, zorder=2)
    ax.quiver(poses[:, 0], poses[:, 1], np.cos(poses[:, 2]), np.sin(poses[:, 2]), color="#222222",
              angles="xy", scale_units="xy", scale=1.4, width=0.007, zorder=5)
    ax.plot(poses[:, 0], poses[:, 1], "o", color=POSE_COLOR, ms=9, zorder=4)
    for k, (x, y, _) in enumerate(poses):
        ax.annotate(f"$T_{k}$", (x, y), xytext=(6, -16), textcoords="offset points", color=POSE_COLOR)
    ax.plot(landmarks[:, 0], landmarks[:, 1], "*", color=LM_COLOR, ms=16, zorder=4)
    for j, (x, y) in enumerate(landmarks):
        ax.annotate(f"$L_{j}$", (x, y), xytext=(8, 4), textcoords="offset points", color=LM_COLOR)

    ax.plot([], [], "o-", color=POSE_COLOR, label="poses $T_k$ + odometry (arrow: heading)")
    ax.plot([], [], "*", color=LM_COLOR, ms=12, label="landmarks $L_j$ (points in the world)")
    ax.plot([], [], "--", color=OBS_COLOR, label="observations: pose $k$ sees landmark $j$")
    ax.set(xlabel="x [m]", ylabel="y [m]", aspect="equal", xlim=(-1, 8.5), ylim=(-2.5, 6.8))
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "slam_state.png", dpi=120)
    print(f"{len(poses)} poses x 3 numbers + {len(landmarks)} landmarks x 2 numbers = "
          f"{3 * len(poses) + 2 * len(landmarks)} unknowns; "
          f"{len(poses) - 1} odometry + {len(observations)} observation measurements")
    print("saved slam_state.png")


if __name__ == "__main__":
    main()
