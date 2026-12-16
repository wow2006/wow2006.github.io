"""Post 00a: drift from dead reckoning.

A 2D robot drives one 72 m loop around a block and comes back to where it
started. Its wheel odometry is a little noisy at every step. We chain the noisy
steps (dead reckoning) and watch the error grow.
Run:  python drift.py [output_dir]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[3] / "static/images/slam/post00"
GT_COLOR, DR_COLOR = "#888888", "#D55E00"

STEP = 0.5                     # metres driven per odometry reading
SIGMA_STEP = 0.02              # metres: noise on each forward / sideways step
SIGMA_TURN = np.deg2rad(0.5)   # radians: noise on each heading change
SEED = 4


# #region compose
def compose(pose, step):
    """Apply a step (dx, dy, dtheta), given in the robot's own frame, to a pose (x, y, theta)."""
    x, y, th = pose
    dx, dy, dth = step
    c, s = np.cos(th), np.sin(th)
    return np.array([x + c * dx - s * dy, y + s * dx + c * dy, th + dth])
# #endregion compose


# #region simulate
def simulate(seed=SEED):
    """Return the true poses, the noisy odometry steps, and the dead-reckoned poses."""
    # The plan: straight, a 90-degree left turn in 6 steps, and so on around the block.
    turn = [(STEP, 0.0, np.deg2rad(15.0))] * 6
    plan = ([(STEP, 0.0, 0.0)] * 40 + turn + [(STEP, 0.0, 0.0)] * 20 + turn) * 2
    true_steps = np.array(plan)

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, [SIGMA_STEP, SIGMA_STEP, SIGMA_TURN], size=true_steps.shape)
    odom = true_steps + noise                    # what the wheel encoders report

    gt, dr = [np.zeros(3)], [np.zeros(3)]
    for true_step, measured_step in zip(true_steps, odom):
        gt.append(compose(gt[-1], true_step))    # where the robot really went
        dr.append(compose(dr[-1], measured_step))  # where it thinks it went
    return np.array(gt), odom, np.array(dr)
# #endregion simulate


def main():
    gt, odom, dr = simulate()
    err = np.linalg.norm(dr[:, :2] - gt[:, :2], axis=1)
    length = len(odom) * STEP
    heading_err = np.rad2deg(dr[-1, 2] - gt[-1, 2])
    print(f"steps: {len(odom)}, path length: {length:.1f} m")
    print(f"true end - true start: {np.linalg.norm(gt[-1, :2] - gt[0, :2]):.3f} m")
    print(f"dead-reckoning error at end: {err[-1]:.2f} m ({100 * err[-1] / length:.1f}% of the path)")
    print(f"largest error along the path: {err.max():.2f} m")
    print(f"heading error at end: {heading_err:.1f} deg")
    print("error after 1/4, 1/2, 3/4, all of the loop:",
          np.array2string(err[[len(err) // 4, len(err) // 2, 3 * len(err) // 4, -1]], precision=2))

    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ax.plot(gt[:, 0], gt[:, 1], color=GT_COLOR, lw=2.5, label="ground truth")
    ax.plot(dr[:, 0], dr[:, 1], color=DR_COLOR, lw=1.6, label="dead reckoning (chained odometry)")
    ax.plot(*gt[0, :2], "ks", ms=8, label="start (= true end)")
    ax.plot(*dr[-1, :2], "o", color=DR_COLOR, ms=8, label="where the robot thinks it ended")
    ax.annotate("", xy=gt[-1, :2], xytext=dr[-1, :2],
                arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.2))
    ax.text(*(0.5 * (gt[-1, :2] + dr[-1, :2]) + [0.4, 0.0]), f"{err[-1]:.2f} m", va="center")
    ax.set(xlabel="x [m]", ylabel="y [m]", aspect="equal", title="One loop, noisy odometry")
    ax.legend(loc="center", frameon=False, fontsize=9)
    ax.grid(alpha=0.3)

    dist = np.arange(len(err)) * STEP
    ax2.plot(dist, err, color=DR_COLOR, lw=1.8)
    ax2.set(xlabel="distance driven [m]", ylabel="position error [m]", title="The error grows")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "drift.png", dpi=120)
    print("saved drift.png")


if __name__ == "__main__":
    main()
