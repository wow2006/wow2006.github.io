"""Post 00a: one loop closure fixes the drift.

Same robot and the same noisy odometry as drift.py. We keep only positions (no
headings), so every measurement is linear in the unknowns, and the whole problem
is one call to numpy's linear least squares. We solve it twice: with the
odometry alone, and with one extra "I am back at the start" edge.
Run:  python loop_closure.py [output_dir]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from drift import STEP, simulate

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[3] / "static/images/slam/post00"
GT_COLOR, DR_COLOR, LC_COLOR, EDGE_COLOR = "#888888", "#D55E00", "#0072B2", "#CC79A7"

SIGMA_ODO = 0.05     # metres: how much we trust one odometry displacement
SIGMA_LOOP = 0.05    # metres: how much we trust the loop-closure measurement
SIGMA_PRIOR = 1e-3   # metres: pin the first position to (0, 0)


# #region build
def build_system(odo, loop=None):
    """Stack all measurements as rows of A x = b, each row divided by its sigma.

    x = (x0, y0, x1, y1, ..., xN, yN): the unknown positions.
    odo[k] = measured displacement from position k to position k+1 (world frame).
    loop = (i, j, z): position j minus position i was measured as z.
    """
    n = len(odo) + 1
    rows, rhs = [], []

    def add(i, j, z, sigma):              # one edge: p_j - p_i = z, for x and for y
        for axis in range(2):
            row = np.zeros(2 * n)
            if i is not None:
                row[2 * i + axis] = -1.0
            row[2 * j + axis] = 1.0
            rows.append(row / sigma)
            rhs.append(z[axis] / sigma)

    add(None, 0, np.zeros(2), SIGMA_PRIOR)            # prior: p_0 = (0, 0)
    for k, d in enumerate(odo):
        add(k, k + 1, d, SIGMA_ODO)                   # odometry: p_{k+1} - p_k = d_k
    if loop is not None:
        add(*loop, SIGMA_LOOP)                        # loop closure: p_j - p_i = z
    return np.array(rows), np.array(rhs)
# #endregion build


# #region solve
def solve(odo, loop=None):
    A, b = build_system(odo, loop)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)         # minimise ||A x - b||^2
    return x.reshape(-1, 2), A.shape
# #endregion solve


def main():
    gt, _, dr = simulate()
    # Odometry as world-frame displacements, read off the dead-reckoned path.
    # Headings are frozen at their (drifted) values: that is what makes it linear.
    odo = np.diff(dr[:, :2], axis=0)

    # #region loop
    rng = np.random.default_rng(1)
    last = len(gt) - 1
    z_loop = gt[last, :2] - gt[0, :2] + rng.normal(0.0, SIGMA_LOOP, 2)  # "I am at the start again"
    p_open, shape_open = solve(odo)
    p_loop, shape_loop = solve(odo, loop=(0, last, z_loop))
    # #endregion loop

    assert np.allclose(p_open, dr[:, :2], atol=1e-6)  # without the loop, LS = dead reckoning

    def report(name, p, shape):
        e = np.linalg.norm(p - gt[:, :2], axis=1)
        print(f"{name:<22} A is {shape[0]} x {shape[1]}:  RMS error {np.sqrt(np.mean(e**2)):.2f} m, "
              f"end error {e[-1]:.2f} m, max error {e.max():.2f} m")
        return e

    print(f"loop-closure measurement z = {np.array2string(z_loop, precision=3)} m (truth: [0 0])")
    e_open = report("odometry only", p_open, shape_open)
    e_loop = report("odometry + 1 loop edge", p_loop, shape_loop)
    share = np.linalg.norm(np.diff(p_loop, axis=0) - odo, axis=1)
    print(f"correction per odometry edge: {share.mean() * 100:.2f} cm (min {share.min() * 100:.2f}, "
          f"max {share.max() * 100:.2f}), {share.sum():.2f} m in total")
    print(f"RMS error reduced by a factor of {np.sqrt(np.mean(e_open**2)) / np.sqrt(np.mean(e_loop**2)):.1f}")

    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ax.plot(gt[:, 0], gt[:, 1], color=GT_COLOR, lw=2.5, label="ground truth")
    ax.plot(p_open[:, 0], p_open[:, 1], color=DR_COLOR, lw=1.4, label="odometry only")
    ax.plot(p_loop[:, 0], p_loop[:, 1], color=LC_COLOR, lw=1.6, label="odometry + loop closure")
    ax.plot(*np.stack([p_open[0], p_open[-1]]).T, "--", color=EDGE_COLOR, lw=2.0,
            label="loop-closure edge: \"these two are the same place\"")
    ax.plot(*gt[0, :2], "ks", ms=8, label="start")
    ax.set(xlabel="x [m]", ylabel="y [m]", aspect="equal", title="Least squares, with and without the loop")
    ax.legend(loc="center", frameon=False, fontsize=9)
    ax.grid(alpha=0.3)

    dist = np.arange(len(gt)) * STEP
    ax2.plot(dist, e_open, color=DR_COLOR, lw=1.6, label="odometry only")
    ax2.plot(dist, e_loop, color=LC_COLOR, lw=1.8, label="odometry + loop closure")
    ax2.set(xlabel="distance driven [m]", ylabel="position error [m]", title="Error along the path")
    ax2.legend(loc="upper left", frameon=False, fontsize=9)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "loop_closure.png", dpi=120)
    print("saved loop_closure.png")


if __name__ == "__main__":
    main()
