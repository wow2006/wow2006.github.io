"""Post 00b: absolute trajectory error (ATE), done wrong twice and then right.

We take real EuRoC ground truth (IMU body frame B, Vicon world W), turn it into a fake stereo-SLAM
estimate (cam0 frame, world = first camera pose, with drift and noise), and measure the ATE:
  (a) without alignment, (b) with SE(3) alignment but forgetting T_BS, (c) done right.
Run:  python3 ate_demo.py <sequence folder> [output_dir] [tum_dir]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from euroc import (associate, ate, exp_so3, inv_pose, make_pose, quat_to_rot, read_cam_csv, read_groundtruth,
                   read_t_bs, rmse, write_tum)

MAX_DT_NS = 10_000_000          # 10 ms: largest time difference for a pair (evo's default --t_max_diff 0.01)
SIGMA_ROT = 0.0005              # rad per frame: rotation noise of each frame-to-frame motion
SIGMA_STEP = 0.002              # m per frame: translation noise of each frame-to-frame motion
SEED = 7
GT_COLOR, WRONG_COLOR, RIGHT_COLOR = "#888888", "#D55E00", "#0072B2"


def load(seq):
    mav0 = Path(seq) / "mav0"
    cam_ns = read_cam_csv(mav0 / "cam0" / "data.csv")
    gt_ns, gt_xyz, gt_q = read_groundtruth(mav0 / "state_groundtruth_estimate0" / "data.csv")
    T_BS = read_t_bs(mav0 / "cam0" / "sensor.yaml")
    return cam_ns, gt_ns, gt_xyz, gt_q, T_BS


# #region estimate
def make_estimate(G, T_BS, seed=SEED, sigma_rot=SIGMA_ROT, sigma_step=SIGMA_STEP):
    """A fake stereo-SLAM output: cam0 poses in a world that is the first camera pose, with drift.

    G: true body poses T_W_B, one per frame. Returns the perfect estimate and the drifting one.
    """
    C = [g @ T_BS for g in G]                        # true camera poses T_W_C = T_W_B T_BS
    C0_inv = inv_pose(C[0])
    perfect = [C0_inv @ c for c in C]                # SLAM world = first camera pose, so perfect[0] = I
    rng = np.random.default_rng(seed)
    noisy = [perfect[0]]
    for prev, cur in zip(perfect[:-1], perfect[1:]):
        step = inv_pose(prev) @ cur                  # true motion from one frame to the next
        noise = make_pose(exp_so3(rng.normal(0.0, sigma_rot, 3)), rng.normal(0.0, sigma_step, 3))
        noisy.append(noisy[-1] @ step @ noise)       # chain noisy steps: visual odometry drifts
    return perfect, noisy
# #endregion estimate


def to_body(E, T_BS):
    # #region convert
    T_SB = inv_pose(T_BS)                            # T_BS^-1
    return [e @ T_SB for e in E]                     # T_W_B = T_W_C T_BS^-1
    # #endregion convert


def positions(poses):
    return np.array([p[:3, 3] for p in poses])


def three_ways(E, G, T_BS):
    """ATE errors for (a) no alignment, (b) SE(3) but cam0 vs body, (c) SE(3) after cam0 -> body."""
    gt = positions(G)
    a, *_ = ate(positions(E), gt, align=None)
    b, *_ = ate(positions(E), gt, align="se3")
    c, s, R, t = ate(positions(to_body(E, T_BS)), gt, align="se3")
    return a, b, c, (R, t)


def ground_truth_at_frames(cam_ns, gt_ns, gt_xyz, gt_q):
    i_cam, i_gt = associate(cam_ns, gt_ns, MAX_DT_NS)
    G = [make_pose(quat_to_rot(*gt_q[j]), gt_xyz[j]) for j in i_gt]
    return i_cam, i_gt, G


def main():
    seq = Path(sys.argv[1])
    out = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
    tum_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    cam_ns, gt_ns, gt_xyz, gt_q, T_BS = load(seq)

    # #region association
    print(f"cam0 frames: {len(cam_ns)}, ground-truth poses: {len(gt_ns)}")
    print(f"frames with exactly the same timestamp in the ground truth: {np.isin(cam_ns, gt_ns).sum()}")
    for tol_ms in (0.001, 1.0, 10.0):
        i_cam, _ = associate(cam_ns, gt_ns, round(tol_ms * 1e6))
        print(f"frames with a ground-truth pose within {tol_ms:6.3f} ms: {len(i_cam)}")
    i_cam, i_gt, G = ground_truth_at_frames(cam_ns, gt_ns, gt_xyz, gt_q)
    dt = np.abs(gt_ns[i_gt] - cam_ns[i_cam])
    print(f"  kept frames {i_cam[0]}..{i_cam[-1]}; |dt| of the pairs: max {dt.max()} ns, "
          f"values {np.unique(dt).tolist()} ns")
    print(f"  for scale: one step of a float64 at {cam_ns[0] / 1e9:.0f} s is {np.spacing(cam_ns[0] / 1e9) * 1e9:.0f} ns")
    print(f"  dropped: {i_cam[0]} frames before the ground truth starts, "
          f"{len(cam_ns) - 1 - i_cam[-1]} after it ends")
    # #endregion association

    perfect, noisy = make_estimate(G, T_BS)

    # #region check
    # Which composition turns the camera estimate into body poses? Right answer: B_i = E_i T_BS^-1 differs
    # from the ground truth G_i by ONE fixed transform (the unknown world offset), the same for every i.
    candidates = {"E T_BS^-1": lambda e: e @ inv_pose(T_BS), "E T_BS": lambda e: e @ T_BS,
                  "T_BS^-1 E": lambda e: inv_pose(T_BS) @ e, "E (no change)": lambda e: e}
    print("\nperfect estimate: spread of B_i G_i^-1 over all frames (0 = one fixed world offset)")
    for name, f in candidates.items():
        offsets = np.array([f(e) @ inv_pose(g) for e, g in zip(perfect, G)])
        print(f"  {name:14s} max |B_i G_i^-1 - B_0 G_0^-1| = {np.abs(offsets - offsets[0]).max():.3e}")
    # #endregion check

    np.set_printoptions(precision=4, suppress=True)
    for label, E in (("perfect estimate", perfect), (f"drifting estimate (seed {SEED})", noisy)):
        a, b, c, (R, t) = three_ways(E, G, T_BS)
        print(f"\n{label}, {len(E)} poses:")
        print(f"  (a) no alignment                 ATE RMSE {rmse(a):8.4f} m   max {a.max():.4f} m")
        print(f"  (b) SE(3) aligned, T_BS forgotten ATE RMSE {rmse(b):8.4f} m   max {b.max():.4f} m")
        print(f"  (c) T_BS applied, SE(3) aligned   ATE RMSE {rmse(c):8.4f} m   max {c.max():.4f} m"
              f"   ({rmse(c):.1e} m)")
    print(f"  (c) in detail: mean {c.mean():.4f} m, median {np.median(c):.4f} m")
    print("  alignment found in (c): t =", t, "m")

    est_len = np.linalg.norm(np.diff(positions(to_body(noisy, T_BS)), axis=0), axis=1).sum()
    gt_len = np.linalg.norm(np.diff(positions(G), axis=0), axis=1).sum()
    print(f"  path length: estimate {est_len:.2f} m, ground truth {gt_len:.2f} m")
    end_error = np.linalg.norm(positions(to_body(noisy, T_BS))[-1] - positions(to_body(perfect, T_BS))[-1])
    print(f"  drift: the estimate ends {end_error:.3f} m from where the perfect estimate ends")

    # #region sim3
    body = positions(to_body(noisy, T_BS))
    gt = positions(G)
    for name, est in (("stereo estimate", body), ("same estimate, scaled by 0.5", 0.5 * body)):
        e_se3, *_ = ate(est, gt, align="se3")
        e_sim3, s, _, _ = ate(est, gt, align="sim3")
        print(f"\n{name}: SE(3) ATE {rmse(e_se3):.4f} m | Sim(3) ATE {rmse(e_sim3):.4f} m, scale s = {s:.4f}")
    # #endregion sim3

    if tum_dir is not None:
        tum_dir.mkdir(parents=True, exist_ok=True)
        write_tum(tum_dir / "groundtruth.tum", gt_ns, [make_pose(quat_to_rot(*q), p) for p, q in zip(gt_xyz, gt_q)])
        write_tum(tum_dir / "estimate_cam0.tum", cam_ns[i_cam], noisy)
        write_tum(tum_dir / "estimate_body.tum", cam_ns[i_cam], to_body(noisy, T_BS))
        print(f"\nwrote groundtruth.tum, estimate_cam0.tum, estimate_body.tum to {tum_dir}")

    plot(noisy, G, T_BS, (cam_ns[i_cam] - cam_ns[i_cam[0]]) / 1e9, out)


def plot(E, G, T_BS, seconds, out):
    gt = positions(G)
    a, b, c, _ = three_ways(E, G, T_BS)
    raw = positions(E)
    _, _, R_b, t_b = ate(raw, gt, align="se3")
    _, _, R_c, t_c = ate(positions(to_body(E, T_BS)), gt, align="se3")
    shown_b = (R_b @ raw.T).T + t_b
    shown_c = (R_c @ positions(to_body(E, T_BS)).T).T + t_c

    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    panels = [(axes[0, 0], raw, a, "(a) no alignment", WRONG_COLOR),
              (axes[0, 1], shown_b, b, "(b) SE(3) aligned, T_BS forgotten", WRONG_COLOR),
              (axes[1, 0], shown_c, c, "(c) T_BS applied, then SE(3) aligned", RIGHT_COLOR)]
    for ax, xyz, err, title, color in panels:
        ax.plot(gt[:, 0], gt[:, 1], color=GT_COLOR, lw=2.5, label="ground truth (body)")
        ax.plot(xyz[:, 0], xyz[:, 1], color=color, lw=1, label="estimate")
        ax.set(title=f"{title}\nATE RMSE {rmse(err):.3f} m", xlabel="x [m]", ylabel="y [m]", aspect="equal")
        ax.grid(color="#dddddd", lw=0.6)
        ax.legend(loc="lower left", frameon=False, fontsize=9)

    ax = axes[1, 1]
    ax.plot(seconds, b * 100, color=WRONG_COLOR, lw=1, label="(b) T_BS forgotten")
    ax.plot(seconds, c * 100, color=RIGHT_COLOR, lw=1, label="(c) right")
    ax.set(title="position error after alignment", xlabel="time [s]", ylabel="error [cm]", ylim=(0, None))
    ax.grid(color="#dddddd", lw=0.6)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "ate_three_ways.png", dpi=130)
    print("saved ate_three_ways.png")


if __name__ == "__main__":
    main()
