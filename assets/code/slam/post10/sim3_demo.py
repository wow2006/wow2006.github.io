"""Post 10: tests of the similarity transform on synthetic data: Horn's method is exact without noise, equals the
SVD answer of Umeyama for a fixed scale, and the RANSAC of the original finds the transform among wrong matches.

Run:  python3 sim3_demo.py [figure_dir]
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for post in ("post08", "post00b", "post01b"):
    sys.path.insert(0, str(HERE.parent / post))
import euroc
import mapping_common as mc
from lie import exp_so3
from sim3 import Sim3Ransac, horn_sim3, ransac_iterations

K = mc.K


def random_rotation(rng, max_deg):
    axis = rng.normal(size=3)
    return exp_so3(axis / np.linalg.norm(axis) * np.radians(rng.uniform(0, max_deg)))


def rot_error_deg(R_est, R_true):
    return float(np.degrees(np.arccos(np.clip((np.trace(R_est @ R_true.T) - 1) / 2, -1, 1))))


# #region exactness
def exactness(rng):
    """Horn on 3 and on 50 noise-free correspondences: the error is rounding, for any scale."""
    rows = []
    for n in (3, 50):
        for s_true in (1.0, 1.3):
            X2 = rng.uniform(-4, 4, (n, 3)) + [0, 0, 8]
            R, t = random_rotation(rng, 180), rng.uniform(-2, 2, 3)
            X1 = s_true * X2 @ R.T + t
            s, R_est, t_est = horn_sim3(X1, X2, fix_scale=False)
            rows.append((n, s_true, abs(s - s_true), rot_error_deg(R_est, R), np.linalg.norm(t_est - t)))
    return rows


def against_umeyama(rng, n=50, noise=0.02):
    """With the scale fixed, Horn and Umeyama (SVD) minimise the same sum of squares: the same answer."""
    X2 = rng.uniform(-4, 4, (n, 3)) + [0, 0, 8]
    R, t = random_rotation(rng, 90), rng.uniform(-2, 2, 3)
    X1 = X2 @ R.T + t + rng.normal(0, noise, (n, 3))
    s, R_h, t_h = horn_sim3(X1, X2, fix_scale=True)
    _, R_u, t_u = euroc.umeyama(X2, X1, with_scale=False)
    s_free, _, _ = horn_sim3(X1, X2, fix_scale=False)
    s_umeyama, _, _ = euroc.umeyama(X2, X1, with_scale=True)
    return rot_error_deg(R_h, R_u), float(np.linalg.norm(t_h - t_u)), s_free, s_umeyama
# #endregion exactness


# #region scene
def make_scene(rng, n, outlier_fraction, s_true=1.0, pixel_noise=0.5, disparity_noise=0.3):
    """n correspondences between two stereo cameras that see the same points from two places 0.1 - 0.8 m apart
    (rotation up to 25 degrees), with stereo-depth noise (sigma_z = z^2 sigma_d / bf) and pixel noise. A fraction of
    the correspondences is wrong: keypoint 2 is another point of the scene."""
    R, t = random_rotation(rng, 25), rng.uniform(-0.8, 0.8, 3)
    X1 = np.c_[rng.uniform(-3, 3, n), rng.uniform(-2, 2, n), rng.uniform(1.5, 6, n)]
    X2 = (X1 - t) @ R / s_true                                      # X1 = s R X2 + t
    other = np.c_[rng.uniform(-3, 3, n), rng.uniform(-2, 2, n), rng.uniform(1.5, 6, n)]
    wrong = rng.random(n) < outlier_fraction
    X2[wrong] = other[wrong]
    sigma_z = lambda X: X[:, 2] ** 2 * disparity_noise / mc.BF
    uv1 = project_noisy(X1, rng, pixel_noise)
    uv2 = project_noisy(X2, rng, pixel_noise)
    X1m = backproject(uv1, X1[:, 2] + rng.normal(0, sigma_z(X1)))
    X2m = backproject(uv2, X2[:, 2] + rng.normal(0, sigma_z(X2)))
    return (X1m, X2m, uv1, uv2), (s_true, R, t), wrong


def project_noisy(X, rng, noise):
    return np.c_[K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2], K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]] + rng.normal(0, noise, (len(X), 2))


def backproject(uv, z):
    return np.c_[(uv[:, 0] - K[0, 2]) * z / K[0, 0], (uv[:, 1] - K[1, 2]) * z / K[1, 1], z]
# #endregion scene


# #region success
def ransac_success(rng, n, outlier_fraction, trials=200, fix_scale=True):
    """How often the RANSAC of the original (3-point samples, more than 20 inliers, at most 300 iterations; all rounds
    of 5 iterations as in ComputeSim3) returns a transform within 5 degrees and 0.25 m of the truth."""
    ok, iterations, wrong_accepted = 0, [], 0
    for _ in range(trials):
        (X1, X2, uv1, uv2), (s_true, R, t), wrong = make_scene(rng, n, outlier_fraction)
        solver = Sim3Ransac(X1, X2, uv1, uv2, np.ones(n), np.ones(n), K, fix_scale, rng)
        result, no_more = None, False
        while result is None and not no_more:
            result, no_more = solver.iterate(5)
        iterations.append(solver.done)
        if result is None:
            continue
        s, R_est, t_est, mask = result
        if rot_error_deg(R_est, R) < 5 and np.linalg.norm(t_est - t) < 0.25:
            ok += 1
        else:
            wrong_accepted += 1
    return ok / trials, float(np.mean(iterations)), wrong_accepted / trials
# #endregion success


if __name__ == "__main__":
    rng = np.random.default_rng(10)
    print("Horn without noise: n, true s, |s error|, rotation error [deg], translation error")
    for row in exactness(rng):
        print("  n=%d s=%.1f  %.1e  %.1e  %.1e" % row)
    rot, trans, s_free, s_um = against_umeyama(rng)
    print(f"Horn (s fixed) vs Umeyama (s fixed): rotation differs by {rot:.1e} deg, translation by {trans:.1e} m")
    print(f"scale of a noisy set, true 1: Horn (original formula) {s_free:.4f}, Umeyama {s_um:.4f}")
    print("RANSAC: correspondences, wrong fraction, budget (iterations), success, mean iterations, wrong accepted")
    curves = {}
    for n in (30, 60, 100):
        for f in (0.0, 0.3, 0.5, 0.7, 0.8):
            ok, its, bad = ransac_success(rng, n, f)
            curves.setdefault(n, []).append((f, ok, bad))
            print(f"  n={n:3d} wrong={f:.1f}  budget={ransac_iterations(n):3d}  success={ok:.3f}  mean its={its:5.1f}  wrong accepted={bad:.3f}")
    if len(sys.argv) > 1:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for (n, rows), col in zip(curves.items(), ("#d62728", "#ff7f0e", "#1f77b4")):
            ax.plot([100 * r[0] for r in rows], [100 * r[1] for r in rows], "o-", color=col, label=f"{n} matches (budget {ransac_iterations(n)} iterations)")
        ax.set_xlabel("wrong matches [%]")
        ax.set_ylabel("a correct Sim3 is returned [%]")
        ax.set_ylim(-3, 103)
        ax.legend(fontsize=8)
        ax.set_title("RANSAC of Sim3Solver on synthetic stereo scenes (200 trials each)")
        fig.tight_layout()
        Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(sys.argv[1]) / "sim3_ransac.png", dpi=140)
