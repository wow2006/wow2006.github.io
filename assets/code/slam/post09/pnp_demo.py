"""Post 09: PnP and RANSAC on synthetic data, where the right answer is known.

  1. What the pixel noise does to a pose from 4 points, and from many (EPnP of reloc_common).
  2. How often one random sample of 4 points is clean (w ** 4), measured, and how many iterations that needs.
  3. The success of `pnp_ransac` against the share of wrong matches, with the original's parameters (needs half of the
     matches as inliers, 35 iterations) and with a looser setting.

Run:  python3 pnp_demo.py <output_dir>
"""
import sys
from math import ceil, log
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import reloc_common as rc

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, RED, GREEN, GREY = "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#7f7f7f"
rng = np.random.default_rng(7)
K = np.array([[rc.FX, 0, rc.CX], [0, rc.FY, rc.CY], [0, 0, 1.0]])


# #region scene
def scene(n, outlier_share, noise_px=0.7):
    """A random camera pose (world -> camera), n 3D points 2 to 8 m in front of it with their pixels (Gaussian noise), and
    a share of them replaced by a random pixel (a wrong match)."""
    R = cv2.Rodrigues(rng.normal(size=3) * 0.2)[0]
    t = rng.normal(size=3) * 0.5
    pc = np.c_[rng.uniform(-2, 2, n), rng.uniform(-1.5, 1.5, n), rng.uniform(2, 8, n)]
    pw = (pc - t) @ R                                             # world points: R pw + t = pc
    uv = np.c_[rc.FX * pc[:, 0] / pc[:, 2] + rc.CX, rc.FY * pc[:, 1] / pc[:, 2] + rc.CY] + rng.normal(size=(n, 2)) * noise_px
    wrong = rng.permutation(n)[:int(round(outlier_share * n))]
    uv[wrong] = np.c_[rng.uniform(0, 752, len(wrong)), rng.uniform(0, 480, len(wrong))]
    return R, t, pw, uv, wrong
# #endregion scene


def pose_err(R, t, R0, t0):
    c = np.linalg.norm((-R.T @ t) - (-R0.T @ t0))
    ang = np.degrees(np.arccos(np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1)))
    return c, ang


# --- 1. noise and the number of points -------------------------------------------------------------------------------------
print("1. pose error of EPnP on clean matches with 0.7 px noise (200 scenes, 50 points, a random subset is used)")
table1 = {}
for k in (4, 5, 8, 15, 50):
    errs = []
    for _ in range(200):
        R0, t0, pw, uv, _ = scene(50, 0.0)
        pick = rng.choice(50, k, replace=False)
        sol = rc.epnp(pw[pick], uv[pick])
        errs.append(pose_err(sol[0], sol[1], R0, t0) if sol else (np.inf, np.inf))
    e = np.array(errs)
    table1[k] = (np.median(e[:, 0]), np.percentile(e[:, 0], 90), np.mean(e[:, 0] < 0.1))
    print(f"   {k:3d} points: camera position error median {1000 * table1[k][0]:7.0f} mm, 90th percentile {1000 * table1[k][1]:7.0f} mm, within 10 cm: {100 * table1[k][2]:3.0f} %")

# --- 2. one sample of four is clean with probability w ** 4 ----------------------------------------------------------------
print("2. a sample of 4 points that gives a pose with at least half of the matches as inliers (100 matches, 3000 samples)")
ws = [0.5, 0.6, 0.7, 0.8, 0.9]
hit = []
for w in ws:
    n_ok = 0
    for _ in range(3000):
        R0, t0, pw, uv, wrong = scene(100, 1 - w)
        pick = rng.choice(100, 4, replace=False)
        sol = rc.epnp(pw[pick], uv[pick])
        if sol is not None:
            inl = rc.reproj_error2(sol[0], sol[1], pw, uv) < 5.991
            n_ok += int(inl.sum() >= 50)
    hit.append(n_ok / 3000)
    print(f"   inlier share {w:.1f}: w^4 = {w ** 4:.3f}; samples that reach 50 inliers: {hit[-1]:.3f}")

# --- 3. the whole loop -------------------------------------------------------------------------------------------------------
print("3. pnp_ransac on 100 matches: share of scenes (60 each) solved to within 5 cm and 1 degree, and the iterations used")
shares = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
settings = {"original: epsilon 0.5": dict(epsilon=0.5), "looser: epsilon 0.2": dict(epsilon=0.2)}
rate = {s: [] for s in settings}
its_used = {s: [] for s in settings}
for f in shares:
    for name, kw in settings.items():
        ok, used = 0, []
        for trial in range(60):
            R0, t0, pw, uv, _ = scene(100, f)
            R, t, inl, its = rc.pnp_ransac(pw, uv, 1.0, np.random.default_rng(trial), **kw)
            used.append(its)
            if R is not None:
                c, a = pose_err(R, t, R0, t0)
                ok += int(c < 0.05 and a < 1.0)
        rate[name].append(ok / 60)
        its_used[name].append(np.median(used))
    print(f"   wrong matches {int(100 * f):2d} %: " + "   ".join(f"{n}: {100 * rate[n][-1]:3.0f} % (median {its_used[n][-1]:.0f} its)" for n in settings))
print("   iterations and inliers needed by the formula:")
for n in (15, 30, 60, 100, 300):
    its, need = rc.ransac_iterations(n)
    print(f"     {n:4d} matches: need {need:3d} inliers, {its} iterations")

# --- figure ------------------------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
k = np.arange(1, 101)
for w, c in zip((0.3, 0.5, 0.7, 0.9), (RED, ORANGE, BLUE, GREEN)):
    ax[0].plot(k, 1 - (1 - w ** 4) ** k, color=c, label=f"inlier share w = {w}")
ax[0].axvline(35, color=GREY, ls="--")
ax[0].text(36, 0.05, "35 iterations\n(the original)", color=GREY, fontsize=8)
ax[0].set_xlabel("iterations k")
ax[0].set_ylabel("P(at least one clean sample of 4)")
ax[0].set_title("1 - (1 - w^4)^k")
ax[0].legend(fontsize=8, loc="center right")
for (name, r), c in zip(rate.items(), (BLUE, ORANGE)):
    ax[1].plot([100 * s for s in shares], [100 * x for x in r], "o-", color=c, label=name)
ax[1].axvline(50, color=GREY, ls="--")
ax[1].set_xlabel("wrong matches among the 100 [%]")
ax[1].set_ylabel("scenes solved (5 cm, 1 degree) [%]")
ax[1].set_title("pnp_ransac on synthetic scenes")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "ransac_theory.png", dpi=140)
