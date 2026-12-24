"""Post 08: figures that need the map in the middle of a run: the epipolar search of one keyframe pair, the parallax of
the triangulations, and the structure of the matrix of one local bundle adjustment (and the Schur complement check).

Run:  python3 figures.py <cache> <sequence>/mav0 <EuRoC.yaml> <run_dir> <figure_dir> [first frame] [n frames]
      (run_dir holds ba_problem.npz from ba_variants.py)
"""
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "post07"))
import mapper
import mapping_common as mc
import orb_common as orb
from cache_features import load_frame
from mapper import Features
from run_mapper import MODES
from tracker import Tracker

cache, mav0, settings, runs, figs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5])
first = int(sys.argv[6]) if len(sys.argv) > 6 else 11
count = int(sys.argv[7]) if len(sys.argv) > 7 else 1420
figs.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, RED, GREEN, GREY, PURPLE = "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#7f7f7f", "#9467bd"
COLORS = [BLUE, ORANGE, GREEN, RED, PURPLE, "#17becf"]
TARGET_KF = 40                                           # the keyframe whose triangulation we draw

# --- replay the run with two hooks ------------------------------------------------------------------------------------
captured, parallax, accepted = {}, [], []
original_create, original_triangulate = mapper.create_new_points, mc.triangulate_pair


def create_hook(m, kf, n_neighbors=10, **kw):
    """Before the real triangulation of each keyframe: (a) a side experiment that does not touch the map: match the keypoints
    that have a stereo depth (map point or not) with each neighbour, triangulate them from two views and compare with the stereo
    depth; (b) keep the search of one keyframe pair for the figure."""
    for kf2 in m.best_covisible(kf, n_neighbors):
        if np.linalg.norm(kf2.center - kf.center) < mc.BASELINE:
            continue
        close = np.flatnonzero(kf.f.close)
        pairs = mc.search_for_triangulation(kf.f, kf2.f, kf.T, kf2.T, close, np.arange(len(kf2.f.kps)))
        for i1, i2 in pairs:
            x1 = np.array([(kf.f.kps[i1, 0] - mc.CX) / mc.FX, (kf.f.kps[i1, 1] - mc.CY) / mc.FY, 1.0])
            x2 = np.array([(kf2.f.kps[i2, 0] - mc.CX) / mc.FX, (kf2.f.kps[i2, 1] - mc.CY) / mc.FY, 1.0])
            r1, r2 = kf.T[:3, :3].T @ x1, kf2.T[:3, :3].T @ x2
            angle = np.degrees(np.arccos(np.clip(r1 @ r2 / (np.linalg.norm(r1) * np.linalg.norm(r2)), -1, 1)))
            X = mc.triangulate_dlt(x1, x2, kf.T[:3], kf2.T[:3])
            if X is not None and (kf.T[:3, :3] @ X + kf.T[:3, 3])[2] > 0:
                z = (kf.T[:3, :3] @ X + kf.T[:3, 3])[2]
                parallax.append((angle, abs(z - kf.f.depth[i1]) / kf.f.depth[i1], kf.f.depth[i1]))
        if kf.id == TARGET_KF and not captured:
            free1, free2 = np.flatnonzero(kf.mp < 0), np.flatnonzero(kf2.mp < 0)
            pairs = mc.search_for_triangulation(kf.f, kf2.f, kf.T, kf2.T, free1, free2)
            pts, keep, how, ang, why = original_triangulate(kf.f, kf2.f, kf.T, kf2.T, pairs)
            captured.update(kf=(kf.stamp, kf.f, kf.T.copy()), kf2=(kf2.stamp, kf2.f, kf2.T.copy()), free1=free1, free2=free2,
                            pairs=pairs, pts=pts, keep=keep, how=how, why=why)
    return original_create(m, kf, n_neighbors, **kw)


def triangulate_hook(f1, f2, T1, T2, pairs):
    """The real triangulation; also record the parallax angle of every point that is accepted."""
    result = original_triangulate(f1, f2, T1, T2, pairs)
    accepted.extend(zip(result[3][result[1]], result[2]))
    return result


mapper.create_new_points, mc.triangulate_pair = create_hook, triangulate_hook
stamps = np.load(cache / "stamps.npy")[first:first + count]
tr = Tracker(MODES["full"])
t0 = time.time()
for s in stamps:
    tr.step(int(s), Features(*load_frame(cache, int(s))))
print(f"replay: {time.time() - t0:.0f} s, {len(tr.kf_log)} keyframes")

# --- 1. the epipolar search of one pair --------------------------------------------------------------------------------
# #region epipolar_figure
stamp1, f1, T1 = captured["kf"]
stamp2, f2, T2 = captured["kf2"]
pairs, keep, pts = captured["pairs"], captured["keep"], captured["pts"]
img1 = orb.load_rectified(mav0, str(stamp1), settings, "LEFT")
img2 = orb.load_rectified(mav0, str(stamp2), settings, "LEFT")
F = mc.fundamental(T2 @ np.linalg.inv(T1))
chosen = keep[np.linspace(0, len(keep) - 1, 6).astype(int)] if len(keep) >= 6 else keep
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
for a, img, f, title in ((ax[0], img1, f1, "new keyframe: its keypoints without a map point"),
                         (ax[1], img2, f2, "covisible keyframe: the epipolar lines")):
    a.imshow(img, cmap="gray")
    a.set_title(title, fontsize=10)
    a.set_xlim(0, img.shape[1]); a.set_ylim(img.shape[0], 0); a.axis("off")
free1, free2 = captured["free1"], captured["free2"]
ax[0].scatter(f1.kps[free1, 0], f1.kps[free1, 1], s=3, color="white", alpha=0.5)
ax[1].scatter(f2.kps[free2, 0], f2.kps[free2, 1], s=3, color="white", alpha=0.5)
w_img = img2.shape[1]
for n, color in zip(chosen, COLORS):
    i1, i2 = pairs[n]
    x1 = np.array([f1.kps[i1, 0], f1.kps[i1, 1], 1.0])
    a_, b_, c_ = F @ x1
    xs = np.array([0, w_img])
    ax[1].plot(xs, -(a_ * xs + c_) / b_, color=color, lw=1)
    d2 = (a_ * f2.kps[free2, 0] + b_ * f2.kps[free2, 1] + c_) ** 2 / (a_ ** 2 + b_ ** 2)
    band = free2[d2 < 3.84 * mc.SIGMA2[f2.kps[free2, 2].astype(int)]]
    ax[1].scatter(f2.kps[band, 0], f2.kps[band, 1], s=18, facecolors="none", edgecolors=color, lw=0.8)
    ax[1].scatter(f2.kps[i2, 0], f2.kps[i2, 1], s=70, marker="*", color=color, edgecolors="black", lw=0.6, zorder=5)
    ax[0].scatter(f1.kps[i1, 0], f1.kps[i1, 1], s=70, marker="*", color=color, edgecolors="black", lw=0.6, zorder=5)
    print(f"  pair {i1} -> {i2}: {len(band)} keypoints near the line, Hamming {int(mc.hamming(f1.desc[i1], f2.desc[i2]))}, "
          f"point {pts[list(keep).index(n)].round(2)}, depth in the new keyframe {(T1[:3, :3] @ pts[list(keep).index(n)] + T1[:3, 3])[2]:.2f} m")
fig.tight_layout()
fig.savefig(figs / "epipolar_search.png", dpi=120)
base = np.linalg.norm(-T2[:3, :3].T @ T2[:3, 3] + T1[:3, :3].T @ T1[:3, 3])
print(f"keyframe pair for the figure: stamps {stamp1} and {stamp2}, baseline {1000 * base:.0f} mm, {len(free1)} and {len(free2)} free keypoints, "
      f"{len(pairs)} epipolar pairs, {len(keep)} new points, rejected {captured['why']}, made by {dict(zip(*np.unique(captured['how'], return_counts=True)))}")
# #endregion epipolar_figure

# --- 2. parallax against the depth difference -----------------------------------------------------------------------
par = np.array(parallax)
st = np.degrees(2 * np.arctan2(mc.BASELINE / 2, par[:, 2]))
print(f"\nnew points: {len(accepted)} accepted, parallax of the two rays: median {np.median([a for a, _ in accepted]):.1f} deg, "
      f"5th percentile {np.percentile([a for a, _ in accepted], 5):.1f}, 95th {np.percentile([a for a, _ in accepted], 95):.1f}; "
      f"from two rays {sum(1 for _, k in accepted if k == 'dlt')}, from a stereo depth {sum(1 for _, k in accepted if k == 'stereo')}")
print(f"\ntwo-view depth against stereo depth, {len(par)} pairs whose keypoint has a stereo depth below {mc.TH_DEPTH:.2f} m "
      f"(stereo parallax of these points, 11 cm baseline: median {np.median(st):.1f} deg, 5th to 95th percentile {np.percentile(st, 5):.1f} to {np.percentile(st, 95):.1f}):")
edges = [0, 0.5, 1, 1.15, 1.5, 2, 3, 4, 6, 8, 12, 20, 90]
for lo, hi in zip(edges[:-1], edges[1:]):
    sel = (par[:, 0] >= lo) & (par[:, 0] < hi)
    if sel.sum() > 5:
        print(f"  parallax {lo:>4}-{hi:<4} deg: {sel.sum():6d} pairs, median |difference| {100 * np.median(par[sel, 1]):5.1f} %, 90th percentile {100 * np.percentile(par[sel, 1], 90):6.1f} %")
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.scatter(par[:, 0], 100 * par[:, 1], s=2, alpha=0.2, color=GREY, label="one pair")
mid, med = [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    sel = (par[:, 0] >= lo) & (par[:, 0] < hi)
    if sel.sum() > 20:
        mid.append(par[sel, 0].mean()); med.append(100 * np.median(par[sel, 1]))
ax.plot(mid, med, "o-", color=RED, label="median per bin")
ax.axvspan(np.percentile(st, 5), np.percentile(st, 95), color=BLUE, alpha=0.15, label="stereo parallax of these points (5th-95th pct)")
ax.axvline(np.degrees(np.arccos(0.9998)), color="k", ls="--", lw=1, label="1.15 deg: the limit 0.9998")
ax.set_xlim(0, 20); ax.set_ylim(0, 60)
ax.set_xlabel("parallax between the two rays [deg]"); ax.set_ylabel("| two-view depth - stereo depth | / stereo depth [%]")
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(figs / "parallax_error.png", dpi=120)

# --- 3. the matrix of one local BA, and the Schur complement ---------------------------------------------------------------
# #region schur_check
p = np.load(runs / "ba_problem.npz")
T, fixed, X, ki, ji, uv, ur, w = (p[k] for k in ("T", "fixed", "X", "ki", "ji", "uv", "ur", "w"))
Hpp, Hll, Hpl, gp, gl, chi2, ok, free = mc.normal_equations(T, fixed, X, ki, ji, uv, ur, w, robust=True)
nF, nP = len(free), len(X)
N = 6 * nF + 3 * nP
H = np.zeros((N, N))                                         # the whole matrix: poses first, then points
g = np.concatenate([gp.reshape(-1), gl.reshape(-1)])
for f in range(nF):
    H[6 * f:6 * f + 6, 6 * f:6 * f + 6] = Hpp[f]
for j in range(nP):
    a = 6 * nF + 3 * j
    H[a:a + 3, a:a + 3] = Hll[j]
    for f in range(nF):
        H[6 * f:6 * f + 6, a:a + 3] = Hpl[f, j]
        H[a:a + 3, 6 * f:6 * f + 6] = Hpl[f, j].T
lam = 1e-4
Hd = H + lam * np.diag(np.diag(H)) + 1e-9 * np.eye(N)
t0 = time.time()
step_full = np.linalg.solve(Hd, -g)
t_full = time.time() - t0
t0 = time.time()
dp, dl, S = mc.solve_schur(Hpp, Hll, Hpl, gp, gl, lam)
t_schur = time.time() - t0
step_schur = np.concatenate([dp.reshape(-1), dl.reshape(-1)])
nnz = np.count_nonzero(H)
print(f"\nlocal BA with {int(p['n_local'])} local keyframes; local + fixed = {len(T)} keyframes ({nF} free), {nP} points, {len(ki)} observations: "
      f"the matrix is {N} x {N}, {100 * nnz / N ** 2:.2f} % of its entries are not zero; the reduced matrix S is {6 * nF} x {6 * nF}")
print(f"dense solve of the whole system {1000 * t_full:.0f} ms, Schur complement {1000 * t_schur:.0f} ms; "
      f"largest difference between the two steps {np.abs(step_full - step_schur).max():.2e} (largest step entry {np.abs(step_full).max():.2e})")
# #endregion schur_check


# The structure is easier to see on a small piece of the same problem: the 6 free keyframes that see the most points, and 30
# of the points that at least 3 of them see, points first and keyframes last.
# #region schur_figure
seen = {}
for k, j in zip(ki, ji):
    seen.setdefault(j, set()).add(k)
counts = {k: int(np.sum(ki == k)) for k in free}
sub_kf = sorted(sorted(free, key=lambda k: -counts[k])[:6])
common = [j for j in seen if len(seen[j] & set(sub_kf)) >= 3]
sub_pts = common[::max(1, len(common) // 30)][:30]
pt_map = {j: n for n, j in enumerate(sub_pts)}
sel = np.array([k in sub_kf and j in pt_map for k, j in zip(ki, ji)])
sub_T = T[sub_kf]
sub_fixed = np.zeros(len(sub_kf), dtype=bool)
sub_ki = np.array([sub_kf.index(k) for k in ki[sel]])
sub_ji = np.array([pt_map[j] for j in ji[sel]])
sHpp, sHll, sHpl, sgp, sgl, _, _, sfree = mc.normal_equations(sub_T, sub_fixed, X[sub_pts], sub_ki, sub_ji, uv[sel], ur[sel], w[sel], robust=True)
nf, npt = len(sfree), len(sub_pts)
size = 3 * npt + 6 * nf
img = np.ones((size, size, 3))
GREEN_, ORANGE_, BLUE_ = np.array([0.55, 0.8, 0.55]), np.array([1.0, 0.75, 0.45]), np.array([0.45, 0.65, 0.9])
for j in range(npt):
    img[3 * j:3 * j + 3, 3 * j:3 * j + 3] = ORANGE_                          # Hll: one 3 x 3 block per point
for f in range(nf):
    a = 3 * npt + 6 * f
    img[a:a + 6, a:a + 6] = BLUE_                                           # Hpp: one 6 x 6 block per keyframe
    for j in range(npt):
        if np.any(sHpl[f, j] != 0):
            img[3 * j:3 * j + 3, a:a + 6] = GREEN_                          # Hpl: where the keyframe sees the point
            img[a:a + 6, 3 * j:3 * j + 3] = GREEN_
_, _, S_small = mc.solve_schur(sHpp, sHll, sHpl, sgp, sgl, 1e-4)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.6), gridspec_kw={"width_ratios": [3, 1.3]})
ax[0].imshow(img, interpolation="nearest")
ax[0].set_title(f"H of a piece of the problem: {nf} free keyframes, {npt} points, {size} x {size}", fontsize=10)
ax[0].axvline(3 * npt - 0.5, color="black", lw=0.5); ax[0].axhline(3 * npt - 0.5, color="black", lw=0.5)
ax[0].set_xlabel("points (left)  |  keyframes (right)", fontsize=9)
S_img = np.ones((6 * nf, 6 * nf, 3))
S_img[np.abs(S_small.reshape(6 * nf, 6 * nf)) > 0] = BLUE_
ax[1].imshow(S_img, interpolation="nearest")
ax[1].set_title(f"S: {6 * nf} x {6 * nf}, only keyframes", fontsize=10)
for a in ax:
    a.set_xticks([]); a.set_yticks([])
ax[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE_), plt.Rectangle((0, 0), 1, 1, color=BLUE_), plt.Rectangle((0, 0), 1, 1, color=GREEN_)],
             labels=["point-point (3 x 3 blocks)", "keyframe-keyframe (6 x 6)", "keyframe-point (where seen)"], fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(figs / "schur_structure.png", dpi=120)
print(f"figure piece: {nf} free keyframes, {npt} points, {int(sel.sum())} observations: H is {size} x {size}, S is {6 * nf} x {6 * nf}")
# #endregion schur_figure
