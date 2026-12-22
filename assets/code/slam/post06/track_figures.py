"""Post 06: figures that follow one tracking step, from the frame of posts 04 and 05 to the next frame.

The step before it (previous frame -> our frame) gives the velocity. Then we follow one 3D point, the keypoint of
post 05 (median disparity), through the prediction, the search window, the residual and the optimizer rounds.

Run:  python3 track_figures.py <sequence>/mav0 <timestamp> <EuRoC.yaml> [output_dir]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import track_common as tc
import orb_common as orb
import euroc

MAV0, STAMP, SETTINGS = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
OUT = Path(sys.argv[4] if len(sys.argv) > 4 else ".")
ORANGE, BLUE, RED, GREEN, GREY, PURPLE = "#ff7f0e", "#1f77b4", "#d62728", "#2ca02c", "#7f7f7f", "#9467bd"
RADIUS, WIDE = 7.0, 4 * 7.0

stamps = euroc.read_cam_csv(MAV0 / "cam0" / "data.csv")
k = int(np.flatnonzero(stamps == STAMP)[0])
s_before, s_last, s_cur = stamps[k - 1], stamps[k], stamps[k + 1]


def load(stamp):
    return (orb.load_rectified(MAV0, str(stamp), SETTINGS, "LEFT"),
            orb.load_rectified(MAV0, str(stamp), SETTINGS, "RIGHT"))


imgs = {s: load(s) for s in (s_before, s_last, s_cur)}
frames = {s: tc.Frame(*imgs[s]) for s in imgs}
before, last, cur = frames[s_before], frames[s_last], frames[s_cur]

# Ground truth of the rectified left camera, as in track_demo.py.
gt_t, gt_p, gt_q = euroc.read_groundtruth(MAV0 / "state_groundtruth_estimate0" / "data.csv")
T_BS = euroc.read_t_bs(MAV0 / "cam0" / "sensor.yaml")
fs = cv2.FileStorage(str(SETTINGS), cv2.FILE_STORAGE_READ)
Rr = np.eye(4)
Rr[:3, :3] = fs.getNode("LEFT.R").mat()
fs.release()


def gt_pose(stamp):
    j = int(euroc.associate(np.array([stamp]), gt_t, 3_000_000)[1][0])
    return euroc.make_pose(euroc.quat_to_rot(*gt_q[j]), gt_p[j]) @ T_BS @ np.linalg.inv(Rr)


def pose_error(T_est, T_true):
    E = np.linalg.inv(T_true) @ T_est
    angle = np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1)))
    return 1000 * np.linalg.norm(E[:3, 3]), angle


# --- The step: velocity from the step before, then the motion model guess and the optimized pose -------------------
# Poses are relative: the last camera is the "world", so the guess V * T_last is V itself.
V, _, _ = tc.track_step(before, last, np.eye(4), radius=WIDE)
T_true = np.linalg.inv(gt_pose(s_cur)) @ gt_pose(s_last)
T_final, n_matches, n_inliers = tc.track_step(last, cur, V)
print(f"frames: {s_before} -> {s_last} (velocity) -> {s_cur} (tracked)")
print(f"true step: {1000 * np.linalg.norm(T_true[:3, 3]):.1f} mm, {pose_error(np.eye(4), T_true)[1]:.3f} deg")
for name, T in (("last pose (no motion model)", np.eye(4)), ("motion model guess", V), ("after optimization", T_final)):
    t_err, r_err = pose_error(T, T_true)
    print(f"  {name:28s} error {t_err:5.1f} mm, {r_err:.3f} deg")
print(f"matches {n_matches}, inliers {n_inliers}")

# The same matches as track_step, kept here so that we can look inside.
idx, pts = last.points_camera()
m = tc.search_by_projection(pts, idx, last, cur, V, RADIUS)
assert len(m) == n_matches
dst = cur.kps[m[:, 1]]
inv_sigma2 = 1.0 / tc.SCALES[dst[:, 2].astype(int)] ** 2
u_rights = cur.u_right[m[:, 1]]


def project(T, p):
    pc = T[:3, :3] @ p + T[:3, 3]
    u, v = tc.FX * pc[0] / pc[2] + tc.CX, tc.FY * pc[1] / pc[2] + tc.CY
    return u, v, u - tc.BF / pc[2]


def window_tests(p, level):
    """The tests of search_by_projection() for one point, kept apart so we can colour each keypoint."""
    u, v, ur = project(V, p)
    r = RADIUS * tc.SCALES[level]
    in_win = np.flatnonzero((np.abs(cur.kps[:, 0] - u) < r) & (np.abs(cur.kps[:, 1] - v) < r))
    lvl_ok = [j for j in in_win if abs(int(cur.kps[j, 2]) - level) <= 1]
    right_ok = [j for j in lvl_ok if np.isnan(cur.u_right[j]) or abs(cur.u_right[j] - ur) < r]
    return in_win, lvl_ok, right_ok


_, inl = tc.optimize_pose(V, pts[m[:, 0]], dst[:, :2], u_rights, inv_sigma2)
src_level = last.kps[idx[m[:, 0]], 2].astype(int)

# The running example: of the stereo inliers on level 2, the one with the most candidates in its window (so the
# figure shows the search at work). The keypoint of post 05 is not a good example here: no keypoint in its window is
# closer than 68 bits, so it finds no reliable partner.
pool = [t for t in range(len(m)) if inl[t] and src_level[t] == 2 and not np.isnan(u_rights[t])]
mi = max(pool, key=lambda t: (len(window_tests(pts[m[t, 0]], 2)[2]), -t))
pi = int(m[mi, 0])
kp, level, P = int(idx[pi]), 2, pts[pi]
print(f"\nrunning example: keypoint {kp} of the last frame, level {level}, "
      f"P = ({P[0]:.3f}, {P[1]:.3f}, {P[2]:.3f}) m")

# --- 1. How far is the projection from the true match? ---------------------------------------------------------------
# Use the inliers of the final pose as the true matches; measure the offset in the window's units.


def offsets(T):
    out = []
    for (i, j, _), lv in zip(m, src_level):
        u, v, _ = project(T, pts[i])
        out.append(max(abs(cur.kps[j, 0] - u), abs(cur.kps[j, 1] - v)) / tc.SCALES[lv])
    return np.array(out)[inl]


off_last, off_model = offsets(np.eye(4)), offsets(V)
print(f"\noffset of the true match from the projection (max(|du|, |dv|) / 1.2^level, {inl.sum()} inliers):")
for name, o in (("last pose", off_last), ("motion model", off_model)):
    print(f"  {name:13s} median {np.median(o):.1f} px, 95th pct {np.percentile(o, 95):.1f} px, "
          f"inside 7 px: {100 * np.mean(o < RADIUS):.0f} %, inside 28 px: {100 * np.mean(o < WIDE):.0f} %")

fig, ax = plt.subplots(figsize=(8, 3.2))
bins = np.linspace(0, 48, 97)
ax.hist(off_last, bins, color=GREY, alpha=0.7, label="projected with the last pose")
ax.hist(off_model, bins, color=BLUE, alpha=0.7, label="projected with the motion model guess")
for x, txt in ((RADIUS, "7 px window"), (WIDE, "28 px window")):
    ax.axvline(x, color=RED, ls="--", lw=1.2)
    ax.text(x + 0.4, ax.get_ylim()[1] * 0.92, txt, color=RED, fontsize=9, va="top")
ax.set_xlabel("distance from the projection to the matching keypoint, in pixels of the point's level")
ax.set_ylabel("matches")
ax.legend(fontsize=9, frameon=False, loc="center right")
fig.tight_layout()
fig.savefig(OUT / "prediction_offsets.png", dpi=130)

# --- 2. The search window of the running example ---------------------------------------------------------------------
u_hat, v_hat, ur_hat = project(V, P)
u_last, v_last, _ = project(np.eye(4), P)
r = RADIUS * tc.SCALES[level]
in_win, lvl_ok, right_ok = window_tests(P, level)
ham = {j: orb.hamming(cur.desc[j], last.desc[kp]) for j in right_ok}
winner = min(ham, key=ham.get)
assert winner == m[mi, 1]
print(f"\nsearch: projection ({u_hat:.1f}, {v_hat:.1f}), window half side 7 x 1.2^{level} = {r:.1f} px; "
      f"{len(in_win)} keypoints in the window, {len(lvl_ok)} on levels {level - 1} to {level + 1}, "
      f"{len(right_ok)} agree in the right image; Hamming {sorted(ham.values())}, winner {ham[winner]} bits")
print(f"  with the last pose the projection would be at ({u_last:.1f}, {v_last:.1f}), "
      f"{np.hypot(u_last - cur.kps[winner, 0], v_last - cur.kps[winner, 1]):.1f} px from the match; with the guess "
      f"{np.hypot(u_hat - cur.kps[winner, 0], v_hat - cur.kps[winner, 1]):.1f} px")

H = 20
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1, 1.5]})
x0, y0 = int(last.kps[kp, 0]) - H, int(last.kps[kp, 1]) - H
ax[0].imshow(imgs[s_last][0][y0:y0 + 2 * H, x0:x0 + 2 * H], cmap="gray", vmin=0, vmax=255,
             extent=(x0 - 0.5, x0 + 2 * H - 0.5, y0 + 2 * H - 0.5, y0 - 0.5))
ax[0].plot(*last.kps[kp, :2], "o", ms=14, mfc="none", mec=ORANGE, mew=2)
ax[0].set_title(f"last frame: the keypoint (level {level}), depth {P[2]:.2f} m", fontsize=10)
x0, x1, y0, y1 = int(u_hat) - 34, int(u_hat) + 26, int(v_hat) - H, int(v_hat) + H
ax[1].imshow(imgs[s_cur][0][y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255,
             extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5))
ax[1].add_patch(Rectangle((u_hat - r, v_hat - r), 2 * r, 2 * r, fill=False, ec="yellow", lw=1.5))
near = np.flatnonzero((cur.kps[:, 0] > x0) & (cur.kps[:, 0] < x1 - 1) & (cur.kps[:, 1] > y0) & (cur.kps[:, 1] < y1 - 1))
shown = set()
for j in near:
    x, y = cur.kps[j, :2]
    if j not in in_win:
        ax[1].plot(x, y, "x", color="white", ms=6, mew=1.2), shown.add("out")
    elif j not in lvl_ok:
        ax[1].plot(x, y, "o", color=GREY, ms=8, mfc="none", mew=1.8), shown.add("level")
    elif j not in right_ok:
        ax[1].plot(x, y, "s", color=RED, ms=8, mfc="none", mew=1.8), shown.add("right")
    else:
        ax[1].plot(x, y, "o", color=GREEN if j == winner else BLUE, ms=7, mec="white", mew=0.8)
# Hamming distances in a column right of the window, top to bottom in the order of the keypoints.
cands = sorted(right_ok, key=lambda j: cur.kps[j, 1])
for n, j in enumerate(cands):
    ty = v_hat - r + 2 * r * n / max(1, len(cands) - 1)
    col = GREEN if j == winner else BLUE
    ax[1].plot([cur.kps[j, 0], u_hat + r + 2.5], [cur.kps[j, 1], ty], color=col, lw=0.7, alpha=0.8)
    ax[1].text(u_hat + r + 3, ty, f"{ham[j]} bits", color=col, fontsize=9, fontweight="bold", va="center",
               bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
ax[1].plot(u_hat, v_hat, "+", color=ORANGE, ms=16, mew=2.4)
ax[1].plot(u_last, v_last, "+", color=PURPLE, ms=14, mew=2.2)
ax[1].set_title(f"current frame: window of half side 7 × 1.2² = {r:.1f} px (yellow)", fontsize=10)
for a in ax:
    a.set_xticks([]), a.set_yticks([])
handles = [Line2D([], [], marker="+", color=ORANGE, ls="", ms=12, mew=2, label="projection with the guess"),
           Line2D([], [], marker="+", color=PURPLE, ls="", ms=12, mew=2, label="projection with the last pose")]
if "out" in shown:
    handles.append(Line2D([], [], marker="x", color=GREY, ls="", label="outside the window"))
if "level" in shown:
    handles.append(Line2D([], [], marker="o", color=GREY, mfc="none", mew=1.8, ls="", label="level too far"))
if "right" in shown:
    handles.append(Line2D([], [], marker="s", color=RED, mfc="none", mew=1.8, ls="", label="right image disagrees"))
handles += [Line2D([], [], marker="o", color=BLUE, ls="", label="candidate"),
            Line2D([], [], marker="o", color=GREEN, ls="", label="winner")]
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig(OUT / "search_window.png", dpi=130)

# --- 3. Orientation histogram of the step ----------------------------------------------------------------------------
m_all = tc.search_by_projection(pts, idx, last, cur, V, RADIUS, orientation_check=False)
rot = (last.kps[idx[m_all[:, 0]], 3] - cur.kps[m_all[:, 1], 3]) % 360.0
rbins = np.rint(rot * 30 / 360).astype(int) % 30
counts = np.bincount(rbins, minlength=30)
top3 = np.argsort(-counts, kind="stable")[:3]
print(f"\norientation: {len(m_all)} matches before the check, {np.isin(rbins, top3).sum()} in the 3 fullest bins "
      f"{sorted(top3.tolist())}, counts {counts[np.sort(top3)].tolist()}")
fig, ax = plt.subplots(figsize=(8, 2.8))
colors = [GREEN if b in top3 else RED for b in range(30)]
centres = np.where(np.arange(30) < 15, np.arange(30) * 12, np.arange(30) * 12 - 360)     # bin 29 is -12 deg
ax.bar(centres, counts, width=10, color=colors)
ax.set_yscale("symlog", linthresh=1)
ax.set_xlabel("angle difference between the two keypoints [deg], 30 bins of 12 deg")
ax.set_ylabel("matches")
ax.set_xticks(range(-180, 181, 60))
ax.legend(handles=[Rectangle((0, 0), 1, 1, color=GREEN, label="3 fullest bins: kept"),
                   Rectangle((0, 0), 1, 1, color=RED, label="other bins: dropped")], fontsize=9, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "orientation_hist.png", dpi=130)

# --- 4. The residual of the running example --------------------------------------------------------------------------
uv_m, ur_m = cur.kps[m[mi, 1], :2], cur.u_right[m[mi, 1]]
pred_g, pred_f = project(V, P), project(T_final, P)
print(f"\nresidual of the running example: measured u = {uv_m[0]:.2f}, v = {uv_m[1]:.2f}, u_R = {ur_m:.2f}")
for name, pr in (("guess", pred_g), ("optimized", pred_f)):
    res = np.array([uv_m[0] - pr[0], uv_m[1] - pr[1], ur_m - pr[2]])
    print(f"  {name:9s} predicted ({pr[0]:.2f}, {pr[1]:.2f}, {pr[2]:.2f}), r = ({res[0]:+.2f}, {res[1]:+.2f}, "
          f"{res[2]:+.2f}) px, error {np.sqrt(inv_sigma2[mi] * res @ res):.2f} sigma")

Z = 5
fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
for a, img, (mx, my), px, fx, title in (
        (ax[0], imgs[s_cur][0], uv_m, pred_g[:2], pred_f[:2], "left image"),
        (ax[1], imgs[s_cur][1], (ur_m, uv_m[1]), (pred_g[2], pred_g[1]), (pred_f[2], pred_f[1]), "right image")):
    x0, y0 = int(round(mx)) - Z, int(round(my)) - Z
    a.imshow(img[y0:y0 + 2 * Z + 1, x0:x0 + 2 * Z + 1], cmap="gray", vmin=0, vmax=255,
             extent=(x0 - 0.5, x0 + 2 * Z + 0.5, y0 + 2 * Z + 0.5, y0 - 0.5))
    a.plot(mx, my, "o", ms=14, mfc="none", mec=GREEN, mew=2)
    a.plot(*px, "x", color=ORANGE, ms=10, mew=2.2)
    a.plot(*fx, "+", color=BLUE, ms=12, mew=2.2)
    a.annotate("", (mx, my), px, arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.5))
    a.set_title(title, fontsize=10)
    a.set_xticks([]), a.set_yticks([])
handles = [Line2D([], [], marker="o", color=GREEN, mfc="none", ls="", ms=10, mew=2, label="measured keypoint"),
           Line2D([], [], marker="x", color=ORANGE, ls="", ms=9, mew=2, label="projected with the guess"),
           Line2D([], [], marker="+", color=BLUE, ls="", ms=10, mew=2, label="projected after optimization")]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(OUT / "residual.png", dpi=130)

# --- 5. Squared cost against Huber -----------------------------------------------------------------------------------
d = np.sqrt(tc.CHI2_STEREO)
e = np.linspace(0, 8, 400)
huber = np.where(e <= d, e ** 2, 2 * d * e - d ** 2)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.1))
ax[0].plot(e, e ** 2, color=GREY, lw=2, label="squared: $e^2$")
ax[0].plot(e, huber, color=BLUE, lw=2, label="Huber")
ax[0].set_ylabel("cost")
ax[1].plot(e, 2 * e, color=GREY, lw=2, label="squared")
ax[1].plot(e, np.minimum(2 * e, 2 * d), color=BLUE, lw=2, label="Huber")
ax[1].set_ylabel("pull on the pose (slope of the cost)")
for a in ax:
    a.axvline(d, color=RED, ls="--", lw=1.2)
    a.text(d + 0.1, a.get_ylim()[1] * 0.95, f"δ = √7.815 = {d:.2f} (stereo)", color=RED, fontsize=9, va="top")
    a.set_xlabel("error e [sigmas]")
    a.legend(fontsize=9, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "huber.png", dpi=130)

# --- 6. The four rounds: every match's error after each round --------------------------------------------------------
# optimize_pose with `rounds=r` stops after round r, at the same pose as round r of the full run (it is deterministic).
P_m = pts[m[:, 0]]
limit = np.where(np.isnan(u_rights), tc.CHI2_MONO, tc.CHI2_STEREO)


def chi2_at(T):
    out = []
    for i in range(len(m)):
        res, _, _ = tc.linearize(T, P_m[i], dst[i, :2], u_rights[i])
        out.append(inv_sigma2[i] * res @ res)
    return np.array(out) / limit


ratios, flags = [chi2_at(V)], [chi2_at(V) <= 1]
for rnd in range(1, 5):
    T_r, act = tc.optimize_pose(V, P_m, dst[:, :2], u_rights, inv_sigma2, rounds=rnd)
    ratios.append(chi2_at(T_r))
    flags.append(act)
ratios, flags = np.array(ratios), np.array(flags)
came_back = np.flatnonzero((~flags[1:-1]).any(axis=0) & flags[-1])
lost_late = np.flatnonzero(flags[1] & ~flags[-1])
print(f"\nrounds: inliers at the guess {flags[0].sum()}, after rounds 1-4 {flags[1:].sum(axis=1).tolist()} "
      f"of {len(m)}; {len(came_back)} matches were outliers after some round and are inliers at the end; "
      f"{len(lost_late)} were inliers after round 1 and are outliers at the end")
print(f"  running example (match {mi}): error / limit {np.round(ratios[:, mi], 3).tolist()}")

fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(5)
for i in range(len(m)):
    if i in came_back:
        continue
    col = GREEN if flags[-1, i] else RED
    ax.plot(x, ratios[:, i], color=col, lw=0.6, alpha=0.35)
for i in came_back:
    ax.plot(x, ratios[:, i], color=ORANGE, lw=1.6)
ax.plot(x, ratios[:, mi], color=BLUE, lw=2.2, marker="o")
ax.axhline(1, color="black", ls="--", lw=1.2)
ax.set_yscale("log")
ax.set_xticks(x, ["guess"] + [f"after round {i}\n{n} inliers" for i, n in enumerate(flags[1:].sum(axis=1), 1)])
ax.set_ylabel("squared error / chi-square limit")
handles = [Line2D([], [], color=GREEN, label="inlier at the end"), Line2D([], [], color=RED, label="outlier at the end"),
           Line2D([], [], color=BLUE, lw=2.2, marker="o", label="our point"),
           Line2D([], [], color="black", ls="--", label="limit (7.815 stereo, 5.991 mono)")]
if len(came_back):
    handles.insert(2, Line2D([], [], color=ORANGE, lw=1.6, label="rejected, then back"))
ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()
fig.savefig(OUT / "outlier_rounds.png", dpi=130)
