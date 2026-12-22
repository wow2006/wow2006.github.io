"""Post 08: triangulation and local bundle adjustment on real keyframes of V1_01_easy, checked with ground truth.

Run:  python3 mapping_demo.py <test_cache> <test sequence>/mav0 <EuRoC.yaml> [output_dir]
      (test_cache made by cache_features.py: V1_01_easy, every 2nd frame = 10 frames per second)
"""
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "post07"))
import mapping_common as mc
import track_common as tc
from cache_features import load_frame
from seq_gt import GroundTruth, pose_error
from lie import exp_se3

CACHE, MAV0, SETTINGS = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
OUT = Path(sys.argv[4] if len(sys.argv) > 4 else ".")
stamps = np.load(CACHE / "stamps.npy")
gt = GroundTruth(MAV0, SETTINGS)


class CachedFrame(tc.Frame):
    """A frame whose features come from the cache instead of from the images."""

    def __init__(self, stamp):
        self.kps, self.desc, self.u_right, self.depth = load_frame(CACHE, stamp)


def track_chain(first, n):
    """Run the tracker of post 06 over n consecutive cached frames. Returns frames and world -> camera poses (the world
    is the camera of frame `first`)."""
    frames = [CachedFrame(int(stamps[first + i])) for i in range(n)]
    poses, rel = [np.eye(4)], np.eye(4)
    for i in range(1, n):
        # The very first step has no velocity yet: start from the identity and search a window 4 times wider (as in post 06).
        T, n_match, n_in = tc.track_step(frames[i - 1], frames[i], rel, radius=28.0 if i == 1 else 7.0)
        rel = T                                                           # constant velocity for the next frame
        poses.append(T @ poses[-1])
    return frames, poses


def true_pose_to_first(first, i):
    """World -> camera pose of frame first+i, with the camera of frame `first` as the world (from ground truth)."""
    return gt.relative(int(stamps[first + i]), int(stamps[first]))


STEP = 3                                    # a keyframe every 3 frames = every 0.3 s
rows_tri, rows_ba, par_rows = [], [], []
why_total, how_total = {}, {"dlt": 0, "stereo": 0}
t0 = time.time()
starts = [150, 350, 550, 750]               # four stretches of the sequence (frame numbers of the 10 Hz cache)
for first in starts:
    n = 5 * STEP + 1                        # six keyframes: frames 0, 3, 6, 9, 12, 15
    frames, poses = track_chain(first, n)
    kf = list(range(0, n, STEP))
    chain_err = [pose_error(np.linalg.inv(poses[i]), np.linalg.inv(true_pose_to_first(first, i))) for i in kf[1:]]
    print(f"\nframes {first}..{first + n - 1}: tracker chain vs ground truth at the keyframes: "
          f"translation {1000 * np.median([e[0] for e in chain_err]):.0f} mm, rotation {np.median([e[1] for e in chain_err]):.2f} deg "
          f"(median over {len(chain_err)} keyframes)")

    # --- 1. triangulation between neighbouring keyframes --------------------------------------------------------------
    for a, b in zip(kf[:-1], kf[1:]):
        fa, fb, Ta, Tb = frames[a], frames[b], poses[a], poses[b]
        T_ba = Tb @ np.linalg.inv(Ta)
        pairs = mc.search_for_triangulation(fa, fb, T_ba, np.arange(len(fa.kps)), np.arange(len(fb.kps)))
        pts, keep, how, why = mc.triangulate_pair(fa, fb, Ta, Tb, pairs)
        for k, v in why.items():
            why_total[k] = why_total.get(k, 0) + v
        for h in how:
            how_total[h] += 1
        # Two-view depth against stereo depth, whatever the parallax: how good is triangulation, as a function of the angle?
        for i1, i2 in pairs:
            if np.isnan(fa.depth[i1]) or fa.depth[i1] >= 3.853:
                continue
            xn1 = np.array([(fa.kps[i1, 0] - mc.CX) / mc.FX, (fa.kps[i1, 1] - mc.CY) / mc.FY, 1.0])
            xn2 = np.array([(fb.kps[i2, 0] - mc.CX) / mc.FX, (fb.kps[i2, 1] - mc.CY) / mc.FY, 1.0])
            r1, r2 = Ta[:3, :3].T @ xn1, Tb[:3, :3].T @ xn2
            angle = np.degrees(np.arccos(np.clip(r1 @ r2 / (np.linalg.norm(r1) * np.linalg.norm(r2)), -1, 1)))
            X = mc.triangulate_dlt(xn1, xn2, Ta[:3], Tb[:3])
            z = (Ta[:3, :3] @ X + Ta[:3, 3])[2]
            if z > 0:
                par_rows.append((angle, abs(z - fa.depth[i1]) / fa.depth[i1], fa.depth[i1]))
        rows_tri.append((len(pairs), len(keep), np.linalg.norm(np.linalg.inv(T_ba)[:3, 3])))

    # --- 2. local bundle adjustment: keyframe 0 fixed, keyframes 1..5 and the points of keyframe 0 free ---------------
    f0 = frames[0]
    idx0, p_cam = f0.points_camera()
    close = f0.depth[idx0] < 3.853
    idx0, p_cam = idx0[close], p_cam[close]                               # the world is the camera of frame 0
    obs = [(0, j, f0.kps[k, 0], f0.kps[k, 1], f0.u_right[k], 1 / tc.SCALES[int(f0.kps[k, 2])] ** 2) for j, k in enumerate(idx0)]
    for ki in kf[1:]:
        m = tc.search_by_projection(p_cam, idx0, f0, frames[ki], poses[ki])
        for j, k in m[:, :2]:
            kp = frames[ki].kps[k]
            obs.append((kf.index(ki), j, kp[0], kp[1], frames[ki].u_right[k], 1 / tc.SCALES[int(kp[2])] ** 2))
    n_obs = len(obs)
    truth = [true_pose_to_first(first, i) for i in kf]

    def errors(P):
        e = [pose_error(np.linalg.inv(P[i]), np.linalg.inv(truth[i])) for i in range(1, len(kf))]
        return np.mean([x[0] for x in e]), np.mean([x[1] for x in e])

    start_poses = [poses[i] for i in kf]
    rng = np.random.default_rng(first)
    noisy = [start_poses[0]] + [exp_se3(np.concatenate([rng.normal(0, 0.03, 3), np.radians(rng.normal(0, 1.0, 3))])) @ T
                                for T in start_poses[1:]]                  # 3 cm and 1 degree of noise
    for name, init in (("tracker poses", start_poses), ("tracker poses + 3 cm / 1 deg noise", noisy)):
        t1 = time.time()
        new_poses, new_pts, n_out, before, after = mc.local_ba(init, [True] + [False] * (len(kf) - 1), p_cam, obs)
        e0, e1 = errors(init), errors(new_poses)
        print(f"  local BA from {name}: {len(p_cam)} points, {n_obs} observations, {time.time() - t1:.1f} s; "
              f"{n_out} observations removed as outliers; reprojection {before:.2f} -> {after:.2f} px; mean pose error {1000 * e0[0]:.1f} mm / {e0[1]:.2f} deg -> "
              f"{1000 * e1[0]:.1f} mm / {e1[1]:.2f} deg")
        rows_ba.append((first, name, before, after, e0[0], e0[1], e1[0], e1[1]))

print(f"\n{time.time() - t0:.0f} s in total")
t = np.array(rows_tri, dtype=float)
print(f"\ntriangulation over {len(t)} keyframe pairs (0.3 s apart, baseline median {1000 * np.median(t[:, 2]):.0f} mm):")
print(f"  epipolar matches {int(t[:, 0].sum())}; accepted points {int(t[:, 1].sum())} "
      f"(from two views {how_total['dlt']}, from stereo depth {how_total['stereo']})")
print(f"  rejected: {why_total}")
par = np.array(par_rows)
print(f"\ntwo-view depth against stereo depth, for {len(par)} matches whose keypoint has a stereo depth below 3.85 m:")
for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 90)):
    sel = (par[:, 0] >= lo) & (par[:, 0] < hi)
    if sel.any():
        print(f"  parallax {lo:>2}-{hi:<2} deg: {sel.sum():5d} matches, median |difference| {100 * np.median(par[sel, 1]):5.1f} %, "
              f"90th percentile {100 * np.percentile(par[sel, 1], 90):5.1f} %")
st = np.degrees(2 * np.arctan2(mc.BF / mc.FX / 2, par[:, 2]))
print(f"  for comparison, the stereo parallax of these points (11 cm baseline) is median {np.median(st):.1f} deg (range {np.percentile(st, 5):.1f} to {np.percentile(st, 95):.1f})")

# --- figures ------------------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.scatter(par[:, 0], 100 * par[:, 1], s=2, alpha=0.25, color="#7f7f7f", label="one match")
edges = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 20]
mid = [(lo + hi) / 2 for lo, hi in zip(edges[:-1], edges[1:])]
med = [np.median(par[(par[:, 0] >= lo) & (par[:, 0] < hi), 1]) * 100 if ((par[:, 0] >= lo) & (par[:, 0] < hi)).sum() > 5 else np.nan
       for lo, hi in zip(edges[:-1], edges[1:])]
ax.plot(mid, med, "o-", color="#d62728", label="median per bin")
ax.axvspan(np.percentile(st, 5), np.percentile(st, 95), color="#1f77b4", alpha=0.15, label="stereo parallax of these points (5th-95th pct)")
ax.axvline(np.degrees(np.arccos(0.9998)), color="k", ls="--", lw=1, label="1.15 deg: the limit of 0.9998")
ax.set_xlim(0, 20); ax.set_ylim(0, 60)
ax.set_xlabel("parallax between the two rays [deg]"); ax.set_ylabel("| two-view depth - stereo depth | / stereo depth [%]")
ax.legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "parallax_error.png", dpi=120)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
labels = ["tracker poses", "tracker poses + 3 cm / 1 deg noise"]
w = 0.2
for n, (name, color) in enumerate(zip(labels, ("#1f77b4", "#d62728"))):
    sel = [r for r in rows_ba if r[1] == name]
    x = np.arange(len(sel)) + (n - 0.5) * 2 * w
    ax[0].bar(x - w / 2, [1000 * r[4] for r in sel], w, color=color, alpha=0.35, label=f"start: {name}")
    ax[0].bar(x + w / 2, [1000 * r[6] for r in sel], w, color=color, label=f"after local BA")
    ax[1].bar(x - w / 2, [r[2] for r in sel], w, color=color, alpha=0.35)
    ax[1].bar(x + w / 2, [r[3] for r in sel], w, color=color)
ax[0].set_title("mean keyframe position error against ground truth [mm]", fontsize=10)
ax[1].set_title("reprojection error of the observations [px]", fontsize=10)
for a in ax:
    a.set_xticks(range(len(starts))); a.set_xticklabels([f"frames {s}+" for s in starts], fontsize=8)
ax[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "local_ba.png", dpi=120)
