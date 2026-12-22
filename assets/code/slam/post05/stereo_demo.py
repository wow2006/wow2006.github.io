"""Post 05: match the ORB features of a rectified EuRoC pair and check the depths against an independent method.

Run:  python3 stereo_demo.py <sequence>/mav0 <timestamp> <EuRoC.yaml> [output_dir]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import stereo_common as sc
import orb_common as orb

MAV0, STAMP, SETTINGS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
OUT = Path(sys.argv[4] if len(sys.argv) > 4 else ".")
img_l = orb.load_rectified(MAV0, STAMP, SETTINGS, "LEFT")
img_r = orb.load_rectified(MAV0, STAMP, SETTINGS, "RIGHT")
left, right = orb.extract(img_l), orb.extract(img_r)
kps_l, kps_r = left[1], right[1]
print(f"keypoints: left {len(kps_l)}, right {len(kps_r)}")

# #region run
u_right, depth, sad, dist = sc.compute_stereo_matches(left, right)
n_cand = int((~np.isnan(sad)).sum())
valid = ~np.isnan(depth)
disparity = kps_l[:, 0] - u_right
print(f"left keypoints with a valid stereo match: {valid.sum()} of {len(kps_l)} ({100 * valid.mean():.0f} %)")
print(f"  rejected by the SAD median test: {n_cand - valid.sum()} of {n_cand}")
print(f"  descriptor distance of the matches: median {np.nanmedian(dist[valid]):.0f} bits")
print(f"  disparity: median {np.median(disparity[valid]):.1f} px, range {disparity[valid].min():.2f} to "
      f"{disparity[valid].max():.1f} px")
print(f"  depth: median {np.median(depth[valid]):.2f} m, 5th to 95th percentile {np.percentile(depth[valid], 5):.2f} to "
      f"{np.percentile(depth[valid], 95):.2f} m")
close = valid & (depth < 35 * sc.BASELINE)
print(f"  close points (depth < 35 baselines = {35 * sc.BASELINE:.3f} m): {close.sum()} of {valid.sum()}")
# #endregion run

# #region sgbm
# An independent check: dense block matching of the same rectified pair (OpenCV StereoSGBM, no ORB at all).
sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=128, blockSize=5, P1=8 * 25, P2=32 * 25,
                             uniquenessRatio=10, speckleWindowSize=100, speckleRange=2)
dense = sgbm.compute(img_l, img_r).astype(np.float32) / 16.0          # fixed point with 4 fractional bits


def dense_at(i):
    """SGBM disparity at the left keypoint i, or NaN when SGBM has no answer there."""
    d = dense[int(round(kps_l[i, 1])), int(round(kps_l[i, 0]))]
    return d if d > 0 else np.nan


def compare(name, u_r, mask):
    ref = np.array([dense_at(i) for i in range(len(kps_l))])
    both = mask & ~np.isnan(ref)
    err = np.abs((kps_l[:, 0] - u_r)[both] - ref[both])
    print(f"  {name:36s} {both.sum():4d} keypoints with an SGBM value: median |difference| {np.median(err):.2f} px, "
          f"90th percentile {np.percentile(err, 90):.2f} px")
    return err
# #endregion sgbm

print("\nAgainst dense SGBM (a different algorithm, so a sanity check, not ground truth):")
compare("ORB matcher, with sub-pixel", u_right, valid)
u_int, d_int, _, _ = sc.compute_stereo_matches(left, right, subpixel=False)
compare("ORB matcher, integer SAD shift only", u_int, ~np.isnan(d_int))
u_raw, d_raw, _, _ = sc.compute_stereo_matches(left, right, outlier_rejection=False)
err_all = compare("ORB matcher, no median test", u_raw, ~np.isnan(d_raw))
removed = ~np.isnan(d_raw) & np.isnan(depth)
compare("only the matches the median test drops", u_raw, removed)

# --- figures ---------------------------------------------------------------------------------------------------
fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
a0.imshow(img_l, cmap="gray", vmin=0, vmax=255)
sc_ = a0.scatter(kps_l[valid, 0], kps_l[valid, 1], c=depth[valid], s=14, cmap="turbo_r", vmin=0.5, vmax=6, linewidths=0)
a0.scatter(kps_l[~valid, 0], kps_l[~valid, 1], s=5, c="white", marker="x", linewidths=0.5, alpha=0.7)
a0.axis("off")
a0.set_title(f"{valid.sum()} keypoints with depth (colour), {int((~valid).sum())} without (white x)", fontsize=10)
fig.colorbar(sc_, ax=a0, fraction=0.03, pad=0.01, label="depth [m]")
a1.hist(depth[valid], bins=np.linspace(0, 8, 33), color="#1f77b4")
a1.axvline(35 * sc.BASELINE, color="#d62728", ls="--", label=f"close / far border {35 * sc.BASELINE:.2f} m")
a1.set_xlabel("depth [m]")
a1.set_ylabel("keypoints")
a1.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "stereo_depth.png", dpi=130)

# The SAD curve of one match, with its parabola.
i = int(np.flatnonzero(valid)[np.argsort(disparity[valid])[len(np.flatnonzero(valid)) // 2]])
level = int(kps_l[i, 2]); s = 1.2 ** level
lx, ly = round(kps_l[i, 0] / s), round(kps_l[i, 1] / s)
rx = round(u_right[i] / s)
shifts = np.arange(-sc.SHIFT, sc.SHIFT + 1)
sads = [sc.sad_window(left[0][level], lx, right[0][level], rx + k, ly) for k in shifts]
k = int(np.argmin(sads)); before, best, after = sads[k - 1], sads[k], sads[k + 1]
delta = (before - after) / (2 * (before + after - 2 * best))
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.plot(shifts, sads, "o-", color="#1f77b4", label="SAD at each integer shift")
xs = np.linspace(shifts[k] - 1, shifts[k] + 1, 50)
ax.plot(xs, np.polyval(np.polyfit(shifts[k - 1:k + 2], sads[k - 1:k + 2], 2), xs), color="#ff7f0e", label="parabola through 3 points")
ax.axvline(shifts[k] + delta, color="#d62728", ls="--", label=f"minimum at {shifts[k] + delta:+.2f} px")
ax.set_xlabel("shift of the right window [px of the level]")
ax.set_ylabel("SAD")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "sad_parabola.png", dpi=130)
print(f"\nSAD curve example: keypoint {i} on level {level}, best shift {shifts[k]:+d}, sub-pixel delta {delta:+.3f}")
