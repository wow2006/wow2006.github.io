"""Post 03: rectify a real EuRoC stereo pair, and measure how well matches share a row before and after.

Run:  python3 rectify_pair.py <sequence>/mav0 <timestamp> [EuRoC.yaml] [output_dir]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from euroc_stereo import load_orbslam_settings, load_pair, match_rows, rectify, rectify_maps, relative_pose, undistorter

MAV0, STAMP = Path(sys.argv[1]), sys.argv[2]
SETTINGS = sys.argv[3] if len(sys.argv) > 3 else None
OUT = Path(sys.argv[4] if len(sys.argv) > 4 else ".")
cam0, cam1 = load_pair(MAV0)
raw_l = cv2.imread(str(MAV0 / "cam0" / "data" / f"{STAMP}.png"), cv2.IMREAD_GRAYSCALE)
raw_r = cv2.imread(str(MAV0 / "cam1" / "data" / f"{STAMP}.png"), cv2.IMREAD_GRAYSCALE)
W, H = cam0[2]
assert raw_l.shape == raw_r.shape == (H, W)

# #region remap
R1, R2, P1, P2, Q = rectify(cam0, cam1)
map_l = rectify_maps(cam0, R1, P1)      # built once ...
map_r = rectify_maps(cam1, R2, P2)
rect_l = cv2.remap(raw_l, *map_l, cv2.INTER_LINEAR)   # ... used for every frame
rect_r = cv2.remap(raw_r, *map_r, cv2.INTER_LINEAR)
# #endregion remap


# #region measure
def row_stats(name, pl, pr, n_kp=None):
    """|v_left - v_right| of the inlier matches, and the sign of the disparity u_left - u_right."""
    dv = np.abs(pl[:, 1] - pr[:, 1])
    disparity = pl[:, 0] - pr[:, 0]
    head = f"{name:34s} {len(dv):4d} inliers" + (f" (of {n_kp[2]} after the ratio test)" if n_kp else "")
    print(head)
    print(f"    |row difference| px: mean {dv.mean():6.2f}  median {np.median(dv):6.2f}  "
          f"95th pct {np.percentile(dv, 95):6.2f}  max {dv.max():6.2f}")
    print(f"    disparity u_L - u_R <= 0: {np.sum(disparity <= 0)} matches")
    return dv


identity = lambda p: p                  # rectified images have no distortion left
raw = match_rows(raw_l, raw_r, undistorter(*cam0[:2]), undistorter(*cam1[:2]))
rect = match_rows(rect_l, rect_r, identity, identity)
print(f"SIFT keypoints: raw {raw[2]} / {raw[3]}, rectified {rect[2]} / {rect[3]} (left / right)")
dv_raw = row_stats("raw images", raw[0], raw[1], raw[2:])
print(f"    signed v_R - v_L: median {np.median(raw[1][:, 1] - raw[0][:, 1]):+.2f} px")
# Where does a far point on the left optical axis land in the raw right image? (calibration only, no matching)
T_c1_c0 = relative_pose(cam0[3], cam1[3])
far = np.array([[0.0, 0.0, 1000.0]])                                 # 1 km in front of cam0
v_r = cv2.projectPoints(far, cv2.Rodrigues(T_c1_c0[:3, :3])[0], T_c1_c0[:3, 3], cam1[0], cam1[1])[0][0, 0, 1]
print(f"    far point on the left axis: v_L = cy0 = {cam0[0][1, 2]:.3f}, v_R = {v_r:.3f}, "
      f"offset {v_r - cam0[0][1, 2]:+.2f} px (cy1 - cy0 alone: {cam1[0][1, 2] - cam0[0][1, 2]:+.3f} px)")
dv_rect = row_stats("rectified (our stereoRectify)", rect[0], rect[1], rect[2:])
# #endregion measure

# #region analytic
# Same physical matches: push the raw inlier keypoints through the rectification itself (no new detection).
to_rect_l = cv2.undistortPoints(raw[0].reshape(-1, 1, 2), cam0[0], cam0[1], R=R1, P=P1).reshape(-1, 2)
to_rect_r = cv2.undistortPoints(raw[1].reshape(-1, 1, 2), cam1[0], cam1[1], R=R2, P=P2).reshape(-1, 2)
row_stats("raw inliers mapped by R1/P1, R2/P2", to_rect_l, to_rect_r)
# #endregion analytic

if SETTINGS:
    s = load_orbslam_settings(SETTINGS)
    yl = cv2.remap(raw_l, *rectify_maps(cam0, s["LEFT.R"], s["LEFT.P"]), cv2.INTER_LINEAR)
    yr = cv2.remap(raw_r, *rectify_maps(cam1, s["RIGHT.R"], s["RIGHT.P"]), cv2.INTER_LINEAR)
    yaml_m = match_rows(yl, yr, identity, identity)
    row_stats("rectified (EuRoC.yaml R and P)", yaml_m[0], yaml_m[1], yaml_m[2:])

# ---- figures ---------------------------------------------------------------------------------------------------
LINE_COLOR = "#D55E00"
plt.rcParams.update({"font.size": 11})


def pair_panel(ax, left, right, title):
    ax.imshow(np.hstack([left, right]), cmap="gray", vmin=0, vmax=255)
    for v in range(20, H, 40):
        ax.axhline(v, color=LINE_COLOR, lw=0.8)
    ax.axvline(W - 0.5, color="white", lw=2)
    ax.set(xlim=(-0.5, 2 * W - 0.5), ylim=(H - 0.5, -0.5), title=title)
    ax.set_axis_off()


fig, axes = plt.subplots(2, 1, figsize=(12, 8.2))
pair_panel(axes[0], raw_l, raw_r, "raw: left (cam0) | right (cam1)")
pair_panel(axes[1], rect_l, rect_r, "rectified: left | right")
fig.tight_layout()
fig.savefig(OUT / "euroc_pair_lines.png", dpi=110)

fig, ax = plt.subplots(figsize=(7, 3.8))
bins = np.arange(0, 20.25, 0.25)
ax.hist(dv_raw, bins=bins, color="#0072B2", alpha=0.75, label=f"raw ({len(dv_raw)} matches)")
ax.hist(dv_rect, bins=bins, color=LINE_COLOR, alpha=0.75, label=f"rectified ({len(dv_rect)} matches)")
ax.set(xlabel="|row difference| between left and right match [px]", ylabel="matches")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "row_difference.png", dpi=150)
print("\nsaved euroc_pair_lines.png, row_difference.png")
