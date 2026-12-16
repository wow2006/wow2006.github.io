"""Post 03: depth from disparity for the rectified EuRoC pair, its error, and ORB-SLAM2's close/far split.

Run:  python3 depth_disparity.py <sequence>/mav0 <timestamp> [output_dir]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from euroc_stereo import load_pair, match_rows, rectify, rectify_maps

MAV0, STAMP = Path(sys.argv[1]), sys.argv[2]
OUT = Path(sys.argv[3] if len(sys.argv) > 3 else ".")
cam0, cam1 = load_pair(MAV0)
R1, R2, P1, P2, Q = rectify(cam0, cam1)

# #region depth
f = P1[0, 0]
bf = -P2[0, 3]                    # baseline [m] times focal length [px]
b = bf / f
TH_DEPTH = 35                     # ORB-SLAM2 code value (EuRoC.yaml); the paper text says 40


def depth(d):
    return bf / d                 # Z = f b / d


def depth_error(Z, dd):
    """How far the depth moves when the disparity is off by dd pixels: dZ/dd = -bf / d^2 = -Z^2 / bf."""
    return Z * Z / bf * dd
# #endregion depth


print(f"f = {f:.4f} px, b = {b:.6f} m, bf = {bf:.4f} px*m")
print("   Z [m]   disparity [px]   depth error for 1 px   for 0.25 px")
for Z in (0.5, 1.0, 2.0, TH_DEPTH * b, 5.0, 10.0, 20.0):
    print(f"  {Z:6.2f}   {bf / Z:10.2f}       {depth_error(Z, 1.0):10.3f} m      {depth_error(Z, 0.25):8.3f} m")
exact = depth(bf / 10.0 - 1.0) - 10.0
print(f"exact check at Z = 10 m: bf/(d - 1) - bf/d = {exact:.3f} m (the slope rule gives {depth_error(10, 1):.3f} m)")

# #region close
close_far = TH_DEPTH * b
print(f"\nThDepth = {TH_DEPTH} baselines -> close/far border at {close_far:.3f} m "
      f"(disparity {bf / close_far:.2f} px = f / {TH_DEPTH})")
print(f"paper value 40 baselines -> {40 * b:.3f} m (disparity {f / 40:.2f} px)")
print(f"smallest allowed depth in ORB-SLAM2's stereo search: b = {b:.3f} m (largest disparity f = {f:.1f} px)")
# #endregion close

# Real matches from the rectified pair: what depths does this frame see?
rect = [cv2.remap(cv2.imread(str(MAV0 / c / "data" / f"{STAMP}.png"), cv2.IMREAD_GRAYSCALE),
                  *rectify_maps(cam, R, P), cv2.INTER_LINEAR)
        for c, cam, R, P in (("cam0", cam0, R1, P1), ("cam1", cam1, R2, P2))]
pl, pr, *_ = match_rows(*rect, lambda p: p, lambda p: p)
d = pl[:, 0] - pr[:, 0]
Z = depth(d)
print(f"\nreal matches in this frame: {len(d)}, disparity {d.min():.1f} to {d.max():.1f} px, "
      f"depth {Z.min():.2f} to {Z.max():.2f} m, median {np.median(Z):.2f} m")
print(f"close (Z < {close_far:.2f} m): {np.sum(Z < close_far)}, far: {np.sum(Z >= close_far)}")

# ---- figure -----------------------------------------------------------------------------------------------------
plt.rcParams.update({"font.size": 11})
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
ax = axes[0]
dd = np.linspace(1.5, 60, 400)
ax.plot(dd, depth(dd), color="#0072B2", lw=2, label=r"$Z = bf / d$")
ax.plot(d, Z, "o", ms=4, color="#555555", alpha=0.6, label="matches in this frame")
ax.axhline(close_far, color="#D55E00", ls="--", lw=1.5, label=f"ThDepth: {TH_DEPTH} b = {close_far:.2f} m")
ax.set(xlabel="disparity d [px]", ylabel="depth Z [m]", ylim=(0, 20), xlim=(0, 60))
ax.legend(frameon=False)
ax = axes[1]
zz = np.linspace(0.2, 20, 400)
ax.plot(zz, depth_error(zz, 1.0), color="#0072B2", lw=2, label="disparity off by 1 px")
ax.plot(zz, depth_error(zz, 0.25), color="#009E73", lw=2, label="disparity off by 0.25 px")
ax.axvline(close_far, color="#D55E00", ls="--", lw=1.5, label="ThDepth")
ax.set(xlabel="depth Z [m]", ylabel="depth error [m]", xlim=(0, 20), ylim=(0, 9))
ax.legend(frameon=False)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "depth_disparity.png", dpi=150)
print("\nsaved depth_disparity.png")
