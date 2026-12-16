"""Post 03: the relative pose of the EuRoC stereo pair, from the two T_BS matrices.

Run:  python3 relative_pose.py <sequence>/mav0
"""
import sys

import cv2
import numpy as np

from euroc_stereo import load_pair, relative_pose, rotation_angle_deg

np.set_printoptions(precision=6, suppress=True)
cam0, cam1 = load_pair(sys.argv[1])
T_B_c0, T_B_c1 = cam0[3], cam1[3]
print("camera centers in the body frame [m]:")
print("  cam0:", T_B_c0[:3, 3])
print("  cam1:", T_B_c1[:3, 3])
for name, T in (("cam0", T_B_c0), ("cam1", T_B_c1)):
    R = T[:3, :3]
    print(f"  {name}: |R^T R - I| max = {np.abs(R.T @ R - np.eye(3)).max():.1e}, det R = {np.linalg.det(R):.9f}")

# #region compose
T_c1_c0 = relative_pose(T_B_c0, T_B_c1)
print("\nT_c1_c0 = inv(T_B_c1) @ T_B_c0 =\n", T_c1_c0)

# Check the composition on random points: going through the body frame by hand must give the same answer.
rng = np.random.default_rng(0)
p_c0 = np.vstack([rng.uniform(-5, 5, (3, 1000)), np.ones((1, 1000))])   # homogeneous points in cam0 coordinates
by_hand = np.linalg.inv(T_B_c1) @ (T_B_c0 @ p_c0)                      # cam0 -> body -> cam1, step by step
print(f"max |T_c1_c0 p - inv(T_B_c1) (T_B_c0 p)| over 1000 points = {np.abs(T_c1_c0 @ p_c0 - by_hand).max():.1e} m")
# #endregion compose

# #region baseline
t = T_c1_c0[:3, 3]                     # where the cam0 center lands in cam1 coordinates
R = T_c1_c0[:3, :3]
center_gap = np.linalg.norm(T_B_c1[:3, 3] - T_B_c0[:3, 3])
print(f"\nt = {t} m")
print(f"baseline |t| = {np.linalg.norm(t):.6f} m, distance of the centers in the body frame = {center_gap:.6f} m")
print(f"share of the baseline along x: {abs(t[0]) / np.linalg.norm(t) * 100:.3f} %")
print(f"rotation between the cameras: {rotation_angle_deg(R):.4f} deg")
rvec = np.degrees(cv2.Rodrigues(R)[0].ravel())    # axis * angle: how much of the turn is about x, y and z
print(f"  as a rotation vector (x, y, z) in deg: {rvec}")
# #endregion baseline

print("\nthe other direction, T_c0_c1 = inv(T_c1_c0): t =", np.linalg.inv(T_c1_c0)[:3, 3], "m")
