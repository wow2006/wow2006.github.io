"""Post 03: cv2.stereoRectify on the EuRoC calibration, and a comparison with ORB-SLAM2's EuRoC.yaml.

Run:  python3 rectify_calib.py <sequence>/mav0 [EuRoC.yaml]
"""
import sys

import cv2
import numpy as np

from euroc_stereo import load_orbslam_settings, load_pair, rectify, relative_pose, rotation_angle_deg

np.set_printoptions(precision=6, suppress=True)
cam0, cam1 = load_pair(sys.argv[1])
R1, R2, P1, P2, Q = rectify(cam0, cam1)
print("OpenCV", cv2.__version__)
print("R1 =\n", R1, "\nR2 =\n", R2)
print("P1 =\n", P1, "\nP2 =\n", P2, "\nQ =\n", Q)

# #region check
T_c1_c0 = relative_pose(cam0[3], cam1[3])
R, t = T_c1_c0[:3, :3], T_c1_c0[:3, 3]
f = P1[0, 0]
bf = -P2[0, 3]                          # P2 = [f 0 cx -f*b; 0 f cy 0; 0 0 1 0]
print(f"\nrectified focal length f = {f:.4f} px, cx = {P1[0, 2]:.4f}, cy = {P1[1, 2]:.4f}")
print(f"bf = -P2[0, 3] = {bf:.4f} px*m, baseline b = bf / f = {bf / f:.6f} m")
print(f"R1 turns cam0 by {rotation_angle_deg(R1):.4f} deg, R2 turns cam1 by {rotation_angle_deg(R2):.4f} deg")
# After rectification the two cameras are parallel, and the baseline lies on the new x axis.
print(f"max |R2 R R1^T - I| = {np.abs(R2 @ R @ R1.T - np.eye(3)).max():.1e}")
print("R2 t =", R2 @ t, "m  (only x is left)")
# #endregion check

if len(sys.argv) > 2:
    s = load_orbslam_settings(sys.argv[2])
    print("\nORB-SLAM2 EuRoC.yaml:")
    print("LEFT.P =\n", s["LEFT.P"], "\nRIGHT.P =\n", s["RIGHT.P"])
    f_y, bf_y = s["LEFT.P"][0, 0], s["Camera.bf"]
    print(f"Camera.bf = {bf_y:.4f}, baseline = bf / fx = {bf_y / f_y:.6f} m")
    print(f"max |R1 - LEFT.R| = {np.abs(R1 - s['LEFT.R']).max():.1e}, "
          f"max |R2 - RIGHT.R| = {np.abs(R2 - s['RIGHT.R']).max():.1e}")
    print(f"ours minus EuRoC.yaml: f {f - f_y:+.4f} px, cx {P1[0, 2] - s['LEFT.P'][0, 2]:+.4f} px, "
          f"cy {P1[1, 2] - s['LEFT.P'][1, 2]:+.4f} px, bf {bf - bf_y:+.4f}")
    for alpha in (-1, 0, 1):
        _, _, P1a, P2a, _, _, _ = cv2.stereoRectify(cam0[0], cam0[1], cam1[0], cam1[1], cam0[2], R.copy(),
                                                    t.reshape(3, 1).copy(), flags=cv2.CALIB_ZERO_DISPARITY,
                                                    alpha=alpha)
        print(f"  alpha = {alpha:2d}: f = {P1a[0, 0]:.4f}, cx = {P1a[0, 2]:.4f}, cy = {P1a[1, 2]:.4f}, "
              f"bf = {-P2a[0, 3]:.4f}")

# #region flags
K0, D0, size, _ = cam0
K1, D1 = cam1[0], cam1[1]
_, _, P1n, P2n, _, _, _ = cv2.stereoRectify(K0, D0, K1, D1, size, R.copy(), t.reshape(3, 1).copy(), flags=0, alpha=0)
print(f"\nwithout CALIB_ZERO_DISPARITY: cx left = {P1n[0, 2]:.4f}, cx right = {P2n[0, 2]:.4f}")
# #endregion flags

# #region bugs
T_c0_c1 = np.linalg.inv(T_c1_c0)        # the wrong direction
_, _, P1w, P2w, _, _, _ = cv2.stereoRectify(K0, D0, K1, D1, size, T_c0_c1[:3, :3].copy(), T_c0_c1[:3, 3:4].copy(),
                                            flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
print(f"bug, inverse transform: P2[0, 3] = {P2w[0, 3]:+.4f}, so bf = {-P2w[0, 3]:+.4f}")
_, _, P1s, _, _, _, _ = cv2.stereoRectify(K0, D0, K1, D1, (size[1], size[0]), R.copy(), t.reshape(3, 1).copy(),
                                          flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
print(f"bug, size given as (height, width): f = {P1s[0, 0]:.4f}, cx = {P1s[0, 2]:.4f}, cy = {P1s[1, 2]:.4f}")
print(f"bug, raw fx instead of the rectified f: bf = {K0[0, 0] * bf / f:.4f}, "
      f"every depth {100 * (K0[0, 0] / f - 1):+.2f} %")
# #endregion bugs
