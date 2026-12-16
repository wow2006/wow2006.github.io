"""Post 01: what the EuRoC cam0 intrinsics mean: K, normalized image corners and field of view.

Run:  python3 euroc_intrinsics.py <mav0>/cam0/sensor.yaml
"""
import sys

import numpy as np

from pinhole import load_sensor_yaml

K, (W, H), _ = load_sensor_yaml(sys.argv[1])
fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
np.set_printoptions(suppress=True)
print(f"resolution = {W} x {H}")
print("K =\n", K)
print(f"fy / fx = {fy / fx:.4f}")
center = ((W - 1) / 2, (H - 1) / 2)       # middle of the pixel grid 0 .. W-1, 0 .. H-1
print(f"image center ({center[0]:.1f}, {center[1]:.1f}), principal point - center = "
      f"({cx - center[0]:+.3f}, {cy - center[1]:+.3f}) px")

# #region fov
# The image spans u = 0 .. W and v = 0 .. H. In normalized coordinates, its edges are at
# x = (0 - cx) / fx and x = (W - cx) / fx, and x is the tangent of the angle to the optical axis.
x_left, x_right = (0 - cx) / fx, (W - cx) / fx
y_top, y_bottom = (0 - cy) / fy, (H - cy) / fy
h_left, h_right = np.degrees(np.arctan(-x_left)), np.degrees(np.arctan(x_right))
v_top, v_bottom = np.degrees(np.arctan(-y_top)), np.degrees(np.arctan(y_bottom))
# #endregion fov
print(f"\nimage edges in normalized coordinates: x in [{x_left:+.6f}, {x_right:+.6f}], "
      f"y in [{y_top:+.6f}, {y_bottom:+.6f}]")
print(f"horizontal FOV = {h_left:.2f} (left) + {h_right:.2f} (right) = {h_left + h_right:.2f} deg")
print(f"vertical   FOV = {v_top:.2f} (up)   + {v_bottom:.2f} (down)  = {v_top + v_bottom:.2f} deg")
print(f"diagonal corner (0, 0): x = {x_left:.6f}, y = {y_top:.6f}, "
      f"angle to the axis = {np.degrees(np.arctan(np.hypot(x_left, y_top))):.2f} deg")
print(f"one pixel at the image center = {np.degrees(1 / fx) * 60:.2f} arcmin")
