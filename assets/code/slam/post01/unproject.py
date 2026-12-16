"""Post 01: a pixel is a ray, not a point. A second camera brings the depth back.

Run:  python3 unproject.py <mav0>/cam0/sensor.yaml <mav0>/cam1/sensor.yaml
"""
import sys

import numpy as np

from pinhole import load_sensor_yaml, project, unproject

K, SIZE, T_BS0 = load_sensor_yaml(sys.argv[1])
_, _, T_BS1 = load_sensor_yaml(sys.argv[2])
fx = K[0, 0]
u, v = 600.0, 100.0                                    # any pixel will do
np.set_printoptions(suppress=True, precision=4)

# #region ray
ray = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])   # (x, y, 1): the point at depth 1
print(f"pixel ({u:.0f}, {v:.0f}) -> ray through (x, y, 1) = {ray}, "
      f"{np.degrees(np.arccos(1 / np.linalg.norm(ray))):.2f} deg from the optical axis")
print("   depth Z [m]   point (X, Y, Z) [m]              projects back to (u, v)")
for depth in (0.5, 1.0, 2.0, 4.0, 8.0):
    p_c = unproject(u, v, depth, K)
    uv, _ = project(p_c[None, :], K, SIZE)
    print(f"   {depth:5.1f}         {str(p_c):30s}   ({uv[0, 0]:.6f}, {uv[0, 1]:.6f})")
# #endregion ray

# #region baseline
# Where is cam1 in the cam0 frame? Both sensor.yaml files give T_BS: camera -> body (IMU) frame.
T_C0C1 = np.linalg.inv(T_BS0) @ T_BS1                  # cam1 -> cam0
b = np.linalg.norm(T_C0C1[:3, 3])
# #endregion baseline
print(f"\ncam1 center in the cam0 frame: {T_C0C1[:3, 3]} m, baseline b = {b:.4f} m")
print(f"angle between the two optical axes: "
      f"{np.degrees(np.arccos(np.clip(T_C0C1[2, 2], -1, 1))):.2f} deg")

# #region stereo
# An IDEAL pair: the right camera has the same K and sits b metres along the left camera's x axis.
# Post 03 shows how rectification turns the real EuRoC pair into one like this.
print(f"\nideal stereo pair, fx = {fx} px, b = {b:.4f} m, bf = fx * b = {fx * b:.3f} px m")
print("   depth Z [m]   u_left    u_right   disparity d [px]   bf / d [m]")
for depth in (0.5, 1.0, 2.0, 4.0, 8.0):
    p_left = unproject(u, v, depth, K)
    p_right = p_left - np.array([b, 0.0, 0.0])          # the same point, seen from the right camera
    u_right = fx * p_right[0] / p_right[2] + K[0, 2]
    d = u - u_right
    print(f"   {depth:5.1f}         {u:6.1f}    {u_right:6.1f}    {d:8.3f}           {fx * b / d:.3f}")
# #endregion stereo
