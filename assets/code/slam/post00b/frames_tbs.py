"""Post 00b: the body frame B and the camera frames, from the real T_BS of cam0 and cam1.

Prints T_BS, where each camera sits in the body frame, which way it looks, and the stereo
baseline, then draws the three frames.
Run:  python3 frames_tbs.py <mav0 folder> [output_dir]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from euroc import inv_pose, read_t_bs

MAV0 = Path(sys.argv[1])
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
np.set_printoptions(precision=6, suppress=True)

# #region tbs
T_B_C0 = read_t_bs(MAV0 / "cam0" / "sensor.yaml")    # p_B = T_B_C0 p_C0
T_B_C1 = read_t_bs(MAV0 / "cam1" / "sensor.yaml")
print("T_BS of cam0 =\n", T_B_C0)
R, t = T_B_C0[:3, :3], T_B_C0[:3, 3]
print(f"R^T R = I up to {np.abs(R.T @ R - np.eye(3)).max():.1e}, det R = {np.linalg.det(R):.9f}")
print(f"cam0 origin in the body frame: t = {t} m, |t| = {np.linalg.norm(t) * 100:.2f} cm")
for name, axis in zip("xyz", R.T):                  # column k of R = camera axis k, in body coordinates
    print(f"  camera {name} axis in body coordinates: {axis}")
# #endregion tbs

# #region baseline
T_C0_C1 = inv_pose(T_B_C0) @ T_B_C1                 # cam1 seen from cam0
print("\nT_C0_C1 = T_BS(cam0)^-1 T_BS(cam1): translation", T_C0_C1[:3, 3], "m")
print(f"stereo baseline |t| = {np.linalg.norm(T_C0_C1[:3, 3]) * 1000:.2f} mm")
angle = np.degrees(np.arccos(np.clip((np.trace(T_C0_C1[:3, :3]) - 1) / 2, -1, 1)))
print(f"rotation between the two cameras: {angle:.3f} deg")
print("inverse T_BS of cam0 (T_C0_B) =\n", inv_pose(T_B_C0))
# #endregion baseline

# Top view of the x_B-y_B plane. The camera z axes are almost parallel to z_B (printed below), so all
# three z axes point out of the page; we draw them as a dot in a circle.
for name, T in (("cam0", T_B_C0), ("cam1", T_B_C1)):
    tilt = np.degrees(np.arccos(T[2, 2]))
    print(f"angle between {name} z (optical axis) and body z: {tilt:.2f} deg")
fig, ax = plt.subplots(figsize=(7, 6.2))
colors = {"x": "#D55E00", "y": "#009E73"}
L = 0.03


def draw(T, label, offset):
    o = T[:3, 3]
    for k, name in enumerate("xy"):
        a = T[:2, k] * L
        ax.annotate("", xy=o[:2] + a, xytext=o[:2], arrowprops=dict(arrowstyle="-|>", color=colors[name], lw=2))
        ax.text(*(o[:2] + a * 1.18), name, color=colors[name], fontsize=11, ha="center", va="center")
    ax.plot(*o[:2], "o", ms=12, mfc="white", mec="#0072B2", mew=2)
    ax.plot(*o[:2], ".", ms=5, color="#0072B2")
    ax.text(o[0] + offset[0], o[1] + offset[1], label, fontsize=11, ha="left", va="center")


draw(np.eye(4), "B (IMU body)", (0.006, -0.009))
draw(T_B_C0, "cam0 (left)", (0.006, -0.009))
draw(T_B_C1, "cam1 (right)", (0.006, 0.010))
ax.plot(*np.c_[T_B_C0[:2, 3], T_B_C1[:2, 3]], color="#888888", linestyle="--", lw=1)
ax.text(-0.027, 0.002, f"baseline {np.linalg.norm(T_C0_C1[:3, 3]) * 1000:.1f} mm", rotation=90, fontsize=10,
        color="#555555", ha="center", va="center")
ax.annotate("", xy=T_B_C0[:2, 3], xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1,
                                                                    linestyle=":"))
ax.text(-0.006, -0.045, "t of T_BS", fontsize=10, color="#555555")
ax.set(xlabel="x_B [m]", ylabel="y_B [m]", aspect="equal", xlim=(-0.075, 0.065), ylim=(-0.085, 0.09),
       title="EuRoC sensor frames, top view of the body frame B\n(circled dot: z axis, out of the page)")
ax.grid(color="#dddddd", lw=0.6)
fig.tight_layout()
fig.savefig(OUT / "frames_tbs.png", dpi=150)
print("\nsaved frames_tbs.png")
