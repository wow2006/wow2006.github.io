"""Post 02: undistorting a point by fixed-point iteration, checked against OpenCV.

We take the top-left corner pixel of a raw EuRoC cam0 image, the point with almost the
strongest distortion, and invert the lens model step by step.
Run:  python3 undistort_points.py <mav0>/cam0/sensor.yaml [output_dir]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from radtan import distort, load_sensor_yaml, normalized_to_pixel, pixel_to_normalized, undistort

K, D, (W, H) = load_sensor_yaml(sys.argv[1])
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
fx = K[0, 0]
print(f"OpenCV {cv2.__version__}")

# #region iterate
u_raw, v_raw = 0.0, 0.0                              # top-left pixel of the raw image
x_d, y_d = pixel_to_normalized(u_raw, v_raw, K)
history = np.array(undistort(x_d, y_d, D, iterations=30))
x_ref, y_ref = history[-1]

# error of every iterate, in pixels (normalized units times the focal length)
error_px = fx * np.hypot(history[:, 0] - x_ref, history[:, 1] - y_ref)
# residual: push the guess forward through the lens, compare with the observed point
residual_px = np.array([fx * np.hypot(*np.subtract(distort(x, y, D), (x_d, y_d))) for x, y in history])
# #endregion iterate

u_ref, v_ref = normalized_to_pixel(x_ref, y_ref, K)
print(f"raw pixel ({u_raw:.0f}, {v_raw:.0f}) -> normalized distorted ({x_d:.6f}, {y_d:.6f})")
print(f"undistorted after 30 iterations: normalized ({x_ref:.6f}, {y_ref:.6f}) = pixel ({u_ref:.3f}, {v_ref:.3f})")
print("iteration   error to final [px]   residual [px]")
for k in [0, 1, 2, 3, 4, 5, 6, 8, 10, 15]:
    print(f"  {k:3d}        {error_px[k]:12.3e}        {residual_px[k]:12.3e}")
first_below = {t: int(np.argmax(error_px < t)) for t in (1.0, 0.01, 1e-6)}
for t, k in first_below.items():
    print(f"  error below {t:g} px after {k} iterations")
print("  error ratio per iteration, k = 4..8:", np.round(error_px[5:9] / error_px[4:8], 3))
# Theory for the radial part: r <- r_d / f(r) with f = 1 + k1 r^2 + k2 r^4 shrinks errors by |r f'(r) / f(r)|.
r2 = x_ref**2 + y_ref**2
f = 1 + D[0] * r2 + D[1] * r2**2
print(f"  predicted ratio |2 k1 r^2 + 4 k2 r^4| / f at the answer (r^2 = {r2:.3f}): "
      f"{abs(2 * D[0] * r2 + 4 * D[1] * r2**2) / f:.3f}")

# #region opencv
pt = np.array([[[u_raw, v_raw]]])
cv_default = cv2.undistortPoints(pt, K, D, P=K).reshape(2)          # OpenCV default: exactly 5 iterations
criteria = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-12)
cv_converged = cv2.undistortPoints(pt, K, D, P=K, criteria=criteria).reshape(2)
# #endregion opencv

ours = np.array([u_ref, v_ref])
ours5 = np.array(normalized_to_pixel(*history[5], K))
print(f"\ncv2.undistortPoints (default)        -> ({cv_default[0]:.3f}, {cv_default[1]:.3f})")
print(f"  ours after 5 iterations            -> ({ours5[0]:.3f}, {ours5[1]:.3f}), "
      f"difference {np.linalg.norm(cv_default - ours5):.2e} px")
print(f"  ours (30 iterations) minus default -> {np.linalg.norm(cv_default - ours):.3f} px")
print(f"cv2.undistortPoints (100 it, eps)    -> ({cv_converged[0]:.3f}, {cv_converged[1]:.3f})")
print(f"  ours (30 iterations) minus that    -> {np.linalg.norm(cv_converged - ours):.2e} px")

plt.rcParams.update({"font.size": 11})
fig, ax = plt.subplots(figsize=(7, 4.2))
k = np.arange(17)                      # after ~17 iterations only double-precision round-off is left
ax.semilogy(k, error_px[k], "-s", color="#0072B2", lw=2, ms=5, label="error to final answer")
ax.semilogy(k, residual_px[k], "-o", color="#D55E00", lw=1.5, ms=4,
            label="residual |distort(x) - x_d|")
ax.axvline(5, color="#999999", ls="--", lw=1)
ax.text(5.3, 1e-9, "OpenCV default\nstops here (5)", fontsize=9, color="#555555")
ax.set(xlabel="iteration", ylabel="pixels (log scale)",
       title=f"Undistorting raw pixel ({u_raw:.0f}, {v_raw:.0f}) of EuRoC cam0")
ax.grid(alpha=0.3, which="both")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "undistort_iterations.png", dpi=150)
print("\nsaved undistort_iterations.png")
