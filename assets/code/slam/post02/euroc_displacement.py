"""Post 02: how far EuRoC cam0's lens moves every pixel.

For every ideal (pinhole) pixel u of the 752 x 480 image, we compute where the real lens puts it,
u_d = K * distort(K^-1 * u), and plot |u_d - u| as a heatmap plus a quiver plot.
Run:  python3 euroc_displacement.py <mav0>/cam0/sensor.yaml [output_dir]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from radtan import distort, load_sensor_yaml, normalized_to_pixel, pixel_to_normalized

K, D, (W, H) = load_sensor_yaml(sys.argv[1])
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
np.set_printoptions(suppress=True)
print("K =\n", K)
print("D (k1, k2, p1, p2) =", D)
print(f"image size = {W} x {H}")

# #region displacement
u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
x, y = pixel_to_normalized(u, v, K)          # pixels -> normalized coordinates
x_d, y_d = distort(x, y, D)                  # the lens acts here
u_d, v_d = normalized_to_pixel(x_d, y_d, K)  # back to pixels
du, dv = u_d - u, v_d - v
shift = np.hypot(du, dv)
# #endregion displacement

i_max = np.unravel_index(np.argmax(shift), shift.shape)
print(f"\nmax displacement = {shift.max():.2f} px at pixel (u, v) = ({u[i_max]:.0f}, {v[i_max]:.0f})")
for name, (uu, vv) in [("top-left", (0, 0)), ("top-right", (W - 1, 0)),
                       ("bottom-left", (0, H - 1)), ("bottom-right", (W - 1, H - 1))]:
    print(f"  {name:12s} corner ({uu:3d}, {vv:3d}): moves by ({du[vv, uu]:+.2f}, {dv[vv, uu]:+.2f}) px, "
          f"|d| = {shift[vv, uu]:.2f} px")
uc, vc = int(round(K[0, 2])), int(round(K[1, 2]))
print(f"  near the principal point ({uc}, {vc}): |d| = {shift[vc, uc]:.4f} px")
center = ((W - 1) / 2, (H - 1) / 2)
print(f"  image center ({center[0]:.1f}, {center[1]:.1f}), principal point - center = "
      f"({K[0, 2] - center[0]:+.3f}, {K[1, 2] - center[1]:+.3f}) px")
x_r, y_r = distort(x, y, (D[0], D[1], 0.0, 0.0))     # the same lens with p1 = p2 = 0
tangential_px = np.hypot(K[0, 0] * (x_d - x_r), K[1, 1] * (y_d - y_r))
print(f"  tangential part alone (p1, p2): at most {tangential_px.max():.3f} px")
for limit in (1.0, 10.0):
    print(f"  pixels moved by more than {limit:4.1f} px: {100 * np.mean(shift > limit):.1f} %")

plt.rcParams.update({"font.size": 11})
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
ax = axes[0]
im = ax.imshow(shift, cmap="Blues", extent=(-0.5, W - 0.5, H - 0.5, -0.5))
cs = ax.contour(u, v, shift, levels=[1, 5, 10, 20, 40, 60], colors="#333333", linewidths=0.8)
ax.clabel(cs, fmt="%d px", fontsize=8)
ax.plot(K[0, 2], K[1, 2], "+", color="#D55E00", ms=12, mew=2)
ax.annotate("principal point", (K[0, 2], K[1, 2]), textcoords="offset points", xytext=(8, 8), fontsize=9)
ax.set(title="EuRoC cam0: pixel displacement |u_d - u|", xlabel="u [px]", ylabel="v [px]")
fig.colorbar(im, ax=ax, label="displacement [px]", shrink=0.85)

ax = axes[1]
step = 32
s = (slice(0, H, step), slice(0, W, step))
ax.quiver(u[s], v[s], du[s], dv[s], angles="xy", scale_units="xy", scale=1, color="#0072B2", width=0.003)
ax.plot(K[0, 2], K[1, 2], "+", color="#D55E00", ms=12, mew=2)
ax.add_patch(plt.Rectangle((-0.5, -0.5), W, H, fill=False, ec="#999999", lw=1))
ax.set(title="where the lens moves each ideal pixel (arrows to scale)", xlabel="u [px]", ylabel="v [px]",
       xlim=(-40, W + 40), ylim=(H + 40, -40), aspect="equal")
fig.tight_layout()
fig.savefig(OUT / "euroc_displacement.png", dpi=150)
print("\nsaved euroc_displacement.png")
