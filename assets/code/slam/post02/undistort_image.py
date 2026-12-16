"""Post 02: undistort a whole EuRoC image by backward mapping, in NumPy, and compare with OpenCV.

For every pixel of the OUTPUT (undistorted) image we ask: where in the raw image did this come from?
That needs only the FORWARD lens model, which has a closed form. Then we sample the raw image there.
Run:  python3 undistort_image.py <mav0>/cam0/sensor.yaml <raw cam0 png> [output_dir]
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
raw = cv2.imread(sys.argv[2], cv2.IMREAD_GRAYSCALE)
OUT = Path(sys.argv[3] if len(sys.argv) > 3 else ".")
assert raw.shape == (H, W), raw.shape
LINE_COLOR = "#D55E00"

# Straight edges in the room, picked by hand as two end points in the RAW image (pixels).
edges = {"board edge": ((145, 96), (172, 458)), "panel top": ((493, 65), (750, 81)),
         "panel side": ((493, 65), (461, 370))}


# #region maps
def build_maps(K, D, new_K, size):
    """For every output pixel (u, v): the raw-image position it comes from. Forward model only."""
    w, h = size
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    x, y = pixel_to_normalized(u, v, new_K)    # output pixel -> ideal normalized coordinates
    x_d, y_d = distort(x, y, D)                # where the lens put that ray
    return normalized_to_pixel(x_d, y_d, K)    # -> raw pixel (map_x, map_y), not integers in general
# #endregion maps


# #region remap
def remap_bilinear(img, map_x, map_y):
    """Sample img at (map_x, map_y) with bilinear interpolation; outside the image counts as black."""
    h, w = img.shape
    padded = np.zeros((h + 2, w + 2))
    padded[1:-1, 1:-1] = img                   # one black pixel all around
    x0, y0 = np.floor(map_x), np.floor(map_y)
    ax, ay = map_x - x0, map_y - y0            # weights of the right and lower neighbors
    inside = (map_x > -1) & (map_x < w) & (map_y > -1) & (map_y < h)
    xi = np.clip(x0.astype(int) + 1, 0, w)     # +1 because of the padding
    yi = np.clip(y0.astype(int) + 1, 0, h)
    out = ((1 - ax) * (1 - ay) * padded[yi, xi] + ax * (1 - ay) * padded[yi, xi + 1]
           + (1 - ax) * ay * padded[yi + 1, xi] + ax * ay * padded[yi + 1, xi + 1])
    return np.where(inside, out, 0.0)
# #endregion remap


# #region compare
map_x, map_y = build_maps(K, D, K, (W, H))     # keep the same K for the output image
ours = np.clip(np.rint(remap_bilinear(raw.astype(float), map_x, map_y)), 0, 255).astype(np.uint8)
ref = cv2.undistort(raw, K, D)                 # OpenCV: initUndistortRectifyMap + remap

cv_x, cv_y = cv2.initUndistortRectifyMap(K, D, None, K, (W, H), cv2.CV_32FC1)
# #endregion compare
diff = np.abs(ours.astype(int) - ref.astype(int))
print(f"output size {W} x {H} = {W * H} pixels, one lens-model evaluation each")
print(f"map vs cv2.initUndistortRectifyMap (CV_32FC1): max |dx| = {np.abs(map_x - cv_x).max():.2e} px, "
      f"max |dy| = {np.abs(map_y - cv_y).max():.2e} px")
print(f"numpy remap vs cv2.undistort: mean |diff| = {diff.mean():.3f} gray levels, max = {diff.max()}, "
      f"pixels with |diff| > 1: {100 * np.mean(diff > 1):.3f} %")
print(f"map range: x in [{map_x.min():.1f}, {map_x.max():.1f}], y in [{map_y.min():.1f}, {map_y.max():.1f}]")
no_source = ~((map_x > -1) & (map_x < W) & (map_y > -1) & (map_y < H))
print(f"output pixels with no source (black) for new K = K: {100 * np.mean(no_source):.2f} %")

# new camera matrix: alpha = 0 keeps only valid pixels (crop), alpha = 1 keeps every raw pixel (black borders)
outputs = {}
for alpha in (0.0, 1.0):
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, D, (W, H), alpha)
    mx, my = build_maps(K, D, new_K, (W, H))
    img = np.clip(np.rint(remap_bilinear(raw.astype(float), mx, my)), 0, 255).astype(np.uint8)
    inside = (mx > -1) & (mx < W) & (my > -1) & (my < H)
    outputs[alpha] = (new_K, img)
    print(f"alpha = {alpha:.0f}: new fx = {new_K[0, 0]:.1f}, fy = {new_K[1, 1]:.1f}, "
          f"cx = {new_K[0, 2]:.1f}, cy = {new_K[1, 2]:.1f}; pixels with no source: {100 * np.mean(~inside):.1f} %")


def undistort_pixel(p, new_K):
    x_d, y_d = pixel_to_normalized(p[0], p[1], K)
    x, y = undistort(x_d, y_d, D, iterations=30)[-1]
    return normalized_to_pixel(x, y, new_K)


def bow(p, q, img_pts):
    """Largest distance (px) of the sampled curve img_pts from the straight chord p-q."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = (q - p) / np.linalg.norm(q - p)
    return np.max(np.abs((img_pts - p) @ np.array([-d[1], d[0]])))


# How much does each straight 3D edge bend in the raw image? Sample the straight line in the
# undistorted image and push it through the lens.
print("\nbend of each straight edge in the raw image (max distance from its chord):")
for name, (p, q) in edges.items():
    a, b = np.array(undistort_pixel(p, K)), np.array(undistort_pixel(q, K))
    t = np.linspace(0, 1, 200)[:, None]
    line = a + t * (b - a)
    xs, ys = pixel_to_normalized(line[:, 0], line[:, 1], K)
    curve = np.column_stack(normalized_to_pixel(*distort(xs, ys, D), K))
    print(f"  {name:10s}: {bow(p, q, curve):.1f} px")

plt.rcParams.update({"font.size": 11})


def show(ax, img, title, new_K=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    for p, q in edges.values():
        if new_K is not None:
            p, q = undistort_pixel(p, new_K), undistort_pixel(q, new_K)
        ax.plot([p[0], q[0]], [p[1], q[1]], "--", color=LINE_COLOR, lw=1.6)
    ax.set(xlim=(-0.5, W - 0.5), ylim=(H - 0.5, -0.5), title=title)
    ax.set_axis_off()


fig, ax = plt.subplots(figsize=(7.52, 4.8))
show(ax, raw, "")
fig.subplots_adjust(0, 0, 1, 1)
fig.savefig(OUT / "euroc_raw_lines.png", dpi=100)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))
show(axes[0], raw, "raw cam0 image")
show(axes[1], ours, "undistorted (our NumPy remap, new K = K)", K)
fig.tight_layout()
fig.savefig(OUT / "euroc_undistorted.png", dpi=120)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))
for ax, alpha in zip(axes, (0.0, 1.0)):
    new_K, img = outputs[alpha]
    show(ax, img, f"alpha = {alpha:.0f}: fx = {new_K[0, 0]:.0f}", new_K)
fig.tight_layout()
fig.savefig(OUT / "euroc_alpha.png", dpi=120)
print("\nsaved euroc_raw_lines.png, euroc_undistorted.png, euroc_alpha.png")
