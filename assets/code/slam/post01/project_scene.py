"""Post 01: project a synthetic 3D scene with the EuRoC cam0 intrinsics.

The scene is a ground grid and three boxes in a z-up world, in metres. We push every point through
world -> camera -> normalized -> pixel, reject points behind the camera, cut points outside the image,
check the result against cv2.projectPoints, and compare zooming with moving closer.
Run:  python3 project_scene.py <mav0>/cam0/sensor.yaml [output_dir]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pinhole import camera_to_normalized, load_sensor_yaml, look_at, normalized_to_pixel, project, world_to_camera

K, SIZE, _ = load_sensor_yaml(sys.argv[1])
W, H = SIZE
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
GRID_COLOR = "#888888"
GHOST_COLOR = "#D55E00"
BOX_COLORS = ["#0072B2", "#E69F00", "#009E73"]
SAMPLES = 100                         # points per edge: we project points, then join them with lines

# #region scene
def segment(a, b):
    return np.linspace(a, b, SAMPLES)


def box_edges(center_xy, size):
    """The 12 edges of an axis-aligned box standing on the ground (z = 0)."""
    (x0, y0), (sx, sy, sz) = center_xy, size
    c = np.array([[x0 + dx * sx / 2, y0 + dy * sy / 2, z] for z in (0.0, sz)
                  for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    return [segment(c[i], c[j]) for i, j in pairs], c


grid = [segment((x, -8.0, 0.0), (x, 12.0, 0.0)) for x in range(-4, 5)] + \
       [segment((-4.0, y, 0.0), (4.0, y, 0.0)) for y in range(-8, 13)]
boxes = [box_edges((-0.6, 3.0), (1.0, 1.0, 1.0)),      # A: near, 1 m cube
         box_edges((1.3, 7.0), (1.0, 1.0, 2.0)),       # B: middle, 2 m tall
         box_edges((-2.2, 10.0), (1.2, 1.2, 1.5))]     # C: far
CAM_CENTER, TARGET = (0.0, 0.0, 1.2), (0.0, 5.0, 0.6)  # eye height 1.2 m, looking ahead and a bit down
R, t = look_at(CAM_CENTER, TARGET)
# #endregion scene


def box_width(corners, K_, R_, t_):
    """Width in pixels of a box's projected corners (all of them are in front of the camera here)."""
    c = world_to_camera(corners, R_, t_)
    u_, _ = normalized_to_pixel(*camera_to_normalized(c), K_)
    return u_.max() - u_.min()


np.set_printoptions(suppress=True, precision=4)

# #region chain
p_w = boxes[0][1][4]                                   # box A: top corner, front left
p_c = world_to_camera(p_w[None, :], R, t)              # world -> camera
x, y = camera_to_normalized(p_c)                       # camera -> normalized
u, v = normalized_to_pixel(x, y, K)                    # normalized -> pixel
uvw = K @ p_c[0]                                       # the same with homogeneous coordinates
# #endregion chain
print("one point through the chain (box A, top front-left corner):")
print(f"  world      p_w = {p_w}")
print(f"  camera     p_c = R p_w + t = {p_c[0]}")
print(f"  normalized (x, y) = ({x[0]:.4f}, {y[0]:.4f})")
print(f"  pixel      (u, v) = ({u[0]:.2f}, {v[0]:.2f})")
print(f"  K p_c = {uvw}, divided by its last entry = ({uvw[0] / uvw[2]:.2f}, {uvw[1] / uvw[2]:.2f})")

# Project everything. One (N, 3) array, one call.
polylines = grid + [e for edges, _ in boxes for e in edges]
P_w = np.vstack(polylines)
P_c = world_to_camera(P_w, R, t)
uv, keep = project(P_c, K, SIZE)
behind = P_c[:, 2] <= 0
print(f"\n{len(P_w)} sample points: {behind.sum()} behind the camera (Z <= 0), "
      f"{(~behind & ~keep).sum()} in front but outside the image, {keep.sum()} kept")

# #region behind
# What if we forget the Z > 0 test? Points behind the camera divide by a negative Z and flip.
with np.errstate(divide="ignore", invalid="ignore"):
    u_naive, v_naive = normalized_to_pixel(*camera_to_normalized(P_c), K)
ghost = behind & (u_naive >= 0) & (u_naive < W) & (v_naive >= 0) & (v_naive < H)
# #endregion behind
print(f"without the Z > 0 test, {ghost.sum()} of the {behind.sum()} points behind the camera "
      f"land INSIDE the image")
center_dist = np.hypot(u_naive - K[0, 2], v_naive - K[1, 2])
i = np.flatnonzero(ghost)[np.argmin(center_dist[ghost])]           # the ghost closest to the principal point
print(f"  example: world {P_w[i]} -> camera {P_c[i]} -> pixel ({u_naive[i]:.1f}, {v_naive[i]:.1f})")

# #region opencv
rvec, _ = cv2.Rodrigues(R)                              # OpenCV wants the rotation as an axis-angle vector
front = ~behind
uv_cv, _ = cv2.projectPoints(P_w[front], rvec, t, K, np.zeros(5))
uv_ours = np.column_stack(normalized_to_pixel(*camera_to_normalized(P_c[front]), K))
diff = np.abs(uv_cv.reshape(-1, 2) - uv_ours).max()
# #endregion opencv
print(f"\nOpenCV {cv2.__version__}: cv2.projectPoints vs ours, {front.sum()} points in front, zero distortion: "
      f"max |diff| = {diff:.2e} px")
ghost_cv, _ = cv2.projectPoints(P_w[i:i + 1], rvec, t, K, np.zeros(5))
print(f"  cv2.projectPoints on the example point behind the camera -> ({ghost_cv[0, 0, 0]:.1f}, "
      f"{ghost_cv[0, 0, 1]:.1f}): no rejection, the check is our job")

# #region zoom
K_zoom = K.copy()
K_zoom[0, 0] *= 2.0                                     # zoom: double fx and fy, keep the camera where it is
K_zoom[1, 1] *= 2.0
forward = R[2]                                          # the camera's z axis in world coordinates


def moved(s):
    """Pose after walking s metres forward. Same R; the center moves, so t changes."""
    return R, -R @ (np.array(CAM_CENTER) + s * forward)


# Move closer until box A is as wide as in the zoomed view (bisection: width grows with s).
target_width = box_width(boxes[0][1], K_zoom, R, t)
lo, hi = 0.0, 2.5
for _ in range(60):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if box_width(boxes[0][1], K, *moved(mid)) < target_width else (lo, mid)
step = 0.5 * (lo + hi)
R_dolly, t_dolly = moved(step)
# #endregion zoom

views = {"original": (K, R, t), "zoom: 2 x focal length": (K_zoom, R, t),
         f"move {step:.2f} m closer, same focal length": (K, R_dolly, t_dolly)}
depth = {name: world_to_camera(np.array([[-0.6, 3.0, 0.5], [1.3, 7.0, 1.0]]), R_, t_)[:, 2]
         for name, (_, R_, t_) in views.items()}

print("\nzoom vs moving closer")
widths = {name: [box_width(c, *view) for _, c in boxes[:2]] for name, view in views.items()}
for name, (wa, wb) in widths.items():
    za, zb = depth[name]
    print(f"  {name:38s} A: {wa:5.1f} px at {za:.2f} m   B: {wb:5.1f} px at {zb:.2f} m   B / A = {wb / wa:.3f}")
u0, v0 = normalized_to_pixel(*camera_to_normalized(P_c[front]), K)
u2, v2 = normalized_to_pixel(*camera_to_normalized(P_c[front]), K_zoom)
scale_err = max(np.abs((u2 - K[0, 2]) - 2 * (u0 - K[0, 2])).max(), np.abs((v2 - K[1, 2]) - 2 * (v0 - K[1, 2])).max())
print(f"  zoom: every pixel offset from (cx, cy) doubles exactly, max error {scale_err:.1e} px")

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 11})
starts = np.cumsum([0] + [len(p) for p in polylines])
colors = [GRID_COLOR] * len(grid) + [c for c in BOX_COLORS for _ in range(12)]
widths_lw = [0.8] * len(grid) + [2.0] * 36


def draw_image(ax, uv_, title):
    for k, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        ax.plot(uv_[a:b, 0], uv_[a:b, 1], color=colors[k], lw=widths_lw[k])
    ax.add_patch(plt.Rectangle((0, 0), W, H, fill=False, color="#333333", lw=1))
    ax.set(xlim=(-20, W + 20), ylim=(H + 20, -20), aspect="equal", title=title)
    ax.set_xticks([0, W])
    ax.set_yticks([0, H])


# Figure 1: top view of the scene and the image.
fig, (ax_top, ax_img) = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1, 2.2]})
for k, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
    ax_top.plot(P_w[a:b, 0], P_w[a:b, 1], color=colors[k], lw=widths_lw[k])
for name, (_, c) in zip("ABC", boxes):
    ax_top.text(c[:, 0].max() + 0.15, c[:, 1].mean(), name, fontsize=12, va="center")
ax_top.scatter(*P_w[behind, :2].T, s=2, color=GHOST_COLOR, zorder=3, label="behind the camera (Z <= 0)")
cam = np.array(CAM_CENTER)
for x_edge in ((0 - K[0, 2]) / K[0, 0], (W - K[0, 2]) / K[0, 0]):   # left and right edge rays, at y = 0
    ray = R.T @ np.array([x_edge, 0.0, 1.0])
    ax_top.plot([cam[0], cam[0] + 14 * ray[0]], [cam[1], cam[1] + 14 * ray[1]], "--", color="#333333", lw=1)
ax_top.plot(*cam[:2], "k^", ms=10, label="camera")
ax_top.set(xlim=(-4.5, 4.5), ylim=(-8.5, 12.5), aspect="equal", xlabel="world x [m]", ylabel="world y [m]",
           title="top view: scene and field of view")
ax_top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9, frameon=False)
draw_image(ax_img, uv, f"image ({W} x {H} px), EuRoC cam0 intrinsics")
fig.tight_layout()
fig.savefig(OUT / "scene_projection.png", dpi=130)

# Figure 2: with and without the Z > 0 test.
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
draw_image(axes[0], uv, "with the Z > 0 test")
uv_naive = np.column_stack([u_naive, v_naive])
outside = ~((u_naive >= 0) & (u_naive < W) & (v_naive >= 0) & (v_naive < H))
uv_front = uv_naive.copy()
uv_front[behind | outside] = np.nan
uv_ghost = uv_naive.copy()
uv_ghost[~ghost] = np.nan
draw_image(axes[1], uv_front, "without it: the floor behind us shows up as a ceiling")
for a, b in zip(starts[:-1], starts[1:]):
    axes[1].plot(uv_ghost[a:b, 0], uv_ghost[a:b, 1], color=GHOST_COLOR, lw=1.2)
fig.tight_layout()
fig.savefig(OUT / "behind_camera.png", dpi=130)

# Figure 3: zoom vs moving closer.
fig, axes = plt.subplots(1, 3, figsize=(18, 4.4))
for ax, (name, (K_, R_, t_)) in zip(axes, views.items()):
    uv_, _ = project(world_to_camera(P_w, R_, t_), K_, SIZE)
    wa, wb = widths[name]
    draw_image(ax, uv_, f"{name}\nA: {wa:.0f} px wide, B: {wb:.0f} px wide")
fig.tight_layout()
fig.savefig(OUT / "zoom_vs_dolly.png", dpi=130)
print("\nsaved scene_projection.png, behind_camera.png, zoom_vs_dolly.png")
