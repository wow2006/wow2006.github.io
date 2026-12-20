"""Post 04b: one keypoint, step by step. Its orientation (intensity centroid) before and after a 30 degree turn
of the image, and its rBRIEF descriptor: the first 16 tests, all 256 bits, and the bits that change in the turn.

Run:  python3 keypoint_closeup.py <sequence>/mav0 <timestamp> <EuRoC.yaml> [output_dir]
"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Rectangle
from matplotlib.lines import Line2D

import orb_common as orb
from bit_pattern import BIT_PATTERN_31

MAV0, STAMP, SETTINGS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
OUT = Path(sys.argv[4] if len(sys.argv) > 4 else ".")
image = orb.load_rectified_left(MAV0, STAMP, SETTINGS)
h, w = image.shape
KP = (359, 96)                               # a level-0 keypoint: the top-left corner of the small dark box (post 04a)
THETA = 30                                   # the turn of describe_demo.py
R = 18                                       # crops of 37 x 37 px: every rBRIEF sample is within 18 px
ORANGE, BLUE, RED, GREEN = "#ff7f0e", "#1f77b4", "#d62728", "#2ca02c"

_, kept = orb.detect_level(image, orb.features_per_level()[0])
assert any((x, y) == KP for x, y, _ in kept), "KP must be one of the 261 level-0 keypoints"

# The turned image, exactly as rotated_view() in describe_demo.py.
M = cv2.getRotationMatrix2D((w / 2, h / 2), THETA, 1.0)
turned = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
KP2 = tuple(M @ np.array([KP[0], KP[1], 1.0]))


def centroid_offset(img, x, y):
    """(m10 / m00, m01 / m00): where the intensity centroid sits, relative to the patch center."""
    cx, cy = int(np.rint(x)), int(np.rint(y))
    m00 = m10 = m01 = 0
    for v in range(-orb.HALF_PATCH, orb.HALF_PATCH + 1):
        e = orb.UMAX[abs(v)]
        row = img[cy + v, cx - e:cx + e + 1].astype(np.int64)
        m00, m10, m01 = m00 + row.sum(), m10 + (np.arange(-e, e + 1) * row).sum(), m01 + v * row.sum()
    return m10 / m00, m01 / m00


def crop(img, x, y):
    cx, cy = int(np.rint(x)), int(np.rint(y))
    return img[cy - R:cy + R + 1, cx - R:cx + R + 1]


def in_patch(u, v):
    """Is pixel (u, v), relative to the keypoint, inside the circular patch (from umax)?"""
    return abs(v) <= orb.HALF_PATCH and abs(u) <= orb.UMAX[abs(v)]


def draw_patch_outline(ax):
    """The border of the circular patch, along pixel edges."""
    for v in range(-R, R + 1):
        for u in range(-R, R + 1):
            if not in_patch(u, v):
                continue
            for du, dv, seg in ((1, 0, ([u + .5] * 2, [v - .5, v + .5])), (-1, 0, ([u - .5] * 2, [v - .5, v + .5])),
                                (0, 1, ([u - .5, u + .5], [v + .5] * 2)), (0, -1, ([u - .5, u + .5], [v - .5] * 2))):
                if not in_patch(u + du, v + dv):
                    ax.plot(*seg, color=GREEN, lw=2)


EXTENT = (-R - 0.5, R + 0.5, R + 0.5, -R - 0.5)   # crop pixel (u, v) is drawn centered on (u, v)

# ------------------------------------------------------------------ figure 1: orientation
fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
angles = []
for ax, img, (x, y), name in ((axes[0], image, KP, "the keypoint"), (axes[1], turned, KP2, f"image turned {THETA}°")):
    angle = orb.centroid_angle(img, x, y)
    ox, oy = centroid_offset(img, x, y)
    assert abs(math.degrees(math.atan2(oy, ox)) % 360.0 - angle) < 1e-9
    angles.append(angle)
    print(f"{name}: at ({x:.1f}, {y:.1f}), centroid offset ({ox:+.2f}, {oy:+.2f}) px "
          f"= {math.hypot(ox, oy):.2f} px, angle {angle:.1f} deg")
    ax.imshow(crop(img, x, y), cmap="gray", vmin=0, vmax=255, interpolation="nearest", extent=EXTENT)
    draw_patch_outline(ax)
    a = math.radians(angle)
    L = orb.HALF_PATCH - 1
    ax.plot([0, L + 2], [0, 0], color="white", lw=1, ls="--")                       # 0 degrees: the +x axis
    ax.add_patch(Arc((0, 0), 10, 10, theta1=0, theta2=angle, color="white", lw=1.2))  # y points down: clockwise
    ax.annotate("", xy=(L * math.cos(a), L * math.sin(a)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.5, mutation_scale=18))
    ax.plot(ox, oy, "o", color=RED, ms=7, mec="white")
    ax.plot(0, 0, "+", color="white", ms=12, mew=2)
    ax.set_title(f"{name}: angle {angle:.1f}°", fontsize=10)
    ax.axis("off")
d = (angles[1] - angles[0] + 180.0) % 360.0 - 180.0
print(f"change {d:+.1f} deg, expected {-THETA} deg, error {d + THETA:+.1f} deg")
fig.legend(handles=[Line2D([], [], color="white", marker="+", mec="black", ms=10, mew=2, ls="", label="keypoint"),
                    Line2D([], [], color=RED, marker="o", mec="white", ms=7, ls="", label="intensity centroid"),
                    Line2D([], [], color=ORANGE, lw=2.5, label="direction = angle"),
                    Line2D([], [], color=GREEN, lw=2, label="circular patch (31 px across)")],
           loc="lower center", ncol=4, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
fig.savefig(OUT / "orientation.png", dpi=130)

# ------------------------------------------------------------------ figure 2: the descriptor
blurred, turned_blurred = orb.blur_for_descriptor(image), orb.blur_for_descriptor(turned)
desc = orb.rbrief(blurred, *KP, angles[0])
desc2 = orb.rbrief(turned_blurred, *KP2, angles[1])
bits, bits2 = np.unpackbits(desc, bitorder="little"), np.unpackbits(desc2, bitorder="little")   # bit i = test i

# The 256 test points, rotated by the angle and rounded exactly as in orb.rbrief().
a = math.radians(angles[0])
c, s = np.float32(math.cos(a)), np.float32(math.sin(a))
px1, py1, px2, py2 = (BIT_PATTERN_31[:, i].astype(np.float32) for i in range(4))
u1, v1 = np.rint(px1 * c - py1 * s).astype(int), np.rint(px1 * s + py1 * c).astype(int)
u2, v2 = np.rint(px2 * c - py2 * s).astype(int), np.rint(px2 * s + py2 * c).astype(int)
patch = crop(blurred, *KP)
assert np.array_equal(bits, patch[v1 + R, u1 + R] < patch[v2 + R, u2 + R])

N_SHOWN = 16
print(f"descriptor: {bits.sum()} of 256 bits are 1; tests 0-{N_SHOWN - 1}: {''.join(map(str, bits[:N_SHOWN]))}")
print(f"after the {THETA} deg turn: {orb.hamming(desc, desc2)} bits differ (Hamming distance)")

fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
ax = axes[0]
ax.imshow(patch, cmap="gray", vmin=0, vmax=255, interpolation="nearest", extent=EXTENT)
for i in range(N_SHOWN):
    color = ORANGE if bits[i] else BLUE
    ax.plot([u1[i], u2[i]], [v1[i], v2[i]], color=color, lw=1.8)
    ax.plot(u1[i], v1[i], "o", color=color, ms=5, mec="white", mew=0.8)                # p1 is the dot end
ax.plot(0, 0, "+", color="white", ms=12, mew=2)
ax.set_title(f"blurred patch, tests 0 to {N_SHOWN - 1}, turned by {angles[0]:.1f}°\n"
             f"dot = p1; orange: p1 darker than p2 (bit 1), blue: bit 0", fontsize=10)
ax.axis("off")

ax = axes[1]
ax.imshow(1 - bits.reshape(16, 16), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
ax.add_patch(Rectangle((-0.5, -0.5), 16, 1, fill=False, color=ORANGE, lw=2))
ax.set_title(f"all 256 bits (black = 1, {bits.sum()} ones)\nrow 1 = the {N_SHOWN} tests on the left", fontsize=10)

ax = axes[2]
diff = (bits ^ bits2).reshape(16, 16)
rgb = np.where(diff[..., None] == 1, np.array([0.84, 0.15, 0.16]), np.array([0.92, 0.92, 0.92]))
ax.imshow(rgb, interpolation="nearest")
ax.set_title(f"XOR with the same point after the {THETA}° turn\n"
             f"red = bit changed: {orb.hamming(desc, desc2)} of 256 (Hamming distance)", fontsize=10)
for ax in axes[1:]:
    ax.set_xticks(np.arange(-0.5, 16, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 16, 1), minor=True)
    ax.grid(which="minor", color="#bbbbbb", lw=0.5)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
fig.tight_layout(pad=1.2, rect=(0, 0, 1, 0.95))
fig.savefig(OUT / "descriptor.png", dpi=130)
