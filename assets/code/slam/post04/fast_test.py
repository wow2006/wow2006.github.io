"""Post 04a: how FAST decides, pixel by pixel. The segment test on three pixels of the frame: a corner,
an edge and a flat pixel, and a check that our test agrees with OpenCV's FAST on every pixel.

Run:  python3 fast_test.py <sequence>/mav0 <timestamp> <EuRoC.yaml> [output_dir]
"""
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import orb_common as orb

MAV0, STAMP, SETTINGS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
OUT = Path(sys.argv[4] if len(sys.argv) > 4 else ".")
image = orb.load_rectified_left(MAV0, STAMP, SETTINGS)
h, w = image.shape
T = orb.INI_TH_FAST                                   # t = 20


# #region segment_test
# The 16 pixels on the circle of radius 3, as (dx, dy), clockwise from the top.
CIRCLE = [(0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3),
          (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3)]


def segment_test(image, x, y, t):
    """Label each circle pixel +1 (brighter than I_p + t), -1 (darker than I_p - t) or 0 (similar).
    Return the labels and the longest run of neighbours with the same non-zero label."""
    p = int(image[y, x])
    labels = []
    for dx, dy in CIRCLE:
        v = int(image[y + dy, x + dx])
        labels.append(1 if v > p + t else -1 if v < p - t else 0)
    longest = 0
    for sign in (1, -1):
        run = 0
        for i in range(32):                           # go round twice, so a run may wrap past the top
            run = run + 1 if labels[i % 16] == sign else 0
            longest = max(longest, min(run, 16))
    return labels, longest                            # p is a corner if longest >= 9
# #endregion segment_test


def run_indices(labels, longest):
    """Circle indices of every run of the longest length (for drawing)."""
    found = set()
    for sign in (1, -1):
        for start in range(16):
            idx = [(start + k) % 16 for k in range(longest)]
            if longest and all(labels[i] == sign for i in idx):
                found.update(idx)
    return found


# The check: our test, without non-maximum suppression, against OpenCV's FAST on the whole frame.
fast = cv2.FastFeatureDetector_create(T, False, cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
theirs = {(int(k.pt[0]), int(k.pt[1])) for k in fast.detect(image)}
ours = {(x, y) for y in range(3, h - 3) for x in range(3, w - 3) if segment_test(image, x, y, T)[1] >= 9}
print(f"t = {T}: our test passes {len(ours)} pixels, cv2.FAST (no non-max suppression) {len(theirs)}, "
      f"same pixels: {ours == theirs}")

# Three pixels around the small dark box on the wall: its top-left corner, its top edge, its inside.
CASES = [("a", "corner", 359, 96), ("b", "edge", 370, 96), ("c", "flat", 368, 106)]
R = 5                                                 # crops of 11 x 11 pixels
COLORS = {1: "#ff7f0e", -1: "#1f77b4", 0: "#7f7f7f"}  # brighter, darker, similar

fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.57, 1, 1, 1]})
axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
for tag, _, x, y in CASES:
    axes[0].add_patch(Rectangle((x - R - 0.5, y - R - 0.5), 2 * R + 1, 2 * R + 1, fill=False, color="#d62728", lw=1))
    axes[0].text(x + (-R - 2 if tag == "a" else R + 2), y, tag, color="#d62728", fontsize=11, ha="center", va="center")
axes[0].set_xlim(295, 445)
axes[0].set_ylim(148, 52)
axes[0].set_title("where the crops come from\n(the small dark box on the wall)", fontsize=10)
axes[0].axis("off")

for ax, (tag, name, x, y) in zip(axes[1:], CASES):
    labels, longest = segment_test(image, x, y, T)
    p = int(image[y, x])
    values = [int(image[y + dy, x + dx]) for dx, dy in CIRCLE]
    verdict = "corner" if longest >= 9 else "not a corner"
    print(f"({tag}) {name}: pixel ({x}, {y}), I_p = {p}, brighter > {p + T}, darker < {p - T}")
    print(f"    circle values {values}")
    print(f"    labels        {labels}")
    print(f"    {labels.count(1)} brighter, {labels.count(-1)} darker, {labels.count(0)} similar; "
          f"longest run {longest} -> {verdict}")
    crop = image[y - R:y + R + 1, x - R:x + R + 1]
    ax.imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="nearest", extent=(-R - 0.5, R + 0.5, R + 0.5, -R - 0.5))
    run = run_indices(labels, longest)
    for i, ((dx, dy), v, lab) in enumerate(zip(CIRCLE, values, labels)):
        ax.add_patch(Rectangle((dx - 0.5, dy - 0.5), 1, 1, fill=False, color=COLORS[lab], lw=4 if i in run else 1.5))
        ax.text(dx, dy, str(v), ha="center", va="center", fontsize=7.5, color="black" if v > 128 else "white")
    ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, fill=False, color="#d62728", lw=2.5))
    ax.text(0, 0, str(p), ha="center", va="center", fontsize=7.5, color="black" if p > 128 else "white")
    ax.set_title(f"({tag}) {name}: $I_p$ = {p}, longest run {longest}\n"
                 f"{longest} {'≥' if longest >= 9 else '<'} 9, so {verdict}", fontsize=10)
    ax.axis("off")

fig.legend(handles=[Rectangle((0, 0), 1, 1, fill=False, color=COLORS[1], lw=2, label=f"brighter than $I_p$ + {T}"),
                    Rectangle((0, 0), 1, 1, fill=False, color=COLORS[-1], lw=2, label=f"darker than $I_p$ - {T}"),
                    Rectangle((0, 0), 1, 1, fill=False, color=COLORS[0], lw=2, label="similar"),
                    Rectangle((0, 0), 1, 1, fill=False, color="#d62728", lw=2, label="the pixel p")],
           loc="lower center", ncol=4, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "fast_test.png", dpi=130)
