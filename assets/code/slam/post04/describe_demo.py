"""Post 04: what orientation and the pre-blur buy us. Hamming distances of the same point seen twice.

Run:  python3 describe_demo.py <sequence>/mav0 <timestamp> <EuRoC.yaml> [output_dir]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import orb_common as orb

MAV0, STAMP, SETTINGS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
OUT = Path(sys.argv[4] if len(sys.argv) > 4 else ".")
image = orb.load_rectified_left(MAV0, STAMP, SETTINGS)
h, w = image.shape
_, kept = orb.detect_level(image, orb.features_per_level()[0])      # level-0 keypoints: (x, y, response)
sharp_blur = orb.blur_for_descriptor(image)


def inside(x, y):
    return orb.BORDER <= x < w - orb.BORDER and orb.BORDER <= y < h - orb.BORDER


# #region rotate
def rotated_view(theta):
    """The image turned by theta degrees counter-clockwise about its center, and where each keypoint went."""
    M = cv2.getRotationMatrix2D((w / 2, h / 2), theta, 1.0)
    img = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    pts = [(M @ np.array([x, y, 1.0])) for x, y, _ in kept]
    return img, pts
# #endregion rotate


print("orientation: angle(rotated) - angle(original), against the expected -theta (image y axis points down)")
for theta in (30, 90, 180):
    img, pts = rotated_view(theta)
    err = []
    for (x, y, _), (u, v) in zip(kept, pts):
        if inside(x, y) and inside(u, v):
            d = (orb.centroid_angle(img, u, v) - orb.centroid_angle(image, x, y) + theta + 180.0) % 360.0 - 180.0
            err.append(abs(d))
    print(f"  theta = {theta:3d} deg: {len(err)} keypoints, median error {np.median(err):5.2f} deg, "
          f"95th percentile {np.percentile(err, 95):5.2f} deg")

print("\nHamming distance between the descriptor of a point and of the same point in the rotated image")
rows = {}
for theta in (30, 90, 180):
    img, pts = rotated_view(theta)
    img_blur = orb.blur_for_descriptor(img)
    d_rot, d_plain = [], []
    for (x, y, _), (u, v) in zip(kept, pts):
        if not (inside(x, y) and inside(u, v)):
            continue
        a0, a1 = orb.centroid_angle(image, x, y), orb.centroid_angle(img, u, v)
        d_rot.append(orb.hamming(orb.rbrief(sharp_blur, x, y, a0), orb.rbrief(img_blur, u, v, a1)))
        d_plain.append(orb.hamming(orb.rbrief(sharp_blur, x, y, 0.0), orb.rbrief(img_blur, u, v, 0.0)))
    rows[theta] = (d_rot, d_plain)
    print(f"  theta = {theta:3d} deg: rotated pattern median {np.median(d_rot):5.1f} bits, "
          f"fixed pattern (plain BRIEF) median {np.median(d_plain):5.1f} bits")

rng = np.random.default_rng(0)
pairs = rng.choice(len(kept), size=(2000, 2))
d_other = [orb.hamming(orb.rbrief(sharp_blur, kept[i][0], kept[i][1], orb.centroid_angle(image, kept[i][0], kept[i][1])),
                       orb.rbrief(sharp_blur, kept[j][0], kept[j][1], orb.centroid_angle(image, kept[j][0], kept[j][1])))
           for i, j in pairs if i != j]
print(f"\nTwo different keypoints of the same image: median {np.median(d_other):.1f} bits, "
      f"5th percentile {np.percentile(d_other, 5):.1f} bits")

# #region noise
print("\nNoise: the same keypoints in the image plus Gaussian noise (sigma = 8 grey levels)")
noisy = np.clip(image + np.random.default_rng(1).normal(0, 8, image.shape), 0, 255).astype(np.uint8)
for name, ref, test in (("blur first (ORB-SLAM2)", sharp_blur, orb.blur_for_descriptor(noisy)), ("no blur", image, noisy)):
    d = [orb.hamming(orb.rbrief(ref, x, y, orb.centroid_angle(image, x, y)),
                     orb.rbrief(test, x, y, orb.centroid_angle(image, x, y))) for x, y, _ in kept]
    print(f"  {name:24s} median {np.median(d):5.1f} bits, 95th percentile {np.percentile(d, 95):5.1f} bits")
# #endregion noise

fig, ax = plt.subplots(figsize=(8, 3.6))
bins = np.arange(0, 140, 4)
ax.hist(rows[30][0], bins, alpha=0.8, label="same point, rotated pattern (30 deg)", color="#1f77b4")
ax.hist(rows[30][1], bins, alpha=0.7, label="same point, fixed pattern (30 deg)", color="#ff7f0e")
ax.hist(d_other, bins, alpha=0.5, label="two different keypoints", color="#7f7f7f")
ax.set_xlabel("Hamming distance [bits of 256]")
ax.set_ylabel("keypoints")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "hamming_hist.png", dpi=130)
