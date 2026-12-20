"""Post 04: detection on all pyramid levels of one frame: sizes, budgets, kept keypoints, and a picture.

Run:  python3 extract_levels.py <sequence>/mav0 <timestamp> <EuRoC.yaml> [output_dir]
"""
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import orb_common as orb

MAV0, STAMP, SETTINGS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
OUT = Path(sys.argv[4] if len(sys.argv) > 4 else ".")
image = orb.load_rectified_left(MAV0, STAMP, SETTINGS)

# #region levels
pyramid = orb.build_pyramid(image)
budgets = orb.features_per_level()
print("level  size        scale  budget  corners  kept")
detected = []
for level, (img, budget) in enumerate(zip(pyramid, budgets)):
    corners, kept = orb.detect_level(img, budget)
    scale = orb.SCALE_FACTOR ** level
    detected.append((scale, kept))
    print(f"{level:5d}  {img.shape[1]:3d} x {img.shape[0]:3d}  {scale:5.3f}  {budget:6d}  {len(corners):7d}  {len(kept):4d}")
print(f"total budget {sum(budgets)}, total kept {sum(len(k) for _, k in detected)}")
# #endregion levels

fig, ax = plt.subplots(figsize=(9.5, 6.1))
ax.imshow(image, cmap="gray", vmin=0, vmax=255)
colors = plt.cm.viridis_r([i / (orb.N_LEVELS - 1) for i in range(orb.N_LEVELS)])
for level, (scale, kept) in enumerate(detected):
    for x, y, _ in kept:                                          # level coordinates -> level-0 coordinates
        ax.add_patch(plt.Circle((x * scale, y * scale), 3.0 * scale, fill=False, color=colors[level], lw=0.8))
ax.set_title("Keypoints of all 8 levels, circle radius = level scale", fontsize=11)
ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "levels.png", dpi=130)
