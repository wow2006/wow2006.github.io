"""Post 05: stereo matching of ORB features, a Python port of our C++ computeStereoMatches (and so of ORB-SLAM2).

Uses the extractor of post 04 (orb_common.py in ../post04).
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "post04"))
import cv2
import orb_common as orb

BF = 47.90639384423901           # Camera.bf of EuRoC.yaml
FX = 435.2046959714599           # LEFT.P[0, 0]: focal length of the rectified cameras [px]
BASELINE = BF / FX               # 0.110078 m
MAX_DESCRIPTOR_DISTANCE = 75     # (50 + 100) / 2 in the original
HALF, SHIFT = 5, 5               # 11 x 11 SAD window, slid over -5..+5 pixels of the level
LEVEL_TOLERANCE = 1
ROW_BAND_SCALE = 2.0
OUTLIER_FACTOR = 1.5 * 1.4


# #region candidates
def best_candidate(kp_l, desc_l, kps_r, descs_r, scales, max_disp):
    """Best right keypoint for one left keypoint: same row (band), similar level, x inside the disparity range,
    smallest Hamming distance below 75. Returns (index, distance) or None."""
    u, v, level = kp_l[0], kp_l[1], int(kp_l[2])
    best, best_dist = None, MAX_DESCRIPTOR_DISTANCE
    for j, (ur, vr, lr, _, _) in enumerate(kps_r):
        band = ROW_BAND_SCALE * scales[int(lr)]                       # coarser levels are less precise: wider band
        if not (math.floor(vr - band) <= round(v) <= math.ceil(vr + band)):
            continue
        if abs(int(lr) - level) > LEVEL_TOLERANCE or not (u - max_disp <= ur <= u):
            continue
        dist = orb.hamming(desc_l, descs_r[j])
        if dist < best_dist:                                           # strict: the lowest index wins a tie
            best, best_dist = j, dist
    return None if best is None else (best, best_dist)
# #endregion candidates


# #region sad
def sad_window(left_level, lx, right_level, rx, y):
    """Sum of absolute differences of two 11 x 11 windows, each minus its own centre pixel (brightness offset)."""
    a = left_level[y - HALF:y + HALF + 1, lx - HALF:lx + HALF + 1].astype(np.int32)
    b = right_level[y - HALF:y + HALF + 1, rx - HALF:rx + HALF + 1].astype(np.int32)
    return int(np.abs((a - a[HALF, HALF]) - (b - b[HALF, HALF])).sum())


def refine_sad(left_level, right_level, lx, ly, rx, scale, subpixel=True):
    """Slide the left window over the right level and return (u_right in level-0 pixels, best SAD), or None."""
    h, w = left_level.shape
    if not (HALF <= lx < w - HALF and HALF <= ly < h - HALF and HALF <= rx - SHIFT and rx + SHIFT < w - HALF):
        return None
    sads = [sad_window(left_level, lx, right_level, rx + s, ly) for s in range(-SHIFT, SHIFT + 1)]
    k = int(np.argmin(sads))                                           # first minimum, as the C++ loop
    if k in (0, len(sads) - 1):
        return None                                                    # no neighbour on one side: no parabola
    delta = 0.0
    if subpixel:
        before, after, best = sads[k - 1], sads[k + 1], sads[k]
        curvature = before + after - 2 * best
        delta = (before - after) / (2 * curvature) if curvature > 0 else 0.0
        if abs(delta) > 1.0:
            return None
    return scale * (rx + (k - SHIFT) + delta), sads[k]
# #endregion sad


# #region match
def compute_stereo_matches(left, right, subpixel=True, outlier_rejection=True):
    """left, right = (pyramid, keypoints, descriptors) from orb.extract. Returns u_right and depth per left
    keypoint (NaN where there is no valid match), plus the SAD and the descriptor distance of every kept match."""
    (pyr_l, kps_l, desc_l), (pyr_r, kps_r, desc_r) = left, right
    scales = [orb.SCALE_FACTOR ** k for k in range(orb.N_LEVELS)]
    max_disp = BF / BASELINE                                           # nothing closer than one baseline
    n = len(kps_l)
    u_right, depth = np.full(n, np.nan), np.full(n, np.nan)
    sad_of, dist_of = np.full(n, np.nan), np.full(n, np.nan)
    for i, kp in enumerate(kps_l):
        cand = best_candidate(kp, desc_l[i], kps_r, desc_r, scales, max_disp)
        if cand is None:
            continue
        j, dist = cand
        level = int(kp[2])
        s = scales[level]
        lx, ly = round(kp[0] / s), round(kp[1] / s)
        rx = round(kps_r[j][0] / s)
        refined = refine_sad(pyr_l[level], pyr_r[level], lx, ly, rx, s, subpixel)
        if refined is None:
            continue
        ur, sad = refined
        disparity = kp[0] - ur
        if not (0.0 <= disparity <= max_disp):
            continue
        if disparity <= 0.0:                                           # a point at infinity: tiny positive disparity
            disparity, ur = 0.01, kp[0] - 0.01
        u_right[i], depth[i], sad_of[i], dist_of[i] = ur, BF / disparity, sad, dist
    if outlier_rejection:
        ok = ~np.isnan(sad_of)
        if ok.any():
            median = np.sort(sad_of[ok])[ok.sum() // 2]                # the upper median, as the C++ code
            bad = ok & (sad_of > OUTLIER_FACTOR * median)
            u_right[bad] = depth[bad] = np.nan
    return u_right, depth, sad_of, dist_of
# #endregion match
