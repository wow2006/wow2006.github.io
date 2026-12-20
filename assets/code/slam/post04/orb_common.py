"""Posts 04a and 04b: an ORB extractor in Python, shared by the other scripts.

This is a line-for-line port of the algorithm of our C++ extractor (which in turn follows ORB-SLAM2).
Post 04a: scale pyramid -> FAST per grid cell -> quadtree thinning. Post 04b: orientation and the descriptor.
"""
import math
from pathlib import Path

import cv2
import numpy as np

# ORB-SLAM2's EuRoC.yaml values.
N_FEATURES, SCALE_FACTOR, N_LEVELS = 1200, 1.2, 8
INI_TH_FAST, MIN_TH_FAST, CELL = 20, 7, 30
BORDER = 19          # EDGE_THRESHOLD: keep this far from every image edge
FAST_RADIUS = 3      # cv2.FAST needs a full circle of radius 3 around a pixel


def load_rectified(mav0, stamp, settings_yaml, side="LEFT"):
    """One image (side "LEFT" = cam0 or "RIGHT" = cam1) of an EuRoC frame, rectified with the K, D, R, P of that side
    in ORB-SLAM2's EuRoC.yaml (post 03a)."""
    fs = cv2.FileStorage(str(settings_yaml), cv2.FILE_STORAGE_READ)
    K, D, R, P = (fs.getNode(f"{side}.{k}").mat() for k in ("K", "D", "R", "P"))
    fs.release()
    cam = "cam0" if side == "LEFT" else "cam1"
    raw = cv2.imread(str(Path(mav0) / cam / "data" / f"{stamp}.png"), cv2.IMREAD_GRAYSCALE)
    h, w = raw.shape
    map_x, map_y = cv2.initUndistortRectifyMap(K, D, R, P[:3, :3], (w, h), cv2.CV_32FC1)
    return cv2.remap(raw, map_x, map_y, cv2.INTER_LINEAR)


def load_rectified_left(mav0, stamp, settings_yaml):
    return load_rectified(mav0, stamp, settings_yaml, "LEFT")


# #region pyramid
def build_pyramid(image, scale_factor=SCALE_FACTOR, n_levels=N_LEVELS):
    """Level k is the previous level shrunk by 1 / scale_factor (bilinear), so it is scale_factor^k times smaller."""
    pyramid = [image]
    inv_scale = 1.0
    for _ in range(1, n_levels):
        inv_scale /= scale_factor
        size = (round(image.shape[1] * inv_scale), round(image.shape[0] * inv_scale))
        pyramid.append(cv2.resize(pyramid[-1], size, interpolation=cv2.INTER_LINEAR))
    return pyramid
# #endregion pyramid


# #region budgets
def features_per_level(n_features=N_FEATURES, scale_factor=SCALE_FACTOR, n_levels=N_LEVELS):
    """Split n_features over the levels as a geometric series with ratio 1 / scale_factor."""
    ratio = 1.0 / scale_factor
    share = n_features * (1.0 - ratio) / (1.0 - ratio ** n_levels)   # the series sums to n_features
    budgets = []
    for _ in range(n_levels - 1):
        budgets.append(math.floor(share + 0.5))                # std::lround: half away from zero
        share *= ratio
    budgets.append(max(n_features - sum(budgets), 0))                # the last level takes the rest
    return budgets
# #endregion budgets


# #region fast_cell
def fast_in_rect(image, x0, y0, x1, y1, threshold):
    """FAST on one rectangle of the image. Returns (x, y, response) in image coordinates."""
    detector = cv2.FastFeatureDetector_create(threshold, True, cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
    corners = detector.detect(image[y0:y1, x0:x1])                      # non-maximum suppression on
    return [(kp.pt[0] + x0, kp.pt[1] + y0, kp.response) for kp in corners]


def detect_fast_per_cell(image, cell=CELL, ini_th=INI_TH_FAST, min_th=MIN_TH_FAST, border=BORDER):
    """FAST cell by cell. A cell with no corner at ini_th is searched again at min_th."""
    h, w = image.shape
    min_x, min_y, max_x, max_y = border, border, w - border, h - border
    keypoints = []
    for cell_y in range(min_y, max_y, cell):
        for cell_x in range(min_x, max_x, cell):
            own_x1, own_y1 = min(cell_x + cell, max_x), min(cell_y + cell, max_y)
            # Search 3 pixels beyond the cell, so corners on the cell edge are not lost ...
            sx0, sy0 = max(cell_x - FAST_RADIUS, min_x - FAST_RADIUS), max(cell_y - FAST_RADIUS, min_y - FAST_RADIUS)
            sx1, sy1 = min(own_x1 + FAST_RADIUS, max_x + FAST_RADIUS), min(own_y1 + FAST_RADIUS, max_y + FAST_RADIUS)
            corners = fast_in_rect(image, sx0, sy0, sx1, sy1, ini_th)
            if not corners:
                corners = fast_in_rect(image, sx0, sy0, sx1, sy1, min_th)
            # ... but keep only the corners inside the cell itself, so none is reported twice.
            keypoints += [c for c in corners if cell_x <= c[0] < own_x1 and cell_y <= c[1] < own_y1]
    return keypoints
# #endregion fast_cell


# #region quadtree_split
def _is_splittable(node):
    x0, y0, x1, y1, ids = node
    return len(ids) > 1 and (x1 - x0 > 1.0 or y1 - y0 > 1.0)


def _split(node, kps):
    x0, y0, x1, y1, ids = node
    mx, my = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    kids = [[x0, y0, mx, my, []], [mx, y0, x1, my, []], [x0, my, mx, y1, []], [mx, my, x1, y1, []]]
    for i in ids:
        kids[(0 if kps[i][0] < mx else 1) + (0 if kps[i][1] < my else 2)][4].append(i)
    return [k for k in kids if k[4]]                                  # empty quadrants are dropped
# #endregion quadtree_split


# #region quadtree_roots
def distribute_quadtree(kps, region, n_features):
    """Pick at most n_features keypoints spread evenly over region = (x, y, w, h); kps are (x, y, response)."""
    rx, ry, rw, rh = region
    root_count = max(1, round(rw / rh))
    root_w = rw / root_count
    nodes = [[rx + root_w * i, ry, rx + rw if i + 1 == root_count else rx + root_w * (i + 1), ry + rh, []]
             for i in range(root_count)]
    for i, (x, y, _) in enumerate(kps):
        if rx <= x < rx + rw and ry <= y < ry + rh:
            next(n for n in nodes if x < n[2])[4].append(i)
    nodes = [n for n in nodes if n[4]]
    # #endregion quadtree_roots

    # #region quadtree_rounds
    # Phase 1: split every splittable node, round after round, while a whole round still fits in the budget.
    while len(nodes) < n_features:
        n_expand = sum(_is_splittable(n) for n in nodes)
        if n_expand == 0 or len(nodes) + 3 * n_expand > n_features:
            break
        nodes = [k for n in nodes for k in (_split(n, kps) if _is_splittable(n) else [n])]

    # Phase 2: fill the rest one split at a time, most crowded node first (stable: ties keep list order).
    while len(nodes) < n_features:
        todo = sorted((i for i, n in enumerate(nodes) if _is_splittable(n)), key=lambda i: -len(nodes[i][4]))
        did_split = False
        for i in todo:
            if len(nodes) >= n_features:
                break
            kids = _split(nodes[i], kps)
            if len(nodes) + len(kids) - 1 > n_features:
                continue
            did_split = True
            nodes[i] = kids[0]
            nodes += kids[1:]
        if not did_split:
            break
    # #endregion quadtree_rounds

    # #region quadtree_pick
    # One keypoint per node: the strongest one (the earlier one on a tie).
    chosen = [max(n[4], key=lambda i: (kps[i][2], -i)) for n in nodes]
    chosen = [kps[i] for i in chosen]
    if len(chosen) > n_features:                                       # more roots than budget (never on EuRoC)
        chosen = sorted(chosen, key=lambda k: -k[2])[:n_features]
    return chosen
# #endregion quadtree_pick


def detect_level(image, budget):
    """FAST corners of one pyramid level, thinned to `budget` keypoints. Returns (all_corners, kept)."""
    corners = detect_fast_per_cell(image)
    h, w = image.shape
    region = (BORDER, BORDER, w - 2 * BORDER, h - 2 * BORDER)
    return corners, (distribute_quadtree(corners, region, budget) if corners else [])


# ---------------------------------------------------------------------------------------------------------
# The description half: orientation and the rBRIEF descriptor (post 04b).
# ---------------------------------------------------------------------------------------------------------
from bit_pattern import BIT_PATTERN_31

HALF_PATCH = 15


# #region umax
def circular_patch_umax():
    """umax[v]: half width of the circular patch in row v. Rows near the diagonal are filled from the columns,
    so that the patch is symmetric under u <-> v (the same construction as the original ORB-SLAM2)."""
    umax = [0] * (HALF_PATCH + 2)
    vmax = math.floor(HALF_PATCH * math.sqrt(2) / 2 + 1)
    vmin = math.ceil(HALF_PATCH * math.sqrt(2) / 2)
    for v in range(vmax + 1):
        umax[v] = math.floor(math.sqrt(HALF_PATCH ** 2 - v * v) + 0.5)
    v0 = 0
    for v in range(HALF_PATCH, vmin - 1, -1):
        while umax[v0] == umax[v0 + 1]:
            v0 += 1
        umax[v] = v0
        v0 += 1
    return umax[:HALF_PATCH + 1]
# #endregion umax


UMAX = circular_patch_umax()


# #region orientation
def centroid_angle(image, x, y):
    """Orientation in degrees [0, 360): the direction from the patch center to its intensity centroid."""
    cx, cy = int(np.rint(x)), int(np.rint(y))
    m10 = m01 = 0
    for v in range(-HALF_PATCH, HALF_PATCH + 1):
        extent = UMAX[abs(v)]
        row = image[cy + v, cx - extent:cx + extent + 1].astype(np.int64)
        m10 += int((np.arange(-extent, extent + 1) * row).sum())
        m01 += int(v * row.sum())
    return math.degrees(math.atan2(m01, m10)) % 360.0
# #endregion orientation


# #region descriptor
def blur_for_descriptor(level):
    """rBRIEF compares single pixels, so smooth first: 7 x 7 Gaussian, sigma 2."""
    return cv2.GaussianBlur(level, (7, 7), 2.0, borderType=cv2.BORDER_REFLECT_101)


def rbrief(blurred, x, y, angle_deg):
    """256-bit descriptor as 32 bytes. Bit i is 1 if pixel(p1) < pixel(p2) for test i, with the pattern rotated."""
    cx, cy = int(np.rint(x)), int(np.rint(y))
    a = math.radians(angle_deg)
    c, s = np.float32(math.cos(a)), np.float32(math.sin(a))
    px1, py1, px2, py2 = (BIT_PATTERN_31[:, i].astype(np.float32) for i in range(4))
    x1, y1 = cx + np.rint(px1 * c - py1 * s).astype(int), cy + np.rint(px1 * s + py1 * c).astype(int)
    x2, y2 = cx + np.rint(px2 * c - py2 * s).astype(int), cy + np.rint(px2 * s + py2 * c).astype(int)
    bits = blurred[y1, x1] < blurred[y2, x2]
    return np.packbits(bits, bitorder="little")                         # bit i is bit i % 8 of byte i / 8
# #endregion descriptor


# #region hamming
def hamming(a, b):
    """Number of differing bits between two descriptors: XOR, then count the ones."""
    return int(np.unpackbits(a ^ b).sum())
# #endregion hamming


# #region extract
def extract(image):
    """The whole extractor. Returns the sharp pyramid, keypoints as an array with columns
    (x, y, octave, angle, response) in level-0 pixels, and the 32-byte descriptors, one row per keypoint."""
    pyramid = build_pyramid(image)
    rows, descs = [], []
    for level, (img, budget) in enumerate(zip(pyramid, features_per_level())):
        _, kept = detect_level(img, budget)                                        # section 4 and 5
        blurred = blur_for_descriptor(img)                                         # section 7: blur AFTER the angle
        scale = SCALE_FACTOR ** level
        for x, y, response in kept:
            angle = centroid_angle(img, x, y)                                      # on the sharp level
            descs.append(rbrief(blurred, x, y, angle))
            rows.append((x * scale, y * scale, level, angle, response))           # back to level-0 pixels
    return pyramid, np.array(rows), np.array(descs, dtype=np.uint8)
# #endregion extract
