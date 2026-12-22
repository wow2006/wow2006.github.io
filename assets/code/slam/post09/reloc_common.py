"""Post 09: relocalization. After tracking is lost, find the camera pose again from one frame, using the BoW database.

Pipeline (ORB-SLAM2's Tracking::Relocalization, in simplified form):
  1. BoW candidates: the past keyframes with the highest BoW score.
  2. For each candidate: match the descriptors of the query to the candidate's keypoints (they have a 3D position
     from stereo depth), then solve PnP with RANSAC.
  3. The first candidate with enough inliers gives the pose.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
for post in ("post07", "post06", "post04", "post05"):
    sys.path.insert(0, str(HERE.parent / post))
import bow
from track_common import FX, FY, CX, CY

K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])


# #region match
def match_descriptors(desc_q, desc_c, ratio=0.75, max_dist=100):
    """Nearest neighbour of each query descriptor among the candidate's, kept if it passes the ratio test
    (best < 0.75 * second best) and is at most 100 bits away. Returns (query index, candidate index) pairs."""
    d = bow.hamming_matrix(desc_q, desc_c)
    two = np.partition(d, 1, axis=1)[:, :2]
    best = d.argmin(axis=1)
    ok = (d[np.arange(len(d)), best] <= max_dist) & (two[:, 0] < ratio * two[:, 1])
    return np.flatnonzero(ok), best[ok]
# #endregion match


# #region pnp
def relocalize_against(query, cand, min_inliers=50):
    """Pose of the query camera relative to the candidate keyframe: T_q_c (candidate camera -> query camera).
    query / cand = (kps, desc, u_right, depth). Returns (T, n_matches, n_inliers) or None."""
    kq, dq = query[0], query[1]
    kc, dc, _, depth_c = cand
    has_depth = ~np.isnan(depth_c)
    idx_c = np.flatnonzero(has_depth)
    qi, ci = match_descriptors(dq, dc[idx_c])
    if len(qi) < 15:                                           # ORB-SLAM2 also needs 15 matches to try PnP
        return None
    ci = idx_c[ci]
    z = depth_c[ci]
    pts3d = np.stack([(kc[ci, 0] - CX) * z / FX, (kc[ci, 1] - CY) * z / FY, z], axis=1)   # candidate camera frame
    pts2d = kq[qi, :2]
    ok, rvec, tvec, inl = cv2.solvePnPRansac(pts3d, pts2d, K, None, iterationsCount=300, reprojectionError=3.0,
                                             confidence=0.99, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < min_inliers:
        return None
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(pts3d[inl], pts2d[inl], K, None, rvec, tvec)   # refine on the inliers only
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return T, len(qi), len(inl)
# #endregion pnp
