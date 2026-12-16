"""Post 03: the EuRoC stereo calibration, shared by the other scripts.

cam0 is the LEFT camera, cam1 the RIGHT one. Every EuRoC camN/sensor.yaml holds the intrinsics, the
radial-tangential distortion (OpenCV order k1, k2, p1, p2) and T_BS: the pose of the camera in the body frame,
a 4 x 4 matrix that maps a point from camera coordinates to body (IMU) coordinates.
"""
import re
from pathlib import Path

import cv2
import numpy as np


def load_camera(sensor_yaml):
    """K, D, (width, height) and T_BS from an EuRoC camN/sensor.yaml (plain YAML: a regex is enough)."""
    text = Path(sensor_yaml).read_text()

    def floats(key):
        m = re.search(rf"^\s*{key}:\s*\[([^\]]*)\]", text, re.MULTILINE)
        return [float(v) for v in m.group(1).split(",")]

    fu, fv, cu, cv = floats("intrinsics")
    K = np.array([[fu, 0.0, cu], [0.0, fv, cv], [0.0, 0.0, 1.0]])
    D = np.array(floats("distortion_coefficients"))     # k1, k2, p1, p2
    width, height = (int(v) for v in floats("resolution"))
    T_BS = np.array(floats("data")).reshape(4, 4)        # the only "data:" list in the file is T_BS
    return K, D, (width, height), T_BS


def load_pair(mav0):
    """Both cameras of one EuRoC sequence folder (.../mav0)."""
    return load_camera(Path(mav0) / "cam0" / "sensor.yaml"), load_camera(Path(mav0) / "cam1" / "sensor.yaml")


# #region relative
def relative_pose(T_B_c0, T_B_c1):
    """T_c1_c0: maps a point from cam0 (left) coordinates to cam1 (right) coordinates.

    Read right to left: cam0 -> body with T_B_c0, then body -> cam1 with the inverse of T_B_c1.
    """
    return np.linalg.inv(T_B_c1) @ T_B_c0
# #endregion relative


def rotation_angle_deg(R):
    """Angle of the rotation R around its own axis, in degrees."""
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


# #region rectify
def rectify(cam0, cam1):
    """cv2.stereoRectify for the EuRoC pair. Returns R1, R2, P1, P2, Q."""
    (K0, D0, size, T_B_c0), (K1, D1, _, T_B_c1) = cam0, cam1
    T_c1_c0 = relative_pose(T_B_c0, T_B_c1)
    R = T_c1_c0[:3, :3].copy()          # OpenCV wants (R, T) that take a point from camera 1 (our cam0)
    T = T_c1_c0[:3, 3:4].copy()         # to camera 2 (our cam1): x1 = R x0 + T
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K0, D0, K1, D1, size, R, T,
                                                flags=cv2.CALIB_ZERO_DISPARITY,  # same cx in both images
                                                alpha=0)                         # crop: no black borders
    return R1, R2, P1, P2, Q
# #endregion rectify


# #region maps
def rectify_maps(cam, R_rect, P_rect):
    """Backward maps (as in post 02) for one camera: undistort with (K, D), rotate by R_rect, project with P_rect."""
    K, D, size, _ = cam
    return cv2.initUndistortRectifyMap(K, D, R_rect, P_rect[:3, :3], size, cv2.CV_32FC1)
# #endregion maps


def load_orbslam_settings(path):
    """LEFT.R/P, RIGHT.R/P, Camera.bf and ThDepth from an ORB-SLAM2 settings file (OpenCV %YAML:1.0 format)."""
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    out = {key: fs.getNode(key).mat() for key in ("LEFT.R", "LEFT.P", "RIGHT.R", "RIGHT.P")}
    out["Camera.bf"] = fs.getNode("Camera.bf").real()
    out["ThDepth"] = fs.getNode("ThDepth").real()
    fs.release()
    return out


# #region match
def match_rows(img_l, img_r, ideal_l, ideal_r, ratio=0.75, ransac_px=1.0):
    """SIFT matches left -> right, ratio test, then a RANSAC fundamental-matrix filter.

    ideal_l / ideal_r map pixel arrays (N x 2) to distortion-free pinhole pixels of the same image, so that the
    epipolar model holds. The filter fits a general F: it does not assume that matches share a row.
    Returns the inlier pixel positions (N x 2 each) in img_l and img_r.
    """
    sift = cv2.SIFT_create(nfeatures=3000)
    kp_l, des_l = sift.detectAndCompute(img_l, None)
    kp_r, des_r = sift.detectAndCompute(img_r, None)
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des_l, des_r, k=2)
    good = [m for m, n in pairs if m.distance < ratio * n.distance]      # Lowe's ratio test
    pl = np.float64([kp_l[m.queryIdx].pt for m in good])
    pr = np.float64([kp_r[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(0)                                                    # same input, same inliers
    _, inlier = cv2.findFundamentalMat(ideal_l(pl), ideal_r(pr), cv2.FM_RANSAC, ransac_px, 0.999)
    keep = inlier.ravel() == 1
    return pl[keep], pr[keep], len(kp_l), len(kp_r), len(good)
# #endregion match


def undistorter(K, D):
    """Pixel -> distortion-free pixel with the same K (no rotation): used only by the outlier filter."""
    return lambda p: cv2.undistortPoints(p.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
