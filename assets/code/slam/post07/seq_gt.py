"""Posts 07 to 10: ground-truth pose of the RECTIFIED left camera of an EuRoC sequence (see post 06)."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "post00b"))
import euroc


class GroundTruth:
    def __init__(self, mav0, settings_yaml):
        mav0 = Path(mav0)
        self.t, self.p, self.q = euroc.read_groundtruth(mav0 / "state_groundtruth_estimate0" / "data.csv")
        self.T_BS = euroc.read_t_bs(mav0 / "cam0" / "sensor.yaml")
        fs = cv2.FileStorage(str(settings_yaml), cv2.FILE_STORAGE_READ)
        self.Rr = np.eye(4)
        self.Rr[:3, :3] = fs.getNode("LEFT.R").mat()
        fs.release()

    def pose(self, stamp):
        """T_W_c: rectified left camera -> world, at a camera timestamp [ns]."""
        k = int(euroc.associate(np.array([stamp]), self.t, 3_000_000)[1][0])
        T_WB = euroc.make_pose(euroc.quat_to_rot(*self.q[k]), self.p[k])
        return T_WB @ self.T_BS @ np.linalg.inv(self.Rr)

    def relative(self, stamp_to, stamp_from):
        """T_to_from: maps a point of camera `from` to camera `to` (both rectified)."""
        return np.linalg.inv(self.pose(stamp_to)) @ self.pose(stamp_from)


def pose_error(T_est, T_true):
    """(translation error [m], rotation error [deg]) between two 4 x 4 transforms."""
    E = np.linalg.inv(T_true) @ T_est
    angle = np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1)))
    return float(np.linalg.norm(E[:3, 3])), float(angle)
