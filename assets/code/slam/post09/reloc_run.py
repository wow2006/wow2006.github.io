"""Post 09: the mapper of post 08 as a generator, a ground truth for the map frame, and the pose error helpers.

`Run` follows the full local-mapping configuration of post 08 over frames `first` ... `first + count - 1` of a cached
sequence (V1_01_easy, every second frame = 10 frames per second) and gives the map after every frame. The map frame is
the camera of the first frame, as in post 08.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for post in ("post08", "post07", "post00b", "post01b"):
    sys.path.insert(0, str(HERE.parent / post))
import bow
import euroc
import mapping_common as mc
from cache_features import load_frame
from mapper import Features
from run_mapper import MODES
from seq_gt import GroundTruth
from tracker import Tracker

NEAR_DIST, NEAR_ANGLE = 1.0, 60.0            # "near" and "same place" of post 07c
SAME_DIST, SAME_ANGLE = 0.5, 40.0


class Run:
    """The sequence, its ground truth and a tracker + mapper that is advanced one frame at a time."""

    def __init__(self, cache, mav0, settings, first, count, mode="full"):
        self.cache = Path(cache)
        self.stamps = np.load(self.cache / "stamps.npy")[first:first + count]
        self.gt = GroundTruth(mav0, settings)
        self.gt0 = self.gt.pose(int(self.stamps[0]))
        self.tr = Tracker(MODES[mode])
        self.next = 0

    def features(self, i):
        return Features(*load_frame(self.cache, int(self.stamps[i])))

    def step(self):
        """Process the next frame; returns its index."""
        i = self.next
        self.tr.step(int(self.stamps[i]), self.features(i))
        self.next += 1
        return i

    # --- ground truth in the map frame (the camera of the first frame) ----------------------------------------------
    def true_pose_world(self, stamp):
        """T_world_camera of the rectified left camera from the ground truth (Vicon world)."""
        return self.gt.pose(int(stamp))

    def true_center(self, stamp):
        """Camera centre in the map frame (the same definition as run_mapper.py)."""
        return (np.linalg.inv(self.gt0) @ self.gt.pose(int(stamp)))[:3, 3]

    def near(self, stamp_a, stamp_b):
        """(distance [m], angle between the optical axes [deg]) of two frames, from the ground truth."""
        a, b = self.gt.pose(int(stamp_a)), self.gt.pose(int(stamp_b))
        d = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
        ang = float(np.degrees(np.arccos(np.clip(a[:3, 2] @ b[:3, 2], -1, 1))))
        return d, ang


# #region errors
def pose_error(T_est, T_ref):
    """Camera-centre distance [m] and rotation angle [deg] between two world -> camera poses of the same frame."""
    c = np.linalg.norm(mc.camera_center(T_est) - mc.camera_center(T_ref))
    cos = (np.trace(T_est[:3, :3] @ T_ref[:3, :3].T) - 1) / 2
    return float(c), float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def align_to_truth(run):
    """The SE(3) alignment of the estimated camera centres to the ground truth (the one of the ATE), over all frames the
    tracker has processed: returns R, t with  truth ~ R @ estimate + t."""
    est = np.array([mc.camera_center(f[1]) for f in run.tr.frames])
    ref = np.array([run.true_center(f[0]) for f in run.tr.frames])
    _, R, t = euroc.umeyama(est, ref)
    return R, t
# #endregion errors
