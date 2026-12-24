"""Post 07: the test sequence (cached features and ground-truth poses) and the ground truth of "same place"."""
import sys
from pathlib import Path

import numpy as np

import bow
from cache_features import load_frame
from seq_gt import GroundTruth

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "post00b"))
import euroc

FPS = 10                                    # the test frames are every 2nd camera frame: 10 per second
MIN_AGE = 10 * FPS                          # a revisit is a frame at least 10 s older than the query
MAX_DIST, MAX_ANGLE = 0.5, 40.0             # same place: closer than 0.5 m and an optical axis within 40 degrees
NEAR_DIST, NEAR_ANGLE = 1.0, 60.0           # "near" is the grey zone: still shares most of its view with the query


class TestSequence:
    """Frames of a sequence that have a ground-truth pose: keypoints, descriptors, pose of the rectified left camera."""

    def __init__(self, cache, mav0, settings):
        self.cache, self.mav0 = Path(cache), Path(mav0)
        stamps = np.load(self.cache / "stamps.npy")
        gt = GroundTruth(mav0, settings)
        has_gt, _ = euroc.associate(stamps, gt.t, 3_000_000)
        self.n_dropped = len(stamps) - len(has_gt)               # the first frames: Vicon does not track yet
        self.stamps = stamps[has_gt]
        self.T = np.array([gt.pose(s) for s in self.stamps])     # T_world_camera
        self.pos, self.axis = self.T[:, :3, 3], self.T[:, :3, 2]  # camera position and optical axis in the world
        frames = [load_frame(self.cache, int(s)) for s in self.stamps]
        self.kps = [f[0] for f in frames]
        self.descs = [f[1] for f in frames]
        self.n = len(self.stamps)
        dist = np.linalg.norm(self.pos[:, None] - self.pos[None], axis=2)
        angle = np.degrees(np.arccos(np.clip(self.axis @ self.axis.T, -1, 1)))
        self.dist, self.angle = dist, angle
        # #region truth
        self.same = (dist < MAX_DIST) & (angle < MAX_ANGLE)      # same[i, j]: frames i and j see about the same place
        self.near = (dist < NEAR_DIST) & (angle < NEAR_ANGLE)    # near[i, j]: same place, or close to it (grey zone)
        # #endregion truth


def bow_vectors(vocab, seq, levels_up=0):
    return [bow.bow_vector(vocab, d, levels_up)[0] for d in seq.descs]


# #region evaluate
def evaluate(seq, vocab, db_step=10):
    """Query every frame against the older frames of a database (every db_step-th frame, at least 10 s old).
    A query is a revisit if a database frame is in the same place (0.5 m, 40 degrees), a no-revisit if none is even
    near (1 m, 60 degrees); the queries in between are left out of the counts. A candidate is right if it is near."""
    n = seq.n
    bows = bow_vectors(vocab, seq)
    db = bow.Database()
    best_score, best_id, ranked = np.zeros(n), np.full(n, -1), []
    revisit, no_revisit, correct, top3 = (np.zeros(n, bool) for _ in range(4))
    stats = []
    # #region loop
    for i in range(n):
        j = i - MIN_AGE
        if j >= 0 and j % db_step == 0:                           # the database grows with the sequence
            db.add(j, bows[j])
        old = np.arange(0, i - MIN_AGE + 1, db_step)
        revisit[i] = len(old) > 0 and seq.same[i, old].any()
        no_revisit[i] = len(old) == 0 or not seq.near[i, old].any()
        result = db.query(bows[i], stats=stats)
        ranked.append(result)
        if result:
            best_score[i], best_id[i] = result[0][0], result[0][1]
            correct[i] = seq.near[i, best_id[i]]
            top3[i] = any(seq.near[i, r[1]] for r in result[:3])
    # #endregion loop
    return dict(bows=bows, db=db, score=best_score, best=best_id, ranked=ranked, revisit=revisit, no_revisit=no_revisit,
                correct=correct, top3=top3, stats=np.array(stats))
# #endregion evaluate
