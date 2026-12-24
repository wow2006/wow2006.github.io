"""Post 10: the similarity transform on real EuRoC frames. Pairs of frames far apart in time that the ground truth puts at
the same place ("revisits"), and pairs at different places (negative control). For each pair: match descriptors, take the
3D points from the stereo depth of each frame, run the RANSAC of Sim3Solver and compare the result with the ground truth.

Run:  python3 sim3_real.py <cache> <sequence>/mav0 <EuRoC.yaml> <output.json> [pairs of each kind, default 40]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for post in ("post08", "post07", "post00b", "post01b"):
    sys.path.insert(0, str(HERE.parent / post))
import bow
import mapping_common as mc
from cache_features import load_frame
from seq_gt import GroundTruth
from sim3 import Sim3Ransac, refine_sim3, sim_matrix


# #region match
def match_frames(a, b, ratio=0.75, max_dist=50):
    """Nearest-neighbour matches with the ratio test from frame b to frame a (the BoW matcher of post 07d without the
    vocabulary node restriction), both with a stereo depth. Returns index pairs (ia, ib) and the 3D points of both frames
    in their own camera frame."""
    ka, da, ura, za = a
    kb, db, urb, zb = b
    ia, ib = np.flatnonzero(~np.isnan(za)), np.flatnonzero(~np.isnan(zb))
    dist = bow.hamming_matrix(db[ib], da[ia])                    # (nb, na)
    order = np.argsort(dist, axis=1)[:, :2]
    best, second = (np.take_along_axis(dist, order[:, :1], 1)[:, 0], np.take_along_axis(dist, order[:, 1:2], 1)[:, 0])
    good = (best <= max_dist) & (best < ratio * second)
    pa, pb = ia[order[good, 0]], ib[good]
    _, unique = np.unique(pa, return_index=True)                 # one keypoint of a is used at most once
    pa, pb = pa[unique], pb[unique]
    return pa, pb


def unproject(k, z):
    return np.c_[(k[:, 0] - mc.CX) * z / mc.FX, (k[:, 1] - mc.CY) * z / mc.FY, z]
# #endregion match


def rot_error_deg(R_est, R_true):
    return float(np.degrees(np.arccos(np.clip((np.trace(R_est @ R_true.T) - 1) / 2, -1, 1))))


# #region pair
def run_pair(cache, gt, stamp1, stamp2, rng, fix_scale=True):
    """Sim3 from frame 2 to frame 1 with the RANSAC of the original; errors against the ground truth."""
    f1, f2 = load_frame(cache, stamp1), load_frame(cache, stamp2)
    p1, p2 = match_frames(f1, f2)                                # frame 1 = a, frame 2 = b
    pa, pb = p1, p2
    X1, X2 = unproject(f1[0][pa], f1[3][pa]), unproject(f2[0][pb], f2[3][pb])
    sig1, sig2 = mc.SIGMA2[f1[0][pa, 2].astype(int)], mc.SIGMA2[f2[0][pb, 2].astype(int)]
    out = {"matches": int(len(pa)), "inliers": 0, "iterations": 0, "found": False}
    if len(pa) < 20:
        return out
    solver = Sim3Ransac(X1, X2, f1[0][pa, :2], f2[0][pb, :2], sig1, sig2, mc.K, fix_scale, rng)
    result, no_more = None, False
    while result is None and not no_more:
        result, no_more = solver.iterate(5)
    out["iterations"] = solver.done
    if result is None:
        out["best_inliers"] = solver.best_inliers
        return out
    s, R, t, mask = result
    T_true = gt.relative(stamp1, stamp2)                          # maps a point of camera 2 into camera 1
    out.update(found=True, inliers=int(mask.sum()), scale=float(s),
               rot_err_deg=rot_error_deg(R, T_true[:3, :3]), trans_err_m=float(np.linalg.norm(t - T_true[:3, 3])),
               true_distance_m=float(np.linalg.norm(T_true[:3, 3])))
    # refinement with all matches (OptimizeSim3): the RANSAC pose is only the start
    (s2, R2, t2), inl, n_in = refine_sim3(X1, X2, f1[0][pa, :2], f2[0][pb, :2], sig1, sig2, mc.K, (s, R, t), fix_scale)
    out.update(refined_inliers=n_in, refined_rot_err_deg=rot_error_deg(R2, T_true[:3, :3]),
               refined_trans_err_m=float(np.linalg.norm(t2 - T_true[:3, 3])), refined_scale=float(s2))
    return out
# #endregion pair


def pick_pairs(stamps, gt, rng, min_gap=150, n_each=20):
    """Revisits (>= min_gap frames apart, <= 1.0 m and <= 40 degrees apart by the ground truth) and non-revisits (> 3 m)."""
    valid = np.zeros(len(stamps), bool)                              # the ground truth starts a little after the images
    poses = np.tile(np.eye(4), (len(stamps), 1, 1))
    for k, s in enumerate(stamps):
        try:
            poses[k], valid[k] = gt.pose(int(s)), True
        except IndexError:
            pass
    c, z = poses[:, :3, 3], poses[:, :3, 2]
    rev, far = [], []
    for _ in range(200000):
        i, j = rng.integers(0, len(stamps), 2)
        if j - i < min_gap or not (valid[i] and valid[j]):
            continue
        d, ang = np.linalg.norm(c[i] - c[j]), np.degrees(np.arccos(np.clip(z[i] @ z[j], -1, 1)))
        if d < 1.0 and ang < 40 and len(rev) < n_each:
            rev.append((int(i), int(j), d, ang))
        elif d > 3.0 and len(far) < n_each:
            far.append((int(i), int(j), d, ang))
        if len(rev) >= n_each and len(far) >= n_each:
            break
    return sorted(rev, key=lambda r: r[2]), far


if __name__ == "__main__":
    cache, mav0, settings, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    stamps = np.load(cache / "stamps.npy")
    gt = GroundTruth(mav0, settings)
    rng = np.random.default_rng(10)
    rev, far = pick_pairs(stamps, gt, rng, n_each=int(sys.argv[5]) if len(sys.argv) > 5 else 40)
    rows = []
    for kind, pairs in (("revisit", rev), ("elsewhere", far)):
        for i, j, d, ang in pairs:
            r = run_pair(cache, gt, int(stamps[i]), int(stamps[j]), rng)
            r.update(kind=kind, i=i, j=j, distance_m=float(d), angle_deg=float(ang))
            free = run_pair(cache, gt, int(stamps[i]), int(stamps[j]), rng, fix_scale=False)
            r["scale_free"] = free.get("scale")
            rows.append(r)
            print(kind, i, j, f"{d:.2f} m {ang:.0f} deg", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                                                           if k in ("matches", "inliers", "found", "rot_err_deg", "trans_err_m", "refined_inliers", "refined_rot_err_deg", "refined_trans_err_m", "scale", "scale_free")}, flush=True)
    out.write_text(json.dumps(rows))

    # #region summary
    for kind in ("revisit", "elsewhere"):
        sel = [r for r in rows if r["kind"] == kind]
        found = [r for r in sel if r["found"]]
        print(f"{kind}: {len(sel)} pairs, matches median {np.median([r['matches'] for r in sel]):.0f} "
              f"(min {min(r['matches'] for r in sel)}, max {max(r['matches'] for r in sel)}); >= 20 matches: {sum(r['matches'] >= 20 for r in sel)}; "
              f"RANSAC found a Sim3: {len(found)}")
        if found:
            for tag, rk, tk in (("RANSAC only", "rot_err_deg", "trans_err_m"), ("refined", "refined_rot_err_deg", "refined_trans_err_m")):
                print(f"   {tag}: rotation error median {np.median([r[rk] for r in found]):.2f} deg (max {max(r[rk] for r in found):.2f}), "
                      f"translation error median {1000 * np.median([r[tk] for r in found]):.0f} mm (max {1000 * max(r[tk] for r in found):.0f}); "
                      f"refined inliers median {np.median([r['refined_inliers'] for r in found]):.0f}; refined >= 20: {sum(r['refined_inliers'] >= 20 for r in found)}")
            print(f"   free scale of the 3-point samples: median {np.median([r["scale_free"] for r in found if r["scale_free"]]):.3f}, "
                  f"range {min(r['scale_free'] for r in found if r['scale_free']):.3f} to {max(r['scale_free'] for r in found if r['scale_free']):.3f}")
    # #endregion summary
