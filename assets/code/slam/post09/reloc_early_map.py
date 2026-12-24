"""Post 09: a place the map has not seen. The map is what the mapper of post 08 has built after the first N0 frames of
V1_01_easy (the drone has only flown part of the room); every 5th later frame is relocalized against it. The ground truth
says which of them have a keyframe near them (within 1 m and 60 degrees, as in post 07c) and which do not; the pose of
the full run (same map frame, the map is a prefix of it) judges the answers.

Run:  python3 reloc_early_map.py <cache> <sequence>/mav0 <EuRoC.yaml> <ORBvoc.txt> <ORBvoc.npz> <out.pkl> [N0=300]
"""
import pickle
import sys

import numpy as np

import reloc_common as rc
from reloc_run import Run, align_to_truth, pose_error, NEAR_ANGLE, NEAR_DIST

import bow

cache, mav0, settings, voc_txt, voc_npz, out = sys.argv[1:7]
n0 = int(sys.argv[7]) if len(sys.argv) > 7 else 300
count = 1420
vocab = bow.load_orbvoc(voc_txt, voc_npz)
run = Run(cache, mav0, settings, 11, count)
db = rc.KeyFrameDB(vocab)
recs = []
for i in range(count):
    run.step()
    if i != n0 - 1:
        continue
    m = run.tr.m
    db.sync(m)
    print(f"map after {n0} frames: {len(m.kfs)} keyframes, {len(m.mps)} points", flush=True)
    for q in range(n0 + 5, count, 5):
        stamp = int(run.stamps[q])
        dist_ang = [run.near(stamp, kf.stamp) for kf in m.kfs.values()]
        near = sum(d < NEAR_DIST and a < NEAR_ANGLE for d, a in dist_ang)
        res = rc.relocalize(m, db, run.features(q), np.random.default_rng(q))
        recs.append({"query": q, "stamp": stamp, "map_near": near, "min_dist": min(d for d, _ in dist_ang), "ok": res["ok"],
                     "n_good": res.get("n_good", 0), "T": res.get("T"), "cands": res["cands"], "per": res["per"],
                     "sharing": res["sharing"], "scored": res["scored"]})
frames = {f[0]: f for f in run.tr.frames}
R_a, t_a = align_to_truth(run)
for r in recs:
    if r["ok"]:
        r["err_online_m"], r["err_online_deg"] = pose_error(r["T"], frames[r["stamp"]][1])
        r["err_gt_m"] = float(np.linalg.norm(R_a @ rc.mc.camera_center(r["T"]) + t_a - run.true_center(r["stamp"])))
pickle.dump({"recs": recs, "n0": n0}, open(out, "wb"))
print("done", len(recs))
