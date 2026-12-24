"""Post 09: lose the camera on purpose, many times, and relocalize.

The mapper of post 08 runs over V1_01_easy without any gap. Every `step` frames we imagine that tracking was lost at that
frame: nothing is added to the map from then on, and after a gap of G frames (10 = 1 s, 30 = 3 s, 90 = 9 s) the frame
that arrives is relocalized against the map as it was when the camera was lost. Nothing of the map is changed by the
attempt, so the attempts are independent. The no-gap run gives the pose the tracker really had at that frame, and the
ground truth the true place, both to judge the answer.

Run:  python3 reloc_events.py <cache> <sequence>/mav0 <EuRoC.yaml> <ORBvoc.txt> <ORBvoc.npz> <out.pkl> [first=11] [count=1420] [step=10] [gaps=10,30,90]
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np

import reloc_common as rc
from reloc_run import Run, align_to_truth, pose_error, NEAR_ANGLE, NEAR_DIST, SAME_ANGLE, SAME_DIST

import bow

MAX_RETRIES = 300                                                # how many more frames a lost tracker is given

cache, mav0, settings, voc_txt, voc_npz, out = sys.argv[1:7]
first = int(sys.argv[7]) if len(sys.argv) > 7 else 11
count = int(sys.argv[8]) if len(sys.argv) > 8 else 1420
step = int(sys.argv[9]) if len(sys.argv) > 9 else 10
gaps = [int(g) for g in sys.argv[10].split(",")] if len(sys.argv) > 10 else [10, 30, 90]

vocab = bow.load_orbvoc(voc_txt, voc_npz)
run = Run(cache, mav0, settings, first, count)
db = rc.KeyFrameDB(vocab)
attempts = []
t_start = time.time()
for i in range(count):
    run.step()
    if i < 150 or (i - 150) % step or i + min(gaps) >= count:
        continue
    m = run.tr.m
    db.sync(m)
    kf_stamps = {k: kf.stamp for k, kf in m.kfs.items()}
    for g in gaps:
        q = i + g
        if q >= count:
            continue
        stamp = int(run.stamps[q])
        # what the map really has near the query (ground truth)
        dist_ang = {k: run.near(stamp, s) for k, s in kf_stamps.items()}
        near = [k for k, (d, a) in dist_ang.items() if d < NEAR_DIST and a < NEAR_ANGLE]
        same = [k for k, (d, a) in dist_ang.items() if d < SAME_DIST and a < SAME_ANGLE]
        res = rc.relocalize(m, db, run.features(q), np.random.default_rng(1000 * i + g))
        rec = {"event": i, "gap": g, "query": q, "stamp": stamp, "n_keyframes": len(m.kfs),
               "map_near": len(near), "map_same": len(same),
               "cands": res["cands"], "cands_near": [k for k in res["cands"] if k in near],
               "cands_same": [k for k in res["cands"] if k in same],
               "cand_dist": {k: dist_ang[k] for k in res["cands"]},
               "sharing": res["sharing"], "scored": res["scored"], "groups": res["groups"], "per": res["per"],
               "ok": res["ok"], "kf": res.get("kf"), "n_good": res.get("n_good", 0), "T": res.get("T"),
               "t_candidates": res["t_candidates"], "t_bow_match": res["t_bow_match"], "t_pnp": res["t_pnp"],
               "t_total": res["t_total"]}
        # #region retry
        if not res["ok"]:                                          # a lost tracker tries again on every following frame
            for extra in range(1, MAX_RETRIES + 1):
                if q + extra >= count:
                    break
                again = rc.relocalize(m, db, run.features(q + extra), np.random.default_rng(1000 * i + g + extra))
                if again["ok"]:
                    rec["later"] = {"extra": extra, "query": q + extra, "stamp": int(run.stamps[q + extra]), "T": again["T"],
                                    "n_good": again["n_good"], "kf": again["kf"]}
                    break
        # #endregion retry
        attempts.append(rec)
    print(f"event at frame {i}: {len(attempts)} attempts, {time.time() - t_start:.0f} s", flush=True)

# --- the references: the tracker's own pose at that frame, and the ground truth after the ATE alignment ---------------
R_a, t_a = align_to_truth(run)
frames = {f[0]: f for f in run.tr.frames}
for rec in attempts:
    T_ref = frames[rec["stamp"]][1]
    rec["T_ref"] = T_ref
    true_c = run.true_center(rec["stamp"])
    rec["true_center"] = true_c
    if rec["ok"]:
        rec["err_online_m"], rec["err_online_deg"] = pose_error(rec["T"], T_ref)
        rec["err_gt_m"] = float(np.linalg.norm(R_a @ rc.mc.camera_center(rec["T"]) + t_a - true_c))
        rec["kf_near"] = rec["kf"] in rec["cands_near"]
    if "later" in rec:
        later = rec["later"]
        later["err_online_m"], later["err_online_deg"] = pose_error(later["T"], frames[later["stamp"]][1])
        later["err_gt_m"] = float(np.linalg.norm(R_a @ rc.mc.camera_center(later["T"]) + t_a - run.true_center(later["stamp"])))
pickle.dump({"attempts": attempts, "gaps": gaps, "first": first, "count": count, "ate_align": (R_a, t_a),
             "wall_s": time.time() - t_start}, open(out, "wb"))
print("done", len(attempts), "attempts,", f"{time.time() - t_start:.0f} s")
