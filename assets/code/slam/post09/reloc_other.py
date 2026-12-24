"""Post 09: relocalize frames of OTHER sequences against the map of V1_01_easy.

V1_02_medium: the same room, another flight (the same Vicon world frame, so the ground truth says where the camera
really is in the map). V2_01_easy: another room, so there is no place in the map that the frames show: every success would
be a false one. The map is the final map of the mapper of post 08 over frames 11 ... 1430 of V1_01_easy.

Run:  python3 reloc_other.py <V1_01 cache> <V1_01>/mav0 <EuRoC.yaml> <ORBvoc.txt> <ORBvoc.npz> <out.pkl> <name=cache,mav0> ...
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np

import reloc_common as rc
from reloc_run import Run, align_to_truth

import bow
from cache_features import load_frame
from mapper import Features
from seq_gt import GroundTruth

cache, mav0, settings, voc_txt, voc_npz, out = sys.argv[1:7]
others = {a.split("=")[0]: a.split("=")[1].split(",") for a in sys.argv[7:]}

vocab = bow.load_orbvoc(voc_txt, voc_npz)
run = Run(cache, mav0, settings, 11, 1420)
t0 = time.time()
for _ in range(1420):
    run.step()
print(f"map built in {time.time() - t0:.0f} s: {len(run.tr.m.kfs)} keyframes, {len(run.tr.m.mps)} points", flush=True)
m = run.tr.m
db = rc.KeyFrameDB(vocab)
db.sync(m)
R_a, t_a = align_to_truth(run)

results = {}
for name, (ocache, omav0) in others.items():
    gt = GroundTruth(omav0, settings)
    stamps = np.load(Path(ocache) / "stamps.npy")
    recs = []
    for n, stamp in enumerate(stamps):
        stamp = int(stamp)
        res = rc.relocalize(m, db, Features(*load_frame(ocache, stamp)), np.random.default_rng(n))
        rec = {"stamp": stamp, "ok": res["ok"], "n_good": res.get("n_good", 0), "cands": res["cands"], "per": res["per"],
               "sharing": res["sharing"], "scored": res["scored"], "t_total": res["t_total"], "kf": res.get("kf"), "T": res.get("T")}
        try:
            T_wc = gt.pose(stamp)                                     # ground truth exists for this frame
            rec["true_center"] = (np.linalg.inv(run.gt0) @ T_wc)[:3, 3]
            rec["true_world_center"] = T_wc[:3, 3]
            if res["ok"]:
                rec["err_gt_m"] = float(np.linalg.norm(R_a @ rc.mc.camera_center(res["T"]) + t_a - rec["true_center"]))
        except Exception as e:                                        # no ground truth within 3 ms of the frame
            rec["no_gt"] = str(e)[:60]
        recs.append(rec)
    results[name] = recs
    ok = sum(r["ok"] for r in recs)
    print(f"{name}: {len(recs)} frames, relocalized {ok}, {time.time() - t0:.0f} s", flush=True)
pickle.dump({"results": results, "n_keyframes": len(m.kfs), "n_points": len(m.mps)}, open(out, "wb"))
