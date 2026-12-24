"""Post 09: the figures and the numbers of the tables (from the runs of reloc_events.py, reloc_other.py and
reloc_early_map.py, and one relocalization re-run in detail).

Run:  python3 reloc_figures.py <cache> <sequence>/mav0 <EuRoC.yaml> <ORBvoc.txt> <ORBvoc.npz> <run_dir> <figure_dir>
      <run_dir> holds events.pkl, other.pkl, early300.pkl, early600.pkl
"""
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import reloc_common as rc
from reloc_run import Run

import bow
import orb_common as orb

cache, mav0, settings, voc_txt, voc_npz, runs, figs = sys.argv[1:8]
RUNS, FIGS = Path(runs), Path(figs)
FIGS.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, RED, GREEN, GREY, PURPLE = "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#7f7f7f", "#9467bd"
EVENT, GAP = 530, 30                                         # the attempt shown in detail

ev = pickle.load(open(RUNS / "events.pkl", "rb"))
A, GAPS = ev["attempts"], ev["gaps"]


# --- 1. the tables ---------------------------------------------------------------------------------------------------------------
# #region tables
def correct(a):
    return a["ok"] and a["err_online_m"] < 0.10 and a["err_online_deg"] < 5.0


print("gap | attempts | a keyframe near | relocalized | correct | wrong | relocalized with none near | ... of which correct")
for g in GAPS:
    s = [a for a in A if a["gap"] == g]
    near = [a for a in s if a["map_near"] > 0]
    ok = [a for a in s if a["ok"]]
    print(f"{g:3d} | {len(s)} | {len(near)} | {len(ok)} | {sum(correct(a) for a in ok)} | {sum(not correct(a) for a in ok)} | "
          f"{sum(a['map_near'] == 0 for a in ok)} | {sum(correct(a) for a in ok if a['map_near'] == 0)}")
    n_ok = sum(a["ok"] for a in near)
    print(f"      with a keyframe near: relocalized {n_ok} of {len(near)} ({100 * n_ok / len(near):.0f} %); "
          f"a candidate near the query: {sum(len(a['cands_near']) > 0 for a in near)}; "
          f"relocalized although no candidate is near: {sum(a['ok'] and not a['cands_near'] for a in s)}")
    retry = [a["later"]["extra"] for a in s if not a["ok"] and "later" in a]
    never = sum(1 for a in s if not a["ok"] and "later" not in a)
    print(f"      first try failed {sum(not a['ok'] for a in s)}: relocalized after {len(retry)} more frames "
          f"(median {np.median(retry) if retry else float('nan'):.0f}, max {max(retry) if retry else 0}); never (300 frames or the end): {never}")
ok = [a for a in A if a["ok"]]
print(f"all {len(A)} attempts: relocalized {len(ok)}; the wrong ones:",
      [(a["event"], a["gap"], round(a["err_online_m"], 3), round(a["err_online_deg"], 1), a["n_good"]) for a in ok if not correct(a)])
print("error of the correct ones: median %.1f mm, 95th percentile %.1f mm; rotation median %.2f deg; against the ground truth (ATE-aligned) median %.1f mm" % (
    1000 * np.median([a["err_online_m"] for a in ok if correct(a)]), 1000 * np.percentile([a["err_online_m"] for a in ok if correct(a)], 95),
    np.median([a["err_online_deg"] for a in ok if correct(a)]), 1000 * np.median([a["err_gt_m"] for a in ok if correct(a)])))
print("candidates per attempt:", sorted(Counter(len(a["cands"]) for a in A).items()),
      "| keyframes in the map (median) %.0f, sharing a word %.0f, scored %.0f" % (
          np.median([a["n_keyframes"] for a in A]), np.median([a["sharing"] for a in A]), np.median([a["scored"] for a in A])))
print("winner position in the candidate list:", sorted(Counter(a["cands"].index(a["kf"]) for a in ok).items()))
won = [a["per"][a["kf"]] for a in ok]
print("RANSAC iterations of the winner: median %.0f, max %d; BoW matches median %.0f; PnP inliers median %.0f" % (
    np.median([w["ransac_iterations"] for w in won]), max(w["ransac_iterations"] for w in won),
    np.median([w["bow_matches"] for w in won]), np.median([w["pnp_inliers"] for w in won])))
print("path to 50: after the first optimization %d, after the search with window 10 %d (second search needed: %d)" % (
    sum("added_1" not in w for w in won), sum("added_1" in w for w in won), sum("added_2" in w for w in won)))
print("final inliers of the successes: median %.0f, min %d" % (np.median([a["n_good"] for a in ok]), min(a["n_good"] for a in ok)))
fails = [a for a in A if not a["ok"]]
why = Counter()
for a in fails:
    if not a["cands"]:
        why["no candidate"] += 1
    elif all(p.get("bow_matches", 0) < 15 for p in a["per"].values()):
        why["every candidate has under 15 BoW matches"] += 1
    elif not any(p.get("ransac_ok") for p in a["per"].values()):
        why["RANSAC finds no pose"] += 1
    else:
        why["too few inliers after the optimization"] += 1
print("why the", len(fails), "attempts failed:", dict(why))
t = np.array([[a["t_candidates"], a["t_bow_match"], a["t_pnp"], a["t_total"]] for a in A]) * 1000
print("Python time [ms]: candidates %.1f, BoW matching %.1f, RANSAC + optimization %.1f, total median %.1f, 95th percentile %.1f, max %.1f" % (
    np.median(t[:, 0]), np.median(t[:, 1]), np.median(t[:, 2]), np.median(t[:, 3]), np.percentile(t[:, 3], 95), t[:, 3].max()))
# #endregion tables

# --- 2. other sequences ----------------------------------------------------------------------------------------------------------
# #region other
other = pickle.load(open(RUNS / "other.pkl", "rb"))
print(f"map of V1_01_easy: {other['n_keyframes']} keyframes, {other['n_points']} points")
for name, recs in other["results"].items():
    ok = [r for r in recs if r["ok"]]
    funnel = (len(recs), sum(1 for r in recs if r["cands"]),
              sum(1 for r in recs if any(p.get("bow_matches", 0) >= 15 for p in r["per"].values())),
              sum(1 for r in recs if any(p.get("ransac_ok") for p in r["per"].values())), len(ok))
    print(f"{name}: frames {funnel[0]}, with a candidate {funnel[1]}, with >= 15 BoW matches {funnel[2]}, RANSAC pose {funnel[3]}, relocalized {funnel[4]}")
    g = [r for r in ok if "true_world_center" in r]
    if g:
        c = np.array([rc.mc.camera_center(r["T"]) for r in g])
        w = np.array([r["true_world_center"] for r in g])
        e = np.abs(np.linalg.norm(c[:, None] - c[None], axis=2) - np.linalg.norm(w[:, None] - w[None], axis=2))[np.triu_indices(len(g), 1)]
        print(f"   {len(g)} relocalized frames with a ground truth: distances between their positions differ from the ground truth by "
              f"median {1000 * np.median(e):.0f} mm, 90th percentile {1000 * np.percentile(e, 90):.0f} mm, {100 * np.mean(e < 0.1):.0f} % within 10 cm")
    errs = [r["err_gt_m"] for r in ok if "err_gt_m" in r]
    if name.startswith("V1") and errs:
        print(f"   error against the ground truth in the map frame: median {1000 * np.median(errs):.0f} mm, within 10 cm {100 * np.mean(np.array(errs) < 0.1):.0f} %, worst {max(errs):.2f} m")
# #endregion other

# --- 3. a place the map does not have ----------------------------------------------------------------------------------------------
# #region early
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
for n0, col in ((300, BLUE), (600, ORANGE)):
    d = pickle.load(open(RUNS / f"early{n0}.pkl", "rb"))["recs"]
    ok = np.array([r["ok"] for r in d])
    good = np.array([r["ok"] and r["err_online_m"] < 0.1 and r["err_online_deg"] < 5 for r in d])
    dist = np.array([r["min_dist"] for r in d])
    near = np.array([r["map_near"] > 0 for r in d])
    print(f"map after {n0} frames: {len(d)} queries; keyframe near (1 m, 60 deg): {near.sum()}, relocalized {ok[near].sum()} ({100 * ok[near].mean():.0f} %); "
          f"none near: {(~near).sum()}, relocalized {ok[~near].sum()}, of those correct {good[~near].sum()}; "
          f"nearest keyframe over 2 m: {(dist > 2).sum()}, relocalized {ok[dist > 2].sum()}; wrong poses accepted: {(ok & ~good).sum()}")
    for r in d:
        if r["ok"] and not (r["err_online_m"] < 0.1 and r["err_online_deg"] < 5):
            print(f"    wrong: query {r['query']}, nearest keyframe {r['min_dist']:.2f} m, inliers {r['n_good']}, error {r['err_online_m']:.2f} m, {r['err_online_deg']:.1f} deg")
    edges = [0, 0.5, 1, 1.5, 2, 3, 6]
    mid, rate, cnt = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (dist >= lo) & (dist < hi)
        if s.sum() >= 3:
            mid.append(f"{lo}-{hi}")
            rate.append(100 * ok[s].mean())
            cnt.append(int(s.sum()))
    axs[0].plot(range(len(mid)), rate, "o-", color=col, label=f"map of the first {n0} frames")
    for x, (y, c) in enumerate(zip(rate, cnt)):
        axs[0].annotate(str(c), (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color=col)
    axs[0].set_xticks(range(len(mid)), mid)
axs[0].set_xlabel("distance from the query to the nearest keyframe [m]")
axs[0].set_ylabel("queries relocalized [%]")
axs[0].set_ylim(-5, 105)
axs[0].legend(fontsize=8)
axs[0].set_title("success against distance to the map (counts above)")
# inliers of every accepted and every failed attempt, by whether a keyframe is near
rng = np.random.default_rng(0)
for k, (label, c) in enumerate((("a keyframe within 1 m, 60 deg", GREEN), ("none", RED))):
    vals = []
    for n0 in (300, 600):
        d = pickle.load(open(RUNS / f"early{n0}.pkl", "rb"))["recs"]
        for r in d:
            if (r["map_near"] > 0) == (k == 0):
                best = max([p.get("n_good_3", p.get("n_good_2", p.get("n_good_1", p.get("pnp_inliers", 0)))) for p in r["per"].values()] or [0])
                vals.append(best)
    axs[1].hist(vals, bins=np.arange(0, 210, 10), alpha=0.6, color=c, label=label)
axs[1].axvline(50, color=GREY, ls="--")
axs[1].set_xlabel("inliers of the best candidate after the optimization (0 = no pose)")
axs[1].set_ylabel("queries")
axs[1].set_yscale("log")
axs[1].legend(fontsize=8)
axs[1].set_title("the 50-inlier limit")
fig.tight_layout()
fig.savefig(FIGS / "new_place.png", dpi=140)
# #endregion early

# --- 4. the summary figure ---------------------------------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
labels, parts = [], {k: [] for k in ("correct", "wrong", "failed, keyframe near", "failed, none near")}
for g in GAPS:
    s = [a for a in A if a["gap"] == g]
    labels.append(f"{g} frames\n({g / 10:.0f} s)")
    parts["correct"].append(sum(correct(a) for a in s))
    parts["wrong"].append(sum(a["ok"] and not correct(a) for a in s))
    parts["failed, keyframe near"].append(sum(not a["ok"] and a["map_near"] > 0 for a in s))
    parts["failed, none near"].append(sum(not a["ok"] and a["map_near"] == 0 for a in s))
bottom = np.zeros(len(GAPS))
for (k, v), c in zip(parts.items(), (GREEN, RED, ORANGE, GREY)):
    axs[0].bar(labels, v, bottom=bottom, color=c, label=k)
    bottom += np.array(v)
axs[0].set_ylabel("attempts")
axs[0].set_title("first frame after the gap")
axs[0].set_ylim(0, 1.45 * max(bottom))
axs[0].legend(fontsize=7, loc="upper center", ncol=2)
ok = [a for a in A if a["ok"]]
for path, col, lab in ((lambda w: "added_1" not in w, BLUE, "50 reached by PnP + optimization"), (lambda w: "added_1" in w, ORANGE, "needed the search by projection")):
    axs[1].hist([a["n_good"] for a in ok if path(a["per"][a["kf"]])], bins=np.arange(40, 260, 10), color=col, alpha=0.75, label=lab)
axs[1].axvline(50, color=GREY, ls="--")
axs[1].set_xlabel("inliers of the accepted pose")
axs[1].set_ylabel("attempts")
axs[1].legend(fontsize=8)
axs[1].set_title("the accepted poses")
err = np.array([a["err_online_m"] for a in ok]) * 1000
axs[2].hist(err[err < 100], bins=np.arange(0, 105, 5), color=BLUE)
axs[2].set_xlabel("position error vs the tracker's pose [mm] (over 100: %d)" % (err >= 100).sum())
axs[2].set_ylabel("attempts")
axs[2].set_title("how exact")
fig.tight_layout()
fig.savefig(FIGS / "reloc_results.png", dpi=140)

# --- 5. one relocalization in detail: the map at frame EVENT, the query EVENT + GAP ---------------------------------------------------
vocab = bow.load_orbvoc(voc_txt, voc_npz)
run = Run(cache, mav0, settings, 11, 1420)
for _ in range(EVENT + 1):
    run.step()
m = run.tr.m
db = rc.KeyFrameDB(vocab)
db.sync(m)
q = EVENT + GAP
feat = run.features(q)
res = rc.relocalize(m, db, feat, np.random.default_rng(1000 * EVENT + GAP))
kf = m.kfs[res["kf"]]
print(f"detail: event {EVENT}, query frame {q}; {len(m.kfs)} keyframes, {res['sharing']} share a word, max shared {max(res['shared'].values())}, "
      f"{res['scored']} scored, {res['groups']} groups, candidates {res['cands']}; winner {res['kf']}: {res['per'][res['kf']]}")
print(f"images: query frame stamp {int(run.stamps[q])}, keyframe {kf.id} stamp {kf.stamp}; keyframe is {run.near(run.stamps[q], kf.stamp)[0]:.2f} m and {run.near(run.stamps[q], kf.stamp)[1]:.0f} deg from the query")
ids = sorted(m.kfs)
shared = np.array([res["shared"].get(k, 0) for k in ids])
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
axs[0].bar(range(len(ids)), shared, color=GREY)
axs[0].axhline(0.8 * shared.max(), color=RED, ls="--")
axs[0].text(0.3, 0.8 * shared.max() + 0.3, "0.8 x the largest count", color=RED, fontsize=8)
axs[0].set_xlabel("keyframe (oldest left)")
axs[0].set_ylabel("words shared with the query")
axs[0].set_title(f"{res['sharing']} keyframes share a word; {res['scored']} pass the limit")
sc = [(k, res["score"][k]) for k in ids if k in res["score"]]
axs[1].bar([ids.index(k) for k, _ in sc], [s for _, s in sc], color=BLUE)
axs[1].set_xlim(-1, len(ids))
axs[1].set_xlabel("keyframe (oldest left)")
axs[1].set_ylabel("BoW score of the scored ones")
axs[1].set_title("scores")
acc = {b: a for a, b in res["groups_acc"]}
axs[2].bar([ids.index(b) for b in acc], list(acc.values()), color=ORANGE)
axs[2].axhline(0.75 * res["best_acc"], color=RED, ls="--")
axs[2].set_xlim(-1, len(ids))
axs[2].set_xlabel("best keyframe of each group")
axs[2].set_ylabel("accumulated score")
axs[2].set_title("groups: %d candidate" % len(res["cands"]) + ("s" if len(res["cands"]) != 1 else ""))
fig.tight_layout()
fig.savefig(FIGS / "candidates.png", dpi=140)

# the matches
q_direct = res["q_direct"]
matches = rc.search_by_bow(kf, db.direct[kf.id], feat, q_direct)
img_q = orb.load_rectified(mav0, str(int(run.stamps[q])), settings, "LEFT")
img_k = orb.load_rectified(mav0, str(int(kf.stamp)), settings, "LEFT")
H, W = img_q.shape[:2]
canvas = np.hstack([img_k, img_q])
fig, ax = plt.subplots(figsize=(11, 3.7))
ax.imshow(canvas, cmap="gray")
final = res["frame_mp"]
kept = set()
for i, j in matches:
    good = final[j] == kf.mp[i]
    kept.add(j) if good else None
    ax.plot([kf.f.kps[i, 0], feat.kps[j, 0] + W], [kf.f.kps[i, 1], feat.kps[j, 1]], "-", color=GREEN if good else RED, lw=0.7)
extra = [j for j in np.flatnonzero(final >= 0) if j not in kept]
ax.plot(feat.kps[extra, 0] + W, feat.kps[extra, 1], ".", color=ORANGE, ms=2.5)
ax.axis("off")
ax.set_title(f"keyframe {kf.id} (left) and the lost frame (right): {len(matches)} BoW matches, {len(kept)} kept (green), "
             f"{len(matches) - len(kept)} dropped (red); orange: {len(extra)} points found later by projection", fontsize=8)
fig.tight_layout()
fig.savefig(FIGS / "bow_matches.png", dpi=140)
