"""Post 10: the tables and the figures of a run of run_loop.py (with and without loop closing) against the ground truth.

Run:  python3 loop_analysis.py <sequence>/mav0 <EuRoC.yaml> <noloop.pkl> <loop.pkl> <figure_dir> <name>
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
for post in ("post08", "post07", "post00b", "post01b"):
    sys.path.insert(0, str(HERE.parent / post))
import euroc
from seq_gt import GroundTruth

BLUE, ORANGE, RED, GREEN, GREY, PURPLE = "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#7f7f7f", "#9467bd"
NEAR_DIST, NEAR_ANGLE = 1.5, 60.0                  # "the same place" here: 1.5 m, because the Sim3 of a loop that closed in V1_02 is at 1.26 m


mav0, settings, f_no, f_loop, figs, name = sys.argv[1:7]
mav0 = Path(mav0)
FIGS = Path(figs)
FIGS.mkdir(parents=True, exist_ok=True)
no, lp = pickle.load(open(f_no, "rb")), pickle.load(open(f_loop, "rb"))
gt = GroundTruth(mav0, settings)
stamp_of = lp["kf_stamp"]


def near(a, b):
    """(distance [m], angle [deg]) between the cameras of two keyframe ids, from the ground truth."""
    pa, pb = gt.pose(int(stamp_of[a])), gt.pose(int(stamp_of[b]))
    return float(np.linalg.norm(pa[:3, 3] - pb[:3, 3])), float(np.degrees(np.arccos(np.clip(pa[:3, 2] @ pb[:3, 2], -1, 1))))


def is_near(a, b):
    d, ang = near(a, b)
    return d <= NEAR_DIST and ang <= NEAR_ANGLE


def rot_err(R, Rt):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rt.T) - 1) / 2, -1, 1))))


# --- 1. the funnel ---------------------------------------------------------------------------------------------------------
# #region funnel
ev = lp["events"]
queries = [e for e in ev if e["ran"]]
with_c = [e for e in queries if e["candidates"]]
consistent = [e for e in queries if e["consistent"]]
attempted = [e for e in consistent if any(a["bow_matches"] >= 20 for a in e["attempts"])]
ransac_ok = [e for e in consistent if any(a.get("ransac_inliers") for a in e["attempts"])]
print(f"{name}: {lp['keyframes_final']} keyframes at the end ({len(ev)} created), {len(queries)} loop queries "
      f"(not in the 10 after a loop or at the start)")
print(f"  queries with a candidate: {len(with_c)}; with a consistent candidate (3 keyframes in a row): {len(consistent)}; "
      f"with a candidate that has 20 BoW matches: {len(attempted)}; RANSAC gave a Sim3 for: {len(ransac_ok)}; loops closed: {len(lp['loops'])}")
n_c = sum(len(e["candidates"]) for e in queries)
near_c = sum(is_near(e["kf"], c) for e in queries for c in e["candidates"])
n_k = sum(len(e["consistent"]) for e in queries)
near_k = sum(is_near(e["kf"], c) for e in queries for c in e["consistent"])
print(f"  candidates: {n_c} ({near_c} at the same place by the ground truth: <= {NEAR_DIST} m, <= {NEAR_ANGLE} deg); "
      f"consistent candidates: {n_k} ({near_k} at the same place)")
att = [(e, a) for e in consistent for a in e["attempts"]]
for label, sel in (("same place", [x for x in att if is_near(x[0]["kf"], x[1]["cand"])]),
                   ("another place", [x for x in att if not is_near(x[0]["kf"], x[1]["cand"])])):
    b = np.array([a["bow_matches"] for _, a in sel]) if sel else np.zeros(1)
    print(f"  attempts at a {label}: {len(sel)}; BoW matches median {np.median(b):.0f}, max {b.max():.0f}; with >= 20 BoW matches: {(b >= 20).sum()}; "
          f"accepted: {sum(a['status'] == 'accepted' for _, a in sel)}")
print("  the attempts with 20 BoW matches or more (GT distance m / angle deg):")
for e in consistent:
    for a in e["attempts"]:
        if a["bow_matches"] < 20:
            continue
        d, ang = near(e["kf"], a["cand"])
        print(f"    kf {e['kf']:4d} -> {a['cand']:4d}  {d:5.2f} m {ang:5.1f} deg  BoW {a['bow_matches']:3d}  ransac its {a['ransac_its']:3d} inl {a['ransac_inliers']:3d}  "
              f"guided {a.get('guided', '-')}  refined {a['refined_inliers']:3d}  projection {a.get('total_matches', '-')}  {a['status']}")
        if "T12" in a:
            T = gt.relative(stamp_of[e["kf"]], stamp_of[a["cand"]])
            R, t = a["T12"]
            print(f"        T12 vs ground truth: translation error {np.linalg.norm(t - T[:3, 3]):.3f} m (truth {np.linalg.norm(T[:3, 3]):.2f} m), "
                  f"rotation error {rot_err(R, T[:3, :3]):.2f} deg;  RANSAC alone: "
                  f"{np.linalg.norm(a['T12_ransac'][1] - T[:3, 3]):.3f} m, {rot_err(a['T12_ransac'][0], T[:3, :3]):.2f} deg")
# #endregion funnel

# --- 2. the loops ----------------------------------------------------------------------------------------------------------
loops = [e for e in ev if e["loop"]]
for e in loops:
    acc = next(a for a in e["attempts"] if a["status"] == "accepted")
    loop_kf = acc["cand"]
    d, ang = near(e["kf"], loop_kf)
    g = e["graph"]
    print(f"  LOOP kf {e['kf']} (t={e['stamp']}) -> kf {loop_kf}: truth {d:.2f} m, {ang:.1f} deg; Sim3 inliers {acc['refined_inliers']}, "
          f"matches after projection {acc['total_matches']}; the current keyframe moved {e['correction_m']:.3f} m; "
          f"{e['points_moved']} points moved, {e['points_fused']} fused, {e['new_links']} new links; graph {g['edges']} edges, cost {g['cost0']:.3g} -> {g['cost1']:.3g} "
          f"({g['iterations']} iterations); GBA {e['gba']['keyframes']} keyframes, {e['gba']['points']} points, {e['gba']['observations']} obs, "
          f"RMSE {e['gba']['rmse_before']:.2f} -> {e['gba']['rmse_after']:.2f} px, {e['gba']['time_s']:.1f} s; essential graph + fusion {e['time_correct_s']:.1f} s")

# --- 3. error before and after, stage by stage --------------------------------------------------------------------------------
# #region stages
truth = lp["truth_centres"]


def stage_error(centres):
    ids = sorted(centres)
    est = np.array([centres[k] for k in ids])
    ref = np.array([truth[k] for k in ids])
    err = euroc.ate(est, ref, "se3")[0]
    return euroc.rmse(err), err.max(), ids, err


for e in loops:
    row = []
    for stage in ("before", "after_sim3", "after_graph", "after_gba"):
        if stage in e["snap"]:
            r, mx, _, _ = stage_error(e["snap"][stage])
            row.append(f"{stage} {1000 * r:.1f} / {1000 * mx:.1f}")
    print(f"  keyframe ATE RMSE / max [mm] at the loop of kf {e['kf']}: " + "; ".join(row))
# #endregion stages
# the same first keyframes in the run without loop closing (its final positions), aligned alone: the two runs are the same until the loop
no_cent = dict(zip(no["kf_ids"], no["kf_est"]))
for e in loops:
    ids = [k for k in sorted(e["snap"]["before"]) if k in no_cent]
    err = euroc.ate(np.array([no_cent[k] for k in ids]), np.array([truth[k] for k in ids]), "se3")[0]
    print(f"  the run without loop closing, the {len(ids)} keyframes that existed at the loop of kf {e['kf']} (final positions), aligned alone: "
          f"ATE {1000 * euroc.rmse(err):.1f} mm, max {1000 * err.max():.0f} mm")
print(f"  END OF THE RUN: keyframe ATE without loop closing {no['ate_keyframes_mm']:.1f} mm, with {lp['ate_keyframes_mm']:.1f} mm; "
      f"per-frame (online) {no['ate_online_mm']:.1f} -> {lp['ate_online_mm']:.1f} mm; keyframes {no['keyframes_final']} -> {lp['keyframes_final']}, "
      f"points {no['points_final']} -> {lp['points_final']}, lost frames {no['lost_frames']} / {lp['lost_frames']}; "
      f"max keyframe error {1000 * no['kf_err'].max():.0f} -> {1000 * lp['kf_err'].max():.0f} mm")

# --- 4. figures ------------------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
ref = lp["online_ref"]
ax[0].plot(ref[:, 0], ref[:, 1], color=GREY, lw=4, alpha=0.4, label="truth")
est_no = euroc.umeyama(no["online"], no["online_ref"])
for run, col, lab in ((no, RED, "no loop closing"), (lp, GREEN, "with loop closing")):
    _, R, t = euroc.umeyama(run["online"], run["online_ref"])
    a = (R @ run["online"].T).T + t
    ax[0].plot(a[:, 0], a[:, 1], color=col, lw=1.2, label=lab + " (per frame)")
for e in loops:
    loop_kf = next(a for a in e["attempts"] if a["status"] == "accepted")["cand"]
    pa, pb = truth[e["kf"]], truth[loop_kf]
    ax[0].plot([pa[0], pb[0]], [pa[1], pb[1]], color=PURPLE, lw=2)
    ax[0].plot(*pa[:2], "o", color=PURPLE)
    ax[0].plot(*pb[:2], "s", color=PURPLE)
ax[0].set_aspect("equal"); ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]"); ax[0].legend(fontsize=8); ax[0].set_title("Top view, after SE3 alignment (purple: loops)")
for run, col, lab in ((no, RED, "no loop closing"), (lp, GREEN, "with loop closing")):
    ids = np.array(run["kf_ids"])
    ax[1].plot(ids, run["kf_err"] * 1000, color=col, lw=1.2, label=f"{lab}: RMSE {run['ate_keyframes_mm']:.0f} mm")
for e in loops:
    ax[1].axvline(e["kf"], color=PURPLE, ls="--", lw=1)
ax[1].set_xlabel("keyframe id"); ax[1].set_ylabel("keyframe position error [mm]"); ax[1].legend(fontsize=8); ax[1].set_title("Error of the final keyframes (dashed: a loop is closed)")
fig.tight_layout()
fig.savefig(FIGS / f"loop_run_{name}.png", dpi=140)

# candidates over time
fig, ax = plt.subplots(figsize=(11, 3.8))
xs = [e["kf"] for e in queries]
ax.plot(xs, [e.get("db_min_score", np.nan) for e in queries], color=GREY, lw=1, label="minScore: lowest score against a covisible neighbour")
ax.plot(xs, [e.get("db_best_score", np.nan) for e in queries], color=BLUE, lw=1, label="best score of a keyframe that is not connected")
for e in queries:
    for c in e["candidates"]:
        ax.plot(e["kf"], e.get("db_best_score", np.nan), "o", color=GREEN if is_near(e["kf"], c) else RED, ms=4)
for e in consistent:
    ax.plot(e["kf"], e.get("db_best_score", np.nan), "D", mfc="none", mec=ORANGE, ms=8)
for e in loops:
    ax.axvline(e["kf"], color=PURPLE, ls="--", lw=1)
ax.plot([], [], "o", color=GREEN, label="candidate, same place (ground truth)")
ax.plot([], [], "o", color=RED, label="candidate, another place")
ax.plot([], [], "D", mfc="none", mec=ORANGE, label="consistent in 3 keyframes in a row")
ax.set_xlabel("keyframe id"); ax.set_ylabel("BoW score"); ax.legend(fontsize=7, ncol=2); ax.set_title("Loop queries of the run")
fig.tight_layout()
fig.savefig(FIGS / f"loop_candidates_{name}.png", dpi=140)
