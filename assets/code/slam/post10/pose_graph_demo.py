"""Post 10: the essential-graph optimization on a synthetic ring of keyframes with drift.

100 keyframes go once around a circle of radius 3 m; the last one is at the place of the first. The visual odometry between
neighbours has a small rotation bias, so the chain drifts and does not close. The "loop" (keyframe 99 against keyframe 0) is
known to a few centimetres, as after a Sim3. Edges: the spanning tree (neighbour i, i+1) and some covisibility edges
(i, i+2), (i, i+3) keep the SHAPE of the chain (their measurement is the relative pose of the chain as it is), the loop edge
pulls the ends together. Keyframe 0 is fixed.

Run:  python3 pose_graph_demo.py <figure_dir>
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "post00b"))
import euroc
from essential_graph import exp_se3, inv_se3, optimize_pose_graph, total_cost

N, RADIUS = 100, 3.0
BLUE, ORANGE, RED, GREEN, GREY = "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#7f7f7f"


# #region ring
def true_poses():
    """World -> camera poses of a camera that goes round a circle looking along its direction of travel."""
    out = []
    for k in range(N):
        a = 2 * np.pi * k / (N - 1)
        centre = np.array([RADIUS * np.cos(a), RADIUS * np.sin(a), 0.0])
        forward = np.array([-np.sin(a), np.cos(a), 0.0])                 # camera z axis
        down = np.array([0.0, 0.0, -1.0])                                # camera y axis
        right = np.cross(down, forward)                                  # camera x axis
        Twc = np.eye(4)
        Twc[:3, :3], Twc[:3, 3] = np.c_[right, down, forward], centre
        out.append(inv_se3(Twc))
    return out


def drifting_chain(T_true, rng, bias_deg=0.15, noise_deg=0.05, noise_m=0.003):
    """Chain the relative poses of the truth with a rotation bias about the vertical axis (and noise) onto them."""
    T = [T_true[0].copy()]
    for k in range(1, N):
        rel = T_true[k] @ inv_se3(T_true[k - 1])
        err = exp_se3(np.r_[rng.normal(0, noise_m, 3), 0, np.radians(bias_deg) + rng.normal(0, np.radians(noise_deg)), 0])
        T.append(err @ rel @ T[-1])                                       # 'down' is the camera y axis: the bias turns about it
    return T
# #endregion ring


# #region edges
def essential_edges(T_chain, T_true, rng, loop_noise_m=0.02, loop_noise_deg=0.2):
    """Spanning tree and covisibility edges: the relative pose of the chain as it is. The loop edge: the true relative pose
    of keyframe 99 and keyframe 0, as a Sim3 would give it, with a little noise."""
    edges = []
    for i in range(N - 1):
        for step in (1, 2, 3):
            j = i + step
            if j < N:
                edges.append((i, j, T_chain[j] @ inv_se3(T_chain[i])))
    noise = exp_se3(np.r_[rng.normal(0, loop_noise_m, 3), rng.normal(0, np.radians(loop_noise_deg), 3)])
    edges.append((N - 1, 0, noise @ T_true[0] @ inv_se3(T_true[N - 1])))
    return edges
# #endregion edges


def centres(T):
    return np.array([-(Tk[:3, :3].T @ Tk[:3, 3]) for Tk in T])


def ate(est, ref):
    err = euroc.ate(est, ref, "se3")[0]
    return err


if __name__ == "__main__":
    figs = Path(sys.argv[1])
    figs.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(10)
    T_true = true_poses()
    T_chain = drifting_chain(T_true, rng)
    edges = essential_edges(T_chain, T_true, rng)
    T_opt, cost0, cost1, n = optimize_pose_graph(dict(enumerate(T_chain)), edges, fixed=0)
    T_opt = [T_opt[k] for k in range(N)]
    ref = centres(T_true)
    before, after = centres(T_chain), centres(T_opt)
    e_before, e_after = ate(before, ref), ate(after, ref)
    gap_before = np.linalg.norm(before[-1] - before[0])
    gap_after = np.linalg.norm(after[-1] - after[0])
    # the same graph without the loop edge: nothing to correct
    T_no, c0n, c1n, _ = optimize_pose_graph(dict(enumerate(T_chain)), edges[:-1], fixed=0)
    moved_no = max(np.linalg.norm(centres([T_no[k] for k in range(N)]) - before, axis=1))
    print(f"edges {len(edges)}, cost {cost0:.4g} -> {cost1:.4g} in {n} accepted iterations")
    print(f"gap between the first and the last keyframe: {gap_before:.3f} m -> {gap_after:.3f} m (truth 0)")
    print(f"ATE (SE3 alignment): before RMSE {euroc.rmse(e_before) * 1000:.0f} mm, max {e_before.max() * 1000:.0f} mm; "
          f"after RMSE {euroc.rmse(e_after) * 1000:.0f} mm, max {e_after.max() * 1000:.0f} mm")
    print(f"without the loop edge the graph is satisfied already (cost {c0n:.3g}) and moves by {moved_no * 1000:.3f} mm")
    shift = np.linalg.norm(after - before, axis=1)
    print(f"how far each keyframe moved: keyframe 0 {shift[0] * 1000:.0f} mm, keyframe 25 {shift[25] * 1000:.0f}, 50 {shift[50] * 1000:.0f}, "
          f"75 {shift[75] * 1000:.0f}, 99 {shift[99] * 1000:.0f} mm")
    # the same loop with only the spanning tree (no covisibility edges): the correction is spread the same way
    tree_only = [e for e in edges if e[1] - e[0] == 1 or e[1] == 0]
    T_t, _, c1t, _ = optimize_pose_graph(dict(enumerate(T_chain)), tree_only, fixed=0)
    e_tree = ate(centres([T_t[k] for k in range(N)]), ref)
    print(f"spanning tree + loop edge only: ATE RMSE {euroc.rmse(e_tree) * 1000:.0f} mm (cost {c1t:.3g})")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})
    ax[0].plot(ref[:, 0], ref[:, 1], color=GREY, lw=5, alpha=0.35, label="truth")
    ax[0].plot(before[:, 0], before[:, 1], color=RED, lw=1.6, label="chained odometry (drift)")
    ax[0].plot(after[:, 0], after[:, 1], color=GREEN, lw=1.6, label="after the essential graph")
    ax[0].plot(*ref[0, :2], "ko")
    ax[0].annotate("start = loop keyframe\n(fixed)", ref[0, :2], textcoords="offset points", xytext=(-118, -4), fontsize=8)
    ax[0].plot(*before[-1, :2], "o", color=RED)
    ax[0].annotate("last keyframe,\nbefore", before[-1, :2], textcoords="offset points", xytext=(-84, 10), fontsize=8, color=RED)
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]"); ax[0].legend(fontsize=8, loc="upper left")
    ax[0].set_title("Top view of 100 keyframes")
    ax[1].plot(np.arange(N), e_before * 1000, color=RED, label="before")
    ax[1].plot(np.arange(N), e_after * 1000, color=GREEN, label="after")
    ax[1].plot(np.arange(N), shift * 1000, color=BLUE, ls="--", label="how far the keyframe moved")
    ax[1].set_xlabel("keyframe"); ax[1].set_ylabel("error [mm]"); ax[1].legend(fontsize=8); ax[1].set_title("Error against the truth (after SE3 alignment)")
    fig.tight_layout()
    fig.savefig(figs / "essential_graph.png", dpi=140)
