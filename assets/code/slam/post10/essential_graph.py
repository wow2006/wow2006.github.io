"""Post 10: pose-graph optimization of the essential graph (`Optimizer::OptimizeEssentialGraph`), in NumPy and SciPy.

A vertex is the pose T_i (world -> camera) of a keyframe. An edge (i, j, T_ji) says "keyframe j sees the world as keyframe i
does, moved by T_ji": T_j = T_ji T_i. Its residual is the 6-vector  log(T_ji T_i T_j^-1)  (zero when the edge is satisfied),
all edges have the same weight (the original uses an identity information matrix), and one keyframe is held fixed: the gauge
of post 05b of the optimization series. In stereo the scale is fixed, so a pose has 6 numbers, not 7.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# #region se3
def hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def exp_se3(xi):
    """xi = (rho, omega) -> 4 x 4 pose."""
    rho, w = xi[:3], xi[3:]
    th = np.linalg.norm(w)
    W = hat(w)
    if th < 1e-10:
        R, V = np.eye(3) + W, np.eye(3) + 0.5 * W
    else:
        R = np.eye(3) + np.sin(th) / th * W + (1 - np.cos(th)) / th ** 2 * (W @ W)
        V = np.eye(3) + (1 - np.cos(th)) / th ** 2 * W + (th - np.sin(th)) / th ** 3 * (W @ W)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, V @ rho
    return T


def log_se3(T):
    """4 x 4 pose -> xi = (rho, omega) with exp_se3(xi) = T."""
    R, t = T[:3, :3], T[:3, 3]
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    s = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-8:
        w, Vinv = s / 2, np.eye(3)
    else:
        if np.pi - th < 1e-5:                                    # near pi the skew part vanishes: use the symmetric part
            S = (R + R.T) / 2 - c * np.eye(3)
            axis = S[:, np.argmax(np.diag(S))]
            axis /= np.linalg.norm(axis)
            w = th * (axis if axis @ s >= 0 else -axis)
        else:
            w = th * s / (2 * np.sin(th))
        W = hat(w)
        Vinv = np.eye(3) - 0.5 * W + (1 / th ** 2 - (1 + c) / (2 * th * np.sin(th))) * (W @ W)
    return np.r_[Vinv @ t, w]


def inv_se3(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti
# #endregion se3


# #region graph
def edge_residual(T_i, T_j, T_ji):
    return log_se3(T_ji @ T_i @ inv_se3(T_j))


def total_cost(T, edges):
    return float(sum(edge_residual(T[i], T[j], M) @ edge_residual(T[i], T[j], M) for i, j, M in edges))


def optimize_pose_graph(T0, edges, fixed, iterations=20, eps=1e-6):
    """Levenberg-Marquardt on the pose graph. T0: dict vertex id -> pose; edges: list of (i, j, T_ji); fixed: id of the
    vertex that keeps its pose. Jacobians are by finite differences on a left perturbation T <- exp(d) T.
    Returns the poses, the cost before, the cost after and the number of iterations that were accepted."""
    ids = [k for k in T0 if k != fixed]
    slot = {k: n for n, k in enumerate(ids)}
    T = {k: v.copy() for k, v in T0.items()}
    cost0 = cost = total_cost(T, edges)
    lam, accepted = 1e-6, 0
    unit = np.eye(6) * eps
    for _ in range(iterations):
        rows, cols, vals = [], [], []
        g = np.zeros(6 * len(ids))
        blocks = {}
        for i, j, M in edges:
            r0 = edge_residual(T[i], T[j], M)
            Ji = np.array([(edge_residual(exp_se3(unit[k]) @ T[i], T[j], M) - r0) / eps for k in range(6)]).T if i != fixed else None
            Jj = np.array([(edge_residual(T[i], exp_se3(unit[k]) @ T[j], M) - r0) / eps for k in range(6)]).T if j != fixed else None
            for a, Ja in ((i, Ji), (j, Jj)):
                if Ja is None:
                    continue
                g[6 * slot[a]:6 * slot[a] + 6] += Ja.T @ r0
                for b, Jb in ((i, Ji), (j, Jj)):
                    if Jb is None:
                        continue
                    blocks[(slot[a], slot[b])] = blocks.get((slot[a], slot[b]), 0) + Ja.T @ Jb
        for (a, b), B in blocks.items():
            rr, cc = np.meshgrid(np.arange(6) + 6 * a, np.arange(6) + 6 * b, indexing="ij")
            rows.append(rr.ravel()); cols.append(cc.ravel()); vals.append(B.ravel())
        H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(6 * len(ids),) * 2)
        for _try in range(8):
            step = spla.spsolve((H + lam * sp.diags(H.diagonal() + 1e-9)).tocsc(), -g)
            Tn = {k: (exp_se3(step[6 * slot[k]:6 * slot[k] + 6]) @ T[k] if k != fixed else T[k]) for k in T}
            c2 = total_cost(Tn, edges)
            if c2 < cost:
                done = cost - c2 < 1e-9 * max(cost, 1e-12)
                T, cost, lam, accepted = Tn, c2, max(lam / 3, 1e-12), accepted + 1
                break
            lam *= 5
        else:
            break
        if done:
            break
    return T, cost0, cost, accepted
# #endregion graph
