"""Post 01e: finite-difference error against the step size eps (the V shape).

For the 2x6 reprojection Jacobian of the post 01b point, compare the analytic Jacobian with central and
forward differences (step through exp, left side) for eps from 1e-14 to 1e-1, and plot the error.
Run:  python3 fd_step_plot.py [output_dir]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from jacobians import exp_se3, jac_residual_left, make_T, project
from pinhole import look_at

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
K = np.array([[458.654, 0.0, 367.215], [0.0, 457.296, 248.375], [0.0, 0.0, 1.0]])
T = make_T(*look_at((0.0, 0.0, 1.2), (0.0, 5.0, 0.6)))
p_w = np.array([-1.1, 2.5, 1.0])
z = project(T[:3, :3] @ p_w + T[:3, 3], K)


def r(T_):
    return z - project(T_[:3, :3] @ p_w + T_[:3, 3], K)


J = jac_residual_left(T, p_w, K)
E = np.eye(6)
eps_list = np.logspace(-14, -1, 53)
central, forward = [], []
for eps in eps_list:
    Jc = np.column_stack([(r(exp_se3(eps * E[i]) @ T) - r(exp_se3(-eps * E[i]) @ T)) / (2 * eps) for i in range(6)])
    Jf = np.column_stack([(r(exp_se3(eps * E[i]) @ T) - r(T)) / eps for i in range(6)])
    central.append(np.abs(Jc - J).max() / np.abs(J).max())
    forward.append(np.abs(Jf - J).max() / np.abs(J).max())
central, forward = np.array(central), np.array(forward)

for name, e in (("central", central), ("forward", forward)):
    i = int(np.argmin(e))
    print(f"{name:8s}: best eps = {eps_list[i]:.0e}, rel. error {e[i]:.1e};  "
          f"at eps = 1e-6: {e[np.argmin(np.abs(np.log10(eps_list) + 6))]:.1e};  "
          f"at 1e-2: {e[np.argmin(np.abs(np.log10(eps_list) + 2))]:.1e};  at 1e-12: {e[np.argmin(np.abs(np.log10(eps_list) + 12))]:.1e}")

fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.loglog(eps_list, central, "-o", color="#0072B2", lw=2, ms=4, label="central: (r(+eps) - r(-eps)) / 2 eps")
ax.loglog(eps_list, forward, "-s", color="#D55E00", lw=2, ms=4, label="forward: (r(+eps) - r(0)) / eps")
ax.axvline(1e-6, color="#888888", lw=1, ls="--")
ax.text(1.3e-6, 1e-2, "eps = 1e-6", color="#333333", fontsize=9)
ax.text(2e-13, 3e-3, "rounding\nerror wins", color="#333333", fontsize=10, ha="left")
ax.text(2e-4, 2e-11, "truncation\nerror wins", color="#333333", fontsize=10, ha="left")
ax.set(xlabel="step size eps (through exp)", ylabel="max relative error of the 2x6 Jacobian",
       title="Finite differences: too big is wrong, too small is noise")
ax.grid(True, which="major", color="#dddddd", lw=0.6)
ax.legend(loc="lower left", fontsize=9, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fd_step_size.png", dpi=130)
print("saved fd_step_size.png")
