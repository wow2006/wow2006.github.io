---
title: "Post 05c: Pose-Graph Benchmark Results: GD vs GN vs LM"
date: 2026-11-10T15:00:00+03:00
weight: 14
toc: false
images:
math: true
series: ["numerical-optimization"]
tags:
  - optimization
  - least-squares
  - python
  - slam
  - pose-graph
---

This is part three of post 05. In [post 05a](../post05a-pose-graph-residuals-and-jacobians/), we built a 2D pose graph of 400 poses and derived its residuals and Jacobians; in [post 05b](../post05b-sparsity-gauge-and-a-fair-comparison/), we solved with sparse matrices, fixed the first pose to remove the gauge freedom, and set the same rules for all three methods. Here are the results: an easy and a hard start, a check against SciPy, and a noise sweep that breaks things.

## What We Will Learn

* How GD, GN and LM compare on cost, time and accuracy, from an easy and a hard start.
* How our GN and LM compare with SciPy, and what happens when we push the heading noise up until things break.

## Table of Contents

8. Results: Easy Start.
9. Results: Hard Start.
10. Sanity Check Against SciPy.
11. Pushing the Noise Further.
12. Honest Caveats.
13. The Full Program.

---

## 8. Results: Easy Start

\(\sigma_\theta = 1°\). Timings are on the author's machine (AMD Ryzen Threadripper PRO 5975WX, Python 3.14.4, NumPy 2.5.3, SciPy 1.18.1).

| method | iterations | time [s] | final cost F | ATE RMSE [m] | heading RMSE [deg] |
|---|---|---|---|---|---|
| initial (odometry) | - | - | 29268.6 | 0.6487 | 4.283 |
| GD | 100 | 0.051 | 1357.15 | 0.2872 | 1.722 |
| GN | 5 | 0.017 | 245.429 | 0.0778 | 0.895 |
| LM | 9 | 0.031 | 245.429 | 0.0778 | 0.895 |
| GD, 10000 iter | 10000 | 4.770 | 264.158 | 0.0788 | 0.897 |
| scipy trf (finite-diff. J) | 7 | 0.197 | 245.429 | 0.0778 | 0.895 |

![Top view: ground truth with loop closures, the drifted initial guess, and the GD, GN and LM results for the easy start](/images/numerical-optimization/post05/trajectories_easy.png)

![Cost vs iteration and cost vs wall time for GD, GN and LM, easy start](/images/numerical-optimization/post05/costs_easy.png)

* **GN** converges in 5 iterations, to a cost of 245.4 (close to the expected 235). The position error drops from 0.65 m to 0.078 m.
* **LM** reaches exactly the same cost and the same poses in 9 iterations. Unlike in post 04, it never rejects a step here (its cost goes 29269, 750, 361, 288, 253, 246, ...). It is slower for a different reason: its starting damping. The script prints \(\lambda_0 = 10^{-3} \max_j H_{jj} = 20.4\). The largest diagonal entries belong to heading variables (a heading change swings the far end of every edge attached to that pose), but the weakest directions of \(H\) have eigenvalues around 0.16. So the first LM steps are heavily damped exactly in the directions that need the biggest correction, and it takes a few iterations of \(\lambda\) shrinking by up to 3 each time before LM behaves like GN. (Marquardt's \(\operatorname{diag}(J^\top J)\) scaling from post 04 is designed for this kind of imbalance. We did not test it here.)
* **GD** uses its whole budget of 100 iterations and is still at a cost of 1357, more than 5 times the optimum. The trajectory has improved, but it is visibly bent. Even with **10,000 iterations** (4.8 s, about 280 times GN's time), GD is still almost 8% above the optimum cost (264.2 vs 245.4). This is a condition number of roughly \(10^5\) at work: GD makes only a tiny bit of progress along the weakest directions at each step.

## 9. Results: Hard Start

Same graph, \(\sigma_\theta = 5°\). The odometry now drifts by 2.2 m and 19° RMS, and the initial cost is 12 times higher:

| method | iterations | time [s] | final cost F | ATE RMSE [m] | heading RMSE [deg] |
|---|---|---|---|---|---|
| initial (odometry) | - | - | 357556 | 2.2306 | 18.634 |
| GD | 100 | 0.051 | 3039.07 | 0.6517 | 12.037 |
| GN | 8 | 0.028 | 242.373 | 0.1060 | 3.023 |
| LM | 14 | 0.048 | 242.373 | 0.1060 | 3.023 |
| GD, 10000 iter | 10000 | 4.755 | 243.22 | 0.1119 | 3.082 |
| scipy trf (finite-diff. J) | 11 | 0.218 | 242.373 | 0.1060 | 3.023 |

![Top view for the hard start: the initial guess is badly drifted and rotated; GN and LM recover the grid, GD after 100 iterations does not](/images/numerical-optimization/post05/trajectories_hard.png)

![Cost vs iteration and cost vs wall time, hard start](/images/numerical-optimization/post05/costs_hard.png)

We expected this case to show GN failing and LM saving the day. **It did not.** GN still converged, in 8 iterations, to the same optimum as LM and SciPy, and LM needed 14. On this problem, from this start, the extra safety of LM only cost time. The cost plot shows GN's second step making almost no progress (it nearly stalls at a cost of about \(10^4\)) before it finds its way, but it never goes up.

GD, after 100 iterations, has barely un-turned the map: it is still rotated by about 39° (the start was off by about 43°), and its heading error is still about 12°. With 10,000 iterations, it gets close to the optimum (243.2 vs 242.4).

The final costs are again close to the expected 235, and the ATE (0.106 m) is a bit larger than in the easy case, because the heading measurements are 5 times noisier.

## 10. Sanity Check Against SciPy

To check our GN and LM against an independent implementation, we also solve every case with `scipy.optimize.least_squares` (method `trf`, a trust-region method). To keep it truly independent of our hand-derived Jacobian, we do **not** pass our Jacobian: we only pass its sparsity pattern (`jac_sparsity`), and SciPy computes the Jacobian with finite differences.

{{< code file="optimization/post05/pose_graph.py" region="scipy_check" title="Reference solve with SciPy" >}}

```text
easy: relative difference to scipy: GN 8.0e-15, LM 2.3e-14
hard: relative difference to scipy: GN 9.7e-14, LM 8.2e-16
```

The final costs agree to 13 or more digits, and the ATE and heading errors in the tables match in every printed digit. The script asserts agreement to \(10^{-6}\).

One practical note: for a sparse Jacobian, `trf` solves its inner linear problems approximately, with the iterative LSMR method. With the default LSMR tolerances, it took thousands of outer iterations here (up to about 100 s). Tightening LSMR's `atol` and `btol` to \(10^{-12}\) brought it down to 7 and 11 function evaluations. The SciPy timings in the tables also include the finite-difference Jacobians, so they are not comparable to our solvers.

## 11. Pushing the Noise Further

The hard start did not break GN. So how far can we push? The script runs a small sweep: heading noise of 8°, 10°, 15° and 20°, on two different random graphs (seeds 3 and 4), with up to 500 iterations. As a reference for "the good answer", we also start LM from the ground truth.

{{< code file="optimization/post05/pose_graph.py" region="sweep" title="Heading-noise sweep" >}}

| \(\sigma_\theta\) [deg] | seed | init ATE [m] | GN it | GN F | GN ATE [m] | LM it | LM F | LM ATE [m] | F from GT start |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 3 | 3.44 | 10 | 239.7 | 0.132 | 36 | 239.7 | 0.132 | 239.7 |
| 8 | 4 | 5.59 | 500 | 4324.2 | 0.538 | 159 | 3107.9 | 0.686 | 221.9 |
| 10 | 3 | 4.16 | 12 | 238.5 | 0.150 | 69 | 383.0 | 0.179 | 238.5 |
| 10 | 4 | 6.61 | 500 | 2606.8 | 0.599 | 358 | 2837.4 | 2.102 | 221.7 |
| 15 | 3 | 5.87 | 18 | 237.1 | 0.198 | 154 | 516.6 | 0.346 | 237.1 |
| 15 | 4 | 8.36 | 57 | 1055.1 | 1.049 | 170 | 801.2 | 0.570 | 221.0 |
| 20 | 3 | 7.99 | 500 | 2164.8 | 1.620 | 233 | 719.0 | 1.092 | 236.4 |
| 20 | 4 | 8.19 | 500 | 932.1 | 1.108 | 195 | 1351.8 | 1.783 | 219.8 |

Iteration counts can differ slightly between machines (on another run, LM needed 360 iterations instead of 358 at 10°/seed 4), and so can rounding-level numbers such as the SciPy differences above.

Here the picture changes, and it is not a simple "LM wins":

* **GN stops converging.** In 4 of the 8 runs, GN hit the 500-iteration limit. In the two we looked at more closely, GN ends up flipping between two states forever: at 8°/seed 4 the cost alternates 4549.4, 4324.2, 4549.4, 4324.2, ..., and at 20°/seed 3 it alternates 2162.8, 2164.8, 2162.8, 2164.8, ... This is the overshoot problem of post 03, at scale.
* **LM always stops**, and its cost never goes up. That is the seat belt working.
* **But stopping is not the same as succeeding.** Where the good answer has a cost of 220 to 240, LM often stops at 383, 517, 719 or even 3108. It has found a **local minimum**: a wrong solution where some loops are "folded" the wrong way, and no small change can lower the cost. Damping makes the search safe, not global.
* **Neither method is reliably better.** At 10° and 15° on seed 3, GN found the good answer and LM did not. At 15°/seed 4 and 20°/seed 3, LM ended lower than GN. On seed 4, both failed from 8° up.

The lesson matches post 01b's two-beacon picture: when the initial guess is far enough off, especially in heading, the cost has many valleys, and *any* local method can land in the wrong one. Real systems attack this with a better initial guess, not a better local optimizer: for example, by first solving for the headings alone, or with chordal or other convex relaxations of the rotations, and with robust cost functions that limit the pull of bad loop closures.

## 12. Honest Caveats

* **Timings measure this implementation, not the algorithms.** Everything is Python with NumPy and SciPy. A GD iteration here is cheap mostly because it avoids a sparse factorization; a GN iteration is dominated by building \(J\), forming \(J^\top J\), and SuperLU. In C++, all of these numbers change, and so do their ratios. The wall-time plots compare these three scripts on one machine, nothing more.
* **Real systems use dedicated solvers.** g2o, Ceres and GTSAM are written in C++, use sparse Cholesky factorizations (often CHOLMOD) with careful variable ordering, exploit the block structure of the problem, and work directly on the SE(2)/SE(3) manifold. GTSAM can also update the solution incrementally as new measurements arrive (iSAM2). They solve a 400-pose 2D graph in milliseconds.
* **GD is here to show why nobody uses it for pose graphs.** With a condition number around \(10^5\), it needed 10,000 iterations to get within 8% of the optimum cost on the easy case, where GN needed 5. Plain GD is the wrong tool for this job, no matter how well it is implemented.
* **One small synthetic problem.** The grid world, the noise levels and the loop-closure rate are our choices. Real data has outliers (wrong loop closures), correlated noise, and much larger graphs. The *qualitative* lessons (GD is hopeless, GN and LM are fast near the answer, all local methods need a good start) are well known to hold in general; the exact numbers are not.

## 13. The Full Program

The complete program, `pose_graph.py` (457 lines), is too long to show here in full; every excerpt in posts 05a to 05c comes from it. [Read the full program on GitHub](https://github.com/wow2006/wow2006.github.io/blob/main/assets/code/optimization/post05/pose_graph.py). To run it:

```bash
python3 pose_graph.py .
```

It prints both tables, the sweep, the gauge and Jacobian checks, and writes the five figures. On the author's machine, the whole run, including the sweep and the 10,000-iteration GD runs, takes about 35 s.

## Key Takeaways

* On the easy start: GN 5 iterations, LM 9, both reaching the same optimum as SciPy to 13+ digits. GD was still at 5.5 times the optimal cost after 100 iterations.
* On the hard start, GN did *not* fail: it beat LM (8 vs 14 iterations). Only at much higher heading noise did GN stop converging, and there LM, while always stopping safely, often stopped in a wrong local minimum. A good initial guess matters more than the choice between GN and LM.
* Timings measure this implementation, not the algorithms. Real systems use dedicated C++ solvers (g2o, Ceres, GTSAM).

{{< quiz >}}
- q: 'On the easy start, LM needed 9 iterations to GN''s 5, without rejecting a single step. Why was it slower?'
  options:
    - 'Its line search halved every step, so it needed almost twice as many steps.'
    - 'Its starting damping, \(\lambda_0 = 20.4\), heavily damps the weakest directions of \(H\).'
    - 'It used Marquardt''s \(\operatorname{diag}(J^\top J)\) scaling, which slows the start.'
  answer: 1
  explain: 'Those directions have eigenvalues around 0.16, and they are exactly the ones that need the biggest correction. It takes a few iterations of \(\lambda\) shrinking by up to 3 each time before LM behaves like GN.'
- q: 'On the easy start, GD was still almost 8% above the optimum cost after 10,000 iterations, while GN needed 5. What is the main reason?'
  options:
    - 'The Armijo line search is implemented wrongly, so the steps are too short.'
    - 'GD ran out of its 60 s time budget before it could reach the optimum.'
    - 'GD ignores the loop-closure edges, so it minimizes a different cost.'
    - 'The condition number of \(H\) is roughly \(10^5\), so GD crawls along the weak directions.'
  answer: 3
  explain: 'The largest eigenvalue of \(H\) is about \(2.6 \times 10^4\) and the smallest about 0.16. In post 02, a condition number of only 29 already cost GD 258 iterations.'
- q: 'What happened on the hard start (\(\sigma_\theta = 5°\))?'
  options:
    - 'GN diverged in the first steps, and LM saved the day with its damping.'
    - 'Both GN and LM stopped in a wrong local minimum, far above 235.'
    - 'GN converged in 8 iterations to the same optimum as LM and SciPy.'
  answer: 2
  explain: 'LM needed 14 iterations. We expected GN to fail, and it did not. On this problem, from this start, the extra safety of LM only cost time.'
- q: 'How was the SciPy check kept independent of our hand-derived Jacobian?'
  options:
    - 'Only the sparsity pattern was passed; SciPy computed the Jacobian by finite differences.'
    - 'SciPy was given our Jacobian, but solved with its own method, `trf`.'
    - 'SciPy solved a separate, smaller graph, so no Jacobian code was shared.'
  answer: 0
  explain: 'The pattern was passed as `jac_sparsity`. The final costs agree to 13 or more digits. The script asserts agreement to \(10^{-6}\).'
- q: 'In the noise sweep, LM always stopped and its cost never went up. Does that mean LM found the good answer?'
  options:
    - 'Yes: damping guarantees the global minimum, since the cost never goes up.'
    - 'No: it often stopped at a cost far above the 220 to 240 of the good answer.'
    - 'Yes, but only on seed 4; on seed 3 it diverged at high noise.'
  answer: 1
  explain: 'It stopped at 383, 517, 719 or even 3108: local minima where some loops are folded the wrong way. Damping makes the search safe, not global. Real systems fix this with a better initial guess, not a better local optimizer.'
{{< /quiz >}}

**Previous:** [Post 05b: Sparsity, Gauge Freedom and a Fair Comparison](../post05b-sparsity-gauge-and-a-fair-comparison/)
**Back to the start:** [Post 00a: The Least-Squares Problem, Words and Cost](../post00a-the-least-squares-problem/)
**Next series:** [SLAM, Post 00a: What Is SLAM? The Chicken-and-Egg Problem](../../slam/post00a-what-is-slam/)
