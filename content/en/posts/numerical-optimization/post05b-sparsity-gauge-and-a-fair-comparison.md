---
title: "Post 05b: Sparsity, Gauge Freedom and a Fair Comparison"
date: 2026-11-10T14:30:00+03:00
weight: 13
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

This is part two of post 05. In [post 05a](../post05a-pose-graph-residuals-and-jacobians/), we built a 2D pose graph with 400 poses, 399 odometry edges and 157 loop closures, and derived the residual of each edge and its two Jacobian blocks \(A_{ij}\) and \(B_{ij}\). Here we solve with sparse matrices, deal with the gauge freedom, and set up a fair comparison of gradient descent (GD), Gauss-Newton (GN) and Levenberg-Marquardt (LM).

## What We Will Learn

* Why \(J^\top \Omega J\) is sparse, and how to solve with it.{{< sidenote >}}\(J\) is the Jacobian, a table of slopes of the residuals, and \(J^\top\) ("J transpose") is that table turned on its side. \(\Omega\) (omega) weights each measurement by how much we trust it.{{< /sidenote >}}
* Gauge freedom: why \(H\) is singular until we fix the first pose.{{< sidenote >}}\(H\) is short for \(J^\top \Omega J\), the Gauss-Newton stand-in for the curvature of the cost. "Singular" means it cannot be inverted: solving with it is like dividing by zero.{{< /sidenote >}}
* The shared rules and the accuracy metrics (ATE and heading RMSE) for a fair comparison of GD, GN and LM.

## Table of Contents

5. Sparse Matrices.
6. Gauge Freedom: Fixing the First Pose.
7. A Fair Comparison.

---

## 5. Sparse Matrices

The stacked Jacobian \(J\) has \(3 \times 556 = 1668\) rows (one per residual number) and 1197 columns (3 per pose, for the 399 poses we optimize; section 6 explains why not 400). But each row block touches only 2 poses. The script counts: \(J\) stores 9990 entries (0.50% of the total), and 6654 of them are actually non-zero (0.33%); the rest are entries that are always zero, such as the 0s in \(A_{ij}\) and \(B_{ij}\).

The same holds for \(H = J^\top \Omega J\): 8329 non-zeros, 0.58%. Its block \((k, l)\) is non-zero only if poses \(k\) and \(l\) share an edge (or \(k = l\)). The pattern of \(H\) is the pattern of the graph itself. Storing it as a dense \(1197 \times 1197\) matrix and solving with dense Cholesky would cost \(O(n^3)\); for a city-sized map with \(10^6\) poses, that is impossible.{{< sidenote >}}\(O(n^3)\) means the work grows like the cube of the size: twice as many poses, about eight times the work.{{< /sidenote >}} Sparse solvers only store and touch the non-zeros.

We build \(J\) as a `scipy.sparse` matrix (the row and column indices are computed once, only the values change per iteration), form \(H = J^\top J\) as a sparse product, and solve \(H\delta = -g\) with `scipy.sparse.linalg.spsolve`.{{< sidenote >}}\(g = J^\top \Omega r\) is the gradient: the slope of the cost, pointing uphill.{{< /sidenote >}} SciPy uses SuperLU here, a sparse LU factorization, with a COLAMD *fill-reducing ordering*: it reorders the variables so that the factors stay sparse. Real SLAM libraries do the same with sparse Cholesky (CHOLMOD, or Eigen's), and the choice of variable ordering matters a lot for their speed.

## 6. Gauge Freedom: Fixing the First Pose

Every edge measures a *relative* pose. If we take the whole solution and rotate and shift it, every relative pose stays the same, so every residual stays the same, and the cost stays the same. In 2D, that is 3 free directions: shift in \(x\), shift in \(y\), rotate. This is called **gauge freedom**.

For the solver, it means \(J v = 0\) for those 3 directions \(v\), so \(H = J^\top \Omega J\) has 3 zero eigenvalues and is singular. The script shows this at the initial guess:

```text
smallest eigenvalues of H, all poses free : [-2.25560368e-12 -3.24696446e-13  3.99184243e-12  9.78378356e+00]
smallest eigenvalues of H, pose 0 fixed   : [0.16401103 0.64829431]   (largest 2.615e+04)
```

With all poses free, exactly 3 eigenvalues are zero (up to rounding, \(10^{-12}\) against a largest of \(2.6 \times 10^4\)), and the 4th one is 9.78. GN would have to divide by zero.

The fix is the one **hard constraint** of this series: we fix the first pose to its known value, \(\delta_0 = 0\) exactly. The simplest way to enforce it is to remove pose 0 from the variables: we drop its 3 columns from \(J\), and the solver never sees it.

{{< code file="optimization/post05/pose_graph.py" region="gauge" title="Fix the first pose" >}}

Now the smallest eigenvalue is 0.164, and \(H\) is invertible. (LM's \(\lambda I\) would also make this \(H\) invertible, but GN would still fail, and where the map ends up would depend on the damping rather than on a clear rule.{{< sidenote >}}\(\lambda\) is LM's damping knob from post 04, and \(I\) the identity matrix (the matrix version of 1), so \(\lambda I\) adds \(\lambda\) to the diagonal of \(H\).{{< /sidenote >}} Fixing the gauge is the clean solution.)

Look at those numbers again: the largest eigenvalue is about \(2.6 \times 10^4\) and the smallest about 0.16, so the condition number of \(H\) is roughly \(10^5\). In post 02, a condition number of 29 cost GD 258 iterations. Keep that in mind.

## 7. A Fair Comparison

All three methods get exactly the same conditions:

* **Same start**: the chained odometry.
* **Same budget**: at most 100 iterations, and at most 60 s of wall time.
* **Same stopping rules**: stop when the relative change in cost is tiny, \(|F_{\text{old}} - F_{\text{new}}| \le 10^{-10} F_{\text{old}}\), or when the step is tiny, \(\lVert\delta\rVert \le 10^{-8}(\lVert x\rVert + 10^{-8})\).{{< sidenote >}}\(|\cdot|\) is the absolute value: the size of a number, ignoring its sign. \(F\) is the cost.{{< /sidenote >}}

{{< code file="optimization/post05/pose_graph.py" region="stopping" title="Shared stopping rules" >}}

* **GD** uses the backtracking Armijo line search of post 02. **GN** takes the full step, as in post 03. **LM** uses \(\lambda I\) damping with Nielsen's rule and \(\tau = 10^{-3}\), as in post 04.{{< sidenote >}}\(\tau\) (tau) sets LM's starting damping, relative to the size of \(H\).{{< /sidenote >}} A rejected LM step counts as an iteration.
* GD, GN and LM each run 5 times; the table shows the median wall time. The "GD, 10000 iter" and "scipy trf" rows are single runs, and for SciPy the iterations column counts function evaluations (`nfev`).

{{< code file="optimization/post05/pose_graph.py" region="solvers" title="GD, GN and LM solvers" >}}

**Accuracy metrics.** The cost tells us how well the poses agree with the *measurements*. Since we know the truth, we can also measure how close they are to the *ground truth*:

* **ATE RMSE** (Absolute Trajectory Error): align the estimated positions to the true ones with the best rotation and translation (no scaling), then take the root mean square of the position errors.
* **Heading RMSE**: the same for the headings, after the same alignment.

{{< code file="optimization/post05/pose_graph.py" region="metrics" title="Align and measure errors" >}}

**What is a good final cost?** At the true optimum of a correct model, \(2F\) behaves like a chi-squared variable with (residuals − variables) degrees of freedom: \(1668 - 1197 = 471\).{{< sidenote >}}Add up the squares of \(k\) independent random numbers, each with the standard bell-curve noise: the sum is a *chi-squared* variable with \(k\) *degrees of freedom*, and its average is \(k\). Our whitened residuals are such noise, but the solver uses its 1197 variables to soak up part of it, so only 471 of the 1668 squares are really free to vary.{{< /sidenote >}} So we expect \(F\) around 235. A much larger final cost means the solver is not at the global optimum.

With the rules set, [post 05c](../post05c-pose-graph-benchmark-gd-gn-lm/) runs all three methods.

## Key Takeaways

* \(J\) and \(H = J^\top \Omega J\) are sparse, with the structure of the graph. Use sparse matrices and a sparse factorization.
* Relative measurements leave 3 gauge directions free: \(H\) has 3 zero eigenvalues. Fixing the first pose, a hard constraint, makes it invertible.
* For a fair comparison, all three methods get the same start, budget and stopping rules. At the true optimum, \(2F\) behaves like a chi-squared variable with 471 degrees of freedom, so we expect \(F\) around 235.

{{< quiz >}}
- q: 'When is block \((k, l)\) of \(H = J^\top \Omega J\) non-zero?'
  options:
    - 'Always: the odometry chain links every pose to every other one.'
    - 'Only if poses \(k\) and \(l\) share an edge, or if \(k = l\).'
    - 'Only on the diagonal, because each residual is whitened on its own.'
  answer: 1
  explain: 'So the pattern of \(H\) is the pattern of the graph itself. \(H\) has 8329 non-zeros, 0.58% of its entries. Sparse solvers only store and touch the non-zeros.'
- q: 'SciPy solves \(H\delta = -g\) with SuperLU and a COLAMD ordering. What is the ordering for?'
  options:
    - 'It reorders the variables so that the factors stay sparse.'
    - 'It sorts the poses by time, so that the odometry edges come first.'
    - 'It makes \(H\) invertible, so the gauge does not need fixing.'
  answer: 0
  explain: 'Real SLAM libraries do the same with sparse Cholesky (CHOLMOD, or Eigen''s), and the choice of variable ordering matters a lot for their speed.'
- q: 'With all 400 poses free, \(H = J^\top \Omega J\) has 3 zero eigenvalues. Why?'
  options:
    - 'Because the 157 loop closures disagree with the odometry and cancel out.'
    - 'Because angle wrapping makes the Jacobian discontinuous at \(\pm\pi\).'
    - 'Because edges measure relative poses, so moving the whole map changes nothing.'
  answer: 2
  explain: 'Shifting the whole map in \(x\) or \(y\), or rotating it, leaves every residual unchanged. This is gauge freedom. Fixing the first pose (dropping its 3 columns from \(J\)) removes it: the smallest eigenvalue becomes 0.164.'
- q: 'LM''s \(\lambda I\) would also make \(H\) invertible. Why fix the first pose anyway?'
  options:
    - 'Because LM cannot run on a pose graph until the first pose is pinned down.'
    - 'Because fixing a pose makes \(H\) dense, and a dense \(H\) is faster to solve.'
    - 'Because GN would still fail, and the final map position would depend on the damping.'
  answer: 2
  explain: 'The map would end up wherever the damping put it, not where a clear rule puts it. Fixing the gauge, by dropping the 3 columns of pose 0 from \(J\), is the clean solution. Then the smallest eigenvalue is 0.164.'
- q: 'With 1668 residual numbers and 1197 variables, what final cost \(F\) do we expect at the true optimum?'
  options: ['About 0', 'About 235', 'About 1668']
  answer: 1
  explain: '\(2F\) behaves like a chi-squared variable with \(1668 - 1197 = 471\) degrees of freedom. A much larger final cost means the solver is not at the global optimum.'
{{< /quiz >}}

**Previous:** [Post 05a: A 2D Pose Graph, Residuals and Jacobians](../post05a-pose-graph-residuals-and-jacobians/)
**Next:** [Post 05c: Pose-Graph Benchmark Results: GD vs GN vs LM](../post05c-pose-graph-benchmark-gd-gn-lm/)
