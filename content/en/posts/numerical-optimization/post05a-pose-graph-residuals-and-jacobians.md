---
title: "Post 05a: A 2D Pose Graph, Residuals and Jacobians"
date: 2026-11-10T14:00:00+03:00
weight: 12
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

So far, our test problem had two unknowns. Real SLAM problems have thousands. In this last post, in three parts, we build a top-view (2D) **pose graph**: a robot drives 400 steps around a grid, its odometry drifts, and a set of loop closures says "you have been here before". Here we write the residuals and their Jacobians by hand; [post 05b](../post05b-sparsity-gauge-and-a-fair-comparison/) solves with sparse matrices and sets the same rules for gradient descent, Gauss-Newton and Levenberg-Marquardt, and [post 05c](../post05c-pose-graph-benchmark-gd-gn-lm/) runs them, checks the answer against SciPy, and pushes the noise up until things break.

## What We Will Learn

* What a 2D pose graph is: poses \((x, y, \theta)\), odometry edges, loop-closure edges.{{< sidenote >}}\(\theta\) (theta) is the usual letter for an angle; here, which way the robot faces.{{< /sidenote >}}
* The relative-pose residual, angle wrapping, and the \(\boxplus\) update.{{< sidenote >}}\(\boxplus\) ("box-plus") is addition with one extra rule: after adding the step, wrap every angle back into \((-\pi, \pi]\), that is, between -180° and 180°.{{< /sidenote >}}
* How to derive the analytic Jacobians of an SE(2) edge with respect to both poses.
* How to check hand-derived Jacobians with finite differences, and how whitening folds \(\Omega\) into the residuals.

## Table of Contents

1. The Pose Graph.
2. The Synthetic Dataset.
3. The Residual of an Edge.
4. The Jacobians of an Edge.

---

## 1. The Pose Graph

A **pose** is where the robot is and which way it faces: \(x_k = (x_k, y_k, \theta_k)\) for pose \(k\). (The letter does double duty: on the left, \(x_k\) is the whole pose; inside the brackets, it is only the pose's \(x\)-coordinate. The context always tells which.) In 2D, the set of all such poses is called **SE(2)**, the special Euclidean group: all rotations and translations of the plane. The state is all poses stacked: with 400 poses, \(x \in \mathbb{R}^{1200}\).{{< sidenote >}}\(x \in \mathbb{R}^{1200}\) reads "\(x\) is a list of 1200 real numbers": 3 numbers for each of the 400 poses. The small \(k\) in \(x_k\) is just a counter.{{< /sidenote >}}

The robot never measures where it *is*. It measures where it moved *relative to where it was*. Each such measurement links two poses \(i\) and \(j\), so we draw it as an **edge** in a graph whose nodes are poses. Two kinds of edges:

* **Odometry edges** connect pose \(k\) to pose \(k+1\). They come from wheel encoders or scan matching. Each one is a bit wrong, and errors add up: the further we drive, the further off we are. This is **drift**.
* **Loop-closure edges** connect pose \(j\) to some much earlier pose \(i\), when the robot recognizes a place it has seen before. They are what lets us correct the drift.

Every edge is a *soft constraint* in the sense of post 00: it adds one residual term \(\frac{1}{2} r_{ij}^\top \Omega_{ij} r_{ij}\) to the cost.{{< sidenote >}}\(r_{ij}\) is the residual (predicted minus measured) of the edge between poses \(i\) and \(j\). In general, \(r^\top \Omega\, r\) also has cross terms between entries, but here \(\Omega\) is diagonal (independent noise, section 2), so it is just a weighted sum of the squared entries of \(r\). The \(\frac{1}{2}\) only makes derivatives tidier.{{< /sidenote >}} Solving the pose graph means finding the poses that disagree the least with all edges at once.

![(a) A toy pose graph with 20 poses, heading arrows, solid odometry edges and dashed loop closures; (b) the true path vs the drifting chained-odometry path](/images/numerical-optimization/post05/pose_graph_schematic.png)

*(a) A toy pose graph with 20 poses: the robot drives once around a 4 m square, then along the first side again, 0.5 m to the side. Each circle is a pose and its arrow the heading; solid lines are odometry edges, dashed ones loop closures ("pose 16 is 0.5 m from pose 0"). (b) Why loop closures matter: chaining the noisy odometry alone drifts, and after one lap pose 16 is 1.4 m from pose 0 instead of 0.5 m. The loop-closure edges (dashed) are what pull the two ends back together. The graph in the rest of this post is the same idea, with 400 poses and 157 loop closures.*

## 2. The Synthetic Dataset

We make the data ourselves, so we know the truth:

{{< code file="optimization/post05/pose_graph.py" region="dataset" title="Generate the pose graph" >}}

* **Ground truth**: a walk on a grid of 1 m cells, 8 by 8 cells, 400 poses. At each node, the robot goes straight (60%) or turns left or right (20% each), and never leaves the grid. This "Manhattan world" walk revisits many nodes.
* **Edges**: 399 odometry edges, plus a loop closure on about half of the revisits: 157 loop closures in total. The measurement is the true relative pose plus Gaussian noise: \(\sigma_{xy} = 0.05\) m on each position part, and \(\sigma_\theta = 1°\) on the angle (5° for the hard start).{{< sidenote >}}\(\sigma\) (sigma) is the standard deviation: the typical size of the noise.{{< /sidenote >}}
* **Information matrix**: \(\Omega = \operatorname{diag}(1/\sigma_{xy}^2, 1/\sigma_{xy}^2, 1/\sigma_\theta^2)\) for every edge.{{< sidenote >}}\(\operatorname{diag}(a, b, c)\) is a \(3 \times 3\) table with \(a, b, c\) on its diagonal and zeros elsewhere. Small noise \(\sigma\) means a big weight \(1/\sigma^2\).{{< /sidenote >}}
* **Initial guess**: chain the noisy odometry from the true first pose. This is exactly what a robot would believe if it had no loop closures. It is visibly drifted.

Everything uses a fixed seed (3). The easy and the hard case use the *same* trajectory, the same edges and the same random draws; only the heading noise is 5 times larger in the hard case.

## 3. The Residual of an Edge

An edge \((i, j)\) carries a measurement \(z_{ij} = (\Delta x, \Delta y, \Delta\theta)\): where pose \(j\) is, *as seen from pose \(i\)*, in pose \(i\)'s own frame.{{< sidenote >}}\(\Delta\) (capital delta) means "change in": \(\Delta\theta\) is how much the heading changed between the two poses.{{< /sidenote >}}

The measurement model predicts that from the current poses. Write \(t_i = (x_i, y_i)\) for the position and \(R_i = R(\theta_i)\) for the 2D rotation matrix of pose \(i\):

$$
R(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} .
$$

To see the vector from \(i\) to \(j\) in pose \(i\)'s frame, we rotate it backward by \(\theta_i\), using \(R_i^\top\). The heading change is just the difference of angles:

$$
h_{ij}(x) = \begin{bmatrix} R_i^\top (t_j - t_i) \\ \theta_j - \theta_i \end{bmatrix} .
$$

The residual is predicted minus measured, as always:

$$
r_{ij}(x) = \begin{bmatrix} R_i^\top (t_j - t_i) - t_z \\ \operatorname{wrap}(\theta_j - \theta_i - \Delta\theta) \end{bmatrix},
\qquad t_z = (\Delta x, \Delta y) .
$$

**Angle wrapping.** Angles live on a circle: \(179°\) and \(-179°\) are only \(2°\) apart, not \(358°\). If we forget this, a robot that turned a little past \(180°\) gets an enormous residual, and the optimizer tries to "unwind" it with a full turn. So every angle difference is wrapped to \((-\pi, \pi]\):

{{< code file="optimization/post05/pose_graph.py" region="wrap" >}}

{{< code file="optimization/post05/pose_graph.py" region="residual" title="Pose-graph residuals" >}}

For the same reason, the update is not plain addition. We write it \(x \leftarrow x \boxplus \delta\) ("box-plus"): add \(\delta\), then wrap every heading back to \((-\pi, \pi]\).{{< sidenote >}}\(\delta\) (delta) is the step the solver wants to take, and \(\leftarrow\) means "replace by".{{< /sidenote >}}

A note for readers who know g2o: it defines the edge error as the relative pose between \(Z_{ij}\) and \(X_i^{-1}X_j\), which rotates our position residual by \(R(\Delta\theta)^\top\). A rotation does not change a vector's length, and our position noise is the same in \(x\) and \(y\), so the cost is exactly the same with either definition.

## 4. The Jacobians of an Edge

Each residual \(r_{ij}\) depends on only two poses, so its Jacobian has only two non-zero \(3 \times 3\) blocks:{{< sidenote >}}\(\partial r_{ij} / \partial x_i\) is a partial derivative: how much the residual changes when we nudge only pose \(i\). A \(3 \times 3\) block is a small table, 3 rows by 3 columns.{{< /sidenote >}}

$$
A_{ij} = \frac{\partial r_{ij}}{\partial x_i}, \qquad B_{ij} = \frac{\partial r_{ij}}{\partial x_j} .
$$

Let \(c = \cos\theta_i\), \(s = \sin\theta_i\) and \(d = t_j - t_i = (d_x, d_y)\). Then

$$
R_i^\top d = \begin{bmatrix} c\, d_x + s\, d_y \\ -s\, d_x + c\, d_y \end{bmatrix} .
$$

Now we differentiate, one variable at a time.

**With respect to \(t_j\).** \(d\) contains \(+t_j\), so the derivative of \(R_i^\top d\) is \(R_i^\top\). The angle part does not depend on \(t_j\).

**With respect to \(t_i\).** \(d\) contains \(-t_i\), so the derivative is \(-R_i^\top\).

**With respect to \(\theta_i\).** Differentiate each entry of \(R_i^\top d\) with respect to \(\theta_i\) (using \(c' = -s\), \(s' = c\)):

$$
\frac{\partial}{\partial \theta_i} R_i^\top d = \begin{bmatrix} -s\, d_x + c\, d_y \\ -c\, d_x - s\, d_y \end{bmatrix} .
$$

The angle residual \(\theta_j - \theta_i - \Delta\theta\) has derivative \(-1\). (The wrap only adds a constant multiple of \(2\pi\), so it does not change the derivative.)

**With respect to \(\theta_j\).** The position part does not depend on it; the angle part has derivative \(+1\).

Putting it together, with columns ordered \((x, y, \theta)\):

$$
A_{ij} = \begin{bmatrix} -c & -s & -s\, d_x + c\, d_y \\ s & -c & -c\, d_x - s\, d_y \\ 0 & 0 & -1 \end{bmatrix},
\qquad
B_{ij} = \begin{bmatrix} c & s & 0 \\ -s & c & 0 \\ 0 & 0 & 1 \end{bmatrix} .
$$

In code, all edges are handled at once with NumPy arrays:

{{< code file="optimization/post05/pose_graph.py" region="jacobian" title="Build the Jacobian blocks" >}}

Hand-derived Jacobians are the most common source of bugs in this kind of code, so the script compares the full Jacobian with central finite differences at the initial guess. The largest difference, relative to the largest entry, is \(7.5 \times 10^{-10}\) (easy) and \(2.2 \times 10^{-10}\) (hard): the derivation is right.

**Whitening.** Instead of carrying \(\Omega\) around, we multiply each residual and each Jacobian row by \(\Omega^{1/2} = \operatorname{diag}(1/\sigma_{xy}, 1/\sigma_{xy}, 1/\sigma_\theta)\). Then \(\frac{1}{2}\lVert \Omega^{1/2} r \rVert^2 = \frac{1}{2} r^\top \Omega r\), and all formulas from posts 02 to 04 apply unchanged, with \(\Omega = I\).{{< sidenote >}}\(\Omega^{1/2}\) is the square root of \(\Omega\): here, \(1/\sigma\) for each part. \(\lVert \cdot \rVert^2\) is a squared length: square every entry and add them up.{{< /sidenote >}}

In [post 05b](../post05b-sparsity-gauge-and-a-fair-comparison/), we put these blocks into one sparse Jacobian and solve with it.

## Key Takeaways

* The initial guess is the chained noisy odometry: what the robot would believe without loop closures, visibly drifted.
* A 2D pose graph has one residual per edge: the predicted relative pose minus the measured one, with the angle wrapped to \((-\pi, \pi]\). Each edge's Jacobian has two \(3 \times 3\) blocks, \(A_{ij}\) and \(B_{ij}\), which we derived and checked against finite differences.
* Whitening each residual and each Jacobian row with \(\Omega^{1/2}\) lets every formula from posts 02 to 04 apply unchanged, with \(\Omega = I\).

{{< quiz >}}
- q: 'What is the initial guess for the solvers?'
  options:
    - 'The ground truth plus a little noise, so every solver starts close.'
    - 'The noisy odometry chained from the true first pose, with no loop closures.'
    - 'All 400 poses at the origin, so no solver gets a head start.'
  answer: 1
  explain: 'It is what the robot would believe without loop closures, and it is visibly drifted. The easy and the hard case use the same trajectory, the same edges and the same random draws; only the heading noise is 5 times larger in the hard case.'
- q: 'Why is the angle part of every residual wrapped to \((-\pi, \pi]\)?'
  options:
    - 'Because \(179°\) and \(-179°\) are only \(2°\) apart, not \(358°\).'
    - 'Because SciPy cannot handle angles larger than \(\pi\) in a residual.'
    - 'Because wrapping makes \(H\) sparse, so a sparse solver can be used.'
  answer: 0
  explain: 'Without wrapping, a small error looks enormous and the optimizer tries to unwind it with a full turn. For the same reason, the update is \(x \boxplus \delta\): add the step, then wrap every heading.'
- q: 'The residual \(r_{ij}\) of one edge depends on which variables?'
  options:
    - 'On all 400 poses, because the odometry chains every pose to the one before.'
    - 'Only on poses \(i\) and \(j\), so its Jacobian has just two non-zero blocks.'
    - 'Only on pose \(j\), because pose \(i\) is held fixed as the reference.'
  answer: 1
  explain: 'The two blocks are \(3 \times 3\): \(A_{ij}\) and \(B_{ij}\). That is why only 0.33% of the entries of \(J\) are non-zero, and why \(H\) has the pattern of the graph itself.'
- q: 'How does the script check the hand-derived Jacobians?'
  options:
    - 'It compares the full Jacobian with central finite differences at the initial guess.'
    - 'It does not: the derivation in the post is checked by hand instead.'
    - 'It only checks that the final cost agrees with SciPy''s to many digits.'
  answer: 0
  explain: 'The largest difference, relative to the largest entry, is below \(10^{-9}\): \(7.5 \times 10^{-10}\) (easy) and \(2.2 \times 10^{-10}\) (hard). Hand-derived Jacobians are the most common source of bugs in this kind of code.'
- q: 'What does whitening do?'
  options:
    - 'It removes the loop-closure edges whose residuals are too large to trust.'
    - 'It wraps every angle to \((-\pi, \pi]\) before the residual is formed.'
    - 'It multiplies each residual and each Jacobian row by \(\Omega^{1/2}\).'
  answer: 2
  explain: 'Then all formulas from posts 02 to 04 apply unchanged, with \(\Omega = I\). The cost does not change: \(\frac{1}{2}\lVert \Omega^{1/2} r \rVert^2 = \frac{1}{2} r^\top \Omega r\).'
{{< /quiz >}}

**Previous:** [Post 04b: Levenberg-Marquardt in Practice](../post04b-levenberg-marquardt-in-practice/)
**Next:** [Post 05b: Sparsity, Gauge Freedom and a Fair Comparison](../post05b-sparsity-gauge-and-a-fair-comparison/)
