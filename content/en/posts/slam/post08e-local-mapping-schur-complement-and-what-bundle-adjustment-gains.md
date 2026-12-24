---
title: "Post 08e: Local Mapping, the Schur Complement and What Bundle Adjustment Gains"
date: 2026-12-16T15:30:00+03:00
weight: 25
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - local-mapping
  - bundle-adjustment
  - schur-complement
  - orb-slam2
  - python
  - cpp
---

[Post 08d](../post08d-local-mapping-fusion-and-local-bundle-adjustment/) set up local bundle adjustment: which keyframes and points move, which are fixed, how outliers are handled. We now have a problem with thousands of unknowns that has to be solved a few times a second. The key is that most of the matrix is zero, and the **Schur complement** turns it into a small system. Then we ask what the adjustment gains: how much one call moves, and what a hundred calls add up to in the trajectory.

## What We Will Learn

* The structure of the normal equations of bundle adjustment, and the **Schur complement**, with real numbers from a keyframe of V1_01_easy.
* How much one call of local bundle adjustment moves the poses and the points.
* What the adjustment gains in the trajectory, with the points free and with the points held fixed.
* How our C++ sets the same problem up with Ceres.

---

## 1. The Schur Complement

A pose has 6 numbers and a point has 3, so for a typical problem of our run (2,896 points and 19 free keyframes; the fixed ones are not unknowns), \(H\) has \(3 \cdot 2896 + 6 \cdot 19 = 8{,}802\) rows and columns. Solving a dense system of that size is out of reach for something that has to run a few times a second.

But \(H\) is mostly zeros. An observation involves exactly one pose and one point, so it only adds to the block of that pose, the block of that point, and the block between them. Group the unknowns by kind, the poses together and the points together, and \(H\) has this block form:

\[
\begin{pmatrix} H_{PP} & H_{PL} \\ H_{PL}^T & H_{LL} \end{pmatrix}
\begin{pmatrix} \Delta_P \\ \Delta_L \end{pmatrix}
= - \begin{pmatrix} \mathbf{g}_P \\ \mathbf{g}_L \end{pmatrix}
\]

with \(P\) for poses and \(L\) for landmarks (points). \(H_{LL}\) is **block diagonal**: one \(3 \times 3\) block per point, since two points are never in the same observation. Inverting it costs one tiny inversion per point. So we eliminate the points, with the **Schur complement**: solve the first row for \(\Delta_L\), put the answer in the second, and what is left is a system for the poses only,

\[
\underbrace{\bigl(H_{PP} - H_{PL} H_{LL}^{-1} H_{PL}^T\bigr)}_{S} \Delta_P = -\mathbf{g}_P + H_{PL} H_{LL}^{-1} \mathbf{g}_L ,
\]

and then \(\Delta_L = -H_{LL}^{-1}(\mathbf{g}_L + H_{PL}^T \Delta_P)\), one \(3 \times 3\) solve per point. \(S\) has only 6 rows per free keyframe. No approximation was made; it is the same step, computed by elimination.

{{< code file="slam/post08/mapping_common.py" region="normal_equations" title="The blocks of H" >}}

{{< code file="slam/post08/mapping_common.py" region="schur" title="Solving by the Schur complement" >}}

<img src="/images/slam/post08/schur_structure.png" alt="Left: a square matrix of 126 by 126 cells, drawn as coloured blocks on white. A diagonal line of small orange 3 by 3 squares fills the top left, a diagonal of larger blue 6 by 6 squares fills the bottom right, and green blocks in the top right and bottom left show where a keyframe sees a point. Right: a small square matrix of 36 by 36 cells, entirely blue" class="center">

*The structure of \(H\) for a piece of the real problem (6 free keyframes and 30 points that at least 3 of them see). The point blocks are diagonal, the keyframes are linked to the points they see, and after eliminating the points what is left is a small, dense matrix \(S\), 6 rows per free keyframe.*

On a real problem, the one of keyframe 40 of our run, we built \(H\) both ways and compared:

```text
keyframes in the problem                39 (15 free, 24 fixed)
points                                  2,728
observations                            8,200
H (3 x 2,728 + 6 x 15 = 8,274 rows)     8,274 x 8,274, 0.35 % of the entries are not zero
S (6 x 15 rows)                         90 x 90
solve the whole system, dense           3,925 ms
solve with the Schur complement         27 ms
largest difference of the two steps     2.98e-13 (the largest entry of the step is 0.526)
```

The two solutions are the same to rounding, and the Schur way is about 150 times faster. (The times are from one run on a busy machine, so read them as an order of magnitude.)

This is why bundle adjustment is feasible in a real-time system. The cost grows with the number of keyframes cubed (the size of \(S\)) and only linearly with the number of points. g2o does the same with its `BlockSolver_6_3` and `LinearSolverEigen` (the "6_3" is the pose and point block sizes), and Ceres in our C++ with `DENSE_SCHUR`.

## 2. What It Gains

Over the 108 calls of the run, the median RMS reprojection error went from 0.94 to 0.90 pixels, and 403 of the 1,355,619 observations (0.03 %) were outliers. That is not much, for a good reason: the tracker has already fitted every pose to the same points, so the start is already close to a minimum, and the floor is the noise of the keypoints.

### One call changes little

For each call we also solved the problem a second way, with the points held **fixed** (only the poses move, like the motion-only optimization of post 06b but for many keyframes at once), and measured how far the free keyframes and the points move:

| | Free keyframes move (median over the calls) | Points move |
|---|---|---|
| Poses only (points fixed) | 0.06 mm (95th percentile 0.23 mm) | not free |
| Joint (poses and points) | 0.58 mm (95th percentile 2.6 mm) | 0.66 mm (95th percentile 3.2 mm) |

With the points fixed the poses hardly move, which is what we expect: the tracker has just fitted them to these very points. When the points move too, everything shifts by about half a millimetre per call, and in a typical call 6 % of the points move by more than a centimetre. Against the ground truth, the free keyframes lie 45 mm from the truth before the call and after it (centres aligned to the ground truth on the fixed keyframes, so the number includes the drift of those), so a single call does not make the measured poses better in a way we can see.

### What a hundred calls add up to

The test is the trajectory. We run the whole mapper with the bundle adjustment switched off, with the points held fixed, and with the joint adjustment, over the same 5 start frames as in post 08f, and measure the ATE of the camera path against the ground truth:

| Local bundle adjustment | Median ATE (mm) | Range over 5 starts (mm) |
|---|---|---|
| none (tracking only) | 76.1 | 46.1 to 301.4 |
| poses only, points fixed | 75.8 | 46.4 to 92.2 |
| **poses and points together** | **39.7** | **38.5 to 41.8** |

Moving the poses alone does nothing. Moving the points and the poses together takes the median from 76 to 40 mm, and, just as important, makes the result **stable**: the five starts differ by 3 mm instead of 255. The mechanism is the points, not the poses. Each call moves them by about 0.7 mm, but they are what the tracker uses for the *next* frames, so a point that has been made consistent with five keyframes is a better reference than one made from a single stereo depth. We did not measure the accuracy of the points directly (there is no ground truth for them), so this is the reading that fits the measurements, not a proof.

A caveat about the size of the gain: the Python tracker without any mapping is less stable than the real one (our C++ tracker alone has 39.0 mm on the full sequence), so a part of what the adjustment repairs is the weakness of our tracker.

## 3. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/optim/local_ba.cpp. -->

The local bundle adjustment is in `src/optim`, with Ceres:

{{< code file="slam/post08/cpp/local_ba_excerpt.cpp" region="problem" title="The local problem (local_ba.cpp)" >}}

{{< code file="slam/post08/cpp/local_ba_excerpt.cpp" region="residual" title="One observation: the residual and its Huber loss" >}}

{{< code file="slam/post08/cpp/local_ba_excerpt.cpp" region="rounds" title="The two rounds" >}}

{{< code file="slam/post08/cpp/local_ba_excerpt.cpp" region="schur" title="Ceres solver options: DENSE_SCHUR with the points eliminated first" >}}

Three things to notice, compared with the original `LocalBundleAdjustment`:

* **Ceres, not g2o.** The solver is Levenberg-Marquardt, the Schur trick is `DENSE_SCHUR` with an ordering that puts the points in the first group (eliminated first) and the poses in the second.
* **The classification is repeated.** After round 1, `classify(false)` re-evaluates **every** observation from the refined poses, including the ones that were dropped before, so an observation that was an outlier at the start can come back. After round 2 the final outliers are chosen the same way, over all observations. In the original, the edges dropped after round 1 are only marked as inactive.
* **Our Python is the same recipe,** with the same iteration counts (5 and 10), thresholds and Huber widths.


## 4. Common Bugs

* **Solving the full \(H\).** It works on a small test, and on a real map it takes seconds.
* **Testing the bundle adjustment on one call.** A single call moves the poses by less than a millimetre; the gain shows only in the trajectory, over many calls.
* **Holding the points fixed "to be safe".** It leaves the poses where the tracker put them (0.06 mm of movement in our run) and the result is the same as without it.
* **Measuring the gain with a single start.** The same configuration gave ATE values from 46 to 301 mm for 5 start frames when no bundle adjustment ran.

## Key Takeaways

* The Schur complement eliminates the points block by block: in our test an 8,274 x 8,274 system became 90 x 90, about 150 times faster, with the same step to 3e-13.
* One call changes little: poses and points move by about half a millimetre, and the poses by a tenth of that when the points are held fixed.
* The gain adds up over the run: the median ATE goes from 76 to 40 mm only when poses and points are optimized together, and the spread over start frames from 255 to 3 mm.
* Our Python tracker alone is less stable than the C++ one, so part of this gain repairs its weakness.

{{< quiz >}}
- q: 'What does the Schur complement do?'
  options:
    - 'It approximates the problem by ignoring the points.'
    - 'It eliminates the point block, which is block diagonal with 3 x 3 blocks, and leaves a small system for the poses only, with the same exact solution.'
    - 'It makes the cost function convex.'
  answer: 1
  explain: 'Inverting H_LL costs one 3 x 3 inverse per point, and S has 6 rows per free keyframe. The step is the same as solving the full system, up to rounding.'
- q: 'Why is the point block H_LL block diagonal?'
  options:
    - 'Because points are numbered in order.'
    - 'Because each observation involves exactly one point, so two different points never share a term of the cost.'
    - 'Because the Huber kernel removes the other terms.'
  answer: 1
  explain: 'Only the block of a point with itself, of a pose with itself and between the pose and the point get a contribution from an observation.'
- q: 'In our run, bundle adjustment with the points held fixed gives the same ATE as no bundle adjustment, while the joint one halves it. What is the best explanation?'
  options:
    - 'The poses are optimized more accurately when the points are free.'
    - 'The tracker has already fitted the poses to these points, so with the points fixed they hardly move; moving the points as well makes them consistent over several keyframes, and later tracking uses them.'
    - 'Fixed points make the solver diverge.'
  answer: 1
  explain: 'The measured movement was 0.06 mm for the poses with the points fixed and 0.58 mm and 0.66 mm for poses and points together. We did not measure the point accuracy directly, so this is the reading that fits.'
{{< /quiz >}}

**Previous:** [Post 08d: Local Mapping, Fusion and Local Bundle Adjustment](../post08d-local-mapping-fusion-and-local-bundle-adjustment/)

**Next:** [Post 08f: Local Mapping, Keyframe Culling and the Whole Run](../post08f-local-mapping-keyframe-culling-and-the-whole-run/)
