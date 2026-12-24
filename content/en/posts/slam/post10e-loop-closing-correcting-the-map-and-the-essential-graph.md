---
title: "Post 10e: Loop Closing, Correcting the Map and the Essential Graph"
date: 2026-12-16T17:20:00+03:00
weight: 37
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - loop-closing
  - pose-graph
  - essential-graph
  - orb-slam2
  - python
  - cpp
---

A loop has passed every gate of [part c](../post10c-loop-closing-checking-a-loop-guided-search-and-optimization/), and the Sim3 says where the current camera really is relative to the old keyframe. Now the map has to change. The current keyframe gets the corrected pose, its neighbours follow, the map points move with them, duplicate points of the two sides are fused. That fixes one end of the loop, and the rest of the trajectory, the hundred keyframes between the old place and the new, has to be bent so that the graph stays smooth. For this ORB-SLAM2 optimizes a small **essential graph** of poses only, which is the pose graph of [numerical optimization 05a](../../numerical-optimization/post05a-pose-graph-residuals-and-jacobians/) with edges chosen from the covisibility graph.

## What We Will Learn

* The steps of `CorrectLoop`: the corrected pose, the neighbours, the points, the fusion, the new links.
* What the essential graph contains (spanning tree, strong covisibility links, loop edges), what its residual is, and why one keyframe is fixed.
* What a loop edge does on a synthetic ring, where everything is known.
* What the correction did to the five real loops of part d, stage by stage, measured against the ground truth.

---

## 1. `CorrectLoop`, Step by Step

The original stops local mapping first (a loop correction and a local mapping cannot both change the map) and aborts a global bundle adjustment that is still running. Then:

1. **The current keyframe.** Its new pose is \(S_{cw}\), the pose that the Sim3 gives: the loop keyframe's pose combined with the transform between the two keyframes.
2. **Its covisible neighbours** (at least 15 shared points) keep their pose **relative to the current keyframe**: the new pose is \(T_{ic}\,S_{cw}\) with \(T_{ic} = T_{iw} T_{wc}\), the old relative pose. The group moves as one rigid block, so the local map stays in shape.
3. **The map points** of those keyframes move with them: each point is taken into the camera of the keyframe with the old pose and back to the world with the corrected pose. A point is moved once (the original marks it with `mnCorrectedByKF`).
4. **Fusion.** The points that the Sim3 matched in the loop neighbourhood replace the current keyframe's points at the same keypoints (or are added as new observations). Then the whole neighbourhood of the loop keyframe is projected into every corrected keyframe (`SearchAndFuse`: window 4 px times the scale, descriptors at most 50 bits), and a point that is already there is replaced by the loop point. Two copies of the same wall become one point that both sides observe.
5. **New covisibility links.** After the fusion the corrected keyframes share points with keyframes on the other side. The links that did not exist before are the **loop connections**; they carry the information of the loop into the graph.
6. **The essential graph** (below), then the **loop edge** between the two keyframes is recorded (both ways; a keyframe with a loop edge is never culled), and a **global bundle adjustment** starts in its own thread (part f). Local mapping is released.

The Python version is `LoopCloser.correct_loop` in `loop_closing.py` (region `correct_loop`), which also snapshots the keyframe positions after each step for the measurements below.

What it did in the five real loops of part d (times are from our single-threaded Python, on a machine that was busy):

| Run, loop | Current keyframe moved | Points moved | Points fused | New links | Graph edges | Graph cost before, after (accepted iterations) | Correction time |
|---|---|---|---|---|---|---|---|
| V2_02 seed 0, 88 to 7 | 0.019 m | 1,236 | 275 | 163 | 701 | 0.00169, 0.000169 (3) | 1.2 s |
| V2_02 seed 1, 87 to 9 | 0.136 m | 1,189 | 330 | 133 | 707 | 0.0482, 0.000724 (4) | 1.5 s |
| V2_02 seed 1, 119 to 49 | 0.275 m | 1,923 | 366 | 918 | 812 | 0.0594, 0.00241 (4) | 2.2 s |
| V2_02 seed 2, 87 to 9 | 0.131 m | 1,189 | 330 | 133 | 707 | 0.045, 0.000676 (4) | 1.5 s |
| V1_02, 80 to 46 | 0.034 m | 1,467 | 340 | 99 | 374 | 0.000842, 0.000247 (3) | 0.8 s |

The correction moves the current keyframe by 2 to 28 cm (these loops were closed early, before much drift had accumulated), and fuses 275 to 366 points. The graph cost falls by a factor of 3 to 67 in 3 or 4 iterations.

## 2. The Essential Graph

After steps 1 to 5 the neighbourhood of the current keyframe is in the right place, and the keyframes just *before* it are not: they are connected to the neighbourhood by relative poses that the correction has stretched. A full bundle adjustment over all points would fix everything, but it is expensive, and it needs a start close to the answer. So ORB-SLAM2 first solves a **pose graph**, with only the keyframe poses as unknowns:

* **Vertices:** all keyframes (the corrected neighbourhood starts at its corrected pose, the others at their poses).
* **Edges**, each an observed relative pose \(T_{ji}\) between two keyframes:
  * the **spanning tree**: every keyframe is connected to its *parent*, the keyframe it shared most points with when it was created (and if the parent is culled the children are re-attached to their strongest remaining link);
  * the **strong covisibility links**: pairs that share **at least 100 points**;
  * the **loop edges**: the new loop connections (these use the *corrected* poses, so they say what the loop changed; like the covisibility links they need 100 shared points, except the link between the current and the loop keyframe) and the loop edges of earlier loops.
* **All the other measurements are taken from the poses before the correction**, so the graph keeps the *shape* of the map, and only the loop edges push it.
* **One keyframe is fixed**, the loop keyframe. This is the *gauge* of [numerical optimization 05b](../../numerical-optimization/post05b-sparsity-gauge-and-a-fair-comparison/): the cost does not change if every pose is moved together, so without an anchor the system has free directions (the matrix is singular), and the fix removes them.

The residual of an edge between keyframes \(i\) and \(j\) with the measured relative pose \(T_{ji}\), when the estimated world-to-camera poses are \(T_{iw}\) and \(T_{jw}\), is the 6-vector

\[ r_{ij} = \log\!\left( T_{ji}\, T_{iw}\, T_{jw}^{-1} \right), \]

which is zero when the estimate agrees with the measurement. This is the residual of 05a, now in 3D (with \(\log\) of SE(3) from [post 01d](../post01d-poses-se3-and-small-updates/)). All edges have the same weight (the original uses an identity information matrix), and with a stereo camera the scale is fixed, so each pose has 6 numbers. The optimization is 20 iterations of Levenberg-Marquardt (as in [05c](../../numerical-optimization/post05c-pose-graph-benchmark-gd-gn-lm/)). Last, **every map point follows its reference keyframe**: it is taken into the old camera of the keyframe that created it and back to the world with the new pose.

The Python version is `LoopCloser.optimize_essential_graph` (region `essential`), with the optimizer in `essential_graph.py` (Levenberg-Marquardt on sparse normal equations, finite-difference Jacobians).

## 3. A Ring Where Everything Is Known

We built a ring of 100 keyframes (radius 3 m) whose odometry has a bias of 0.15 degrees of turn per step, so the chain does not close. Edges join each keyframe to the next three (like strong covisibility links), measured on the drifting chain; one loop edge joins the last keyframe to the first with the true relative pose plus a little noise (2 cm, 0.2 degrees). The first keyframe is fixed. (`pose_graph_demo.py`, seed 10.)

<img src="/images/slam/post10/essential_graph.png" alt="Left: top view of a ring of 100 keyframes of radius 3 metres. The truth is a thick grey circle; the chained odometry in red is a circle that is shifted and does not close, with its last keyframe a little before the start; after the essential graph, in green, the ring is close to the truth and closed. Right: the keyframe error against the truth after SE3 alignment: before (red) it is 410 millimetres at keyframe 0, falls to 15 around keyframe 45 and rises to 480 at keyframe 99; after (green) it is about 50 millimetres everywhere. A dashed blue line shows how far each keyframe moved, rising from 0 to 790 millimetres." class="center">

*Left: the chain (red) does not close; after the optimization (green) it does. Right: the error of each keyframe, and how far each one moved (dashed).*

* The graph has 295 edges. The cost goes from 0.696 to 0.0083 in 4 accepted iterations.
* The gap between the first and the last keyframe goes from **0.726 m to 0.068 m**; the ATE of the keyframes from 213 mm (largest 477) to **38 mm** (largest 53).
* **The correction is spread over the whole loop.** Keyframe 0 does not move (it is fixed), keyframe 25 moves 79 mm, 50 moves 297 mm, 75 moves 608 mm, 99 moves 789 mm. Nobody absorbs the whole correction: this is the point of closing the loop in a graph and not by moving only the last keyframes.
* **Without the loop edge nothing happens.** The same graph with only the chain edges is already satisfied (cost 3e-26) and moves by 0.000 mm. The loop edge is the only information that is new, which is why a *wrong* loop edge does so much damage.
* **The extra links add nothing here**: with only the chain's tree edges plus the loop edge the ATE is 35 mm, as good as with three links per keyframe (38 mm). On this clean ring they have nothing to stiffen; we did not test their effect on a real map.

## 4. What the Correction Did in the Real Runs

The Python run records the position of every keyframe after each stage: before the loop, after the Sim3 correction and fusion (steps 1 to 5 without the graph), after the essential graph, and after the global bundle adjustment (part f). Here is the ATE of the keyframes that existed at that moment (rigid alignment to the ground truth, RMSE over all of them and the largest error, in mm), which is not the final ATE of the run:

| Run, loop | Before | After the Sim3 step | After the essential graph | After the global BA |
|---|---|---|---|---|
| V2_02 seed 0, 88 to 7 | 53.6 / 108.5 | 53.4 / 109.0 | 53.6 / 107.0 | 39.4 / 78.1 |
| V2_02 seed 1, 87 to 9 | 52.8 / 111.7 | 47.5 / 123.4 | 35.5 / 68.9 | 65.8 / 156.8 |
| V2_02 seed 1, 119 to 49 | 68.9 / 135.9 | 93.1 / 212.6 | 89.9 / 199.9 | 38.0 / 123.0 |
| V2_02 seed 2, 87 to 9 | 52.8 / 111.7 | 47.4 / 122.9 | 35.7 / 69.2 | 62.2 / 147.1 |
| V1_02, 80 to 46 | 16.3 / 40.3 | 13.9 / 33.8 | 13.3 / 28.9 | 13.4 / 29.4 |

What we read from it (these are five loops of four runs, not a statistic):

* **In two of the five loops the essential graph is clearly the stage that helps** (47.5 to 35.5 mm and 47.4 to 35.7 mm), and the largest error falls by about 40 % in these two V2_02 cases. In the other three it changes the ATE by less than 4 mm (13.9 to 13.3, 93.1 to 89.9, 53.4 to 53.6 mm), which we do not count as a difference.
* **When the Sim3 is imprecise, the correction makes things worse first.** The loop 119 to 49 (0.21 m and 3 degrees off, part d) raised the ATE from 68.9 to 93.1 mm at the Sim3 step and left it at 89.9 mm after the graph: the graph trusts the loop edge as much as every other edge, and cannot tell that it is imprecise. The global bundle adjustment brought it down to 38.0 mm, because it works on the observations, not on the loop edge.
* **In seed 0 the essential graph did nothing visible** (53.6 to 53.6 mm): the loop was closed after 88 keyframes with a Sim3 that moved the current keyframe by only 2 cm. The global BA changed the error from 53.6 to 39.4 mm.
* **In the other two loops of V2_02 (87 to 9) the global BA raised the ATE** from 35.5 to 65.8 mm and from 35.7 to 62.2 mm. We come back to this in part f: the global BA of the original is a plain least squares of 10 iterations, and it is not always an improvement.

<small>Data: EuRoC MAV dataset, sequences V2_02_medium and V1_02_medium. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: figures drawn from the output of our own runs and the ground truth.</small>

## 5. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/loop/loop_closing.cpp and src/optim/essential_graph.cpp. -->

The same step 1 to 3 in `planCorrection` (a read-only plan that is applied under a write lock afterwards): the neighbourhood keeps its pose relative to the current keyframe, and every point is moved once:

{{< code file="slam/post10/cpp/correction_excerpt.cpp" region="plan" title="planCorrection (loop_closing.cpp)" >}}

The essential graph is solved with Ceres, with the residual of the formula above (`RelativePoseCost` in `essential_graph.cpp`: `log(measured * Tiw * Tjw.inverse())`, the Jacobians by automatic differentiation of Sophus' `log`).

Differences to the original, read from the code: the solver is Ceres (sparse normal Cholesky, 20 iterations, no robust loss) instead of g2o's Levenberg; the spanning tree is not stored as such, the parent is the strongest covisible keyframe at first sight and re-derived if culled; the weight limit of 100 is `kEssentialGraphMinWeight`; the correction runs right after local mapping in our pipeline (the `--threaded` mode is not combined with loop closing), and takes a lock on the shared map in steps (read the plan, write the move, solve without a lock, write the result); and if the essential graph fails or is stopped, the loop is **not recorded** (no loop edge, not counted) and the neighbourhood stays moved, so that the next detection can try again.

## 6. Common Bugs

* **Measuring the tree and covisibility edges on the corrected poses.** Then the graph is satisfied before the loop edge acts and nothing is spread. The measurements come from the poses before the correction; only the loop connections use the corrected ones.
* **Moving a point once per keyframe that sees it.** A point seen by 10 corrected keyframes would be moved 10 times. Each point is moved once, by one reference.
* **Forgetting to fix a keyframe.** The graph has free directions (a rigid motion of everything) and the linear system is singular.
* **Updating the keyframes but not the points** (or the points of the neighbourhood but not the rest). The points follow their reference keyframe, in the corrected neighbourhood and after the graph.
* **Culling a keyframe that has a loop edge.** The original sets `mbNotErase` on both keyframes; without it the loop edge can disappear and the next graph has no loop information.
* **Trusting the loop edge as much as everything else.** The graph has an identity information matrix, so an imprecise Sim3 pulls as hard as a good one (our 0.21 m loop).

## Key Takeaways

* `CorrectLoop` gives the current keyframe the pose \(S_{cw}\), moves its covisible neighbours and their points rigidly with it, fuses duplicate points, creates the loop connections and optimizes the essential graph.
* The essential graph has keyframe poses only: the spanning tree, covisibility links with at least 100 shared points and the loop edges, with the loop keyframe fixed as the gauge; its residual is \(\log(T_{ji} T_{iw} T_{jw}^{-1})\).
* On a synthetic ring, one loop edge brought the ATE from 213 to 38 mm and spread the correction (0 to 789 mm) over the keyframes; without the loop edge the graph does not move.
* In five real loops the correction moved the current keyframe by 2 to 28 cm, fused 275 to 366 points, and the essential graph clearly lowered the ATE of the keyframes in two of five (by less than 4 mm in the others); an imprecise Sim3 made the error worse at the correction step.

{{< quiz >}}
- q: 'In the essential graph, the measurements of the spanning-tree and covisibility edges are the relative poses before the correction. Why?'
  options:
    - 'Because the corrected poses are not available yet.'
    - 'So that the graph keeps the shape of the map, and the loop edges are the only constraints that push: the optimizer spreads the loop correction over the keyframes instead of undoing it.'
    - 'Because the covisibility edges do not exist after the fusion.'
  answer: 1
  explain: 'If they were measured after the correction, the graph would already be satisfied at the corrected poses and nothing would be spread (the ring without a loop edge moved 0.000 mm).'
- q: 'Why is one keyframe, the loop keyframe, fixed in the optimization?'
  options:
    - 'Because it is the only keyframe that has a correct pose.'
    - 'To remove the gauge freedom: the cost is unchanged if all poses move together, so without an anchor the system is singular.'
    - 'To save time, since fixed keyframes need no residuals.'
  answer: 1
  explain: 'The same gauge as in numerical optimization 05b, in 3D. The anchor keeps the poses near where they are.'
- q: 'One of our loops had a Sim3 that was 0.21 m and 3 degrees off. What did the essential graph do about it?'
  options:
    - 'It found the error and removed the loop edge.'
    - 'Nothing useful: with identical weights the graph trusts the loop edge as much as the others, and the ATE stayed at 89.9 mm after it (68.9 before the loop); only the global bundle adjustment on the observations brought it to 38.0 mm.'
    - 'It reduced the ATE to the level of the other loops.'
  answer: 1
  explain: 'A pose graph only knows relative poses; the observations that could show the error are not in it.'
{{< /quiz >}}

**Previous:** [Post 10d: Loop Closing, What the Gates Did in Real Runs](../post10d-loop-closing-what-the-gates-did-in-real-runs/)

**Next:** [Post 10f: Loop Closing, Global Bundle Adjustment and the Whole Python System](../post10f-loop-closing-global-bundle-adjustment-and-the-whole-python-system/)
