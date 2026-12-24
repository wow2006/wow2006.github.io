---
title: "Post 10c: Loop Closing, Checking a Loop: Guided Search, Optimization and the 20-Inlier Rule"
date: 2026-12-16T17:00:00+03:00
weight: 35
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - loop-closing
  - sim3
  - optimization
  - orb-slam2
  - python
  - cpp
---

[Post 10b](../post10b-loop-closing-similarity-transform-horn-and-ransac/) gave a rough Sim3 from three matches. The loop closer does not trust it. It uses the transform to **find more matches**, **optimizes** it on all of them, and then demands a minimum number of inliers and of matched map points. A loop is closed only when every gate says yes, and a wrong loop bends a good map. This part is those gates and the measurement of the refinement on real frame pairs; [part d](../post10d-loop-closing-what-the-gates-did-in-real-runs/) follows them through the whole system.

## What We Will Learn

* `SearchBySim3`: using the Sim3 to find matches that the bag of words missed, with a check in both directions.
* `OptimizeSim3`: the cost, the Huber kernel, the two rounds, and the 20-inlier rule; then the projection of the loop neighbourhood and the 40-match rule.
* How the rough RANSAC pose and the refined pose compare on real frame pairs.
* What the gates are for: why a rough pose is enough, and why the loop still needs 20 and 40.

---

## 1. The Gates After RANSAC

For a consistent candidate the loop closer does these steps in order (all numbers from `LoopClosing::ComputeSim3`):

1. **Bag-of-words matches** between the current keyframe and the candidate (`SearchByBoW` with ratio 0.75, descriptor distance below 50, an orientation histogram, as in [post 09a](../post09a-relocalization-candidates-and-bow-matches/)). **Fewer than 20: the candidate is dropped** and RANSAC never runs.
2. **RANSAC** of part b with `SetRansacParameters(0.99, 20, 300)`, 5 iterations per candidate in turn.
3. **Guided search** (`SearchBySim3`): the rough Sim3 predicts where each map point of one keyframe must appear in the other. Every point that has no match yet is projected into the other keyframe, within a window of 7.5 pixels times the scale factor of its level, and compared with the descriptors there (at most 100 bits). A pair counts only if **both directions agree**.
4. **`OptimizeSim3`** on all the matches (below). It must keep **at least 20 inliers**.
5. **Projection of the neighbourhood.** The map points of the loop keyframe and of its covisible neighbours are projected with the optimized transform into the current keyframe (window 10 pixels, descriptors at most 50 bits, view angle under 60 degrees). **At least 40 matched map points in total** or the loop is refused.

The rough transform is only used to *guide* the search. That is why a rough pose is enough, and why the 20 bag-of-words matches are asked for before anything else: they are the evidence that RANSAC works on.

{{< code file="slam/post10/loop_closing.py" region="search_by_sim3" title="SearchBySim3: both directions must agree" >}}

## 2. OptimizeSim3

The optimization is a small bundle adjustment on the transform alone, with the two keyframes' poses fixed. Every match gives **two** residuals: the point of keyframe 2 moved by the Sim3 and projected into image 1, and the point of keyframe 1 moved by the inverse and projected into image 2. With the scale fixed there are 6 unknowns. The cost of a match is the sum of the two squared pixel errors, divided by the variance of the pyramid level (as in post 06b), with a **Huber** kernel (as in [post 06b](../post06b-tracking-pose-optimization/)) of \(\delta = \sqrt{10}\).

It runs in two rounds, as in the original:

* **5 iterations**; then every match whose error is above 10 in either image is removed. If fewer than 10 matches are left, it fails (0 inliers).
* **10 more iterations** (5 if nothing was removed), and the inliers are counted again with the same limit.

The result is accepted when it has **at least 20 inliers**. (The original solves this with g2o. Our Python uses Levenberg-Marquardt with numerical Jacobians; our C++ uses Ceres. Both do the same two rounds.)

{{< code file="slam/post10/sim3.py" region="refine" title="OptimizeSim3 without g2o: two rounds, Huber, the 10 and the 20" >}}

## 3. The Rough Pose and the Refined Pose, on Real Pairs

Do the two rounds help? We took real frames of V2_02_medium and V1_02_medium (stereo features of the cache of post 07, every second frame) and made **revisit pairs** with the ground truth: two frames at least 150 frames apart in the cache (15 s) whose cameras are within 1 m and 40 degrees. For each, we matched the descriptors with the ratio test (0.75, distance at most 50), made the 3D points from the stereo depth, ran the RANSAC of part b and then the refinement above, and compared both with the ground truth. We did the same for 40 pairs more than 3 m apart (the negative control). The matching here is a plain nearest neighbour over all points, not the vocabulary-guided one of the real system, so its matches differ.

| 40 pairs each | Matches, median (range) | 20 or more | RANSAC returns a Sim3 | Refined to 20 inliers or more | Error of the RANSAC pose, median (largest) | Error after the refinement, median (largest) |
|---|---|---|---|---|---|---|
| V2_02, revisits | 36 (9 to 118) | 32 | 12 | 11 | 3.45 deg, 252 mm (12.9 deg, 983 mm) | 0.98 deg, 48 mm (8.5 deg, 645 mm) |
| V1_02, revisits | 34 (4 to 150) | 27 | 18 | 16 | 3.35 deg, 194 mm (12.5 deg, 520 mm) | 0.47 deg, 32 mm (4.4 deg, 412 mm) |
| V2_02, elsewhere | 5 (0 to 13) | 0 | **0** | | | |
| V1_02, elsewhere | 7 (1 to 32) | 1 | **0** | | | |

<img src="/images/slam/post10/sim3_real.png" alt="Three panels. Left: matches per pair, sorted, for revisit pairs (blue, rising from 4 to 150, crossing 20 at about the tenth pair) and pairs at other places (red, below 13 except one at 32), for V2_02 and V1_02. Middle: a log-log scatter of rotation error against translation error of the pairs that found a Sim3: the RANSAC results (orange) lie between 0.7 and 13 degrees and 50 to 1000 millimetres, the refined results (blue) between 0.2 and 8 degrees and 6 to 650 millimetres. Right: inliers after the refinement for the pairs that found a Sim3, sorted, from 0 to 134, with a dotted line at 20." class="center">

*The real pairs. Left: matches per pair. Middle: error of the Sim3 against the ground truth, RANSAC only (orange) and refined (blue). Right: inliers after the refinement, with the limit of 20.*

<small>Data: EuRoC MAV dataset, sequences V2_02_medium and V1_02_medium. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: pairs of frames chosen and judged with the ground truth.</small>

* **Real revisits are poor material.** Only 12 of 40 (V2_02) and 18 of 40 (V1_02) returned a Sim3, though 32 and 27 had 20 or more matches. At 1 m and 40 degrees of viewpoint change many descriptors do not match.
* **The refinement helps a lot in the median**: from 3.4 degrees and 20 to 25 cm to 0.5 to 1 degree and 3 to 5 cm. But the largest refined errors (645 and 412 mm) are as large as the typical RANSAC ones: the refinement cannot repair a start that explains the wrong matches. We did not separate the error of our depth and of the ground truth from the error of the method, so these numbers are upper bounds.
* **Other places were never a Sim3**: none of 80 pairs, with 5 to 7 matches in the median. They are stopped at the first gate.
* **Scale.** With the scale free, the 3-point estimates of the pairs that found a Sim3 range from 0.83 to 1.07 (V2_02) and 0.96 to 1.04 (V1_02), medians 0.978 and 0.994, for a true scale of 1: a second reason to fix it with a stereo camera.

## 4. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). Code reference: src/loop/loop_closing.cpp. -->

The turns of RANSAC over the candidates, the refinement and the two last gates are in `LoopClosing::detect` (`src/loop/loop_closing.cpp`). The loop gives each candidate `kLoopRansacChunk = 5` iterations, drops the ones whose solver says it is exhausted, and stops at the first that survives the refinement (the 20-inlier rule is inside `refineAttempt`; the constants are the ones shown in part a).

Then the neighbourhood is projected with the optimized transform (`searchByProjectionWithPose`, radius `kLoopProjectionRadius` = 10) and the loop is refused if `detection.totalMatches` is below `kLoopMinTotalMatches` = 40. Differences to the original, read from the code: our C++ replaces g2o's `OptimizeSim3` by a Ceres solver of the relative pose (`optimizeRelativePose`, fixed scale, two reprojection errors, Huber, chi-square 10, the same 5 and 10 or 5 iterations); the refinement of the RANSAC result on all inliers of part b comes before it. We did not measure whether this changes which loops are accepted.

## 5. Common Bugs

* **Letting RANSAC run for candidates with fewer than 20 BoW matches.** The original drops them first; with so few matches the 3-point hypotheses explain noise.
* **Checking the reprojection in one image.** The guided search and the inliers need both directions.
* **Dropping the Huber kernel**, or counting inliers before the removal round. The 20 limit counts the matches that survive the second round.
* **Taking the number of RANSAC inliers as the number of loop inliers.** They are 21 to 32 at the stop and 56 to 81 after the guided search and the optimization (part d).
* **Forgetting the last gate.** The 40 matched points of the projection are a check that the *neighbourhood* of the old keyframe agrees with the current one, not just the 20 matched points.

## Key Takeaways

* A loop must pass: 20 bag-of-words matches, RANSAC, the guided search, `OptimizeSim3` with at least 20 inliers, and at least 40 matched points in the neighbourhood of the loop keyframe.
* The refinement reduced the median error of the Sim3 on real pairs from about 3.4 degrees and 20 to 25 cm to 0.5 to 1 degree and 3 to 5 cm; it cannot repair a start that is built on wrong matches.
* The gates test agreement among matches, not accuracy against the truth; part d shows what they did in whole runs.

{{< quiz >}}
- q: 'A candidate has 15 bag-of-words matches with the current keyframe. What does the loop closer do?'
  options:
    - 'It runs RANSAC with a budget of 300 iterations.'
    - 'It drops the candidate: fewer than 20 matches, and RANSAC never runs.'
    - 'It runs the guided search to find more matches first.'
  answer: 1
  explain: 'The guided search needs a Sim3, and the Sim3 comes from RANSAC on the bag-of-words matches. Under 20 matches the candidate is dropped (in our runs, every candidate at another place was).'
- q: 'Why does `SearchBySim3` ask for agreement in both directions?'
  options:
    - 'Because the descriptors are not symmetric.'
    - 'To be strict: a pair that is found by projecting from one keyframe into the other, and also the other way round, is much less likely to be an accident than a single projection with a rough transform.'
    - 'Because a stereo camera has two images.'
  answer: 1
  explain: 'The rough Sim3 is only a guide, and a one-way search with a 7.5 pixel window and a 100-bit limit accepts many wrong pairs.'
- q: 'After the first 5 iterations of `OptimizeSim3`, what is done with the matches?'
  options:
    - 'All matches stay and the Huber kernel is switched off.'
    - 'Matches whose error is above 10 in either image are removed; if fewer than 10 are left the optimization fails, otherwise it runs 10 more iterations (5 if none was removed) and counts the inliers again.'
    - 'The 20 best matches are kept and the others are given to RANSAC.'
  answer: 1
  explain: 'This is the two-round structure of the original. The final count of inliers, after the second round, has to be at least 20.'
{{< /quiz >}}

**Previous:** [Post 10b: Loop Closing, the Similarity Transform, Horn's Method and RANSAC](../post10b-loop-closing-similarity-transform-horn-and-ransac/)

**Next:** [Post 10d: Loop Closing, What the Gates Did in Real Runs](../post10d-loop-closing-what-the-gates-did-in-real-runs/)
