---
title: "Post 09c: Relocalization and RANSAC"
date: 2026-12-16T16:10:00+03:00
weight: 30
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - relocalization
  - ransac
  - orb-slam2
  - python
  - cpp
---

[Post 09b](../post09b-relocalization-pnp-and-epnp/) solved PnP for a set of points, and showed that a pose from only 4 noisy points is a hypothesis. In a real relocalization some of the matches are also **wrong** (7 of 37 in the example of part a), and one wrong match among the 4 ruins the pose. **RANSAC** is the way to survive: draw 4 matches, fit, count how many of *all* the matches agree, repeat. ORB-SLAM2 uses its own RANSAC loop around EPnP in `PnPsolver.cc`. We write it in Python, read what the numbers of the original really do, and measure them on synthetic scenes and on our real attempts.

## What We Will Learn

* How **RANSAC** works, and the probability behind the number of iterations.
* The parameters of `PnPsolver` in `Tracking::Relocalization`, and where the code differs from the textbook: the power of 3, the first good hypothesis, the 50 % rule.
* How many wrong matches the original's settings survive, from synthetic scenes.
* What our C++ uses instead.

---

## 1. RANSAC in Plain Words

Imagine 40 matches, 7 of them wrong, and no way to tell which. **RANSAC** (random sample consensus) is a vote:

1. Pick 4 matches at random and fit a pose to them (EPnP).
2. Count how many of *all* the matches agree with that pose: the points whose projection lands within a few pixels of their keypoint. These are the **inliers**.
3. Repeat. Keep a pose with enough inliers.

A pose fitted to 4 good matches agrees with all the other good matches; a pose fitted to a sample with a wrong match agrees with almost none. So the good matches win by votes, however wrong the others are.

How many repeats? If a share \(w\) of the matches is good, a sample of 4 is clean with probability \(w^4\). In \(k\) tries, at least one is clean with probability

\[
P = 1 - \left(1 - w^4\right)^k, \qquad k = \frac{\ln(1 - P)}{\ln\left(1 - w^4\right)}.
\]

For \(w = 0.9\) one try is clean 66 % of the time and 5 tries are enough for 99 %. For \(w = 0.7\), 17 tries for 99 %. For \(w = 0.5\), 72.

<img src="/images/slam/post09/ransac_theory.png" alt="Two plots. Left: the probability of at least one clean sample against the number of iterations from 1 to 100, four curves for inlier shares of 0.3, 0.5, 0.7 and 0.9; the 0.9 curve reaches 1 within 5 iterations, 0.7 within 15, 0.5 reaches 0.9 at 35 iterations (a dashed vertical line), and 0.3 only 0.5 at 100. Right: the share of synthetic scenes solved against the percentage of wrong matches from 0 to 70. The curve for the original settings is at 100 percent up to 30 percent wrong matches and falls to 58, 13 and 0 percent at 40, 50 and 60. The curve for looser settings stays at 95 to 100 percent up to 60 percent and falls to 68 at 70" class="center">

*Left: the formula, for four inlier shares; the dashed line is the 35 iterations of the original. Right: the share of synthetic scenes (100 matches each; 60 scenes per point on the curve) that `pnp_ransac` solves to within 5 cm and 1 degree, for the original's settings and for looser ones. The dashed line marks 50 % wrong matches.*

### What ORB-SLAM2 sets

`Tracking::Relocalization` makes the solver with `SetRansacParameters(0.99, 10, 300, 4, 0.5, 5.991)`: probability 0.99, at least 10 inliers, at most 300 iterations, 4 points per sample, \(\epsilon = 0.5\), and an inlier limit of 5.991. `SetRansacParameters` then computes, for \(N\) matches:

* The inliers a pose needs: \(\max(\lfloor 0.5 N \rfloor, 10, 4)\). **Half of the matches, at least 10.**
* The iterations: \(\lceil \ln(1 - 0.99) / \ln(1 - \epsilon^3) \rceil = 35\), when \(N \ge 20\) (for \(N = 15\) the 10 inliers are 67 % of the matches, \(\epsilon\) becomes 0.67, and the answer is 14).
* The inlier test for a match: squared reprojection error below \(5.991 \, \sigma^2\), where \(\sigma^2\) is \(1.2^{2 \ell}\) for the pyramid level \(\ell\) of the keypoint. 5.991 is the 95 % limit of a chi-square with 2 degrees of freedom (as in post 06b), so the limit is 2.45 px at level 0, 2.94 px at level 1.

{{< code file="slam/post09/reloc_common.py" region="ransac" title="The iteration count and the loop of PnPsolver::iterate" >}}

### Where the code differs from the textbook

* **The power is 3, not 4.** The sample has 4 points, so the textbook count uses \(\epsilon^4\) (72 iterations for \(\epsilon = 0.5\)). The code uses `pow(mRansacEpsilon, 3)`, which gives 35. We do not know why; the three-point (P3P) solvers use 3.
* **The first good hypothesis wins.** The loop does not look for the best of all iterations. The first sample whose pose has the needed inliers is refitted with EPnP on *all* its inliers, and if the refitted pose keeps more than the needed number, the function returns it at once. Only if no iteration does that does it return the best unrefined pose, after the last one.
* **"5 iterations" per call.** `Relocalization` calls `iterate(5, ...)` for each candidate in turn, with the comment "perform 5 RANSAC iterations". But the loop condition is `while(mnIterations < mRansacMaxIts || nCurrentIterations < nIterations)`, with an *or*. As we read it, a call runs until the whole budget of that solver (35 iterations) is used, unless a pose is returned first. So the candidates are tried one after another, not in turns, and our Python does it that way. We did not instrument the original to confirm it.
* **The 50 % rule.** The needed inliers are \(0.5 N\): a candidate whose matches are mostly wrong is dropped, whatever the number of iterations. We measure this next.

## 2. Synthetic Scenes: What the Original's Numbers Cost

`pnp_demo.py` makes scenes of 100 matches where a chosen share is replaced by a random pixel, and runs our `pnp_ransac` with the original's parameters, and with \(\epsilon = 0.2\) (20 inliers needed, at most 300 iterations). It counts a scene as solved when the pose is within 5 cm and 1 degree of the truth (60 scenes per row):

| Wrong matches | Original: solved (median iterations) | \(\epsilon = 0.2\): solved (median iterations) |
|---|---|---|
| 0 % | 100 % (1) | 95 % (1) |
| 10 % | 100 % (3) | 98 % (2) |
| 20 % | 100 % (3) | 97 % (3) |
| 30 % | 100 % (8) | 98 % (4) |
| 40 % | 58 % (28) | 100 % (8) |
| 50 % | 13 % (35) | 97 % (22) |
| 60 % | 0 % (35) | 98 % (74) |
| 70 % | 0 % (35) | 68 % (194) |

And how often one sample gives a pose that has the 50 inliers a 100-match scene needs:

| Inlier share \(w\) | \(w^4\) | Samples whose pose reaches 50 inliers |
|---|---|---|
| 0.5 | 0.062 | 0.002 |
| 0.7 | 0.240 | 0.091 |
| 0.9 | 0.656 | 0.313 |

(3,000 samples per row.) What we read from it:

* **The original's settings are safe up to 30 % wrong matches, and fail beyond 40 %.** This is the 50 % rule: with 45 % wrong matches, 55 % are good and the gate wants 50 %, with noise on top. Looser settings (fewer needed inliers, more iterations) go much further, at the cost of up to 200 iterations. The original chose cheap and strict: a candidate that fails is replaced by another, or by the next frame.
* **A clean sample is not enough.** At \(w = 0.9\), \(w^4 = 0.66\), yet only 31 % of the samples reach 50 inliers. The rest are clean but noisy: a 4-point pose is a bad pose (part b), and the gate counts inliers *before* the refit. This is why the formula's iteration count is a lower bound, and why a real run needs more than the formula says.
* **The refit is what makes the final pose good.** A hypothesis with at least 50 inliers is refitted on all of them, and the refit is as accurate as the 15 to 50 point rows of the first table of part b.

## 3. What Happens on Real Matches

On our 241 successful attempts (part d has the whole table), the matches of the winning candidate are good: a median of 44 matches from the bag of words and 38 inliers of the PnP pose. The RANSAC needed a median of **3 iterations** (the formula says 35; the first sample that works ends the loop), and at most 35. Python takes a median of 6.8 ms for RANSAC and the optimization together (part d). When the matches are bad, the loop uses its 35 iterations and gives up: that is what the 16 attempts that failed in RANSAC did.

## 4. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpt is from src/tracking/tracker.cpp. -->

Our C++ does **not** port `PnPsolver`. The roadmap said "start with `cv::solvePnPRansac`; own EPnP optional", and the own EPnP is not written. `relocalizeAgainst` calls OpenCV's `solvePnPRansac` with the AP3P solver (three points and a fourth to choose the solution), 300 iterations, a limit of 4 px, confidence 0.99, and needs 10 inliers:

{{< code file="slam/post09/cpp/relocalization_excerpt.cpp" region="pnp" title="The pose from the matches (tracker.cpp)" >}}

So the C++ differs from the original, and from our Python, in this step:

* **The solver.** AP3P instead of EPnP; 4 px for every level, instead of 2.45 px times the level scale.
* **The loop.** OpenCV's RANSAC, with its random generator seeded the same way every run (the result is deterministic and a unit test checks it), not the first-good-hypothesis loop above.
* **The inlier gate.** 10 inliers, not half of the matches.

Whether this changes how often our C++ relocalizes we have not measured against the original. Part e shows what the C++ does on the same sequence.

## 5. Common Bugs

* **Trusting 4 points.** The pose of a minimal sample is a hypothesis; its error is in metres, not millimetres (part b). Count inliers on all the matches, then refit.
* **Checking inliers in pixel units of level 0.** A keypoint found at pyramid level 4 has a position error 2 times larger (1.2 to the power 4). The original multiplies the limit by the level's \(\sigma^2\).
* **Points behind the camera.** A wrong pose can put points at \(Z_c < 0\): their "projection" lands inside the image. Our `reproj_error2` gives them an infinite error.
* **Signs and reflections.** EPnP's null-space solution has an arbitrary sign: the code flips it when the first point comes out behind the camera. And the final rigid alignment can return a reflection (determinant -1); the code flips a row of the rotation, as `PnPsolver.cc` does.
* **Mixing world-to-camera and camera-to-world.** PnP gives \(T_{cw}\); the map stores camera centres. A wrong inverse puts the camera at the wrong end of the room.

## Key Takeaways

* RANSAC: draw 4, fit, count inliers, repeat; the number of tries is \(\ln(1-P) / \ln(1 - w^4)\). The original takes the first pose with at least half of the matches as inliers (refit on them), and sets 35 iterations from \(\epsilon^3\).
* With the original's settings, synthetic scenes are solved up to 30 % wrong matches and not beyond 40 %; looser settings reach 60 %, at up to 200 iterations. On real matches the median is 3 iterations.
* Our C++ uses OpenCV's `solvePnPRansac` with AP3P instead of the original's EPnP and loop.

{{< quiz >}}
- q: 'A third of the matches are wrong (w = 0.67). About how many RANSAC samples of 4 do we need to be 99 % sure that at least one is clean?'
  options:
    - 'About 5.'
    - 'About 21, from ln(0.01) / ln(1 - 0.67^4).'
    - 'About 300, the maximum of the original.'
  answer: 1
  explain: '0.67^4 = 0.20, ln(1 - 0.20) = -0.223, ln(0.01) = -4.6, and 4.6 / 0.223 = 20.6, so 21 samples (17 for w = 0.7). The original uses 35, from epsilon^3.'
- q: 'The original relocalizes with 100 BoW matches, of which 45 are right and noise-free. What does PnPsolver::iterate do?'
  options:
    - 'It finds the pose: 45 inliers are plenty.'
    - 'It can never accept a pose: it needs max(0.5 x 100, 10) = 50 inliers, so after 35 iterations it returns nothing.'
    - 'It lowers the threshold until 45 matches are enough.'
  answer: 1
  explain: 'The inliers a pose needs are N x epsilon with epsilon = 0.5. Our synthetic test shows the same: with 50 % wrong matches the original settings solve 13 % of the scenes.'
- q: 'Why does the solver refit the pose on all inliers of the first good hypothesis?'
  options:
    - 'Because EPnP only works with more than 100 points.'
    - 'A pose from 4 points is noisy (our synthetic table: 4 points are off by 4 m in one scene of ten); on 40 or more inliers the same method is accurate to centimetres or better.'
    - 'To remove the sign ambiguity of the solution.'
  answer: 1
  explain: 'The first table of part b: 4 points have a 90th percentile error of 4.4 m; 15 points 23 mm; 50 points 11 mm.'
{{< /quiz >}}

**Previous:** [Post 09b: Relocalization, PnP and EPnP](../post09b-relocalization-pnp-and-epnp/)

**Next:** [Post 09d: Relocalization, Optimization and the 50 Inlier Rule](../post09d-relocalization-optimization-and-the-50-inlier-rule/)
