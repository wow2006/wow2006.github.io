---
title: "Post 10b: Loop Closing, the Similarity Transform, Horn's Method and RANSAC"
date: 2026-12-16T16:50:00+03:00
weight: 33
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - loop-closing
  - sim3
  - horn
  - ransac
  - orb-slam2
  - python
  - cpp
---

[Post 10a](../post10a-loop-closing-drift-and-loop-candidates/) ended with a list of candidates: keyframes that *might* be at the place where the camera is now. Bag of words only says "similar", and the correction needs more: the **transform between the old keyframe and the current one**. We get it from matched points whose 3D positions both keyframes know, with a closed-form formula of Horn and a RANSAC loop around it. The transform is called **Sim3**, a similarity transform, and in ORB-SLAM2 it has a seventh number that a stereo camera never uses.

## What We Will Learn

* What a Sim3 is, why ORB-SLAM2 uses one, and what `fixScale` means for our stereo camera.
* Horn's method: the centroids, the 4 x 4 matrix, the eigenvector that is the rotation.
* The RANSAC loop of `Sim3Solver`: 3-point samples, the inlier test in both images, the iteration budget, the 5-iteration turns.
* What we measured: synthetic scenes with known answers (real EuRoC frame pairs follow in part c, together with the refinement).

---

## 1. What Is a Sim3, and Why Not an SE(3)?

Call the old keyframe 2 and the current keyframe 1. A point seen by both has two 3D positions, \(X_2\) in the frame of the old camera and \(X_1\) in the frame of the new one, both measured from their own stereo depth. A **similarity transform** relates them:

\[ X_1 = s\,R\,X_2 + t, \qquad R \in SO(3),\; t \in \mathbb{R}^3,\; s > 0 . \]

That is seven numbers: three for the rotation, three for the translation, one for the scale. With \(s = 1\) it is the rigid motion SE(3) of [post 01d](../post01d-poses-se3-and-small-updates/).

Why a scale at all? A **monocular** camera does not know the size of the world, and its scale **drifts**: after a long walk the map may be 10 % too big at the end. Closing a loop then has to fix the scale too, so the loop transform needs 7 numbers.

For a **stereo** camera the baseline gives the metric scale, and ORB-SLAM2 sets `mbFixScale = (mSensor != MONOCULAR)` in `System.cc`. With the flag on, the solver computes no scale (it stays 1) and the optimization zeroes the scale part of its update (`VertexSim3Expmap::oplusImpl`), so the "Sim3" is an SE(3) with the machinery of a Sim3. The names (`Sim3Solver`, `OptimizeSim3`, `Scw`) stay. We use stereo, so for us \(s = 1\) everywhere, and we keep the 7-number version in the code to see what the flag removes.

## 2. Horn's Method

Given N matches \(X_{1,i} \leftrightarrow X_{2,i}\), we want the \(s, R, t\) that minimize \(\sum_i \| X_{1,i} - (sRX_{2,i} + t)\|^2\). Horn (1987) solved it in closed form:

1. **Translation first.** Take the centroids \(c_1, c_2\) and the centred points \(a_i = X_{2,i} - c_2\) and \(b_i = X_{1,i} - c_1\). The best transform maps centroid to centroid, so \(t = c_1 - s R c_2\) once \(s\) and \(R\) are known.
2. **Rotation.** We want to rotate the \(a_i\) onto the \(b_i\): maximize \(\sum_i b_i \cdot (R a_i)\). Write R as a unit quaternion \(q\); the sum is a quadratic form \(q^T N q\), where the symmetric 4 x 4 matrix N is built from the 3 x 3 matrix \(M = \sum_i a_i b_i^T\) (its trace and its differences and sums of off-diagonal pairs, see the code). The maximum is the **eigenvector of the largest eigenvalue** of N. A quaternion has no gimbal lock and the result is always a valid rotation.
3. **Scale.** \(s = \sum_i b_i \cdot (R a_i) \,/\, \sum_i \|a_i\|^2\), or 1 if the scale is fixed. (Horn's paper also gives a symmetric form; ORB-SLAM2 uses this asymmetric one, and so do we.)

Three points are the minimum (they give 9 equations for the 7 unknowns) and more points just average the noise.

{{< code file="slam/post10/sim3.py" region="horn" title="Horn's closed form, as in Sim3Solver::ComputeSim3" >}}

We checked it on synthetic data with a known answer (`sim3_demo.py`): on noise-free matches the error is rounding (translation errors of 4e-15 to 9e-15 m, rotation 0 degrees, for 3 and for 50 points, scale 1 and 1.3). With the scale fixed it agrees with the SVD method of Umeyama that we used for the ATE in [post 00b](../post00b-orb-slam2-tour-euroc-and-error/): the rotations are identical and the translations differ by 1e-15 m. On a noisy set with true scale 1, the scale of Horn's formula and of Umeyama's are both 1.0003.

## 3. RANSAC Around It

The matches of the loop are not clean: a keyframe pair has a few dozen matches, some of them wrong. `Sim3Solver` is a RANSAC loop like those of posts 09b and 09c:

1. Pick **3** matches at random, compute a Sim3 from them with Horn.
2. Count the inliers: a match is an inlier if **both** reprojection errors are small: \(X_2\) moved by the transform and projected into image 1 against where it was seen there, and \(X_1\) moved by the inverse and projected into image 2. The squared error must be below \(9.210\,\sigma^2\), the 99 % limit of a chi-square variable with 2 degrees of freedom, with \(\sigma^2 = 1.2^{2\ell}\) for the pyramid level \(\ell\) of the keypoint ([post 06b](../post06b-tracking-pose-optimization/)).
3. Keep the best hypothesis (the original replaces it when the count is *equal or* larger: `>=`). **Stop as soon as a hypothesis has more than 20 inliers.**
4. The budget is the usual \(\lceil \log(1-p) / \log(1-\epsilon^3) \rceil\) with \(p = 0.99\), \(\epsilon = 20/N\) (20 inliers out of N matches), at most 300. For N = 30 it is 14 iterations, for 60 it is 123, for 100 or more it is 300.

`ComputeSim3` does not run one keyframe to the end: it gives **5 iterations** to each candidate in turn, and returns as soon as one of them has a result. A candidate whose budget is exhausted is dropped. This way a cheap, good candidate is not delayed by an expensive, bad one.

{{< code file="slam/post10/sim3.py" region="ransac" title="The budget and the RANSAC loop of Sim3Solver (NumPy)" >}}

### How often does it find the answer?

`sim3_demo.py` makes scenes with 3D points at 1.5 to 6 m, a random Sim3, 0.5 px of noise on each pixel and 0.3 px on the right-hand pixel of the stereo depth, replaces a fraction of the matches by wrong ones, runs the loop as `ComputeSim3` does and calls it a success when the result is within 5 degrees and 0.25 m of the truth. 200 trials per cell:

<img src="/images/slam/post10/sim3_ransac.png" alt="Three lines of the percentage of trials in which a correct Sim3 is returned against the percentage of wrong matches (0, 30, 50, 70, 80). With 100 matches: 99.5, 92, 43.5, 5 and 0 percent. With 60 matches: 91.5, 39.5, 3, 0.5 and 0 percent. With 30 matches: 4.5 percent at no wrong matches and 0 percent for the others." class="center">

*Success of the RANSAC loop of `Sim3Solver` on synthetic stereo scenes (seed 10, 200 trials per point).*

| Matches (budget) | 0 % wrong | 30 % | 50 % | 70 % |
|---|---|---|---|---|
| 100 (300 iterations) | 99.5 % | 92.0 % | 43.5 % | 5.0 % |
| 60 (123) | 91.5 % | 39.5 % | 3.0 % | 0.5 % |
| 30 (14) | 4.5 % | 0 % | 0 % | 0 % |

* **A wrong result was almost never accepted**: 0.5 % in 1 cell, 0 in all the other 14 (a result that is accepted but wrong would be the dangerous kind).
* **The number of matches is what matters.** With 30 matches the budget is 14 iterations, and even with no wrong match success is 4.5 %: a 3-point hypothesis is noisy and rarely explains 21 of 30 matches. This is the cost of asking for more than 20 inliers; it is the original's rule.
* **The budget is a gamble on \(\epsilon\).** The formula assumes that 20 of N matches are good. At 60 matches with 50 % wrong, there are only 30 good ones and success is 3 %.

## 4. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/loop/sim3_solver.cpp. -->

`Sim3Solver` is the same algorithm. Horn's matrix in Eigen, with the largest eigenvector found by a Jacobi iteration on the symmetric 4 x 4:

{{< code file="slam/post10/cpp/sim3_excerpt.cpp" region="horn" title="alignHorn (sim3_solver.cpp)" >}}

The differences to the original and our Python, read from the code:

| | Original, our Python | Our C++ |
|---|---|---|
| Scale if not fixed | \(\sum b\cdot Ra / \sum\|a\|^2\) (asymmetric) | \(\sqrt{\sum\|b\|^2 / \sum\|a\|^2}\) (symmetric); not used with a stereo camera |
| A better hypothesis replaces the best | with `>=` | only with `>` |
| After the first hypothesis with more than 20 inliers | the transform of the 3 points is returned | Horn is run again on **all inliers** of that hypothesis; the result is kept if it has at least as many inliers |
| Random numbers | DBoW2's `Random::RandomInt` / NumPy | `mt19937`, a partial Fisher-Yates shuffle (portable across standard libraries) |

The budget and the number of iterations are the same formula (`kLoopRansacChunk = 5` iterations per turn).

## 5. Common Bugs

* **Taking the eigenvector of the smallest eigenvalue**, or of a non-symmetric N. The rotation is the eigenvector of the *largest* eigenvalue of the symmetric matrix.
* **Mixing the direction.** Our convention is \(X_1 = sRX_2 + t\) (the points of keyframe 2 are moved into keyframe 1). Swapping the two sets gives the inverse transform, the rotation transposed and the translation \(-R^T t / s\); used where the other one is expected, every corrected pose is wrong.
* **Checking the error in one image only.** A hypothesis can fit in image 1 and not in image 2, in particular when the scale is wrong. The original checks both.
* **Using the \(\epsilon\) of the real inlier ratio.** The budget uses \(20/N\), the *required* inliers, not the unknown real fraction.
* **Trusting the 3-point pose.** It is a start for the refinement of part c, not the answer.

## Key Takeaways

* A Sim3 has 7 numbers; with a stereo camera `fixScale` is true and the scale stays 1, so the loop transform is an ordinary rigid motion.
* Horn's closed form: centroids, a 4 x 4 symmetric matrix from the point sets, the rotation as the eigenvector of its largest eigenvalue, then the translation. It is exact on clean data and agrees with Umeyama.
* `Sim3Solver` is RANSAC with 3-point samples, an inlier test in both images (9.210 \(\sigma^2\)), a budget of at most 300 iterations and a stop at more than 20 inliers; 5 iterations per candidate in turn.
* On synthetic scenes it finds the answer in 99.5 % of the trials with 100 matches and none wrong, in 92 % with 30 % of them wrong; with only 30 matches it rarely reaches 21 inliers.
* The pose of a 3-point RANSAC hypothesis is rough, so the original refines it before it trusts it (part c, with the measurements on real frames).

{{< quiz >}}
- q: 'ORB-SLAM2 runs the Sim3 code even with a stereo camera. What does `fixScale = true` do?'
  options:
    - 'It skips the rotation, because a stereo camera never rotates.'
    - 'It keeps the scale at 1 (Horn skips its scale step and the optimizer does not update the scale), so the transform is a rigid SE(3) motion; a monocular camera needs the scale because it drifts.'
    - 'It makes the solver use 7 matches instead of 3.'
  answer: 1
  explain: 'The baseline gives a stereo camera a metric scale, so there is no scale drift to correct. The monocular case needs the seventh number.'
- q: 'In Horn''s method, which quantity gives the rotation?'
  options:
    - 'The mean of the two point sets.'
    - 'The eigenvector of the largest eigenvalue of a symmetric 4 x 4 matrix built from the centred point sets, read as a unit quaternion.'
    - 'The SVD of the 3 x 3 matrix with the smallest singular value removed.'
  answer: 1
  explain: 'Maximizing the sum of dot products of the rotated points with the targets is a quadratic form in the quaternion; its maximum is the top eigenvector. (The SVD route is Umeyama''s method, which gives the same rotation.)'
- q: 'In our synthetic test with 30 matches and no wrong match, RANSAC succeeded in only 4.5 % of the trials. Why?'
  options:
    - 'Because the budget is 300 iterations and the loop stopped too early.'
    - 'Because the loop stops only with more than 20 inliers, and a Sim3 from 3 noisy points rarely explains 21 of 30 matches; the budget is only 14 iterations.'
    - 'Because 30 matches are too many for Horn''s method.'
  answer: 1
  explain: 'The requirement of 21 inliers is the original''s, and the budget formula for 30 matches gives 14 iterations. With more matches the 3-point hypotheses are no better, but there are more ways to reach 21.'
{{< /quiz >}}

**Previous:** [Post 10a: Loop Closing, Drift and Loop Candidates](../post10a-loop-closing-drift-and-loop-candidates/)

**Next:** [Post 10c: Loop Closing, Checking a Loop: Guided Search, Optimization and the 20-Inlier Rule](../post10c-loop-closing-checking-a-loop-guided-search-and-optimization/)
