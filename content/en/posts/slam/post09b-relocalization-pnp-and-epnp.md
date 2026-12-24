---
title: "Post 09b: Relocalization, PnP and EPnP"
date: 2026-12-16T16:00:00+03:00
weight: 41
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - relocalization
  - pnp
  - epnp
  - orb-slam2
  - python
  - cpp
---

[Post 09a](../post09a-relocalization-candidates-and-bow-matches/) ended with a candidate keyframe and a list of matches: for each of some 40 keypoints of the lost frame, a **3D point of the map**. This post turns such matches into a camera pose with no starting guess. The problem is called **PnP**, perspective-n-point. ORB-SLAM2 solves it with **EPnP**, through its own copy of the authors' code in `PnPsolver.cc`. We port the solver to Python, check it against OpenCV's EPnP on synthetic scenes where the right answer is known, and see why a pose from the smallest number of points cannot be trusted. [Part c](../post09c-relocalization-ransac/) deals with the wrong matches (RANSAC).

## What We Will Learn

* What PnP asks, in plain words, and why a pose needs at least 3 points and in practice 4 or more.
* How **EPnP** works: four control points, a linear system, and a rigid motion at the end.
* How accurate a pose from 4, 8, 15 or 50 noisy points is.
* How our port compares with OpenCV's EPnP.

---

## 1. What PnP Asks

In [post 06b](../post06b-tracking-pose-optimization/) we *refined* a pose: the tracker had a guess from the motion model, and Gauss-Newton moved it a little. A lost camera has no guess. PnP is the one-shot version:

> Given \(n\) points \(P_i\) whose position in the world we know, and the pixel \(p_i = (u_i, v_i)\) where each one appears in the image, find the rotation \(R\) and translation \(t\) of the camera.

Each point must satisfy the projection of [post 01](../post01a-the-pinhole-camera/): \(P_c = R P_w + t\), then \(u = f_x X_c / Z_c + c_x\) and \(v = f_y Y_c / Z_c + c_y\). The pose has **6 unknowns** (3 for the rotation, 3 for the translation), and every point gives **2 equations** (one for \(u\), one for \(v\)). Three points give 6 equations, which is enough to count, and that case, **P3P**, is a classic: it has up to **four** solutions. A fourth point tells the right one from the others. So 3 points is the least in principle, and 4 is the least in practice. ORB-SLAM2 draws **4** (`minSet = 4`).

Two things make it hard. The equations have the depth \(Z_c\) in a division, and the rotation must stay a rotation. And the pixels are noisy: one pixel is about 2.3 milliradians (\(f_x = 435\) px), which is 1 cm of position at a distance of 5 m. We measure what that does with synthetic scenes (a random camera pose, 50 points 2 to 8 m in front of it, Gaussian pixel noise of 0.7 px, no wrong matches):

| Points used | Camera position error, median (mm) | 90th percentile (mm) | Within 10 cm |
|---|---|---|---|
| 4 | 74 | 4,396 | 54 % |
| 5 | 26 | 60 | 98 % |
| 8 | 16 | 38 | 100 % |
| 15 | 12 | 23 | 100 % |
| 50 | 7 | 11 | 100 % |

(200 scenes per row, the points picked at random from the 50; `pnp_demo.py`.) With 4 points the median is not bad, but the tail is: one scene in ten is off by more than 4 m. A pose from the minimal set is a **hypothesis**, not an answer. With 15 or 50 points it is an answer. That is the idea of the next part too: guess from 4, check against all, refit on the ones that agree.

## 2. EPnP in Plain Words

ORB-SLAM2 solves PnP with **EPnP** (Lepetit, Moreno-Noguer and Fua), through a modified copy of the authors' code. The idea in five steps:

1. **Four control points.** Take the centre of the 3D points and three points along the main directions of their spread. Every 3D point can be written as a weighted sum of these four, with weights that add up to 1 (the barycentric weights \(\alpha\)). These weights are properties of the points, not of the camera.
2. **The unknowns become 12 numbers.** If we knew where the four control points are *in the camera frame* (4 times 3 = 12 numbers), every point would follow, with the same weights, because a rigid motion keeps weighted sums.
3. **A linear system.** The projection of each point gives two equations that are linear in those 12 numbers: a matrix \(M\) of \(2n\) rows and 12 columns with \(M x = 0\). The solution \(x\) lies in the null space of \(M\), a space of up to four dimensions: \(x = \sum_i \beta_i v_i\).
4. **The betas.** We know the distances between the control points (they are the same in the world and in the camera frame). That gives 6 equations in the \(\beta\). The code solves them in three ways (four, two or three \(\beta\)s are free, each an approximation of the full problem), refines each with 5 Gauss-Newton steps, and keeps the one with the smallest reprojection error.
5. **The rigid motion.** With the control points in the camera frame we have every point in the camera frame, and \(R, t\) is the rigid motion between the world points and the camera points (an SVD, the same step as the alignment of post 00b2).

{{< code file="slam/post09/reloc_common.py" region="epnp" title="EPnP, ported from PnPsolver.cc (NumPy)" >}}

It is the same algorithm as the C++ of ORB-SLAM2; we ported it step by step and use NumPy for the linear algebra. To check it we compare with OpenCV's EPnP (`check_epnp.py`; the other scripts use OpenCV only for a rotation helper), 300 random scenes with 0.5 px noise, position error against the truth, median (90th percentile):

| Points | Ours (mm) | OpenCV (mm) | Distance between the two answers (mm) |
|---|---|---|---|
| 4 | 52.5 (5,023) | 49 (4,741) | 293 (6,003) |
| 6 | 19 (42) | 19 (41) | 9 (27) |
| 30 | 7.1 (13) | 7.0 (13) | 4.5 (10) |

The accuracy is the same, but the answers are not identical: EPnP is an approximation, noise moves it, and the two codes differ in details. With 4 points both are unreliable, as the first table said.

## Key Takeaways

* PnP: 6 unknowns, 2 equations per point. Three points are the least in principle (P3P has up to 4 solutions), four in practice.
* A pose from 4 noisy points is a hypothesis: on our synthetic scenes the median error is 74 mm but one scene in ten is off by more than 4 m. With 15 points the 90th percentile is 23 mm, with 50 points 11 mm.
* EPnP writes every point as a weighted sum of four control points, solves a linear system (a null space of dimension up to 4) for their camera-frame positions, fixes the unknowns with the known distances between them, and recovers the pose with an SVD.
* Our port matches OpenCV's EPnP in accuracy (7.1 against 7.0 mm with 30 points). The next step is to choose which 4 points to use and how to survive wrong matches: RANSAC.

{{< quiz >}}
- q: 'Why does P3P, with three points, not give a unique pose?'
  options:
    - 'Three points give only 3 equations for 6 unknowns.'
    - 'Three points give 6 equations for the 6 unknowns, but the equations are not linear and have up to four solutions; a fourth point chooses the right one.'
    - 'Because three points are always on a line.'
  answer: 1
  explain: 'Each point gives 2 equations (u and v), so 3 points give 6, enough to count. The system has up to 4 solutions, and one more point separates them.'
- q: 'In EPnP, how many unknowns does the linear system have, and what are they?'
  options:
    - '6: the rotation and the translation of the camera.'
    - '12: the three coordinates of each of the four control points in the camera frame.'
    - '2n: one pixel coordinate for each of the n points.'
  answer: 1
  explain: 'Every point is a weighted sum of the four control points, with weights fixed by the world coordinates. Knowing the control points in the camera frame gives all the points, and the pose follows from a rigid alignment.'
- q: 'Our synthetic table says that 4 points have a median position error of 74 mm and a 90th percentile of 4.4 m. What follows for relocalization?'
  options:
    - 'That EPnP is wrong and should not be used.'
    - 'That the pose of a minimal sample is only a hypothesis: it must be checked against all the matches and refitted on the ones that agree.'
    - 'That 4 points are enough when the pixel noise is below 1 px.'
  answer: 1
  explain: 'The noise was 0.7 px. With 8 or more points the answer is accurate to centimetres; the minimal sample is not, so the pose needs a check and a refit.'
{{< /quiz >}}

**Previous:** [Post 09a: Relocalization, Candidates and Bag-of-Words Matches](../post09a-relocalization-candidates-and-bow-matches/)

**Next:** [Post 09c: Relocalization and RANSAC](../post09c-relocalization-ransac/)
