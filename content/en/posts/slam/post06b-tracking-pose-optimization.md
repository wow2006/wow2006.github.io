---
title: "Post 06b: Tracking, Motion-Only Bundle Adjustment and Outliers"
date: 2026-12-16T14:00:00+03:00
weight: 28
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - tracking
  - optimization
  - pose-estimation
  - orb-slam2
  - python
  - cpp
---

In posts [06a](../post06a-tracking-motion-model-and-search/) and [06a2](../post06a2-tracking-search-by-projection/) we did the first two steps of tracking. We **guessed** the pose of the new frame with the constant-velocity model, and we **matched** the 3D points of the last frame to keypoints of the new frame, by searching a small window around where each point lands. On our step, from the frame of posts 04 and 05 to the next one, that gave 369 matches and a guess that is off by 3.0 mm and 0.35 degrees.

This post does the third step: **refine** the pose, so that every point lands exactly on its matched keypoint. [Post 06c](../post06c-tracking-ground-truth-and-keyframes/) then runs the whole tracker over 60 steps, compares it with the ground truth, and shows why ORB-SLAM2 needs more than the last frame: keyframes and a local map.

## What We Will Learn

* What the **reprojection error** is: three numbers for a stereo keypoint, two for a monocular one.
* How **Gauss-Newton** finds the pose that makes it small, with the 6-number pose update of [post 01d](../post01d-poses-se3-and-small-updates/).
* How the **Huber kernel** and **four rounds of chi-square tests** keep wrong matches from pulling the pose.

---

## 1. The Idea: Springs

Picture each match as a small spring. One end is pinned to the keypoint in the image. The other end is pinned to the place where the 3D point lands with the current pose. A wrong pose stretches the springs. Let go, and the pose moves until all the pulls balance. That balance is the pose we want.

The 3D points are fixed; only the 6 numbers of the pose may move. So this is called **motion-only bundle adjustment**. (Full bundle adjustment also moves the points; that comes with local mapping, post 08 (coming soon).)

Three questions remain. How do we measure the stretch of one spring (section 2)? How do we move the pose to relax them (section 3)? And what about springs pinned to the wrong keypoint (section 4)?

## 2. The Reprojection Error

### Three numbers per match

For a point in camera coordinates \(P_c = R P_w + t = (X, Y, Z)\), the predicted stereo observation is

\[
u = f_x \frac{X}{Z} + c_x, \qquad v = f_y \frac{Y}{Z} + c_y, \qquad u_R = u - \frac{bf}{Z},
\]

where the third number is the right-image position, from the \(bf / d\) relation of post 03b. The **residual** is measurement minus prediction: \(r = (u_m - u,\; v_m - v,\; u_{R,m} - u_R)\). A keypoint with no stereo match is *monocular*: it only has the first two rows.

Why the third number? The first two say *where* the point is seen. The third, the right-image position, says *how far* it is. With it, each match also constrains the distance of the point from the camera, not only its direction.

We measure the error in the image because that is where we measured the keypoint, and where its noise is: about a pixel, times the level scale.

### Our point

Here is the point we followed through post 06a2. Its keypoint in the current frame is measured at \(u = 285.12\), \(v = 218.88\), \(u_R = 270.66\). With the guess, the point lands at \(u = 283.70\), \(v = 219.32\), \(u_R = 269.45\). So its residual is \(r = (+1.42, -0.44, +1.21)\) px.

<img src="/images/slam/post06/residual.png" alt="Two small crops of the current frame, left and right image. In each, a green circle marks the measured keypoint, an orange cross the projection with the guess, about 1.4 pixels away, and a blue plus, the projection after optimization, on the green circle" class="center">

*The residual of our point, in the left and the right image. The orange arrow is the residual at the guess. After the optimization, the point lands on its keypoint (blue +): \(r = (+0.17, +0.02, -0.05)\) px.*

<small>Images: EuRoC MAV dataset, sequence V1_02_medium, cam0 and cam1, timestamp 1403715563962142976. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: rectified and cropped; keypoint and projections drawn.</small>

### Weights

Not every keypoint is equally precise. Each residual is weighted by \(1/\sigma^2\), where \(\sigma = 1.2^{\ell}\): a keypoint from a coarse level is less precise by that factor. The cost is the sum of \(\sigma^{-2}\, r^\top r\) over all matches.

It helps to measure each error in "sigmas": \(e = \sqrt{\sigma^{-2}\, r^\top r}\). Our point is on level 2, so \(\sigma = 1.44\). At the guess its error is \(e = 1.33\) sigmas; after the optimization, 0.12.

## 3. Moving the Pose: Gauss-Newton

### The idea

We cannot solve for the pose in one go: the projection divides by \(Z\), and a rotation is not linear. So we go in small steps.

Think of walking down into a valley in fog. You feel the slope under your feet, pretend the ground is a perfect bowl, step to where its bottom would be, and feel again. **Gauss-Newton** does this. At the current pose it asks: if I nudge the pose a tiny bit, how does each residual change? For a small nudge the answer is linear: a matrix called the **Jacobian** \(J\). With it, the best nudge is the answer of a small linear least-squares problem. Apply it, and ask again.

### The nudge

We update the pose by a small step \(\delta = (\rho, \phi) \in \mathbb{R}^6\), translation and rotation (post 01d):

\[
T_{cw} \leftarrow \exp(\delta^\wedge)\, T_{cw}.
\]

The step is multiplied on the **left**: it moves the camera a little, in the camera's own frame, after the current pose.

### The Jacobian

A small step moves the camera-frame point by \(P_c \to P_c + \rho + \phi \times P_c\), so the derivative of \(P_c\) is \([\,I \mid -[P_c]_\times\,]\). With the chain rule, the Jacobian of the residual is

\[
J = -\frac{\partial h}{\partial P_c}\,[\,I \mid -[P_c]_\times\,], \qquad
\frac{\partial h}{\partial P_c} =
\begin{pmatrix}
f_x/Z & 0 & -f_x X/Z^2 \\
0 & f_y/Z & -f_y Y/Z^2 \\
f_x/Z & 0 & -f_x X/Z^2 + bf/Z^2
\end{pmatrix}.
\]

{{< sidenote >}}\(h\) is the projection \((u, v, u_R)\) of section 2. Each row of \(\partial h / \partial P_c\) is the derivative of one of them: from \(u = f_x X / Z + c_x\) we get \(\partial u / \partial X = f_x / Z\) and \(\partial u / \partial Z = -f_x X / Z^2\). The row of \(u_R = u - bf / Z\) is the row of \(u\) plus \(bf / Z^2\) in the \(Z\) column. The minus in front of \(J\) is there because \(r\) is measurement *minus* prediction. And \(\phi \times P_c = -[P_c]_\times\,\phi\), which gives the right half of \([\,I \mid -[P_c]_\times\,]\).{{< /sidenote >}}

[Post 01e](../post01e-derivatives-on-so3-and-se3/) derives this Jacobian step by step and checks it with finite differences.

### The step

Gauss-Newton solves the 6 × 6 system \(H\,\delta = -g\) with \(H = \sum w\,J^\top J\) and \(g = \sum w\,J^\top r\), applies the step, and repeats (at most 10 times, or until the step is below \(10^{-10}\)).{{< sidenote >}}Near the current pose, the residual after a step \(\delta\) is about \(r + J\delta\). The weighted cost \(\sum w\,|r + J\delta|^2\) is a bowl in \(\delta\). Its bottom is where the derivative is zero: \(\sum w\,J^\top (r + J\delta) = 0\), which is \(H\,\delta = -g\).{{< /sidenote >}} Here \(w\) is the weight of the match, \(\sigma^{-2}\) (times the Huber factor of the next section).

## 4. Wrong Matches: Huber and Chi-Square

Some of the 369 springs are pinned to the wrong keypoint. In least squares, a match with 10 times the error has 100 times the cost, so a single wrong match can drag the pose away from all the good ones. Two tools keep wrong matches from ruining the fit.

### The Huber kernel: weaken the long springs

**The Huber kernel** reduces the weight of a large residual. If the error in sigmas is \(e = \sqrt{\sigma^{-2} r^\top r}\), the weight is multiplied by 1 when \(e \le \delta\), and by \(\delta / e\) otherwise. (This \(\delta\) is a threshold in sigmas, not the pose step of section 3.) A match with a large error then has a cost that grows linearly, not quadratically, so its pull on the pose stops growing.

<img src="/images/slam/post06/huber.png" alt="Two plots against the error in sigmas, with a dashed line at delta = 2.80. Left: the squared cost keeps curving up; the Huber cost follows it up to delta, then grows as a straight line. Right: the pull of a squared match keeps growing; the pull of a Huber match stops growing at delta" class="center">

*Left: the cost of one match, squared (grey) and Huber (blue). Right: its pull on the pose. Beyond \(\delta\), a Huber match pulls with a constant force, however wrong it is.*

### Chi-square: decide who is an outlier

Huber only weakens a wrong match; we also want to *remove* it. Where is the line? If a match is correct, its error is only noise, about one sigma per number, so the sum of the squares is usually small. For three numbers, a sum above 7.815 happens only 5 % of the time. A match above that is either very unlucky or wrong, and we bet on wrong.

**Chi-square gating** removes them. If the matches are correct and the noise is Gaussian with the assumed \(\sigma\), the weighted squared error follows a chi-square distribution: 3 degrees of freedom for a stereo observation, 2 for a monocular one. The 95 % limits are **7.815** and **5.991**. A match above its limit is an outlier. The Huber half-width is the square root of the same limit.{{< sidenote >}}The chi-square distribution with \(k\) degrees of freedom is the distribution of the sum of \(k\) squared standard normal numbers. 95 % of its values are below 5.991 for \(k = 2\) and below 7.815 for \(k = 3\).{{< /sidenote >}}

### Four rounds

We do this in **4 rounds** of 10 Gauss-Newton iterations, each round continuing from the pose of the last one.{{< sidenote >}}ORB-SLAM2 (g2o, Levenberg-Marquardt) runs 4 rounds of 10 iterations and restarts each round from the initial pose, with the new inlier/outlier labels. Our code uses Gauss-Newton and continues from the last round's pose.{{< /sidenote >}} After each round, *all* matches are classified again (an earlier outlier can come back when the pose improved), and the next round uses only the inliers. Huber is used in the first three rounds; the last one is plain least squares on the clean inliers.

Why not test the matches once, at the guess? Because the guess is not good enough to judge them. On our step, only 278 of the 369 matches are under their limit at the guess. After the first round, 343 are. Testing at the guess would have thrown away good matches whose only fault was a poor starting pose.

<img src="/images/slam/post06/outlier_rounds.png" alt="One thin line per match, from the guess through rounds 1 to 4, showing its squared error divided by its chi-square limit on a log scale, with a dashed line at 1. Green lines, the final inliers, mostly drop sharply after round 1 and stay low. Red lines, the outliers, stay above 1. A thick blue line, our point, goes from 0.23 to 0.002" class="center">

*Each line is one match of our step: its squared error divided by its chi-square limit, at the guess and after each round. Many correct matches (green) start above the limit and drop below it in the first round. The outliers (red) stay above. Our point (blue) goes from 0.23 to 0.002.*

On this step no match changes side after round 1. On a step with a worse guess, a correct match can still be over its limit after round 1 and pass after round 2, once the pose has improved. That is why all matches are tested again after every round.

And the pose itself? After the optimization, our step is 6.0 mm and 0.077 degrees from the ground truth (the guess was 3.0 mm and 0.35 degrees). At this scale, that is within the ground truth's own uncertainty of a few millimetres, so one step cannot tell the guess and the optimized pose apart. For that we need many steps ([post 06c](../post06c-tracking-ground-truth-and-keyframes/)).

{{< code file="slam/post06/track_common.py" region="optimize" title="Residual, Jacobian and the four rounds" >}}

{{< code file="slam/post06/track_common.py" region="track" title="One tracking step" >}}

## 5. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/optim/pose_optimizer.hpp and src/optim/pose_residual.hpp. -->

The optimizer has the same defaults as ORB-SLAM2's `PoseOptimization`:

```cpp
// optim/pose_optimizer.hpp
struct PoseOptimizerParams final {
  int rounds = 4;
  int iterationsPerRound = 10;
  double chi2Stereo = 7.815;   // chi-square 95 %, 3 DOF
  double chi2Mono = 5.991;     // chi-square 95 %, 2 DOF
  double huberDeltaStereo = std::sqrt(7.815);
  double huberDeltaMono = std::sqrt(5.991);
  int huberRounds = 3;         // rounds 0-2 use Huber; the last round is plain least squares
};
```

and the Jacobian is the one of section 3, written with Sophus' ordering (translation first):

```cpp
// optim/pose_residual.hpp, linearize(): r = measurement - prediction, perturbation Tcw' = exp(delta) * Tcw
dPc.leftCols<3>().setIdentity();
dPc.rightCols<3>() << 0.0, z, -y,  //
    -z, 0.0, x,                    //
    y, -x, 0.0;
lin.jacobian = -dh * dPc;
```

## 6. Common Bugs

* **The sign of the residual.** The residual is measurement minus prediction, and the Jacobian carries the minus of the chain rule. Mixing the two makes Gauss-Newton walk away from the solution.
* **Order of the perturbation.** \(\exp(\delta)\,T\) (left) and \(T\,\exp(\delta)\) (right) have different Jacobians. Use one and write down which.
* **Points behind the camera.** A point with \(Z \le 0\) must never be used; the residual is not defined and the Jacobian blows up near zero.
* **Skipping the re-classification.** If outliers found in round 1 stay out forever, a bad first guess removes good matches for good. ORB-SLAM2 re-checks all of them after each round.

## Key Takeaways

* Motion-only bundle adjustment moves the 6 numbers of the pose until the 3D points land on their keypoints. The residual has three numbers for a stereo observation: \(u\), \(v\) and the right-image \(u\). For our point it shrinks from 1.33 to 0.12 sigmas.
* Gauss-Newton on \(SE(3)\) uses the Jacobian \(-\,\partial h / \partial P_c\,[\,I \mid -[P_c]_\times\,]\), with Huber weights and four rounds of chi-square outlier rejection (7.815 for stereo, 5.991 for mono). On our step, 278 of 369 matches pass at the guess, 343 after the first round.

{{< quiz >}}
- q: 'A stereo observation has 3 residuals and a monocular one has 2. How does that show in the chi-square outlier test?'
  options:
    - 'The limits differ: 7.815 for 3 degrees of freedom, 5.991 for 2 (the 95 % points of the chi-square distribution).'
    - 'Monocular observations are never tested.'
    - 'Both use the same limit, 5.991.'
  answer: 0
  explain: 'If the noise is Gaussian, the weighted squared error of an inlier follows a chi-square distribution with as many degrees of freedom as residuals. A larger error than its 95 % limit marks the match as an outlier.'
- q: 'ORB-SLAM2 re-classifies ALL matches after each of the four optimization rounds, including those already rejected. Why?'
  options:
    - 'To make the optimizer run longer.'
    - 'A match that was an outlier at a poor pose can become an inlier once the pose has improved. Re-checking prevents a bad start from removing good matches for good.'
    - 'Because rejected matches are deleted from the map.'
  answer: 1
  explain: 'The first round runs from the predicted pose, which can be off. After the pose improves, correct matches that looked bad are in their window again and pass the test.'
- q: 'One wrong match has an error of 20 sigmas, while the good ones are near 1. What does the Huber kernel change?'
  options:
    - 'It removes the match from the optimization.'
    - 'It caps the pull of the match: beyond δ its cost grows linearly, so it pulls with a constant force instead of a force 20 times larger than a good match at 1 sigma.'
    - 'Nothing: Huber only matters for errors below δ.'
  answer: 1
  explain: 'Huber weakens a wrong match but keeps it. Removing it is the job of the chi-square test at the end of each round.'
{{< /quiz >}}

**Previous:** [Post 06a2: Tracking, Search by Projection](../post06a2-tracking-search-by-projection/)

**Next:** [Post 06c: Tracking Against Ground Truth, Keyframes and the Local Map](../post06c-tracking-ground-truth-and-keyframes/)
