---
title: "Post 01e: Derivatives on SO(3) and SE(3), the Jacobians an Optimizer Needs"
date: 2026-12-14T12:45:00+03:00
weight: 10
toc: false
images:
math: true
draft: false
series: ["slam"]
tags:
  - slam
  - computer-vision
  - lie-groups
  - optimization
  - python
---

In [post 01d](../post01d-poses-se3-and-small-updates/) we learned to change a pose with six numbers, \(T_{cw} \leftarrow \exp(\hat{\boldsymbol{\xi}})\, T_{cw}\). An optimizer must also know *which* six numbers to choose. For that it needs derivatives: how much does each error change when we nudge the pose? This post builds that toolbox. We derive the few Jacobians that SLAM uses, follow one point all the way to a pixel, and check every formula with numbers, so that a wrong sign or a wrong side cannot hide.

All code is plain Python with NumPy and Matplotlib. Every number in this post comes from running these scripts.

## What We Will Learn

* Why we differentiate with respect to the six-number update, not the 12 stored numbers of a pose.
* The derivatives of a moved point on SO(3) and SE(3), for the left and the right update, and the **adjoint** that links them.
* The 2 × 6 Jacobian of a pixel, and how to check any Jacobian with finite differences.

## 1. Why We Need Derivatives on a Pose

Tracking and bundle adjustment both minimize a sum of squared **residuals**, the errors \(r\) between what we measure and what we predict. **Gauss-Newton**, the method of [post 06b](../post06b-tracking-pose-optimization/), needs the **Jacobian** \(J = \partial r / \partial(\text{pose})\): a table of slopes, one row per residual number and one column per thing we can change.{{< sidenote >}}A *Jacobian* is the matrix of all first derivatives. If \(r\) has 2 numbers and the pose has 6 ways to move, \(J\) is 2 × 6. Entry \((i, j)\) says how fast residual \(i\) changes when we push direction \(j\).{{< /sidenote >}}

What are the columns? A pose stores 12 numbers, but it has only 6 degrees of freedom. A step along the 12 entries would break \(R\) ([post 01c](../post01c-rotations-and-so3/), section 3). So we take the derivative with respect to the six-number update \(\boldsymbol{\xi} = (\boldsymbol{\rho}, \boldsymbol{\omega})\) of post 01d, translation first, as in Sophus. Post 01c pictured the tangent space as a flat map held against a globe. We measure the slopes on the flat map at the current pose, the optimizer picks a step on the map, and \(\exp\) wraps it back onto the globe.

The definition is one line. For a function \(f\) of the pose, the **left derivative** is the matrix \(J\) with

$$
f\big(\exp(\hat{\boldsymbol{\xi}})\, T\big) \approx f(T) + J\, \boldsymbol{\xi} \quad \text{for small } \boldsymbol{\xi}.
$$

The **right derivative** uses \(T \exp(\hat{\boldsymbol{\xi}})\) instead. Our optimizer updates on the left, so it needs the left one.

## 2. The Derivative on SO(3)

Everything in this post comes from one fact. For a small rotation vector \(\boldsymbol{\omega}\), Rodrigues' formula of post 01c gives \(\exp(\hat{\boldsymbol{\omega}}) \approx I + \hat{\boldsymbol{\omega}}\), because \(\sin\theta \approx \theta\) and \(1 - \cos\theta \approx \theta^2/2\) is too small to count. So a small rotation moves a vector \(\mathbf{q}\) sideways:

$$
\exp(\hat{\boldsymbol{\omega}})\, \mathbf{q} \approx \mathbf{q} + \boldsymbol{\omega} \times \mathbf{q} = \mathbf{q} - [\mathbf{q}]_\times\, \boldsymbol{\omega}.
$$

Here \([\mathbf{q}]_\times\) is the skew matrix with \([\mathbf{q}]_\times \mathbf{v} = \mathbf{q} \times \mathbf{v}\). It is the hat of post 01c, \([\mathbf{q}]_\times = \hat{\mathbf{q}}\); we use the bracket because it reads well inside a formula. The last step swaps the cross product, \(\boldsymbol{\omega} \times \mathbf{q} = -\mathbf{q} \times \boldsymbol{\omega}\), so that \(\boldsymbol{\omega}\) stands on the right, where a Jacobian wants it.

Now rotate a point, \(f(R) = R\mathbf{p}\):

* **Left update** \(\exp(\hat{\boldsymbol{\omega}})R\): take \(\mathbf{q} = R\mathbf{p}\) above. Then \(\partial(R\mathbf{p})/\partial\boldsymbol{\omega} = -[R\mathbf{p}]_\times\).
* **Right update** \(R\exp(\hat{\boldsymbol{\omega}})\): the small turn acts on \(\mathbf{p}\) first, then \(R\) carries it along: \(R(\mathbf{p} - [\mathbf{p}]_\times\boldsymbol{\omega})\). So \(\partial(R\mathbf{p})/\partial\boldsymbol{\omega} = -R\,[\mathbf{p}]_\times\).

{{< code file="slam/post01e/jacobians.py" region="so3" title="The two SO(3) Jacobians" >}}

{{< sidenote >}}First order is enough here, because Gauss-Newton takes small steps and computes new slopes at every iteration. For large steps, or for IMU preintegration, the exact derivative of \(\exp\) brings in the *left and right Jacobians of SO(3)*, \(J_l(\boldsymbol{\omega})\) and \(J_r(\boldsymbol{\omega})\), 3 × 3 matrices that are \(I\) at \(\boldsymbol{\omega} = 0\). The stereo tracking of ORB-SLAM2 does not need them.{{< /sidenote >}}

## 3. The Derivative on SE(3)

A pose moves a point, \(\mathbf{p}' = T\mathbf{p} = R\mathbf{p} + \mathbf{t}\). To first order, the 4 × 4 exponential of post 01d is \(\exp(\hat{\boldsymbol{\xi}}) \approx [\,I + \hat{\boldsymbol{\omega}} \mid \boldsymbol{\rho}\,]\). In plain words, a small left step **slides** every point by \(\boldsymbol{\rho}\) and **turns** it by \(\boldsymbol{\omega}\):

$$
\exp(\hat{\boldsymbol{\xi}})\, \mathbf{p}' \approx \mathbf{p}' + \boldsymbol{\rho} + \boldsymbol{\omega} \times \mathbf{p}'.
$$

The slide is the same for every point, so \(\boldsymbol{\rho}\) enters with the identity \(I\). The turn depends on where the point is, which gives the skew matrix of section 2. Side by side, the 3 × 6 Jacobians are

$$
\frac{\partial \mathbf{p}'}{\partial \boldsymbol{\xi}}\Big|_{\text{left}} = \big[\, I \;\big|\; -[\mathbf{p}']_\times \,\big], \qquad
\frac{\partial \mathbf{p}'}{\partial \boldsymbol{\xi}}\Big|_{\text{right}} = \big[\, R \;\big|\; -R\,[\mathbf{p}]_\times \,\big].
$$

The right one follows the same way: \(T(\mathbf{p} + \boldsymbol{\rho} + \boldsymbol{\omega} \times \mathbf{p}) = \mathbf{p}' + R\boldsymbol{\rho} - R[\mathbf{p}]_\times \boldsymbol{\omega}\). Note which point appears: the left Jacobian uses the moved point \(\mathbf{p}'\), the right one the original \(\mathbf{p}\).

{{< code file="slam/post01e/jacobians.py" region="se3" title="The two SE(3) Jacobians of a moved point" >}}

Post 06b writes the same step as \(\delta = (\rho, \phi)\), with \(\phi\) for our \(\boldsymbol{\omega}\), and its line \(P_c \to P_c + \rho + \phi \times P_c\) is the left formula above with \(\mathbf{p}' = P_c\).

## 4. Left, Right and the Adjoint

The two sides are linked by one matrix. Moving a small step on the right of \(T\) is the same as moving a different small step on the left:

$$
T \exp(\hat{\boldsymbol{\xi}}) = \exp\big(\widehat{\mathrm{Ad}_T \boldsymbol{\xi}}\big)\, T, \qquad
\mathrm{Ad}_T = \begin{bmatrix} R & [\mathbf{t}]_\times R \\ 0 & R \end{bmatrix}.
$$

\(\mathrm{Ad}_T\) is the 6 × 6 **adjoint** of \(T\), written here for the \((\boldsymbol{\rho}, \boldsymbol{\omega})\) order. It re-expresses a step given in one frame in the other frame. Put it into the definition of section 1: \(f(T\exp(\hat{\boldsymbol{\xi}})) = f(\exp(\widehat{\mathrm{Ad}_T\boldsymbol{\xi}})\,T) \approx f(T) + J_{\text{left}}\,\mathrm{Ad}_T\,\boldsymbol{\xi}\). So

$$
J_{\text{right}} = J_{\text{left}}\, \mathrm{Ad}_T.
$$

Multiply the left SE(3) Jacobian by \(\mathrm{Ad}_T\) and you get exactly \([\,R \mid -R[\mathbf{p}]_\times\,]\).{{< sidenote >}}The check uses \(\mathbf{p}' = R\mathbf{p} + \mathbf{t}\) and the rule \([R\mathbf{p}]_\times = R\,[\mathbf{p}]_\times R^\top\): a cross product turns with the rotation. Then \([I \mid -[\mathbf{p}']_\times]\,\mathrm{Ad}_T = [R \mid [\mathbf{t}]_\times R - [\mathbf{p}']_\times R] = [R \mid -R[\mathbf{p}]_\times]\).{{< /sidenote >}}

{{< code file="slam/post01e/jacobians.py" region="adjoint" title="The adjoint for xi = (rho, omega)" >}}

This explains the "wrong side" mistake of [post 01d](../post01d-poses-se3-and-small-updates/#5-common-mistakes). A Jacobian for the wrong side is off by the factor \(\mathrm{Ad}_T\). That matrix is invertible, so \(J^\top r = 0\) holds for both at the same pose: if the optimizer converges, it stops at the same answer. But every step points in a skewed direction, so it converges slowly or not at all.

## 5. Chain Rule to a Pixel

Now a real residual. A world point \(\mathbf{p}_w\) is seen at pixel \(\mathbf{z}\). We predict it with the pose and the pinhole of post 01a, and the residual is measurement minus prediction:

$$
\mathbf{r} = \mathbf{z} - \pi(P_c), \qquad P_c = T_{cw}\,\mathbf{p}_w = (X, Y, Z), \qquad \pi(P_c) = \Big(f_x \tfrac{X}{Z} + c_x,\; f_y \tfrac{Y}{Z} + c_y\Big).
$$

The **chain rule** says that the derivative of a chain of steps is the product of the derivatives of each step. Here there are two: the pose moves the point (section 3), and the pinhole turns the point into a pixel:

$$
J = \frac{\partial \mathbf{r}}{\partial \boldsymbol{\xi}} = -\frac{\partial \pi}{\partial P_c}\,\big[\, I \;\big|\; -[P_c]_\times \,\big], \qquad
\frac{\partial \pi}{\partial P_c} = \begin{bmatrix} f_x/Z & 0 & -f_x X/Z^2 \\ 0 & f_y/Z & -f_y Y/Z^2 \end{bmatrix}.
$$

The leading minus comes from "measurement minus prediction". This is the monocular 2 × 6 Jacobian. Post 06b adds a third row, for the right-image coordinate \(u_R\) of a stereo match; the first two rows are these.

{{< code file="slam/post01e/jacobians.py" region="pixel" title="The 2 x 6 reprojection Jacobian, left update on T_cw" >}}

We use the scene of [post 01b](../post01b-extrinsics-and-projecting-a-scene/): the EuRoC cam0 intrinsics, the camera at eye height 1.2 m looking ahead and a little down, and the top front-left corner of box A.

{{< code file="slam/post01e/verify_jacobians.py" region="scene" title="The point and the camera of post 01b" >}}

```text
the point of post 01b (box A, top front-left corner)
  p_w = [-1.1  2.5  1. ], p_c = [-1.1   -0.099  2.506], pixel = (165.89, 230.26)
  J = dr/dxi, columns (rho_x, rho_y, rho_z, w_x, w_y, w_z):
[[-183.021    0.     -80.336    7.976 -547.023  -18.172]
 [   0.    -182.479   -7.23   458.014   -7.953  200.727]]
```

The pixel \((165.89, 230.26)\) is the one post 01b found. Read the columns as "pixels per unit of step". The first is \(-f_x/Z = -458.654/2.506\): sliding the point 1 mm along the camera's x axis moves its prediction 0.183 px to the right, so the residual drops by 0.183 px. A turn of 1 mrad about the camera's y axis moves the prediction 0.547 px in \(u\). So for this point, 1 mrad of turn moves the pixel three times as far as 1 mm of slide.

## 6. Check It with Finite Differences

A sign, a transpose or a side is easy to get wrong by hand. **Finite differences** catch all three: nudge the pose in each of the six directions, measure how \(r\) changes, and divide by the nudge. **Central** differences nudge both ways:

$$
J_{:,i} \approx \frac{r\big(\exp(\varepsilon\,\hat{\mathbf{e}}_i)\,T\big) - r\big(\exp(-\varepsilon\,\hat{\mathbf{e}}_i)\,T\big)}{2\varepsilon}.
$$

The nudge goes **through** \(\exp\), on the same side as the update, never into the entries of \(R\).

{{< code file="slam/post01e/verify_jacobians.py" region="numjac" title="Central differences through the exponential map" >}}

```bash
python3 verify_jacobians.py
```

```text
central differences through exp, eps = 1e-06, 100 random poses and points
  SO(3) left   d(Rp)/dw  = -[Rp]x       max rel. error 1.6e-10
  SO(3) right  d(Rp)/dw  = -R [p]x      max rel. error 1.6e-10
  SE(3) left   d(Tp)/dxi = [I | -[p']x] max rel. error 2.0e-10
  SE(3) right  d(Tp)/dxi = [R | -R[p]x] max rel. error 2.9e-10
  adjoint      J_left Ad_T vs J_right   max rel. error 6.3e-16
  adjoint      T exp(xi^) vs exp((Ad xi)^) T, entries of xi in [-1, 1]: max |diff| 1.6e-15
  pixel 2x6    left, r = z - pi(T p)    max rel. error 1.9e-10
...
  vs left finite differences:  max rel. error 3.3e-11
BUG: the same left J vs RIGHT finite differences: max rel. error 1.03
  right finite differences:
[[-183.021  -79.763    9.572  103.692 -172.492  545.292]
 [   0.      14.563  182.04   440.538  200.245  -16.02 ]]
  left J times Ad_T vs right finite differences: max rel. error 3.3e-11
```

The middle of the output, the point of section 5, is cut (`...`). The relative error is the largest entry of the difference divided by the largest entry of the Jacobian. Every formula of this post agrees with its finite differences to \(3 \times 10^{-10}\) or better, over 100 random poses and points. The adjoint relation holds to \(1.6 \times 10^{-15}\), even for large steps, because it is exact, not a first-order approximation.

**The deliberate bug.** The last lines compare our *left* 2 × 6 Jacobian with finite differences taken on the *right*. The error is 1.03: the mismatch is as large as the Jacobian itself. Only the first column agrees, because here the camera's x axis is the world's x axis; the other five do not. Multiply by \(\mathrm{Ad}_T\) and the match is back at \(3.3 \times 10^{-11}\). That is how the check catches the wrong side: a correct Jacobian matches to about \(10^{-10}\), a wrong one is off by a number near 1, with nothing in between.

How big should \(\varepsilon\) be? The figure sweeps it from \(10^{-14}\) to \(10^{-1}\) for the 2 × 6 Jacobian.

```bash
python3 fd_step_plot.py
```

```text
central : best eps = 6e-06, rel. error 4.7e-12;  at eps = 1e-6: 3.3e-11;  at 1e-2: 5.3e-05;  at 1e-12: 5.3e-05
forward : best eps = 2e-08, rel. error 3.5e-09;  at eps = 1e-6: 4.4e-07;  at 1e-2: 4.3e-03;  at 1e-12: 3.5e-05
```

![Log-log plot of the relative error of the finite-difference 2 by 6 Jacobian against the step size, from 1e-14 to 1e-1. Both curves form a V. The central-difference curve falls to about 5e-12 near eps = 6e-6 and rises steeply on the right; the forward-difference curve bottoms out at about 3e-9 near eps = 2e-8. On the left both rise together as the step shrinks](/images/slam/post01e/fd_step_size.png)

The curve is a V. On the right, a big step is wrong because the function is not a straight line over it: that is the **truncation error**, and for central differences it shrinks like \(\varepsilon^2\). On the left, a tiny step is noise: \(r(+\varepsilon)\) and \(r(-\varepsilon)\) agree in almost all their digits, and **rounding error** in double precision (about \(10^{-16}\) per number) is divided by \(\varepsilon\). The bottom sits where the two meet. For central differences it is near \(10^{-16/3} \approx 5 \times 10^{-6}\); here the best step is \(6 \times 10^{-6}\). So use \(\varepsilon \approx 10^{-6}\) for central differences in double precision. One-sided forward differences need a smaller step, near \(10^{-8}\), and are never as accurate.

## 7. Common Mistakes

* **The wrong side.** A left Jacobian with a right update (or the reverse). The demo above gives an error of 1.03. Fix the update side, or multiply by \(\mathrm{Ad}_T\).
* **The wrong order.** We order \(\boldsymbol{\xi}\) as \((\boldsymbol{\rho}, \boldsymbol{\omega})\), like Sophus. g2o's `SE3Quat::exp` takes \((\boldsymbol{\omega}, \boldsymbol{\rho})\), as the sidenote in [section 2 of post 01d](../post01d-poses-se3-and-small-updates/#2-why-slam-needs-a-small-update-in-six-numbers) shows. With the other order, the two 3-column blocks of every Jacobian swap, and so do the blocks of \(\mathrm{Ad}_T\).
* **The sign of the residual.** With \(r = \text{measurement} - \text{prediction}\), the Jacobian carries a leading minus, as in post 06b. Write \(r = \text{prediction} - \text{measurement}\) and the minus goes away. Either is fine, but \(r\) and \(J\) must use the same one, or each Gauss-Newton step goes uphill.
* **Finite differences by adding to \(R\).** \(R + \varepsilon E\) is not a rotation, and the slope you get is for the 12 entries, not the 6-column Jacobian.
* **Forgetting \(Z > 0\).** \(\partial\pi/\partial P_c\) divides by \(Z\) and \(Z^2\). A point behind the camera still gives finite numbers, and they pull the pose the wrong way. Our `jac_residual_left` refuses such a point, as the projection of post 01b did.

The Jacobians of this post run inside our tracker in [post 06b](../post06b-tracking-pose-optimization/#3-moving-the-pose-gauss-newton). For the same ideas on every Lie group used in robotics, see J. Solà, J. Deray, D. Atchuthan, ["A micro Lie theory for state estimation in robotics"](https://arxiv.org/abs/1812.01537), arXiv:1812.01537.

## Key Takeaways

* Differentiate with respect to the six-number update \(\boldsymbol{\xi}\), on the side where you apply it, not with respect to the 12 matrix entries.
* One fact does the work: a small turn \(\boldsymbol{\omega}\) moves a vector \(\mathbf{q}\) by \(\boldsymbol{\omega} \times \mathbf{q}\). Every Jacobian here follows from it with the chain rule.
* \(J_{\text{right}} = J_{\text{left}}\,\mathrm{Ad}_T\).
* Check every Jacobian with central differences through \(\exp\), with \(\varepsilon \approx 10^{-6}\). Right is about \(10^{-10}\); wrong is about 1.

{{< quiz >}}
- q: 'We update a rotation on the left, \(R \leftarrow \exp(\hat{\boldsymbol{\omega}})\,R\). What is the derivative of \(R\mathbf{p}\) with respect to \(\boldsymbol{\omega}\)?'
  options:
    - '\(-[R\mathbf{p}]_\times\)'
    - '\(-R\,[\mathbf{p}]_\times\)'
    - '\([\mathbf{p}]_\times\)'
  answer: 0
  explain: 'A small left turn moves the rotated point \(\mathbf{q} = R\mathbf{p}\) by \(\boldsymbol{\omega} \times \mathbf{q} = -[\mathbf{q}]_\times\boldsymbol{\omega}\). The answer \(-R[\mathbf{p}]_\times\) belongs to the right update.'
- q: 'Why do we differentiate with respect to the six numbers of \(\boldsymbol{\xi}\), and not the 12 stored numbers of \(T\)?'
  options:
    - 'Because six columns make the matrix products faster, and the answer is the same.'
    - 'Because a pose has only 6 degrees of freedom: a step along the 12 entries leaves SE(3), while a step in \(\boldsymbol{\xi}\) goes through \(\exp\) and stays a pose.'
    - 'Because the translation needs no derivative.'
  answer: 1
  explain: 'The 12 entries are tied by the rotation constraints. The tangent space has exactly 6 directions, and \(\exp\) maps any step there to a valid pose.'
- q: 'Your analytic Jacobian agrees with left finite differences to \(10^{-10}\), but the optimizer updates with \(T \leftarrow T\exp(\hat{\boldsymbol{\xi}})\). What do you do?'
  options:
    - 'Nothing: the error of \(10^{-10}\) proves the Jacobian is right.'
    - 'Lower \(\varepsilon\) until the error is \(10^{-16}\).'
    - 'Make the update and the Jacobian use the same side: update on the left, or use \(J\,\mathrm{Ad}_T\) for the right update.'
  answer: 2
  explain: 'The Jacobian is right for the left update only. Checked against right finite differences it is off by about 1 (1.03 in our demo). \(J_{\text{right}} = J_{\text{left}}\,\mathrm{Ad}_T\).'
- q: 'Which step \(\varepsilon\) should central finite differences use in double precision?'
  options:
    - 'About \(10^{-12}\): smaller is always more accurate.'
    - 'About \(10^{-6}\): there truncation error and rounding error are both small.'
    - 'About \(10^{-2}\): a big step avoids rounding.'
  answer: 1
  explain: 'The error is a V. In our plot, \(10^{-12}\) and \(10^{-2}\) both give a relative error of \(5.3 \times 10^{-5}\), while \(10^{-6}\) gives \(3.3 \times 10^{-11}\).'
{{< /quiz >}}

**Previous:** [Post 01d: Poses, SE(3) and Small Updates](../post01d-poses-se3-and-small-updates/)

**Next:** [Post 02: Lens Distortion, Why Straight Lines Bend](../post02-lens-distortion/)
