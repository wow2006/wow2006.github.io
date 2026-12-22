---
title: "Post 01b: Rotations, SO(3) and SE(3), the Pose Math We Need"
date: 2026-12-14T12:00:00+03:00
weight: 4
toc: false
images:
math: true
draft: false
series: ["slam"]
tags:
  - slam
  - computer-vision
  - lie-groups
  - rotation
  - python
  - cpp
---

<!-- TODO(author): add a link to our repository once it is confirmed public. Not linked yet. -->

In [post 01](../post01-the-pinhole-camera/) we wrote the camera pose as \(T_{cw} = [R \mid \mathbf{t}]\), and we used \(R\) without saying what it is. This post fills that gap. A camera pose is a rotation plus a translation. We need to store those two parts, combine them, and change them during optimization without breaking them.

After this post you can read \(T_{cw}\) and convert a rotation between a matrix, an axis-angle vector and a quaternion. You will also know why a 3 by 3 matrix is a poor thing to optimize directly. We use the same camera frame as before (x right, y down, z forward) and the same EuRoC MAV data.

All code is plain Python with NumPy and Matplotlib. Every number in this post comes from running these scripts.

## What We Will Learn

* What a rotation matrix is, and the two checks that make a matrix a rotation.
* SO(3), the set of all rotations, and why a 3 by 3 matrix wastes numbers.
* Axis-angle vectors, Rodrigues' formula, and the log map that goes back.
* Quaternions, and why \(q\) and \(-q\) are the same rotation.
* SE(3), rotation plus translation, and why the order of composition matters.
* How an optimizer makes a small update with six numbers.

## 1. Why We Need This

Post 01 used \(R\) as a black box. Tracking estimates a new pose for every frame. Bundle adjustment changes poses to reduce the reprojection error. Both need three things: a way to write a rotation in a few numbers, a way to combine and invert poses, and a way to nudge a pose without leaving the set of valid poses.

## 2. What a Rotation Is

A rotation is a 3 by 3 matrix \(R\) with two properties:

$$
R^\top R = I, \qquad \det R = +1
$$

The first says that \(R\) keeps lengths and angles. Its rows are unit vectors at right angles to each other, and so are its columns. The second rules out mirrors. A mirror also satisfies the first property, but with \(\det R = -1\).{{< sidenote >}}A *reflection* flips handedness. Its matrix is orthogonal, so \(R^\top R = I\) holds, but its determinant is \(-1\). Our check rejects it.{{< /sidenote >}}

Here is a plain-language check for the stored pose \(T_{cw}\). Its rows are the camera axes written in world coordinates. Since \(\mathbf{p}_c = R\,\mathbf{p}_w + \mathbf{t}\), the x component of \(\mathbf{p}_c\) is the dot product of the first row of \(R\) with \(\mathbf{p}_w\), plus \(t_1\). So the first row is the camera's x axis in world coordinates, and the third row is its forward axis z.

## 3. SO(3): The Set of All 3D Rotations

The set of all matrices with the two properties above is called \(SO(3)\), the *special orthogonal group* in 3D. "Group" means that two rotations combined give a rotation, every rotation can be undone, and the identity is a rotation.

A rotation matrix has 9 numbers, but a rotation has only 3 degrees of freedom: an axis (2 numbers) and an angle (1 number). The other 6 numbers are tied together by constraints. \(R^\top R = I\) gives 6 equations, because \(R^\top R\) is symmetric and has 6 distinct entries. The determinant condition does not remove a degree of freedom. It only picks the right one of two branches.

This matters the moment we change a rotation. Suppose an optimizer adds a small change \(\Delta R\) to \(R\). The result \(R + \Delta R\) is generally not a rotation. Its columns stop being unit vectors, and its determinant drifts from 1. Averaging is no better: the plain mean of several rotation matrices is not a rotation either. Section 8 measures both problems.

## 4. Axis-Angle and the Exponential Map

A rotation is a rotation axis and an angle. We pack both into one vector \(\boldsymbol{\omega}\): its direction is the axis, and its length \(\theta = |\boldsymbol{\omega}|\) is the angle in radians. This is the **axis-angle** form, also called the Rodrigues vector. OpenCV uses it too.

The **hat map** turns a vector into the skew-symmetric matrix \(\hat{\boldsymbol{\omega}}\) with \(\hat{\boldsymbol{\omega}}\,\mathbf{v} = \boldsymbol{\omega} \times \mathbf{v}\). The **exponential map** takes that matrix to a rotation. For a unit axis \(\mathbf{k}\), with \(K = \hat{\mathbf{k}}\), Rodrigues' formula gives:

$$
R = \exp(\hat{\boldsymbol{\omega}}) = I + \sin\theta\, K + (1 - \cos\theta)\, K^2
$$

Each term has a plain meaning:

* \(I\) keeps every vector where it is, which is the rotation by zero.
* \(\sin\theta\, K\) moves each vector sideways, across the axis, by the amount the angle allows.
* \((1 - \cos\theta)\, K^2\) corrects the identity term: a vector along the axis stays put, and the part across the axis is scaled by \(\cos\theta\).

The **log map** goes back. The angle is \(\theta = \arccos\big((\operatorname{tr} R - 1)/2\big)\), and the axis comes from the skew-symmetric part of \(R\). Both formulas break down at the edges: near \(\theta = 0\) the axis is noise, and near \(\theta = \pi\) the skew part vanishes. Our `log_so3` handles both, as the code below shows.

{{< code file="slam/post01b/lie.py" region="rodrigues" title="Rodrigues' formula: axis-angle to a rotation" >}}

{{< code file="slam/post01b/lie.py" region="log" title="The log map: a rotation to axis-angle" >}}

We check both directions numerically. The script compares Rodrigues' formula with a Taylor-series matrix exponential. Our venv has no SciPy, so we use the power series \(\sum_k A^k / k!\) with 40 terms as the reference, not `scipy.linalg.expm`.

```bash
python3 verify_lie.py $EUROC/V1_02_medium/mav0/state_groundtruth_estimate0/data.csv
```

```text
1. Rodrigues vs Taylor-series expm (1000 random w, |w| in [0, pi])
   max |Rodrigues - expm| = 1.11e-15
2. exp(log(R)) = R, 10000 random rotations
   max |exp(log(R)) - R| = 1.11e-15
   near 180 degrees (angles pi - 1e-3, pi - 1e-6, pi):
   delta =   1e-03: |log| = 3.140592654 (true 3.140592654), max |exp(log) - R| = 0.00e+00
   delta =   1e-06: |log| = 3.141591654 (true 3.141591654), max |exp(log) - R| = 2.78e-16
   delta =   0e+00: |log| = 3.141592654 (true 3.141592654), max |exp(log) - R| = 4.44e-16
3. quaternions (w, x, y, z)
   max |R(q(R)) - R| = 1.11e-15, max | |q| - 1 | = 2.22e-16
   q(exp(w)) vs exp(w) from Rodrigues: max diff = 1.11e-16
   axis-angle(q(w)) = [ 0.3 -0.5  0.8], input w = [ 0.3 -0.5  0.8]
   q and -q give the same R: max diff = 0.00e+00
4. SE(3): inverse and composition
   T1 =
 [[ 0. -1.  0.  1.]
 [ 1.  0.  0.  0.]
 [ 0.  0.  1.  0.]
 [ 0.  0.  0.  1.]]
   T2 =
 [[ 1.  0.  0.  0.]
 [ 0.  0. -1.  1.]
 [ 0.  1.  0.  0.]
 [ 0.  0.  0.  1.]]
   T1 @ T2 =
 [[ 0. -0.  1.  0.]
 [ 1.  0. -0.  0.]
 [ 0.  1.  0.  0.]
 [ 0.  0.  0.  1.]]
   T2 @ T1 =
 [[ 0. -1.  0.  1.]
 [ 0.  0. -1.  1.]
 [ 1.  0.  0.  0.]
 [ 0.  0.  0.  1.]]
   max |T1 @ T2 - T2 @ T1| = 1.000  (order matters)
   T1 @ T2 applied to the origin: [0. 0. 0.]
   T2 @ T1 applied to the origin: [1. 1. 0.]
   10000 random poses: max |inverse_T(T) @ T - I| = 1.11e-15
5. SE(3) exponential vs Taylor-series expm of the 4x4 xi^ (1000 random xi)
   max |exp_se3(xi) - expm(xi^)| = 1.78e-15
6. EuRoC ground truth, first data row (header read from the file)
   columns used: ['q_RS_w []', 'q_RS_x []', 'q_RS_y []', 'q_RS_z []']
   q = [ 0.161996  0.789985 -0.205376  0.554528], |q| = 1.000000
   R from (w, x, y, z): max |R^T R - I| = 1.45e-16, det = 1.000000
```

Rodrigues and the series agree to \(1.1 \times 10^{-15}\) over 1000 random vectors with \(|\boldsymbol{\omega}|\) up to \(\pi\). The round trip \(\exp(\log R)\) returns the original matrix, with the same error, for 10000 random rotations. Near \(\pi\) it still works: at \(\pi - 10^{-6}\) the error is \(2.8 \times 10^{-16}\).

## 5. Quaternions

A **quaternion** stores a rotation in four numbers \(q = (w, x, y, z)\) with \(w^2 + x^2 + y^2 + z^2 = 1\). It is the axis and angle in another form:

$$
q = \left(\cos\tfrac{\theta}{2},\ \sin\tfrac{\theta}{2}\,\mathbf{k}\right)
$$

Two things follow. First, \(q\) and \(-q\) give the same rotation, because \(-q\) adds \(\pi\) to the half-angle, which is a full turn of \(2\pi\) in the angle \(\theta\). So a quaternion is not a unique label for a rotation, and we pick \(w \ge 0\) when we need one. Second, quaternions avoid the ambiguity of Euler angles and blend smoothly, which is why most systems store orientation this way.

{{< code file="slam/post01b/lie.py" region="quaternion" title="Quaternion to matrix, matrix to quaternion, and axis-angle" >}}

The ground truth of EuRoC stores the orientation as a quaternion. Its header in `state_groundtruth_estimate0/data.csv` names the columns `q_RS_w, q_RS_x, q_RS_y, q_RS_z`, so the order is \((w, x, y, z)\). The script reads the first data row and checks it: \(q = (0.161996,\ 0.789985,\ -0.205376,\ 0.554528)\), with \(|q| = 1.000000\), and the matrix built from it is orthogonal to \(1.45 \times 10^{-16}\) with determinant 1.

## 6. SE(3): Rotation Plus Translation

A **rigid pose** is a rotation and a translation together. Put them in one 4 by 4 matrix:

$$
T = \begin{bmatrix} R & \mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix}
$$

The set of all such matrices is \(SE(3)\), the *special Euclidean group*. Applying \(T\) to a point in homogeneous form gives \(R\mathbf{p} + \mathbf{t}\), the same formula as in post 01. So \(T_{cw}\) is just this matrix, and \(T_{wc} = T_{cw}^{-1}\) places the camera in the world.

Composition is a matrix product, and the order matters. For two poses, \(T_1 T_2\) applies \(T_2\) first and then \(T_1\). The script uses two simple poses: \(T_1\) turns 90 degrees about z and moves by \((1, 0, 0)\), and \(T_2\) turns 90 degrees about x and moves by \((0, 1, 0)\). Applied to the origin, \(T_1 T_2\) gives \((0, 0, 0)\), while \(T_2 T_1\) gives \((1, 1, 0)\). The largest entrywise difference between the two matrices is 1.0.

The inverse of a pose does not need a general 4 by 4 inverse. Because \(R^\top R = I\), the inverse of \(T = [R \mid \mathbf{t}]\) is

$$
T^{-1} = \begin{bmatrix} R^\top & -R^\top \mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix}
$$

{{< code file="slam/post01b/lie.py" region="se3" title="Poses: make, invert and exponentiate" >}}

On 10000 random poses, \(T^{-1}T\) differs from \(I\) by at most \(1.1 \times 10^{-15}\). The script also checks the 6-vector exponential of the next section against a Taylor series, with a maximum difference of \(1.8 \times 10^{-15}\).

## 7. Why SLAM Needs a Small Update in Six Numbers

An optimizer moves a pose by a small amount at each iteration. The numerical-optimization series covers the same idea for a 2D pose graph, where each pose has three numbers (x, y, theta). See [its post 05a](../../numerical-optimization/post05a-pose-graph-residuals-and-jacobians/). A pose has six degrees of freedom, so the update should be six numbers. Let \(\boldsymbol{\xi} = (\boldsymbol{\rho}, \boldsymbol{\omega})\) be that 6-vector. It lives in the **tangent space** at the current pose. Then we update with a **left perturbation**:

$$
T \leftarrow \exp(\hat{\boldsymbol{\xi}})\, T
$$

Here \(\exp\) is the 4 by 4 exponential of the previous section. The update is small when \(\boldsymbol{\xi}\) is small, and it is always a valid pose, because \(\exp\) returns one. Here \(T\) is the stored \(T_{cw}\). The left form \(\exp(\hat{\boldsymbol{\xi}})\,T_{cw}\) moves the camera in its own frame, because its inverse is \(T_{wc}\exp(-\hat{\boldsymbol{\xi}})\). This series uses the left form, as our C++ code does in section 9. The right form \(T_{cw}\exp(\hat{\boldsymbol{\xi}})\) is the alternative convention, and it moves the camera in the world frame. What matters is that the Jacobian of the residual matches the side you chose.{{< sidenote >}}*Sophus* is the C++ library of Lie groups we use, built on Eigen. `Sophus::SE3d` is a double-precision pose with `exp`, `log` and `inverse`. The original ORB-SLAM2 runs its pose and bundle adjustment with g2o, which uses the same kind of small six-number updates.{{< /sidenote >}}

We do not derive the Jacobians here. That comes when we write the optimizer. The idea to keep is simple: the optimizer works with six numbers, and the pose stays on \(SE(3)\) at every step.

## 8. Demo: Averaging and Plotting Rotations

The demo uses a fixed seed. It draws 200 rotations within about 30 degrees of one base rotation, and computes an average in three ways. The first way is the plain mean of matrices. The second averages in the Lie algebra: \(R_{\text{mean}} = R_0 \exp\big(\text{mean}_i \log(R_0^\top R_i)\big)\). The third projects the plain mean back onto \(SO(3)\) with a singular value decomposition.

{{< code file="slam/post01b/averaging_demo.py" region="average" title="Naive mean versus the Lie-algebra mean" >}}

```bash
python3 averaging_demo.py
```

```text
(a) naive mean of 200 matrices: max |M^T M - I| = 0.1675, det M = 0.7637
    one rotation + 0.01 * noise: max |R^T R - I| = 0.0301, det = 1.0087
(b) mean in the Lie algebra:    max |R^T R - I| = 2.22e-16, det = 1.000000
    mean relative angle |w| = 1.500 deg
(c) SVD projection of the naive mean: max |R^T R - I| = 6.66e-16, det = 1.000000
    angle between (b) and (c) = 0.0871 deg
```

The plain mean breaks the rules: its orthogonality error is 0.1675, and its determinant is 0.7637, not 1. One rotation with a small additive change of size 0.01 already gives an error of 0.0301. The Lie-algebra mean is a rotation to \(2.2 \times 10^{-16}\) and needs no extra step. The SVD projection of the plain mean is also a rotation, and it lands within 0.087 degrees of the Lie-algebra mean.

The last demo draws a camera frame rotating about the world y axis, in the post 01 convention: x right in orange, y down in green, z forward in blue. The script stores the pose as \(T_{cw}\), so the rows of \(R_{cw}\) are the camera axes in world coordinates: the first row is the x axis and the third row is the forward axis. The dashed line is the path of the forward axis.

{{< code file="slam/post01b/rotating_frame.py" region="rotate" title="Four rotations of the camera frame" >}}

```bash
python3 rotating_frame.py
```

```text
saved rotating_frame.png
angle   0 deg: z axis in world = [0. 0. 1.]
angle  30 deg: z axis in world = [0.5   0.    0.866]
angle  60 deg: z axis in world = [0.866 0.    0.5  ]
angle  90 deg: z axis in world = [1. 0. 0.]
```

![A 3D plot of a camera frame with x in orange, y in green and z in blue, drawn at 0, 30, 60 and 90 degrees about the world y axis. The forward axis z sweeps along a dashed arc from the vertical toward the horizontal](/images/slam/post01b/rotating_frame.png)

At 30 degrees the forward axis is \((0.5, 0, 0.866)\). At 90 degrees it is \((1, 0, 0)\). The rotation about y keeps y fixed, and the arc is the path that the forward axis traces.

## 9. In Our C++ Code

Our code stores poses as `Sophus::SE3d` and updates them with six numbers, as in section 7. Here is the update step of our pose optimizer, from our own C++23 code (not from the original ORB-SLAM2). It solves for six numbers, then applies the exponential to the current pose. The excerpt is lines 51 to 56 of `src/optim/pose_optimizer.cpp`, copied verbatim:

```cpp
    // Normal equations H * delta = -J^T W r. Stop when they are singular (e.g. too few or degenerate observations).
    const std::optional<detail::Vector6d> step = detail::solveSpd6(hessian, -gradient);
    if (!step) break;
    const detail::Vector6d& delta = *step;
    tcw = Sophus::SE3d::exp(delta) * tcw;  // left perturbation
    if (delta.norm() < kStepConvergence) break;
```

Our code uses the left form, \(\exp(\boldsymbol{\delta})\, T_{cw}\), as section 7 does. The right form, \(T_{cw}\exp(\boldsymbol{\delta})\), is the other valid convention. Both are valid updates. For the stored \(T_{cw}\), the left form moves the camera in its own frame, because its inverse is \(T_{wc}\exp(-\boldsymbol{\delta})\). The right form moves it in the world frame. The choice has to match the Jacobian that the solver uses.

<!-- TODO(author): add the repo link once the repository is public. The excerpt is from src/optim/pose_optimizer.cpp, lines 51 to 56. -->

## 10. Common Mistakes

* **Transposing \(R\).** \(R\) and \(R^\top\) are both rotations, so the code runs and gives plausible numbers. The fix is a point you know is in front of the camera: after the transform it must have \(Z > 0\).
* **Euler angle order.** A triple like (yaw, pitch, roll) means different rotations for different orders. Always write the order down, or avoid Euler angles in storage.
* **Quaternion order.** This post uses \((w, x, y, z)\), and EuRoC uses it too. Some libraries store \((x, y, z, w)\) in memory. Eigen takes \(w\) first in its constructor, but its coefficient array is stored as \((x, y, z, w)\). Check the order at every boundary.
* **The wrong side of the update.** \(T \exp(\hat{\boldsymbol{\xi}})\) and \(\exp(\hat{\boldsymbol{\xi}})\, T\) are different updates. A Jacobian computed for one side, applied to the other, will still run, but converge slowly or to the wrong answer.
* **Adding to \(R\).** Never write \(R \leftarrow R + \Delta\). Always go through the exponential map, or project the matrix back onto SO(3).

## Key Takeaways

* A rotation is a matrix with \(R^\top R = I\) and \(\det R = 1\). For \(T_{cw}\), its rows are the camera axes in world coordinates.
* SO(3) has 3 degrees of freedom, so we store rotations as axis-angle vectors or quaternions and update them through \(\exp\).
* Quaternions are \((w, x, y, z)\), and \(q\) and \(-q\) are the same rotation.
* SE(3) poses compose by matrix product, and the order matters.
* The optimizer updates a pose with six numbers, \(T \leftarrow \exp(\hat{\boldsymbol{\xi}})\,T\).

{{< quiz >}}
- q: 'A 3 by 3 matrix \(R\) has \(R^\top R = I\), but \(\det R = -1\). What is it?'
  options:
    - 'A rotation, with the sign of the determinant not mattering.'
    - 'A reflection: it is orthogonal, but it flips handedness.'
    - 'A rotation scaled by \(-1\).'
  answer: 1
  explain: 'Orthogonality alone allows reflections. The determinant condition \(\det R = +1\) removes them, because a mirror swaps left and right hands.'
- q: 'How many degrees of freedom does a 3D rotation have, and how many numbers does its matrix store?'
  options:
    - '9 degrees of freedom and 9 numbers: the matrix is exactly the rotation.'
    - '3 degrees of freedom, stored in 9 numbers tied by 6 constraints.'
    - '6 degrees of freedom and 3 numbers, one for each axis.'
  answer: 1
  explain: 'An axis and an angle give 3 degrees of freedom. The matrix has 9 entries, and \(R^\top R = I\) gives 6 equations, so 9 minus 6 leaves 3.'
- q: 'Two quaternions \(q\) and \(-q\) are given. What do they represent?'
  options:
    - 'Two different rotations, by the angle and by the opposite angle.'
    - 'The same rotation, because \(-q\) adds \(\pi\) to the half-angle, which is a full turn of \(2\pi\) in \(\theta\).'
    - 'The same rotation only if \(w = 0\).'
  answer: 1
  explain: 'The rotation depends on \(\cos(\theta/2)\) and \(\sin(\theta/2)\) times the axis. Flipping both signs changes \(\theta/2\) by \(\pi\), which gives the same matrix. Our script checks it: the difference is 0.'
- q: 'Let \(T_1\) turn 90 degrees about z and move by \((1, 0, 0)\), and let \(T_2\) turn 90 degrees about x and move by \((0, 1, 0)\). Which statement about the origin is true?'
  options:
    - 'Both products send the origin to the same point.'
    - 'The origin goes to \((0, 0, 0)\) under \(T_1 T_2\) and to \((1, 1, 0)\) under \(T_2 T_1\).'
    - 'The origin goes to \((1, 1, 0)\) under \(T_1 T_2\) and to \((0, 0, 0)\) under \(T_2 T_1\).'
  answer: 1
  explain: 'Composition is not commutative. \(T_1 T_2\) applies \(T_2\) first: \(T_2\) sends the origin to \((0, 1, 0)\) and \(T_1\) then sends it to \((0, 0, 0)\). The script prints these two points.'
- q: 'Which matrix is the inverse of the pose \(T = [R \mid \mathbf{t}]\)?'
  options:
    - '\([R^\top \mid -\mathbf{t}]\).'
    - '\([R^{-1} \mid \mathbf{t}]\).'
    - '\([R^\top \mid -R^\top \mathbf{t}]\).'
  answer: 2
  explain: 'Undo the translation first, then undo the rotation: \(R^\top (\mathbf{p} - \mathbf{t}) = R^\top \mathbf{p} - R^\top \mathbf{t}\). Using \(-\mathbf{t}\) alone is wrong, because the rotation acts on the translation too.'
{{< /quiz >}}

**Previous:** [Post 01: The Pinhole Camera, From a 3D Point to a Pixel](../post01-the-pinhole-camera/)

**Next:** [Post 02: Lens Distortion, Why Straight Lines Bend](../post02-lens-distortion/)
