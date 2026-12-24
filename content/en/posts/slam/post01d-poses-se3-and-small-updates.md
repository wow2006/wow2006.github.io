---
title: "Post 01d: Poses, SE(3) and Small Updates"
date: 2026-12-14T12:30:00+03:00
weight: 9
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

In [post 01c](../post01c-rotations-and-so3/) we stored a rotation as a matrix, an axis-angle vector or a quaternion, and we built it from three numbers with the exponential map. Now we add the translation. This post builds the full pose, combines and inverts poses, and shows how an optimizer changes a pose with six numbers without breaking it.

All code is plain Python with NumPy and Matplotlib. Every number in this post comes from running these scripts.

## What We Will Learn

* SE(3), rotation plus translation, and why the order of composition matters.
* How an optimizer makes a small update with six numbers.
* Why the plain mean of rotation matrices is not a rotation, and how to average rotations instead.

## 1. SE(3): Rotation Plus Translation

A **rigid pose** is a rotation and a translation together. Put them in one 4 by 4 matrix:

$$
T = \begin{bmatrix} R & \mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix}
$$

The set of all such matrices is \(SE(3)\), the *special Euclidean group*. Applying \(T\) to a point in homogeneous form gives \(R\mathbf{p} + \mathbf{t}\), the same formula as in [post 01b](../post01b-extrinsics-and-projecting-a-scene/). So \(T_{cw}\) is just this matrix, and \(T_{wc} = T_{cw}^{-1}\) places the camera in the world.

Composition is a matrix product, and the order matters. For two poses, \(T_1 T_2\) applies \(T_2\) first and then \(T_1\). The `verify_lie.py` script of post 01c (part 4 of its output) uses two simple poses: \(T_1\) turns 90 degrees about z and moves by \((1, 0, 0)\), and \(T_2\) turns 90 degrees about x and moves by \((0, 1, 0)\). Applied to the origin, \(T_1 T_2\) gives \((0, 0, 0)\), while \(T_2 T_1\) gives \((1, 1, 0)\). The largest entrywise difference between the two matrices is 1.0.

The inverse of a pose does not need a general 4 by 4 inverse. Because \(R^\top R = I\), the inverse of \(T = [R \mid \mathbf{t}]\) is

$$
T^{-1} = \begin{bmatrix} R^\top & -R^\top \mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix}
$$

{{< code file="slam/post01b/lie.py" region="se3" title="Poses: make, invert and exponentiate" >}}

On 10000 random poses, \(T^{-1}T\) differs from \(I\) by at most \(1.1 \times 10^{-15}\). The script also checks the 6-vector exponential of the next section against a Taylor series, with a maximum difference of \(1.8 \times 10^{-15}\).

## 2. Why SLAM Needs a Small Update in Six Numbers

An optimizer moves a pose by a small amount at each iteration. The numerical-optimization series covers the same idea for a 2D pose graph, where each pose has three numbers (x, y, theta). See [its post 05a](../../numerical-optimization/post05a-pose-graph-residuals-and-jacobians/). A pose has six degrees of freedom, so the update should be six numbers. Let \(\boldsymbol{\xi} = (\boldsymbol{\rho}, \boldsymbol{\omega})\) be that 6-vector. It is an element of \(\mathfrak{se}(3)\), the Lie algebra of \(SE(3)\). Like \(\mathfrak{so}(3)\) of [post 01c](../post01c-rotations-and-so3/), it is a flat space of small motions, the **tangent space**, now with three numbers for translation and three for rotation. We apply it at the current pose with a **left perturbation**:

$$
T \leftarrow \exp(\hat{\boldsymbol{\xi}})\, T
$$

Here \(\exp\) is the 4 by 4 exponential of the previous section. The update is small when \(\boldsymbol{\xi}\) is small, and it is always a valid pose, because \(\exp\) returns one. Here \(T\) is the stored \(T_{cw}\). The left form \(\exp(\hat{\boldsymbol{\xi}})\,T_{cw}\) moves the camera in its own frame, because its inverse is \(T_{wc}\exp(-\hat{\boldsymbol{\xi}})\). This series uses the left form, as our C++ code does in section 4. The right form \(T_{cw}\exp(\hat{\boldsymbol{\xi}})\) is the alternative convention, and it moves the camera in the world frame. What matters is that the Jacobian of the residual matches the side you chose.{{< sidenote >}}*Sophus* is the C++ library of Lie groups we use, built on Eigen. `Sophus::SE3d` is a double-precision pose with `exp`, `log` and `inverse`. The original ORB-SLAM2 runs its pose and bundle adjustment with g2o, which uses the same kind of small six-number updates. g2o's `VertexSE3Expmap` also updates on the left, `setEstimate(SE3Quat::exp(update)*estimate())`. But `SE3Quat::exp` takes the rotation first, \((\boldsymbol{\omega}, \boldsymbol{\rho})\), while Sophus takes the translation first, \((\boldsymbol{\rho}, \boldsymbol{\omega})\). Mixing the two swaps rotation and translation.{{< /sidenote >}}

[Post 01e](../post01e-derivatives-on-so3-and-se3/) derives the Jacobians for this update and checks them with finite differences. The idea to keep is simple: the optimizer works with six numbers, and the pose stays on \(SE(3)\) at every step.

## 3. Demo: Averaging and Plotting Rotations

The demo uses a fixed seed. It draws 200 rotations \(R_i = R_0 \exp(\hat{\boldsymbol{\omega}}_i)\) around one base rotation \(R_0\). Each component of \(\boldsymbol{\omega}_i\) has a standard deviation of 0.3 rad, about 17 degrees. So a typical \(R_i\) is about 27 degrees from \(R_0\), and many are more than 30 degrees away. The demo computes an average in three ways. The first way is the plain mean of matrices. The second averages in the Lie algebra: \(R_{\text{mean}} = R_0 \exp\big(\text{mean}_i \log(R_0^\top R_i)\big)\). This is one step of the iterative mean (the *Karcher mean*), started at \(R_0\). Here \(R_0\) is the true center, so one step is enough. With an unknown center, you repeat the step from the new estimate until the mean of the logs stops changing. The third projects the plain mean back onto \(SO(3)\) with a singular value decomposition.

{{< code file="slam/post01b/averaging_demo.py" region="average" title="Naive mean versus the Lie-algebra mean" >}}

```bash
python3 averaging_demo.py
```

```text
(a) naive mean of 200 matrices: max |M^T M - I| = 0.1675, det M = 0.7637
    one rotation + 0.01 * noise: max |R^T R - I| = 0.0301, det = 1.0087
(b) mean in the Lie algebra:    max |R^T R - I| = 2.22e-16, det = 1.000000
    distance of the mean from R0 = 1.500 deg
(c) SVD projection of the naive mean: max |R^T R - I| = 2.49e-16, det = 1.000000
    angle between (b) and (c) = 0.0871 deg
```

The plain mean breaks the rules: its orthogonality error is 0.1675, and its determinant is 0.7637, not 1. One rotation with a small additive change of size 0.01 already gives an error of 0.0301. The Lie-algebra mean is a rotation to \(2.2 \times 10^{-16}\) and needs no extra step. It lies 1.5 degrees from \(R_0\), because 200 random draws do not cancel out exactly. The SVD projection of the plain mean is also a rotation, and it lands within 0.087 degrees of the Lie-algebra mean.

The last demo draws a camera frame that pans about the vertical world z axis. The world has z up, as in post 01b. At 0 degrees the camera looks horizontally along world \(+y\). The camera axes follow the convention of post 01a: x right in orange, y down in green, z forward in blue. The script stores the pose as \(T_{cw}\), so the rows of \(R_{cw}\) are the camera axes in world coordinates: the first row is the x axis and the third row is the forward axis. The dashed line is the path of the forward axis.

{{< code file="slam/post01b/rotating_frame.py" region="rotate" title="Four rotations of the camera frame" >}}

```bash
python3 rotating_frame.py
```

```text
saved rotating_frame.png
angle   0 deg: z axis in world = [0. 1. 0.]
angle  30 deg: z axis in world = [-0.5    0.866  0.   ]
angle  60 deg: z axis in world = [-0.866  0.5    0.   ]
angle  90 deg: z axis in world = [-1.  0.  0.]
```

![A 3D plot of a camera frame with x in orange, y in green and z in blue, drawn at 0, 30, 60 and 90 degrees of a pan about the vertical world z axis. The y axis points straight down, and the forward axis z sweeps a horizontal dashed arc from world +y toward world -x](/images/slam/post01b/rotating_frame.png)

At 30 degrees the forward axis is \((-0.5, 0.866, 0)\). At 90 degrees it is \((-1, 0, 0)\). Seen from above, the camera turns counterclockwise, to its left, from \(+y\) toward \(-x\). The pan keeps the camera's y axis fixed, because that axis points down along the rotation axis. The forward axis stays horizontal, and the dashed arc is its path. At 90 degrees the x axis points where the forward axis pointed at 0 degrees.

## 4. In Our C++ Code

Our code stores poses as `Sophus::SE3d` and updates them with six numbers, as in section 2. Here is the update step of our pose optimizer, from our own C++23 code (not from the original ORB-SLAM2). It solves for six numbers, then applies the exponential to the current pose. The excerpt is lines 51 to 56 of `src/optim/pose_optimizer.cpp`, copied verbatim:

```cpp
    // Normal equations H * delta = -J^T W r. Stop when they are singular (e.g. too few or degenerate observations).
    const std::optional<detail::Vector6d> step = detail::solveSpd6(hessian, -gradient);
    if (!step) break;
    const detail::Vector6d& delta = *step;
    tcw = Sophus::SE3d::exp(delta) * tcw;  // left perturbation
    if (delta.norm() < kStepConvergence) break;
```

`delta` is the 6-vector \(\boldsymbol{\xi}\) of section 2, ordered (translation, rotation) as in Sophus, and the update is the left form of section 2.

Our C++ repository is not public yet. We will link it here when it is.

<!-- TODO(author): add the repo link once the repository is public. The excerpt is from src/optim/pose_optimizer.cpp, lines 51 to 56. -->

## 5. Common Mistakes

* **Transposing \(R\).** \(R\) and \(R^\top\) are both rotations, so the code runs and gives plausible numbers. A point in front of the camera is a weak test: for small rotations, both \(R\) and \(R^\top\) keep it in front. Instead, compute the camera center \(\mathbf{C} = -R^\top \mathbf{t}\) and compare it with a position you know, from the ground truth or the start of the trajectory. A transposed \(R\) moves the center.
* **Euler angle order.** A triple like (yaw, pitch, roll) means different rotations for different orders. Always write the order down, or avoid Euler angles in storage.
* **Quaternion order.** [Post 01c](../post01c-rotations-and-so3/) uses \((w, x, y, z)\), and EuRoC uses it too. Some libraries store \((x, y, z, w)\) in memory. Eigen takes \(w\) first in its constructor, but its coefficient array is stored as \((x, y, z, w)\). Check the order at every boundary.
* **Frames of the EuRoC ground truth.** The columns are `p_RS_R` and `q_RS`: the pose of the IMU body frame S in the world frame R. `q_RS` rotates vectors from the body (IMU) frame into the world. So it is a body-to-world rotation \(R_{wb}\) for the IMU. It is not the camera, and it is not \(R_{cw}\). To get the camera pose, combine it with `T_BS` of cam0 from `cam0/sensor.yaml`, the cam0-to-body transform: \(T_{wc} = T_{wb}\, T_{BS}\), then \(T_{cw} = T_{wc}^{-1}\).
* **The wrong side of the update.** \(T \exp(\hat{\boldsymbol{\xi}})\) and \(\exp(\hat{\boldsymbol{\xi}})\, T\) are different updates. A Jacobian computed for one side, applied to the other, will still run, but converge slowly or diverge. If it does converge, it stops at the same pose, because the two Jacobians differ only by an invertible 6 by 6 matrix (the adjoint of \(T\), see [post 01e](../post01e-derivatives-on-so3-and-se3/#4-left-right-and-the-adjoint)).
* **Adding to \(R\).** Never write \(R \leftarrow R + \Delta\). Always go through the exponential map, or project the matrix back onto SO(3).

## Key Takeaways

* SE(3) poses compose by matrix product, and the order matters.
* The optimizer updates a pose with six numbers, \(T \leftarrow \exp(\hat{\boldsymbol{\xi}})\,T\).

{{< quiz >}}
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
- q: 'Our optimizer updates the stored pose with \(T_{cw} \leftarrow \exp(\hat{\boldsymbol{\xi}})\, T_{cw}\). In which frame does this left update move the camera?'
  options:
    - 'In the frame of the camera itself.'
    - 'In the world frame.'
    - 'In neither: it changes only the rotation.'
  answer: 0
  explain: 'Its inverse is \(T_{wc}\exp(-\hat{\boldsymbol{\xi}})\), so the change acts in the camera frame. The right form \(T_{cw}\exp(\hat{\boldsymbol{\xi}})\) moves the camera in the world frame. Both are valid, as long as the Jacobian matches the side you chose. \(\boldsymbol{\xi}\) has six numbers, three for translation and three for rotation, so it moves both.'
{{< /quiz >}}

**Previous:** [Post 01c: Rotations and SO(3)](../post01c-rotations-and-so3/)

**Next:** [Post 01e: Derivatives on SO(3) and SE(3), the Jacobians an Optimizer Needs](../post01e-derivatives-on-so3-and-se3/)
