---
title: "Post 01c: Rotations and SO(3)"
date: 2026-12-14T12:00:00+03:00
weight: 5
aliases:
  - /posts/slam/post01b-rotations-so3-and-se3/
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

In [post 01b](../post01b-extrinsics-and-projecting-a-scene/) we wrote the camera pose as \(T_{cw} = [R \mid \mathbf{t}]\), and we used \(R\) without saying what it is. This post and [post 01d](../post01d-poses-se3-and-small-updates/) fill that gap. A camera pose is a rotation plus a translation. We need to store those two parts, combine them, and change them during optimization without breaking them. This part is about the rotation.

After this post you can read \(T_{cw}\) and convert a rotation between a matrix, an axis-angle vector and a quaternion. You will also know why a 3 by 3 matrix is a poor thing to optimize directly. We use the same camera frame as before (x right, y down, z forward) and the same EuRoC MAV data.

All code is plain Python with NumPy and Matplotlib. Every number in this post comes from running these scripts.

## What We Will Learn

* What a rotation matrix is, and the two checks that make a matrix a rotation.
* SO(3), the set of all rotations, and why a 3 by 3 matrix wastes numbers.
* Axis-angle vectors, Rodrigues' formula, and the log map that goes back.
* Quaternions, and why \(q\) and \(-q\) are the same rotation.

## 1. Why We Need This

Post 01b used \(R\) as a black box. Tracking estimates a new pose for every frame. Bundle adjustment changes poses to reduce the reprojection error. Both need three things: a way to write a rotation in a few numbers, a way to combine and invert poses, and a way to nudge a pose without leaving the set of valid poses. This post covers the first; [post 01d](../post01d-poses-se3-and-small-updates/) covers the other two.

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

This matters the moment we change a rotation. Suppose an optimizer adds a small change \(\Delta R\) to \(R\). The result \(R + \Delta R\) is generally not a rotation. Its columns stop being unit vectors, and its determinant drifts from 1. Averaging is no better: the plain mean of several rotation matrices is not a rotation either. [Section 3 of post 01d](../post01d-poses-se3-and-small-updates/#3-demo-averaging-and-plotting-rotations) measures both problems.

## 4. Axis-Angle and the Exponential Map

A rotation is a rotation axis and an angle. We pack both into one vector \(\boldsymbol{\omega}\): its direction is the axis, and its length \(\theta = |\boldsymbol{\omega}|\) is the angle in radians. This is the **axis-angle** form, also called the rotation vector, the form OpenCV uses.{{< sidenote >}}Some texts use the name *Rodrigues vector* for a different vector: the axis times \(\tan(\theta/2)\), not times \(\theta\).{{< /sidenote >}}

The **hat map** turns a vector into the skew-symmetric matrix \(\hat{\boldsymbol{\omega}}\) with \(\hat{\boldsymbol{\omega}}\,\mathbf{v} = \boldsymbol{\omega} \times \mathbf{v}\). The **exponential map** takes that matrix to a rotation. The skew matrices \(\hat{\boldsymbol{\omega}}\) form the **Lie algebra** \(\mathfrak{so}(3)\): the small rotations around the identity. It is a flat space, and \(\exp\) wraps it onto the curved set \(SO(3)\), like a flat map held against a globe at one point.

For a unit axis \(\mathbf{k}\), with \(K = \hat{\mathbf{k}}\), Rodrigues' formula gives:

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

We check both directions numerically. The script compares Rodrigues' formula with a Taylor-series matrix exponential. Our venv has no SciPy, so we use the power series \(\sum_k A^k / k!\) with 40 terms as the reference, not `scipy.linalg.expm`. The same script also checks the poses of post 01d (parts 4 and 5 of its output).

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

Two things follow. First, \(q\) and \(-q\) give the same rotation, because \(-q\) adds \(\pi\) to the half-angle, which is a full turn of \(2\pi\) in the angle \(\theta\). So a quaternion is not a unique label for a rotation, and we pick \(w \ge 0\) when we need one. Second, quaternions have no gimbal lock: Euler angles lose a degree of freedom at some poses, and quaternions do not. They are also cheap to renormalize, and they blend smoothly. That is why most systems store orientation this way.

{{< code file="slam/post01b/lie.py" region="quaternion" title="Quaternion to matrix, matrix to quaternion, and axis-angle" >}}

The ground truth of EuRoC stores the orientation as a quaternion. Its header in `state_groundtruth_estimate0/data.csv` names the columns `q_RS_w, q_RS_x, q_RS_y, q_RS_z`. The header is what proves that the order is \((w, x, y, z)\). The numbers cannot prove it: `quat_to_R` normalizes its input, and any ordering of a unit 4-vector gives a valid rotation with determinant 1. The script reads the first data row: \(q = (0.161996,\ 0.789985,\ -0.205376,\ 0.554528)\), with \(|q| = 1.000000\), and the matrix built from it is orthogonal to \(1.45 \times 10^{-16}\) with determinant 1. So the check shows that the row is a unit quaternion and that the conversion gives a proper rotation, nothing more.

Next, [post 01d](../post01d-poses-se3-and-small-updates/) adds the translation and shows how an optimizer changes a pose with six numbers.

## Key Takeaways

* A rotation is a matrix with \(R^\top R = I\) and \(\det R = 1\). For \(T_{cw}\), its rows are the camera axes in world coordinates.
* SO(3) has 3 degrees of freedom, so we store rotations as axis-angle vectors or quaternions and update them through \(\exp\).
* Quaternions are \((w, x, y, z)\), and \(q\) and \(-q\) are the same rotation.

{{< quiz >}}
- q: 'A 3 by 3 matrix \(R\) has \(R^\top R = I\), but \(\det R = -1\). What is it?'
  options:
    - 'A rotation, with the sign of the determinant not mattering.'
    - 'A reflection: it is orthogonal, but it flips handedness.'
    - 'A rotation by 180 degrees.'
  answer: 1
  explain: 'Orthogonality alone allows reflections. The determinant condition \(\det R = +1\) removes them, because a mirror swaps left and right hands. A 180 degree rotation still has determinant \(+1\).'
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
{{< /quiz >}}

**Previous:** [Post 01b: Extrinsics, Placing the Camera in the World](../post01b-extrinsics-and-projecting-a-scene/)

**Next:** [Post 01d: Poses, SE(3) and Small Updates](../post01d-poses-se3-and-small-updates/)
