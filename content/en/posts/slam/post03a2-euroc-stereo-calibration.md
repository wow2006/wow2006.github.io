---
title: "Post 03a2: EuRoC's Stereo Calibration and the Relative Pose"
date: 2026-12-15T09:05:00+03:00
weight: 17
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - computer-vision
  - stereo
  - camera-calibration
  - python
  - cpp
---
In [post 03a](../post03a-stereo-rectification/) we saw why the match of a left pixel lies on one epipolar line, and how rectification turns that line into a row. `cv2.stereoRectify` does it: it takes both cameras and the relative pose between them, and returns \(R_1, R_2, P_1, P_2, Q\). This post reads EuRoC's real stereo calibration and computes that relative pose from the two `T_BS` matrices. [Post 03a3](../post03a3-stereorectify-on-euroc/) then makes the call.

All code is plain Python with NumPy, Matplotlib and OpenCV (`opencv-python`). Every number in this post comes from running these scripts.

## What We Will Learn

* EuRoC's baseline (0.110078 m) and the rotation between its cameras (0.8184 degrees), from the two `T_BS` matrices.
* How to compose the two `T_BS` matrices into the pose of `cam0` in `cam1`, and how to check the composition.

---

## 1. EuRoC's Real Stereo Calibration

Post 02b showed the intrinsics of `cam0`. Each `sensor.yaml` also holds `T_BS`: the camera's pose in the **body** frame (the drone's IMU). Here are the values from our local `V1_02_medium` download (the `cam1` file is byte-for-byte the same in all six V1/V2 sequences we have):

```yaml
# cam0/sensor.yaml
T_BS:
  cols: 4
  rows: 4
  data: [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975,
         0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768,
        -0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949,
         0.0, 0.0, 0.0, 1.0]

# cam1/sensor.yaml
T_BS:
  cols: 4
  rows: 4
  data: [0.0125552670891, -0.999755099723, 0.0182237714554, -0.0198435579556,
         0.999598781151, 0.0130119051815, 0.0251588363115, 0.0453689425024,
        -0.0253898008918, 0.0179005838253, 0.999517347078, 0.00786212447038,
         0.0, 0.0, 0.0, 1.0]
intrinsics: [457.587, 456.134, 379.999, 255.238] #fu, fv, cu, cv
distortion_model: radial-tangential
distortion_coefficients: [-0.28368365,  0.07451284, -0.00010473, -3.55590700e-05]
```

`cam0` is the left camera, `cam1` the right one. The lens of `cam1` is almost the same as `cam0`'s (\(k_1 = -0.2837\) against \(-0.2834\)), but its principal point is different: \((380.0, 255.2)\) against \((367.2, 248.4)\).

**The relative pose.** `stereoRectify` wants the transform from left-camera to right-camera coordinates, \(x_1 = R\, x_0 + T\). We go through the body frame, using \(T_{B c_0}\) (`c0` to body) and the inverse of \(T_{B c_1}\) (body to `c1`):

$$
T_{c_1 c_0} = T_{B c_1}^{-1}\; T_{B c_0}.
$$

Read it right to left: `c0` to body, then body to `c1`.{{< sidenote >}}With this naming, the inner indices cancel: \(T_{c_1 B}\, T_{B c_0} = T_{c_1 c_0}\). If they do not match, the product is wrong.{{< /sidenote >}}

{{< code file="slam/post03/euroc_stereo.py" region="relative" title="Relative pose from the two T_BS matrices" >}}

{{< code file="slam/post03/euroc_stereo.py" title="euroc_stereo.py: calibration, rectification and matching helpers" >}}

The script checks the composition on 1000 random points and measures the baseline and the angle:

{{< code file="slam/post03/relative_pose.py" region="compose" title="Compose and check" >}}

{{< code file="slam/post03/relative_pose.py" region="baseline" title="Baseline and rotation" >}}

{{< code file="slam/post03/relative_pose.py" title="Full relative-pose script" >}}

```bash
python3 relative_pose.py $EUROC/V1_02_medium/mav0
```

```text
camera centers in the body frame [m]:
  cam0: [-0.02164  -0.064677  0.009811]
  cam1: [-0.019844  0.045369  0.007862]
  cam0: |R^T R - I| max = 5.8e-13, det R = 1.000000000
  cam1: |R^T R - I| max = 4.5e-13, det R = 1.000000000

T_c1_c0 = inv(T_B_c1) @ T_B_c0 =
 [[ 0.999997  0.002312  0.000376 -0.110074]
 [-0.002317  0.999898  0.01409   0.000399]
 [-0.000343 -0.014091  0.999901 -0.000854]
 [ 0.        0.        0.        1.      ]]
max |T_c1_c0 p - inv(T_B_c1) (T_B_c0 p)| over 1000 points = 2.7e-15 m

t = [-0.110074  0.000399 -0.000854] m
baseline |t| = 0.110078 m, distance of the centers in the body frame = 0.110078 m
share of the baseline along x: 99.996 %
rotation between the cameras: 0.8184 deg
  as a rotation vector (x, y, z) in deg: [-0.807339  0.02061  -0.132621]

the other direction, T_c0_c1 = inv(T_c1_c0): t = [ 0.110074 -0.000157  0.000889] m
```

What the numbers say:

* **The rotation parts are clean rotations** (\(R^\top R = I\) to \(10^{-12}\), determinant 1), so inverting \(T\) with `np.linalg.inv` is safe.
* **The composition is right**: the one-matrix shortcut and the two-step path agree to \(2.7 \times 10^{-15}\) m, which is floating-point rounding.
* **The baseline is 0.110078 m**, about 11 cm. The distance between the two camera centers in the body frame gives the same number, as a distance must.
* **The translation is \(t \approx (-0.110, 0, 0)\) m.** The center of `cam0` sits 11 cm along the *negative* \(x\) axis of `cam1`. If you see \(+0.110\), you have the inverse, \(T_{c_0 c_1}\) (last line).
* **The cameras are 0.8184 degrees apart**, nearly all of it (\(-0.807\) degrees) around the \(x\) axis. Small, but as [post 03a4](../post03a4-rectifying-a-real-pair/) shows, it moves rows by several pixels.

## Key Takeaways

* EuRoC's baseline is 0.110078 m, from the two `T_BS` matrices: \(T_{c_1 c_0} = T_{B c_1}^{-1}\, T_{B c_0}\), read right to left.
* The translation is \(t \approx (-0.110, 0, 0)\) m, and the cameras are 0.8184 degrees apart, nearly all of it around \(x\).

{{< quiz >}}
- q: 'EuRoC gives `T_BS` (camera to body) for each camera. Which product maps a point from `cam0` coordinates to `cam1` coordinates?'
  options:
    - '\(T_{B c_0}^{-1}\, T_{B c_1}\)'
    - '\(T_{B c_1}\, T_{B c_0}^{-1}\)'
    - '\(T_{B c_1}^{-1}\, T_{B c_0}\)'
  answer: 2
  explain: 'Read right to left: `cam0` to body with \(T_{B c_0}\), then body to `cam1` with \(T_{B c_1}^{-1}\). Its translation is \((-0.110, 0, 0)\) m: the left camera sits on the negative \(x\) side of the right one.'
- q: 'Your relative pose prints \(t \approx (+0.110, 0, 0)\) m instead of \((-0.110, 0, 0)\) m. What happened?'
  options:
    - 'You computed the inverse, \(T_{c_0 c_1}\), not the \(T_{c_1 c_0}\) that `stereoRectify` wants.'
    - 'The translation of `T_BS` is in millimetres, so the baseline was read in the wrong unit.'
    - 'The rotation part is not a clean rotation, so the translation comes out with the wrong sign.'
  answer: 0
  explain: 'The center of `cam0` sits 11 cm along the negative \(x\) axis of `cam1`, so \(T_{c_1 c_0}\) has \(t \approx (-0.110, 0, 0)\) m. The other direction, \(T_{c_0 c_1}\), has \(+0.110\).'
- q: 'How does the script check that \(T_{c_1 c_0} = T_{B c_1}^{-1}\, T_{B c_0}\) is composed correctly?'
  options:
    - 'It compares the result with the rectification stored in ORB-SLAM2''s `EuRoC.yaml` settings file.'
    - 'It maps 1000 random points with the one matrix and with the two steps; they agree to \(2.7 \times 10^{-15}\) m.'
    - 'It checks that the rotation part of the product has \(R^\top R = I\) and determinant 1, to \(10^{-12}\).'
  answer: 1
  explain: 'The difference is floating-point rounding. A second check: the baseline equals the distance between the two camera centers in the body frame, 0.110078 m both ways. A determinant check only shows that each rotation part is a clean rotation, not that the product is in the right order.'
{{< /quiz >}}

**Previous:** [Post 03a: Stereo Rectification, Making Matches Lie on One Row](../post03a-stereo-rectification/)

**Next:** [Post 03a3: cv2.stereoRectify on EuRoC, Checked Against EuRoC.yaml](../post03a3-stereorectify-on-euroc/)
