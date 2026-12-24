---
title: "Post 00b: ORB-SLAM2 Tour, EuRoC, and the T_BS Trap"
date: 2026-12-14T10:00:00+03:00
weight: 4
toc: false
images:
math: true
draft: false
series: ["slam"]
tags:
  - slam
  - orb-slam2
  - euroc
  - evaluation
  - python
---

[Post 00a](../post00a-what-is-slam/) asked what SLAM is and why it is hard. This post does three things. It takes a tour of ORB-SLAM2, the system our C++ code re-implements. It opens the EuRoC dataset that we will run it on. And it shows one trap of measuring error that gives a wrong answer with no warning; [post 00b2](../post00b2-measuring-error-ate-and-rpe/) shows how we measure the error itself.

No SLAM run appears in this post. Every number comes from the small Python scripts in this series, and we ran each one to write it. [Post 00b2](../post00b2-measuring-error-ate-and-rpe/), section 4, explains why.

## 1. A Tour of ORB-SLAM2

[ORB-SLAM2](https://arxiv.org/abs/1610.06475) (Mur-Artal and Tardós, 2017) works with monocular, stereo and RGB-D cameras. We follow its stereo path. Each block below gets its own post later in the series.

1. **Rectify.** Both images are warped so the two cameras look exactly parallel. A point then sits on the same image row in both pictures.{{< sidenote >}}Post 02 covers the lens distortion that bends the raw image before this step, and post 03 covers rectification and depth.{{< /sidenote >}}
2. **ORB features.** Find corners in each image and describe each one with a 256-bit code.
3. **Stereo matching.** For each left feature, search the same row of the right image for its match. The shift between the two, the disparity, gives depth: \(Z = f\,b / d\), as in post 00a.
4. **Tracking.** For every frame, match features against the map and estimate the camera pose.
5. **Keyframes.** Some frames are kept as keyframes. Tracking decides which ones.
6. **Local mapping.** For each keyframe, add new map points and refine the nearby keyframes and points together with bundle adjustment.
7. **Loop closing.** Ask "have I been here before?" If yes, check the geometry, merge the duplicate points at the two ends, and correct the whole pose graph.

Bag of words sits beside this pipeline. It turns each keyframe into a short list of "visual words", so that finding a similar place takes milliseconds. Loop closing and relocalization both use it.

Three words will come up in every later post:

* A **Frame** is one stereo pair with its features and its estimated pose. Most frames are dropped after tracking.
* A **KeyFrame** is a frame we keep. The map is built from keyframes.
* A **MapPoint** is a 3D point in the world. The map stores it, and it remembers which keyframes see it.

Tracking runs on every frame. Local mapping and loop closing only see keyframes, so they run more slowly, each in its own thread.

## 2. The EuRoC MAV Dataset

EuRoC is a set of drone flights from the Autonomous Systems Lab at ETH Zurich. The drone is an Asctec Firefly, as its `body.yaml` says. Each flight has a stereo camera, an IMU (accelerometer and gyroscope), and a ground truth. Our local copy holds six sequences: `V1_01_easy`, `V1_02_medium`, `V1_03_difficult`, `V2_01_easy`, `V2_02_medium` and `V2_03_difficult`. We will use `V1_02_medium` for the demos here.

Each sequence has one folder, `mav0`, with this layout:

* `cam0/` and `cam1/`: the left and right cameras. `data/` holds one PNG per frame, named by its timestamp. `data.csv` lists those timestamps and file names. `sensor.yaml` gives the rate, the resolution, the intrinsics, the distortion model and the extrinsics `T_BS`.
* `imu0/`: accelerometer and gyroscope readings in `data.csv`.
* `state_groundtruth_estimate0/`: the ground-truth pose, velocity and biases of the IMU body, in `data.csv`.
* `vicon0/` and `pointcloud0/`: raw Vicon and laser-scan data. We do not need them yet.
* `body.yaml`: the name of the drone.

The EuRoC site gives the sensor rates: stereo WVGA monochrome images at 2 × 20 frames per second, an IMU at 200 Hz, and a 6D Vicon motion-capture pose as ground truth. We check each of these against the files. The tour script reads `V1_02_medium` and prints what it finds:

{{< code file="slam/post00b/euroc_tour.py" region="layout" title="Walk one sequence and list the folders" >}}

{{< code file="slam/post00b/euroc_tour.py" region="numbers" title="Read the camera and ground-truth numbers" >}}

```bash
python3 euroc_tour.py <euroc root> V1_02_medium
```

```text {title="Output"}
V1_02_medium/mav0
  body.yaml                      comment: Asctec Firefly MAV
  cam0/                          camera           data.csv data/ sensor.yaml       1710 rows in data.csv
  cam1/                          camera           data.csv data/ sensor.yaml       1711 rows in data.csv
  imu0/                          imu              data.csv sensor.yaml             17100 rows in data.csv
  pointcloud0/                   pointcloud       data.ply sensor.yaml             
  state_groundtruth_estimate0/   visual-inertial  data.csv sensor.yaml             16702 rows in data.csv
  vicon0/                        pose             data.csv sensor.yaml             9418 rows in data.csv

cam0/data.csv header: #timestamp [ns],filename
cam0/data.csv line 1: 1403715523912143104,1403715523912143104.png
first cam0 image: 752 x 480 pixels, 1 channel, uint8
sensor.yaml: rate_hz 20, resolution [752, 480]
cam0 period: median 49.999872 ms (20.000 Hz), min 49.999872 ms, max 50.000128 ms
cam0 duration: 85.45 s
cam0 1710 images, cam1 1711 images, same timestamp in both: 1710
ground truth: 16702 poses, median period 4.999936 ms, starts 0.995 s after the first image, ends 0.950 s before the last one
```

Three things to notice. The images are 752 × 480 pixels, one 8-bit grey channel. Timestamps are integers in **nanoseconds**: `1403715523912143104` is one moment, not a date. And the ground truth comes about 200 times a second, against 20 images a second, so we will need to match each image to a ground-truth pose in time.

The ground-truth script draws the path of `V1_02_medium` and also prints a per-sequence speed table, which we do not reproduce here:

{{< code file="slam/post00b/plot_groundtruth.py" title="Plot the ground truth and compare the speeds" >}}

```bash
python3 plot_groundtruth.py <euroc root> V1_02_medium <output dir>
```

```text {title="Output"}
V1_02_medium: 16702 poses over 83.50 s, path length 75.89 m
  x: -2.29 .. +1.93 m
  y: -1.89 .. +3.28 m
  z: +0.97 .. +2.18 m
  start [0.515 1.997 0.971], end [0.525 1.987 0.971], start-to-end 0.01 m
```

![Left: the 3D ground-truth path of V1_02_medium in blue, with a square marking the end and a circle marking the start. Right: the same path seen from above, the two markers almost on top of each other](/images/slam/post00b/groundtruth_v1_02.png)

*Ground truth of V1_02_medium, from the Vicon system. The drone flies 75.89 m and ends 1 cm from where it started.*

<!-- TODO(author): EuRoC rights statement on the ETH Research Collection is "In Copyright - Non-Commercial Use Permitted". Confirm this blog counts as non-commercial use before publishing this figure. The EuRoC site itself gives no licence line. -->
<small>Figure: ground truth from the EuRoC MAV dataset, sequence V1_02_medium, computed by the script above. We show no raw camera images here. Source: M. Burri et al., "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/).</small>

The rights line on the ETH Research Collection reads "In Copyright - Non-Commercial Use Permitted". Please keep that in mind when you reuse the dataset.

## 3. The T_BS Trap

Here is the trap. The ground truth is the pose of the **IMU body**, which we call frame B. Our SLAM estimate is the pose of the **left camera**, cam0. These are two different frames, a few centimetres apart. If we compare them without care, the error looks like a failure of the whole system.

The `T_BS` matrix in `cam0/sensor.yaml` links the two frames. It maps a point from camera coordinates to body coordinates: \(p_B = T_{BS}\,p_C\). The frames script prints the real matrix and the geometry it implies:

{{< code file="slam/post00b/frames_tbs.py" region="tbs" title="Read T_BS and check it is a rigid transform" >}}

{{< code file="slam/post00b/frames_tbs.py" region="baseline" title="The stereo baseline from two T_BS matrices" >}}

```bash
python3 frames_tbs.py <euroc root>/V1_02_medium/mav0 <output dir>
```

```text {title="Output"}
T_BS of cam0 =
 [[ 0.014866 -0.999881  0.00414  -0.02164 ]
 [ 0.999557  0.014967  0.025716 -0.064677]
 [-0.025774  0.003756  0.999661  0.009811]
 [ 0.        0.        0.        1.      ]]
R^T R = I up to 5.8e-13, det R = 1.000000000
cam0 origin in the body frame: t = [-0.02164  -0.064677  0.009811] m, |t| = 6.89 cm
  camera x axis in body coordinates: [ 0.014866  0.999557 -0.025774]
  camera y axis in body coordinates: [-0.999881  0.014967  0.003756]
  camera z axis in body coordinates: [0.00414  0.025716 0.999661]

T_C0_C1 = T_BS(cam0)^-1 T_BS(cam1): translation [ 0.110074 -0.000157  0.000889] m
stereo baseline |t| = 110.08 mm
rotation between the two cameras: 0.818 deg
```

![Top view of the body frame B at the centre, with cam0 and cam1 drawn as circles with their x and y axes. cam0 sits about 7 cm from the body origin, and the two cameras are 110 mm apart](/images/slam/post00b/frames_tbs.png)

*The body frame B, cam0 and cam1, seen from above. The camera optical axes point almost along the body z axis: 1.49 degrees for cam0.*

The camera pose in the world is \(T_{WC} = T_{WB}\,T_{BS}\). So if our estimate gives camera poses, the body pose is

$$
T_{WB} = T_{WC}\, T_{BS}^{-1}.
$$

Do not drop the inverse. The translation of \(T_{BS}^{-1}\) is \(-R^\top t\), not \(t\). Here \(t\) is 6.9 cm long, so the mistake is up to about 14 cm in the wrong direction. Section 2 of [post 00b2](../post00b2-measuring-error-ate-and-rpe/) measures a different mistake, forgetting T_BS entirely.

The conversion is in `ate_demo.py`, and the same script checks it numerically. A perfect estimate, converted correctly, must differ from the ground truth by one fixed transform, the offset between the two world frames. We test four candidate formulas and measure how much that offset changes from frame to frame:

{{< code file="slam/post00b/ate_demo.py" region="check" title="Test four ways to compose the transforms" >}}

```text {title="Output"}
perfect estimate: spread of B_i G_i^-1 over all frames (0 = one fixed world offset)
  E T_BS^-1      max |B_i G_i^-1 - B_0 G_0^-1| = 1.538e-12
  E T_BS         max |B_i G_i^-1 - B_0 G_0^-1| = 8.762e+00
  T_BS^-1 E      max |B_i G_i^-1 - B_0 G_0^-1| = 5.257e+00
  E (no change)  max |B_i G_i^-1 - B_0 G_0^-1| = 5.334e+00
```

Only \(E\,T_{BS}^{-1}\) gives a constant offset, down to \(10^{-12}\). The other three drift by metres. That is the formula the rest of the series uses.

## Key Takeaways

* ORB-SLAM2's stereo path is rectify, ORB features, stereo matching, tracking, keyframes, local mapping and loop closing. Bag of words finds places. Tracking runs on every frame; mapping and loop closing run on keyframes.
* EuRoC gives us stereo images at 20 Hz, an IMU at 200 Hz and a Vicon ground truth. Timestamps are integer nanoseconds.
* The ground truth is in the IMU body frame B, and the estimate is in cam0. Convert with \(T_{WB} = T_{WC}\,T_{BS}^{-1}\).

{{< quiz >}}
- q: 'In EuRoC''s sensor.yaml, what does T_BS describe?'
  options:
    - 'The pose of the IMU body in the cam0 frame.'
    - 'The pose of cam0 in the IMU body frame, so that p_B = T_BS p_C.'
    - 'The offset between the Vicon marker and the world origin.'
    - 'The projection matrix K of cam0.'
  answer: 1
  explain: 'T_BS is the extrinsic calibration of the camera with respect to the body. It maps camera coordinates to body coordinates.'
- q: 'Why must we not drop the inverse when we convert a camera estimate to the body frame?'
  options:
    - 'Because the translation of T_BS^-1 is -R^T t, which is not t.'
    - 'Because EuRoC stores the inverse matrix in sensor.yaml.'
    - 'Because evo only accepts body-frame poses with inverted quaternions.'
  answer: 0
  explain: 'T_WB = T_WC T_BS^-1, and the inverse of a rigid transform moves the translation by a rotation. Dropping it shifts the path by up to about 14 cm in the wrong direction.'
- q: 'How does `ate_demo.py` show, with no SLAM run, that \(T_{WB} = T_{WC}\,T_{BS}^{-1}\) is the right formula?'
  options:
    - 'It converts a real ORB-SLAM2 run with each of the four formulas, and keeps the one with the smallest ATE.'
    - 'It measures how far cam0 is from the body origin (6.89 cm), and keeps the formula that shifts the path by exactly that.'
    - 'On a perfect estimate, the right formula leaves one fixed offset to the ground truth in every frame. Only \(E\,T_{BS}^{-1}\) does, to 1.538e-12.'
  answer: 2
  explain: 'The script tests four ways to compose the transforms on a perfect estimate, and measures how much the offset changes from frame to frame. The other three formulas drift by metres (5.257 to 8.762).'
{{< /quiz >}}

**Previous:** [Post 00a3: The ORB-SLAM2 Pipeline and the Plan of the Series](../post00a3-the-orb-slam2-pipeline-and-the-plan/)

**Next:** [Post 00b2: How We Measure Error, ATE and RPE](../post00b2-measuring-error-ate-and-rpe/)
