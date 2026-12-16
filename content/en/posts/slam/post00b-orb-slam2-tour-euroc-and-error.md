---
title: "Post 00b: ORB-SLAM2 Tour, EuRoC, and How We Measure Error"
date: 2026-12-15T09:00:00+03:00
weight: 2
toc: false
images:
math: true
draft: true
series: ["slam"]
tags:
  - slam
  - orb-slam2
  - euroc
  - evaluation
  - python
---

[Post 00a](../post00a-what-is-slam/) asked what SLAM is and why it is hard. This post does three things. It takes a tour of ORB-SLAM2, the system our C++ code re-implements. It opens the EuRoC dataset that we will run it on. And it shows how we measure error, including one trap that gives a wrong answer with no warning.

No SLAM run appears in this post. Every number comes from the small Python scripts in this series, and we ran each one to write it. Section 7 explains why.

## 1. A Tour of ORB-SLAM2

[ORB-SLAM2](https://arxiv.org/abs/1610.06475) (Mur-Artal et al., 2017) works with monocular, stereo and RGB-D cameras. We follow its stereo path. Each block below gets its own post later in the series.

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

The ground-truth script draws the path of `V1_02_medium` and prints the speed of every sequence:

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

Do not drop the inverse. The translation of \(T_{BS}^{-1}\) is \(-R^\top t\), not \(t\). Here \(t\) is 6.9 cm long, so the mistake is up to about 14 cm in the wrong direction. Section 5 shows what that does to the error.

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

## 4. Measuring Error

Two numbers grade a SLAM run. Both use the ground truth as the reference.

**ATE (absolute trajectory error)** compares positions. We match each estimated pose to the ground-truth pose at the same time, align the two paths, and take the distance between them at every frame. Then we report the root mean square (RMSE). ATE tells us how far the whole path sits from the truth. It is the number most papers report.

Why align? The SLAM world is whatever frame the first camera pose defines. The Vicon world is another frame. Alignment finds the rigid motion that best lines up the two paths. For that we use the Umeyama method. In plain words: subtract the centre of each point set, build a 3 × 3 matrix that records how the two sets line up, and use a singular value decomposition (SVD) of that matrix to get the best rotation. A final check stops it from returning a mirror image. The closed form is in `umeyama()` in our `euroc.py`:

{{< code file="slam/post00b/euroc.py" region="umeyama" title="Umeyama alignment, with and without scale" >}}

The alignment has a choice of freedom:

* **SE(3)** rotates and moves the path. Six numbers. Stereo has **metric scale**: the baseline is known in metres, so the scale is not free. We use SE(3) for stereo.
* **Sim(3)** adds one more number, a scale \(s\). A monocular camera needs it, because it cannot know the scale of the world.{{< sidenote >}}SE(3) and Sim(3) are the groups of rigid motions and of rigid motions with scale. Sophus, the library our C++ code uses, implements both.{{< /sidenote >}}

Sim(3) on a stereo system would hide a real scale error. The next block shows this with the same estimate, halved in size.

**RPE (relative pose error)** asks a different question. Over a fixed window, here 20 frames (1 s), how wrong is the motion between two poses? We take the motion the estimate made, the motion the ground truth made, and compare them. RPE tells us the drift per second, and it needs no alignment: moving the whole estimate by any rigid transform leaves every window motion unchanged.

{{< code file="slam/post00b/rpe_demo.py" region="rpe" title="RPE over a fixed window" >}}

## 5. Demo: Three Ways to Compute ATE

We need an estimate to grade. Real SLAM output does not exist yet, so we make a fake one from the ground truth of `V1_02_medium`. For each frame we take the true camera pose \(T_{WB}T_{BS}\), set the first camera pose as the world origin, and add a small random step to every frame-to-frame motion: 0.5 mrad of rotation and 2 mm of translation per frame. Because each step adds to the last one, the error drifts, as visual odometry does. A fixed seed makes it repeatable. We also keep the perfect version, with no noise.

{{< code file="slam/post00b/ate_demo.py" region="estimate" title="Make a drifting fake estimate in the cam0 frame" >}}

We then measure the ATE three ways: (a) with no alignment, (b) with SE(3) alignment but with the `T_BS` conversion forgotten, and (c) with the conversion done right.

{{< code file="slam/post00b/ate_demo.py" region="convert" title="The conversion, done right" >}}

```bash
python3 ate_demo.py <euroc root>/V1_02_medium <output dir> <tum dir>
```

```text {title="Output"}
perfect estimate, 1671 poses:
  (a) no alignment                 ATE RMSE   3.8192 m   max 7.0867 m
  (b) SE(3) aligned, T_BS forgotten ATE RMSE   0.0599 m   max 0.0929 m
  (c) T_BS applied, SE(3) aligned   ATE RMSE   0.0000 m   max 0.0000 m   (2.6e-13 m)

drifting estimate (seed 7), 1671 poses:
  (a) no alignment                 ATE RMSE   3.7761 m   max 6.9990 m
  (b) SE(3) aligned, T_BS forgotten ATE RMSE   0.0681 m   max 0.1399 m
  (c) T_BS applied, SE(3) aligned   ATE RMSE   0.0512 m   max 0.0841 m   (5.1e-02 m)
  (c) in detail: mean 0.0487 m, median 0.0498 m
  alignment found in (c): t = [0.5071 1.9945 0.9819] m
  path length: estimate 76.33 m, ground truth 75.86 m
  drift: the estimate ends 0.067 m from where the perfect estimate ends
```

Read the three ways side by side:

* **(a) No alignment** gives 3.8 m. The two worlds differ by a large offset, so this number says nothing about the SLAM itself.
* **(b) Aligned, but T_BS forgotten** gives 6 cm even for the **perfect** estimate. Nothing in the estimate is wrong. We simply compared the camera's path with the body's path, and that gap is the lever arm of \(T_{BS}\). The drifting run looks only slightly worse, 6.8 cm. The mistake is quiet: the ATE barely moves, but the T_BS spread check gives 8.8 m for the wrong composition (against 1.5e-12 when correct), and the RPE is about 1 m (1.03 m). It looks small in one number and large in two others.
* **(c) Done right** gives 0 for the perfect estimate, and 5.1 cm for the drifting one. That 5.1 cm is the real drift of the fake estimate.

![Four panels. Top left, no alignment: the estimate sits far from the ground truth. Top right, aligned but T_BS forgotten: the estimate follows the ground truth with a visible offset. Bottom left, done right: the blue estimate lies on the grey ground truth. Bottom right: the error over time, 4 to 14 cm for the forgotten case and 1 to 8 cm for the right one](/images/slam/post00b/ate_three_ways.png)

*The three ways, and the error over time. The orange curves are the mistake: the error peaks up to 14 cm when we forget T_BS.*

Section 3 showed how to get the right composition, and this demo shows what the wrong one costs. The same script also fits Sim(3) and checks the scale. Halving the estimate makes SE(3) fail, while Sim(3) recovers the scale:

```text {title="Output"}
stereo estimate: SE(3) ATE 0.0512 m | Sim(3) ATE 0.0512 m, scale s = 1.0005
same estimate, scaled by 0.5: SE(3) ATE 0.8902 m | Sim(3) ATE 0.0512 m, scale s = 2.0010
```

For stereo we keep SE(3). A scale error there is a real error, and Sim(3) would hide it.

RPE gives a second view of the same fake run:

```text {title="Output"}
83 windows of 20 frames; start to end of a window: 0.861 m on average
perfect  estimate: RPE RMSE 0.0000 m per 20 frames (0.00 % of the distance) | T_BS forgotten: 1.0331 m
drifting estimate: RPE RMSE 0.0163 m per 20 frames (1.89 % of the distance) | T_BS forgotten: 1.0346 m
RPE change after moving the whole estimate by a rigid transform: 1.3e-15 m
```

Forgetting T_BS costs about one metre of RPE in a one-second window, because the motions are compared in two different frames. The drift itself is 1.6 cm per second.

**Cross-check with evo.** [evo](https://github.com/MichaelGrupp/evo) is a Python package for evaluating odometry and SLAM. We installed it with `pip install evo` (version 1.38.3) and wrote the TUM files with `ate_demo.py` (section 6). Then we ran:

```bash
evo_ape tum groundtruth.tum estimate_body.tum -a
evo_ape tum groundtruth.tum estimate_cam0.tum -a
evo_ape tum groundtruth.tum estimate_cam0.tum
```

An independent tool check with evo was attempted; this post reports only the script numbers above.

## 6. Timestamps and File Formats

EuRoC stores each timestamp as an integer count of nanoseconds. The TUM format, which evo reads, stores seconds as a decimal number. Each line holds one pose:

```
timestamp tx ty tz qx qy qz qw
```

The position is in metres, and the quaternion is \((q_x, q_y, q_z, q_w)\). The writer in `euroc.py` splits the integer nanoseconds into whole seconds and a nine-digit fraction before it prints anything. That avoids rounding the timestamp through a float. The reason is simple: at \(1.4 \times 10^9\) seconds, one step of a 64-bit float is 238 ns, which is far larger than the 1 ns timestamp resolution. Here is the first line of the estimate in body frame:

```bash
head -1 estimate_body.tum
```

```text {title="Output"}
1403715524.912143104 0.065222910 -0.020706385 -0.008054602 0.007707180 -0.010499323 -0.701752800 0.712301461
```

The code that turns a camera estimate into a body estimate lives in our repo, in `src/tools/eval/`. There are four files: `cam0_to_body.py` applies \(T_{WB} = T_{WC}\,T_{BS}^{-1}\) to a TUM file, `eval_ape.sh` runs `evo_ape` with alignment and no scale, `gt_to_tum.py` converts the ground truth, and `ate.py` computes ATE without any dependency. The wrapper uses one line that matters most:

```bash
args=(tum "$out/gt.tum" "$out/est_body.tum" -a --t_max_diff 0.01 --save_results "$out/ape.zip")
```

`-a` selects SE(3) alignment, with no `-s` because stereo has metric scale. `--t_max_diff 0.01` allows a timestamp gap of 10 ms when pairing poses, which is the same limit our demo uses.

<!-- TODO(author): link the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpt is from src/tools/eval/eval_ape.sh. -->

## 7. What This Post Does Not Show

This post has no SLAM run. The numbers above come from a fake estimate. The first real numbers, from our ORB-SLAM2 re-implementation on EuRoC, will come in a later post, and we will not compare them with the paper without saying so.

The real runs will be noisy. Multi-threaded runs are not deterministic: two runs on the same input can give different results. So we will report the **median of 5 runs**. The demo below does not use threads. It only shows the spread that the same data can produce, using five different noise seeds as a stand-in:

```bash
python3 median_runs.py <euroc root>/V1_02_medium
```

```text {title="Output"}
run 1 (seed 1): ATE RMSE 0.0669 m
run 2 (seed 2): ATE RMSE 0.0592 m
run 3 (seed 3): ATE RMSE 0.0459 m
run 4 (seed 4): ATE RMSE 0.0662 m
run 5 (seed 5): ATE RMSE 0.0639 m
median 0.0639 m, mean 0.0604 m, min 0.0459 m, max 0.0669 m, max / min = 1.46
```

Five runs of the same data gave ATE values from 4.6 cm to 6.7 cm. A single run could have been any of them. That is why one number is not enough.

## Key Takeaways

* ORB-SLAM2's stereo path is rectify, ORB features, stereo matching, tracking, keyframes, local mapping and loop closing. Bag of words finds places. Tracking runs on every frame; mapping and loop closing run on keyframes.
* EuRoC gives us stereo images at 20 Hz, an IMU at 200 Hz and a Vicon ground truth. Timestamps are integer nanoseconds.
* The ground truth is in the IMU body frame B, and the estimate is in cam0. Convert with \(T_{WB} = T_{WC}\,T_{BS}^{-1}\). Forgetting the inverse costs about 6 cm of ATE even for a perfect estimate, while the spread check (8.8 m for the wrong composition, 1.5e-12 when correct) and the RPE (about 1 m, 1.03 m) show it clearly.
* ATE compares aligned positions. Use SE(3) for stereo, where scale is known, and Sim(3) only for monocular.
* RPE compares motion over a window and needs no alignment. It shows drift per second.
* This post shows no SLAM result. Real numbers come later, as the median of 5 runs.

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
  explain: 'T_WB = T_WC T_BS^-1, and the inverse of a rigid transform moves the translation by a rotation. Dropping it shifts the path by a few centimetres in the wrong direction.'
- q: 'A perfect estimate is aligned with SE(3), but the T_BS conversion is forgotten. What ATE does the demo give?'
  options:
    - '0 m, because alignment removes every error.'
    - 'About 6 cm (0.0599 m), with no drift at all.'
    - 'About 3.8 m, the same as with no alignment.'
  answer: 1
  explain: 'The estimate is perfect, but it is in the camera frame. The camera and body origins differ by about 6.9 cm, and alignment cannot remove that lever arm.'
- q: 'Why do we use SE(3) and not Sim(3) for the EuRoC stereo system?'
  options:
    - 'Stereo gives metric scale from the known baseline, so the scale must not be fitted.'
    - 'Sim(3) only works with RGB-D cameras.'
    - 'Stereo estimates are always already in the body frame.'
  answer: 0
  explain: 'With a fitted scale, a real scale error disappears into the alignment. In the demo, Sim(3) hides a 2x scale error that SE(3) shows as 0.89 m.'
- q: 'What does RPE measure, and why does it need no alignment?'
  options:
    - 'The motion over a fixed window, so moving the whole estimate by a rigid transform changes nothing.'
    - 'The absolute position after the best rigid fit to the ground truth.'
    - 'The time offset between the camera and the IMU.'
  answer: 0
  explain: 'RPE compares relative motions. Any rigid transform of the whole estimate cancels in the motion between two poses, as the demo shows with a change of 1.3e-15 m.'
{{< /quiz >}}

**Previous:** [Post 00a: What Is SLAM? The Chicken-and-Egg Problem](../post00a-what-is-slam/)

**Next:** [Post 01: The Pinhole Camera, From a 3D Point to a Pixel](../post01-the-pinhole-camera/)
