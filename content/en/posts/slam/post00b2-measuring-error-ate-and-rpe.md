---
title: "Post 00b2: How We Measure Error, ATE and RPE"
date: 2026-12-14T10:05:00+03:00
weight: 5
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

In [post 00b](../post00b-orb-slam2-tour-euroc-and-error/) we toured ORB-SLAM2, opened the EuRoC dataset and met the T_BS trap: the ground truth is the pose of the IMU body, our estimate is the pose of cam0, and the body pose is \(T_{WB} = T_{WC}\,T_{BS}^{-1}\). This post shows how we measure error against that ground truth: the ATE and the RPE, three ways to compute the ATE on a fake estimate, the file format we write, and why we will report the median of 5 runs.

No SLAM run appears in this post. Every number comes from the small Python scripts in this series, and we ran each one to write it. Section 4 explains why.

## What We Will Learn

* What the ATE and the RPE measure, and why the ATE needs an alignment: SE(3) for stereo, Sim(3) only for monocular.
* Three ways to compute the ATE on a fake drifting estimate: 3.8 m with no alignment, 6 cm for a perfect estimate when T_BS is forgotten, and 5.1 cm of real drift when it is done right.
* How we write poses in the TUM format without rounding the timestamps, and why we will report the median of 5 runs.

---

## 1. Measuring Error

Two numbers grade a SLAM run. Both use the ground truth as the reference.

**ATE (absolute trajectory error)** compares positions. We match each estimated pose to the ground-truth pose at the same time, align the two paths, and take the distance between them at every frame. Then we report the root mean square (RMSE). ATE tells us how far the whole path sits from the truth. It is the number most papers report.

Why align? The SLAM world is whatever frame the first camera pose defines. The Vicon world is another frame. Alignment finds the rigid motion that best lines up the two paths. For that we use the Umeyama method. In plain words: subtract the centre of each point set, build a 3 × 3 matrix that records how the two sets line up, and use a singular value decomposition (SVD) of that matrix to get the best rotation. A final check stops it from returning a mirror image. The closed form is in `umeyama()` in our `euroc.py`:

{{< code file="slam/post00b/euroc.py" region="umeyama" title="Umeyama alignment, with and without scale" >}}

The alignment has a choice of freedom:

* **SE(3)** rotates and moves the path. Six numbers. Stereo has **metric scale**: the baseline is known in metres, so the scale is not free. We use SE(3) for stereo.
* **Sim(3)** adds one more number, a scale \(s\). A monocular camera needs it, because it cannot know the scale of the world.{{< sidenote >}}SE(3) and Sim(3) are the groups of rigid motions and of rigid motions with scale. Sophus, the library our C++ code uses, implements both.{{< /sidenote >}}

Sim(3) on a stereo system would hide a real scale error. Section 2 shows this with the same estimate, halved in size.

**RPE (relative pose error)** asks a different question. Over a fixed window, here 20 frames (1 s), how wrong is the motion between two poses? We take the motion the estimate made, the motion the ground truth made, and compare them. RPE tells us the drift per second, and it needs no alignment: moving the whole estimate by any rigid transform leaves every window motion unchanged.

{{< code file="slam/post00b/rpe_demo.py" region="rpe" title="RPE over a fixed window" >}}

## 2. Demo: Three Ways to Compute ATE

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
* **(b) Aligned, but T_BS forgotten** gives 6 cm even for the **perfect** estimate. Nothing in the estimate is wrong. We simply compared the camera's path with the body's path, and that gap is the lever arm of \(T_{BS}\). The drifting run looks only slightly worse, 6.8 cm. The mistake is quiet: the ATE barely moves, but the T_BS spread check gives 5.3 m when T_BS is forgotten (against 1.5e-12 when correct), and the RPE is about 1 m (1.03 m). It looks small in one number and large in two others.
* **(c) Done right** gives 0 for the perfect estimate, and 5.1 cm for the drifting one. That 5.1 cm is the real drift of the fake estimate.

![Four panels. Top left, no alignment: the estimate sits far from the ground truth. Top right, aligned but T_BS forgotten: the estimate follows the ground truth with a visible offset. Bottom left, done right: the blue estimate lies on the grey ground truth. Bottom right: the error over time, 4 to 14 cm for the forgotten case and 1 to 8 cm for the right one](/images/slam/post00b/ate_three_ways.png)

*The three ways, and the error over time. The orange curves are the mistake: the error peaks up to 14 cm when we forget T_BS.*

Section 3 of [post 00b](../post00b-orb-slam2-tour-euroc-and-error/) showed how to get the right composition, and this demo shows what the wrong one costs. The same script also fits Sim(3) and checks the scale. Halving the estimate makes SE(3) fail, while Sim(3) recovers the scale:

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

**Cross-check with evo.** [evo](https://github.com/MichaelGrupp/evo) is a Python package for evaluating odometry and SLAM. Readers can cross-check the numbers above with it. The TUM files come from `ate_demo.py` (section 3), and these commands run `evo_ape` on them:

```bash
evo_ape tum groundtruth.tum estimate_body.tum -a
evo_ape tum groundtruth.tum estimate_cam0.tum -a
evo_ape tum groundtruth.tum estimate_cam0.tum
```

## 3. Timestamps and File Formats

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

## 4. What This Post Does Not Show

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

* Forgetting T_BS costs about 6 cm of ATE even for a perfect estimate, while the spread check (5.3 m when T_BS is forgotten, 1.5e-12 when correct) and the RPE (about 1 m, 1.03 m) show it clearly.
* ATE compares aligned positions. Use SE(3) for stereo, where scale is known, and Sim(3) only for monocular.
* RPE compares motion over a window and needs no alignment. It shows drift per second.
* This post shows no SLAM result. Real numbers come later, as the median of 5 runs.

{{< quiz >}}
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

**Previous:** [Post 00b: ORB-SLAM2 Tour, EuRoC, and the T_BS Trap](../post00b-orb-slam2-tour-euroc-and-error/)

**Next:** [Post 01a: The Pinhole Camera, From a 3D Point to a Pixel](../post01a-the-pinhole-camera/)
