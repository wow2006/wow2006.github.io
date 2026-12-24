---
title: "Post 06a: Tracking and the Constant-Velocity Motion Model"
date: 2026-12-16T13:00:00+03:00
weight: 26
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - tracking
  - pose-estimation
  - orb-slam2
  - python
  - cpp
---

In [post 05b](../post05b-stereo-depth/) every frame got about 650 to 740 keypoints with a depth. With the pinhole model of [post 01a](../post01a-the-pinhole-camera/), a pixel plus a depth is a 3D point in the camera frame. Now we use these points to answer the question that ORB-SLAM2 asks on every frame: **where is the camera now?** This is **tracking**.

The idea is simple. The points of the last frame are still out there in the room. If we knew the pose of the new camera, we could project them into the new image (post 01b), and each one would land on its own keypoint. We do not know the pose, so we turn the problem around: we look for the pose that makes the points land on their keypoints.

Tracking does this in three steps:

1. **Guess** the new pose from the motion so far.
2. **Match**: project the points with the guess, and look for each point's keypoint near where it lands.
3. **Refine** the pose, so that the points land exactly on their matched keypoints.

This post covers step 1. [Post 06a2](../post06a2-tracking-search-by-projection/) covers step 2, [post 06b](../post06b-tracking-pose-optimization/) covers step 3, and [post 06c](../post06c-tracking-ground-truth-and-keyframes/) measures the whole tracker against the ground truth and shows what ORB-SLAM2 adds on top: keyframes and a local map.

As before, we write the idea in Python and test it on real EuRoC frames. We follow **one tracking step** from start to end: from the frame of posts 04 and 05 (V1_02_medium, timestamp 1403715563912143104) to the next frame, 50 ms later. Every number comes from running the scripts.

## What We Will Learn

* How a pose is written, and how the **constant-velocity motion model** guesses the next one.
* Real numbers for one step: with the guess, the points land 1.3 px from their keypoints (median), against 20 px without it.

---

## 1. The Problem

We have two frames: the **last** frame \(k-1\) and the **current** frame \(k\). From the last frame we know a list of 3D points \(P_i\). We want the pose of frame \(k\): the rotation and translation that make every \(P_i\) project onto its keypoint in frame \(k\).

Two things make this hard:

* **We do not know which keypoint is which.** The new frame has 1200 keypoints. Comparing every 3D point with every keypoint is slow, and it invites mistakes: the corner of one window looks like the corner of the next window.
* **Some matches will be wrong anyway.** A single bad match, pulled into a least-squares fit, can move the pose by a lot.

The answer to the first is a good **guess** of the pose (this post). With a guess, each point is compared with only a few keypoints. The answer to the second is a **robust** optimizer ([post 06b](../post06b-tracking-pose-optimization/)).

## 2. Writing Down a Pose

From [post 01d](../post01d-poses-se3-and-small-updates/): a pose is a rotation \(R\) and a translation \(t\), packed into one \(4 \times 4\) matrix \(T\). We use \(T_{cw}\), read "world to camera". It takes a point from the world frame into the camera frame:

\[
P_c = R\,P_w + t .
\]

Then the pinhole model of post 01a turns \(P_c = (X, Y, Z)\) into a pixel: \(u = f_x X / Z + c_x\) and \(v = f_y Y / Z + c_y\).

In our Python demo there is no world map yet, so we let the **last camera be the world**. Its pose is then the identity, and the pose of the current camera is simply the motion from the last camera to the current one. That keeps the numbers small and easy to read.

## 3. Step 1: Guess the Pose with Constant Velocity

Think of a car on a highway. If it drove 30 m in the last second, the best guess for the next second is about 30 m more, in the same direction. It will not be exactly right, but it will be close.

A camera on a drone works the same way. It cannot jump: between two frames, 50 ms apart, its motion changes only a little. So if it moved by \(V\) between frames \(k-2\) and \(k-1\), we guess that it moves by the same \(V\) between \(k-1\) and \(k\). With world-to-camera poses:

\[
V = T_{cw}(k-1)\, T_{cw}(k-2)^{-1}, \qquad
\hat T_{cw}(k) = V\, T_{cw}(k-1).
\]

{{< sidenote >}}Read \(V\) from right to left. \(T_{cw}(k-2)^{-1}\) takes a point from camera \(k-2\) back to the world, and \(T_{cw}(k-1)\) takes it into camera \(k-1\). So \(V\) takes points from camera \(k-2\) to camera \(k-1\): it is the motion of one frame. Multiplying \(T_{cw}(k-1)\) by \(V\) once more moves the camera one more frame along.{{< /sidenote >}}

\(V\) is called the **velocity**, but it is not a speed. \(V\) is the camera motion as a transform between camera frames: a rotation and a translation, per frame. The hat on \(\hat T\) marks a guess. Our C++ code has exactly these two lines, in `tracking/motion_model.hpp` (section 5). With the last camera as the world, \(T_{cw}(k-1)\) is the identity, so the guess is \(V\) itself: the last step, applied again.

How good is the guess? On our step the drone is turning fast: the true motion is 55.8 mm and 2.74 degrees in 50 ms. If we assumed that the camera did not move, the pose would be off by exactly that. The constant-velocity guess is off by only **3.0 mm and 0.35 degrees**.

This is only a *guess*: the optimizer of post 06b will correct it. It only has to be good enough that the points land close to their keypoints, so that a small search window is enough.

## 4. Where Do the Points Land?

Let us see what the guess buys. We project every 3D point of the last frame twice, once with "the camera did not move" and once with the guess, and measure how far each one lands from its keypoint. (As the true keypoints we use the 343 matches that the optimizer of post 06b keeps in the end.)

<img src="/images/slam/post06/prediction_offsets.png" alt="Two overlapping histograms of the distance between a projected point and its keypoint, in pixels of the point's pyramid level, from 0 to 48. Blue, for the motion model guess: a narrow peak between 0 and 3 pixels, all below 7. Grey, for the last pose: spread flat from about 7 to 46 pixels. Dashed red lines mark the 7 px and 28 px windows" class="center">

*For each of the 343 final matches: the distance from where the point lands to its keypoint. Blue: projected with the constant-velocity guess. Grey: projected with the last pose, as if the camera had not moved.*

With the guess, the points land **1.3 px** from their keypoints (median), and all of them within 7 px. Without it, they land 20 px away (median). Only 1 % are within 7 px, and even a window of 28 px catches only 78 %. On this fast-turning step, the motion model is what makes a small window possible.

Why "pixels of the point's level"? A keypoint found on pyramid level \(\ell\) was detected in an image \(1.2^{\ell}\) times smaller ([post 04a](../post04a-orb-keypoints/)), so its position is only known to about \(1.2^{\ell}\) pixels of the full image. The distance in the plot is the larger of \(|\Delta u|\) and \(|\Delta v|\), divided by \(1.2^{\ell}\). That is also how the search window is sized, as we see in [post 06a2](../post06a2-tracking-search-by-projection/).

## 5. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/tracking/motion_model.hpp, src/optim/pose_optimizer.hpp, src/optim/pose_residual.hpp and src/tracking/tracker.hpp. -->

The motion model is two lines:

```cpp
// tracking/motion_model.hpp
inline Sophus::SE3d computeVelocity(const Sophus::SE3d& tcwNewer, const Sophus::SE3d& tcwOlder) {
  return tcwNewer * tcwOlder.inverse();
}
inline Sophus::SE3d predictPose(const Sophus::SE3d& velocity, const Sophus::SE3d& tcwLast) {
  return velocity * tcwLast;
}
```

## 6. Common Bugs

* **Pose direction.** The velocity \(V = T_k T_{k-1}^{-1}\) is for world-to-camera poses. With camera-to-world poses, the formula is the other way round.
* **A stale velocity.** The velocity only describes the motion between two frames that were both tracked. If a frame was lost, the old velocity says nothing about the next one. Our C++ tracker forgets it, and searches around the last pose with a window four times wider instead ([post 06c](../post06c-tracking-ground-truth-and-keyframes/)).

## Key Takeaways

* Tracking finds the pose of each new frame from the 3D points of the last one, in three steps: guess, match, refine.
* The constant-velocity model guesses the next pose by repeating the last motion. On our fast-turning step it is off by 3.0 mm and 0.35 degrees, where "the camera did not move" is off by 55.8 mm and 2.74 degrees. It lands the points 1.3 px from their keypoints (median), against 20 px.

{{< quiz >}}
- q: 'The camera moved by V between frames k-2 and k-1. Why is it a good guess that it moves by V again?'
  options:
    - 'Because a camera always moves at constant speed.'
    - 'Because at 20 frames per second a real camera changes its motion only a little between frames. It is only a guess: the points are then matched in a small window and the optimizer corrects the pose.'
    - 'Because the optimizer needs exactly the right pose to start.'
  answer: 1
  explain: 'The model only has to land the projected points close to their keypoints, so that a small window is enough. The optimizer fixes the rest. On our step, with the guess the points land 1.3 px from their keypoints (median), all within 7 px. Without it they land 20 px away, and even a 28 px window catches only 78 % of them. (Post 06c shows that a 4 times wider window can still find the pose, at a higher cost.)'
- q: 'With world-to-camera poses \(T_{cw}\), how are the velocity \(V\) and the guess for frame \(k\) computed?'
  options:
    - '\(V = T_{cw}(k-1)\, T_{cw}(k-2)^{-1}\) and \(\hat T_{cw}(k) = V\, T_{cw}(k-1)\).'
    - '\(V = T_{cw}(k-2)\, T_{cw}(k-1)^{-1}\) and \(\hat T_{cw}(k) = V\, T_{cw}(k-1)\).'
    - '\(V = T_{cw}(k-1) - T_{cw}(k-2)\) and \(\hat T_{cw}(k) = T_{cw}(k-1) + V\).'
  answer: 0
  explain: 'Read \(V\) right to left: from camera \(k-2\) back to the world, then into camera \(k-1\). So \(V\) is the motion of one frame, and applying it to \(T_{cw}(k-1)\) moves the camera one frame further. The reversed product \(T_{cw}(k-2)\,T_{cw}(k-1)^{-1}\) is the motion run backwards: the guess would land on frame \(k-2\) again. With camera-to-world poses, the formula is the other way round.'
- q: 'Tracking failed on one frame. What should happen to the constant-velocity guess for the next frame?'
  options:
    - 'Use the old velocity anyway: the motion changes only a little between frames.'
    - 'Double the old velocity, since two frame times have passed since the last tracked frame.'
    - 'Forget it, and search around the last pose with a window four times wider instead.'
  answer: 2
  explain: 'The velocity only describes the motion between two frames that were both tracked; if a frame was lost, it says nothing about the next one (section 6). Our C++ tracker forgets it, and a wider window around the last pose takes the place of the guess.'
{{< /quiz >}}

**Previous:** [Post 05b: Stereo Matching, the Median Test and Depth](../post05b-stereo-depth/)

**Next:** [Post 06a2: Tracking, Search by Projection](../post06a2-tracking-search-by-projection/)
