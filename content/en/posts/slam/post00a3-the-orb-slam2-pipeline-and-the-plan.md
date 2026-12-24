---
title: "Post 00a3: The ORB-SLAM2 Pipeline and the Plan of the Series"
date: 2026-12-14T09:10:00+03:00
weight: 3
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - computer-vision
  - orb-slam2
  - python
---

In [post 00a](../post00a-what-is-slam/) we saw what SLAM estimates, and in [post 00a2](../post00a2-drift-and-loop-closure/) we saw in numbers that odometry alone drifts, and that one loop closure pulls the whole path back. This post shows how ORB-SLAM2 puts these ideas into one system, what it does not teach, and the plan of this series.

## What We Will Learn

* How ORB-SLAM2 splits the work into a front-end, a back-end and three threads.
* What ORB-SLAM2 does *not* teach.
* Why we re-implement it from scratch, and the plan of this series.

---

## 1. The ORB-SLAM2 Pipeline

[ORB-SLAM2](https://arxiv.org/abs/1610.06475) (Mur-Artal and Tardós, IEEE Transactions on Robotics, 2017) works with monocular, stereo and RGB-D cameras. It is a **feature-based, keyframe-based, graph-optimization** system, and the [original code](https://github.com/raulmur/ORB_SLAM2) is open source (GPLv3). Here is how its parts fit together for a stereo camera.

<img src="/images/slam/post00/orbslam2_pipeline.svg" alt="Block diagram: a stereo frame goes into Thread 1 Tracking (ORB features, stereo matching, match to the map, find the camera pose, new keyframe?), which sends keyframes to Thread 2 Local Mapping (insert keyframe, create new map points, local bundle adjustment, delete bad points and redundant keyframes), which sends keyframes to Thread 3 Loop Closing (have I been here, check the geometry, fuse the two ends, pose graph optimization, then full BA in thread 4). All threads read and write the shared Map. Loop Closing uses the Place recognition database, which Tracking also uses for relocalization" class="center">

*The stereo ORB-SLAM2 pipeline. The front-end runs on every frame; the back-end runs only on keyframes.*

**Front-end vs back-end.** The **front-end** turns raw images into measurements: it finds features, matches them, and estimates the current camera pose. It must be fast, because it runs on every frame. The **back-end** takes those measurements and solves the big least-squares problem of [post 00a](../post00a-what-is-slam/), section 2, over many poses and points. It is slower, so it runs in the background on a smaller set of frames.

**Features.** ORB-SLAM2 detects **ORB** features: corners found by the FAST detector, each described by a 256-bit binary code.{{< sidenote >}}ORB = Oriented FAST and Rotated BRIEF. FAST finds corners; BRIEF describes the patch around each corner as 256 yes/no brightness tests. Comparing two binary codes means counting differing bits, which is very fast.{{< /sidenote >}} The same features are used for tracking, mapping, relocalization and loop closing. That is the "ORB" in the name.

**Keyframes.** Not every frame is kept. A frame becomes a **keyframe** when it sees enough new things, or when tracking starts to get weak. The map is made only of keyframes and the 3D map points they see. This keeps the back-end's problem size tied to *how much of the world we have seen*, not to *how long we have been running*.

**Thread 1: Tracking.** For each stereo frame: extract ORB features in both images, match them left to right to get a depth for each, match them to map points, and optimise the camera pose alone against those points. Then decide whether to make a keyframe.

**Thread 2: Local Mapping.** For each new keyframe: create new map points, and run **local bundle adjustment**: refine the new keyframe, its neighbours, and the points they see, together.{{< sidenote >}}Bundle adjustment (BA) adjusts camera poses and 3D points at the same time, so that every point projects onto the pixel where it was seen. The name comes from the "bundles" of light rays from each camera.{{< /sidenote >}} It also deletes points that turn out to be bad, and keyframes that add nothing new.

**Thread 3: Loop Closing.** For each new keyframe: ask "have I been here before?" If a candidate is found, check the geometry, fuse the duplicate map points at the two ends, and run a **pose graph optimization**, the 3D, nonlinear version of [post 00a2](../post00a2-drift-and-loop-closure/), section 2. After that, a fourth thread runs a full bundle adjustment over the whole map.

**Place recognition.** "Have I been here?" must be answered in milliseconds, against thousands of keyframes. ORB-SLAM2 uses a **bag of words**: each keyframe is summarised by which "visual words" (clusters of similar ORB descriptors) it contains, like describing a book by which words it uses and how often.{{< sidenote >}}The vocabulary of visual words is learned offline from many images, once. At run time, turning a keyframe into its word list is a quick tree lookup.{{< /sidenote >}} The same database helps Tracking when it gets lost: find the keyframes that look most like the current image and try to localize against them. That is **relocalization**.

## 2. What ORB-SLAM2 Teaches, and What It Does Not

ORB-SLAM2 is from 2017. It is not state of the art any more, and we will not pretend it is. But it is still a strong, well-documented, readable baseline, and it contains the classic core of visual SLAM in one system:

* sparse features and descriptor matching,
* keyframes and a covisibility graph (which keyframes see the same points),
* bundle adjustment and pose graph optimization,
* place recognition, relocalization and loop closing,
* a multi-threaded design that runs in real time on a CPU.

Here is what it leaves out, so you know what you will *not* learn from this series:

* **Filter-based SLAM** (for example EKF-SLAM), which keeps one running estimate and its uncertainty, and updates them with each measurement instead of solving a graph.{{< sidenote >}}EKF = Extended Kalman Filter. It was the main approach to SLAM before graph optimization became fast enough.{{< /sidenote >}}
* **Direct methods**, which skip features and compare pixel brightness directly.
* **Dense mapping**: a full 3D surface or occupancy grid. ORB-SLAM2's map is a sparse cloud of points, good for localization, not for path planning.
* **LiDAR SLAM**, built on laser scanners instead of cameras.
* **IMU fusion**: visual-inertial SLAM is in ORB-SLAM3, not ORB-SLAM2.
* **Learned SLAM**: neural features, learned matching, learned depth.

For a much wider view, the survey by [Cadena et al. (2016)](https://arxiv.org/abs/1606.05830) is a good map of the field and its open problems. [*14 Lectures on Visual SLAM*](https://github.com/gaoxiang12/slambook-en) (slambook) is a hands-on textbook with code, and Cyrill Stachniss's [online courses](https://www.ipb.uni-bonn.de/online-training-robotics/) cover the probabilistic and least-squares sides with lecture videos.

## 3. Why From Scratch, and the Plan

Reading the original code teaches you *what* it does. Writing it yourself teaches you *why*. Every block of ORB-SLAM2 hides small decisions: a threshold, a grid size, an order of operations. They look arbitrary until you leave one out and watch tracking fail. We want to find those moments ourselves, and measure them.

So we re-implement ORB-SLAM2 from scratch, in C++23, stereo only, on EuRoC. We do not copy the original code. Where the paper and the code disagree, we follow the code and say so. Every block is tested on synthetic data first, and every claim is backed by a number from a real run.

The plan:

* **Posts 00b and 00b2:** a tour of ORB-SLAM2 and EuRoC, and how we measure error against ground truth.
* **Posts 01a to 03:** the camera. The pinhole model, lens distortion, then stereo rectification and depth.
* **Then:** ORB features, stereo matching, tracking, bag of words, local mapping, relocalization and loop closing.

By the end, the 72 m toy loop of [post 00a2](../post00a2-drift-and-loop-closure/) will have become a drone flying through a machine hall, and the 290-unknown linear solve will have become a nonlinear graph with thousands of poses and points.

## Key Takeaways

* ORB-SLAM2 = front-end (Tracking) + back-end (Local Mapping, Loop Closing) on keyframes, plus bag-of-words place recognition. It is the classic core, not the whole field.

{{< quiz >}}
- q: 'In ORB-SLAM2, which thread runs on every camera frame?'
  options:
    - 'Local Mapping.'
    - 'Loop Closing.'
    - 'Tracking.'
    - 'Full bundle adjustment.'
  answer: 2
  explain: 'Tracking is the front-end: it runs on every frame and decides which frames become keyframes. Local Mapping and Loop Closing only see keyframes.'
- q: 'Why is the ORB-SLAM2 map made only of keyframes and the points they see, and not of every frame?'
  options:
    - 'So that the size of the back-end''s problem grows with how much of the world we have seen, not with how long we have been running.'
    - 'Because only keyframes get a stereo depth for their features, so ordinary frames have no 3D points to add.'
    - 'Because Tracking cannot run on frames that are not keyframes, so the other frames are never matched to the map.'
  answer: 0
  explain: 'A frame becomes a keyframe only when it sees enough new things, or when tracking starts to get weak. Tracking still runs on every frame; Local Mapping and Loop Closing only see keyframes.'
- q: 'How does ORB-SLAM2 answer "have I been here before?" in milliseconds, against thousands of keyframes?'
  options:
    - 'It compares the current image pixel by pixel with every keyframe, and keeps the one with the smallest difference.'
    - 'It summarises each keyframe by the visual words it contains (a bag of words), and finds the keyframes whose words are most alike.'
    - 'It runs a full bundle adjustment over the map, and checks which keyframes move closest to the current pose.'
  answer: 1
  explain: 'The vocabulary of visual words is learned offline, once, and turning a keyframe into its word list is a quick tree lookup. Tracking uses the same database to relocalize when it gets lost.'
{{< /quiz >}}

**Previous:** [Post 00a2: Drift and Loop Closure, in Numbers](../post00a2-drift-and-loop-closure/)

**Next:** [Post 00b: ORB-SLAM2 Tour, EuRoC, and the T_BS Trap](../post00b-orb-slam2-tour-euroc-and-error/)
