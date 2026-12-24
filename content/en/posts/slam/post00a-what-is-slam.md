---
title: "Post 00a: What Is SLAM? The Chicken-and-Egg Problem"
date: 2026-12-14T09:00:00+03:00
weight: 1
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

Put a robot in a building it has never seen. Give it a camera and nothing else: no floor plan, no GPS. Ask it two questions: *what does this place look like*, and *where am I in it*? To answer the first, it needs to know where it was when it took each picture. To answer the second, it needs a map to compare against. Each answer needs the other one first. This is **SLAM**: Simultaneous Localization and Mapping.

In this series, we build a real visual SLAM system from scratch: a C++23 re-implementation of **ORB-SLAM2**, stereo only, tested on the EuRoC drone dataset. This post and the next two, [00a2](../post00a2-drift-and-loop-closure/) and [00a3](../post00a3-the-orb-slam2-pipeline-and-the-plan/), are the big picture, with two small Python demos. Posts 00b and 00b2 take a tour of ORB-SLAM2 and of EuRoC, and show how we measure error. Then we start at the bottom: the pinhole camera (posts 01a and 01b), lens distortion (post 02), and stereo rectification and depth (post 03). Later posts cover ORB features, stereo matching, tracking, bag of words, local mapping, relocalization and loop closing, one block at a time.

The demos are plain Python with NumPy and Matplotlib. Every number in this post comes from running them.

## What We Will Learn

* Why mapping and localization have to be solved together.
* What SLAM estimates (poses and landmarks) and what it measures.
* Which sensors give a map in metres, and why this series uses a stereo camera.

## Table of Contents

1. The Chicken-and-Egg Problem.
2. What We Estimate: Poses and Landmarks.
3. Sensors and Scale.

---

## 1. The Chicken-and-Egg Problem

Imagine you walk into a dark house with a flashlight and a notebook. You want to draw the floor plan. You see a door, a table, a corner. You write them down: "table, about 3 steps ahead and a bit to the left." To place the table on the page, you need to know where *you* are on the page. So you also keep track of yourself: "I walked 4 steps forward and turned right."

Both lists go wrong together. Your steps are not all the same length. Your turns are never exactly 90 degrees. If you think you are one step further left than you really are, you draw the next table one step too far left as well. The map inherits your position error, and your position comes from the map.

There is also good news in this story. When you see the same table again, from a new place, you learn something about *both* lists at once. If the table is where you drew it, you are probably where you think you are. If it is not, something is off, and the mismatch tells you how much. SLAM is the art of turning many such small checks into one consistent answer: a map, and a path through it, that agree with all the measurements as well as possible.

**Localization** alone (a map is given, find yourself) is easier. **Mapping** alone (your path is given, for example by a very good GPS, draw the map) is also easier. SLAM is both at once, with neither given.

## 2. What We Estimate: Poses and Landmarks

The unknowns of SLAM are called the **state**. It has two parts.

**Poses.** A pose is *where* the camera is and *which way it faces*.{{< sidenote >}}In 2D, a pose is three numbers \((x, y, \theta)\): a position and a heading angle. In 3D, it is six: three for the position and three for the orientation. We write a pose as \(T\), a rigid-body transform; later posts say more about it.{{< /sidenote >}} A camera that takes 20 images per second has 20 new poses per second.

**Landmarks.** Points in the world that we can see and recognise again: the corner of a poster, a bolt on a machine, a crack in the floor.{{< sidenote >}}A landmark is a *thing* in the world. A feature is how that thing looks in one image: a small patch of pixels at some position. In ORB-SLAM2, landmarks are called **map points**.{{< /sidenote >}} For a visual system, a landmark is a 3D point \((X, Y, Z)\).

The **measurements** connect them:

* **Odometry**: "between pose \(k\) and pose \(k{+}1\), I moved this much." It can come from wheel encoders, an IMU, or from the camera itself.{{< sidenote >}}Odometry means "measuring the way". The word comes from wheel counters on carriages. Today it means any estimate of relative motion between two moments in time.{{< /sidenote >}}
* **Observations**: "from pose \(k\), I see landmark \(j\) at this pixel."

![Four poses T0 to T3 joined by solid odometry lines, each with a heading arrow, and five landmarks L0 to L4 joined to the poses that see them by dashed observation lines](/images/slam/post00/slam_state.png)

*The state of a tiny SLAM problem: 4 poses (blue, with heading arrows) and 5 landmarks (orange). Solid lines are odometry. Dashed lines are observations.*

{{< code file="slam/post00/slam_state.py" title="The picture above" >}}

```text {title="Output"}
4 poses x 3 numbers + 5 landmarks x 2 numbers = 22 unknowns; 3 odometry + 10 observation measurements
saved slam_state.png
```

Every line in this picture is a measurement, and every measurement is a little bit wrong. If we write the measurement model as \(h_i(x)\), "what sensor \(i\) would read if the state were \(x\)", then SLAM is the same problem as in the [least-squares series](../../numerical-optimization/post00a-the-least-squares-problem/):{{< sidenote >}}\(x\) is the full state: all poses and all landmarks in one long list. \(z_i\) is measurement \(i\), and \(\arg\min_x\) reads "the \(x\) that makes this smallest".{{< /sidenote >}}

$$
x^* = \arg\min_x \; \frac{1}{2} \sum_i \lVert h_i(x) - z_i \rVert^2_{\Omega_i} .
$$

Find the poses and landmarks that agree best with all the measurements. The picture is a **graph**: the unknowns are the nodes and the measurements are the edges. Most of modern SLAM is about building this graph quickly and solving it well.

## 3. Sensors and Scale

What can a camera tell us? A pixel tells us the *direction* to a point, not its distance. This one fact decides a lot.

**Monocular (one camera).** From one image, a small toy car close by and a real car far away can look the same. Move the camera and take a second image, and we can triangulate the point. But if we scaled the whole world *and* the camera's motion by 2, every image would stay exactly the same. So a single camera can recover the shape of the map, but not its size in metres. This is called **scale ambiguity**, and the scale also drifts slowly over time.

**Stereo (two cameras).** Two cameras side by side, a known distance \(b\) apart (the **baseline**), see the same point at slightly different pixels. That shift is the **disparity** \(d\). With focal length \(f\) in pixels, the depth is{{< sidenote >}}\(Z\) is the distance along the viewing direction, in the same unit as \(b\). Far points have a small disparity, so their depth is less certain. Post 03 derives this formula.{{< /sidenote >}}

$$
Z = \frac{f\, b}{d} .
$$

Because \(b\) is measured in metres, the map is in metres from the very first frame. No scale ambiguity, no scale drift.

**RGB-D.** A camera with a depth sensor built in (structured light or time of flight). It gives depth per pixel directly. It works well indoors, at short range, and struggles in sunlight.

**+ IMU.** An inertial measurement unit measures acceleration and rotation rate, many times per second.{{< sidenote >}}IMU = Inertial Measurement Unit: an accelerometer and a gyroscope, the same kind of chip that turns your phone screen. Integrating its readings twice gives position, and the noise grows very fast, so an IMU alone drifts within seconds.{{< /sidenote >}} It gives gravity direction and metric scale, and it helps when the images are blurry. Visual-inertial SLAM is its own large topic. ORB-SLAM2 does not use the IMU; its successor [ORB-SLAM3](https://arxiv.org/abs/2007.11898) does.

**Why stereo for this series.** It is the simplest setup that gives a metric map: no scale ambiguity, no special start-up procedure to guess the scale, and depth for every matched feature from a single frame. The [EuRoC MAV dataset](https://projects.asl.ethz.ch/datasets/euroc-mav/) gives us exactly that: stereo images (2 × 20 frames per second, monochrome) from a small drone, a 200 Hz IMU we will ignore, and ground truth from a Vicon motion-capture system and a Leica laser tracker.{{< sidenote >}}MAV = Micro Aerial Vehicle, a small drone. Ground truth is the "true" path, measured by a much more accurate external system, so we can grade our own answer.{{< /sidenote >}}

## Key Takeaways

* SLAM builds a map and finds the camera in it at the same time, because each needs the other.
* The state is poses (where and which way) plus landmarks (points in the world). Measurements are odometry and observations. Solving SLAM is least squares over that graph.
* A single camera cannot know the scale of the world. A stereo camera can, from its known baseline: \(Z = f b / d\).

{{< quiz >}}
- q: 'Why is SLAM called a chicken-and-egg problem?'
  options:
    - 'Because the robot must build the map before it is allowed to move.'
    - 'Because a good map needs good poses, and good poses need a good map.'
    - 'Because the camera and the IMU must be calibrated against each other.'
    - 'Because loop closures can only be found after the map is finished.'
  answer: 1
  explain: 'To place a landmark, we need to know where we were when we saw it. To know where we are, we need landmarks to compare against. SLAM solves for both together.'
- q: 'A monocular SLAM system maps a room. Everything in its map comes out exactly half the real size. Why can it not notice?'
  options:
    - 'Its features are not good enough.'
    - 'It has no loop closure.'
    - 'Scaling the whole world and the camera motion by the same factor gives exactly the same images.'
    - 'Its lens distortion is not calibrated.'
  answer: 2
  explain: 'A pixel only gives a direction. Without a known length (like a stereo baseline, a depth sensor or an IMU), the overall scale cannot be observed.'
- q: 'In the SLAM graph of section 2, what are the nodes and what are the edges?'
  options:
    - 'The nodes are the unknowns (poses and landmarks); the edges are the measurements (odometry and observations).'
    - 'The nodes are the camera images; the edges join two images that share some pixels.'
    - 'The nodes are the landmarks only; the edges are the camera motions measured between them.'
  answer: 0
  explain: 'The tiny example has 4 poses and 5 landmarks (22 unknowns), joined by 3 odometry and 10 observation measurements. SLAM looks for the poses and landmarks that agree best with all the edges: least squares over the graph.'
{{< /quiz >}}

**Next:** [Post 00a2: Drift and Loop Closure, in Numbers](../post00a2-drift-and-loop-closure/)
