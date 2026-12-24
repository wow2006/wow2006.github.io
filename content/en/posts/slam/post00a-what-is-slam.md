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

In this series, we build a real visual SLAM system from scratch: a C++23 re-implementation of **ORB-SLAM2**, stereo only, tested on the EuRoC drone dataset. This post is the big picture, with two small Python demos. Posts 00b and 00b2 take a tour of ORB-SLAM2 and of EuRoC, and show how we measure error. Then we start at the bottom: the pinhole camera (posts 01a and 01b), lens distortion (post 02), and stereo rectification and depth (post 03). Later posts cover ORB features, stereo matching, tracking, bag of words, local mapping, relocalization and loop closing, one block at a time.

The demos are plain Python with NumPy and Matplotlib. Every number in this post comes from running them.

## What We Will Learn

* Why mapping and localization have to be solved together.
* What SLAM estimates (poses and landmarks) and what it measures.
* Which sensors give a map in metres, and why this series uses a stereo camera.
* Why small errors grow into big ones (drift), shown on a 72 m loop.
* How one loop closure pulls the whole path back, solved with plain linear least squares.
* How ORB-SLAM2 splits the work into a front-end, a back-end and three threads.
* What ORB-SLAM2 does *not* teach.

## Table of Contents

1. The Chicken-and-Egg Problem.
2. What We Estimate: Poses and Landmarks.
3. Sensors and Scale.
4. Drift: Small Errors Add Up.
5. Loop Closure: One Edge Fixes a Lot.
6. The ORB-SLAM2 Pipeline.
7. What ORB-SLAM2 Teaches, and What It Does Not.
8. Why From Scratch, and the Plan.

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

## 4. Drift: Small Errors Add Up

Let us see the problem in numbers. A robot drives one loop around a block in 2D and comes back to its start. Every 0.5 m, its wheels report a step: forward, sideways, and turn. Each report has a small error: 2 cm on position and 0.5° on heading. We chain the steps together. This is **dead reckoning**: no map, no landmarks, just adding up odometry.{{< sidenote >}}"Dead reckoning" is an old sailors' term: work out where the ship is from its speed, heading and time, without looking at land or stars.{{< /sidenote >}}

One step is applied to a pose like this: rotate the step into the world frame, then add it.

{{< code file="slam/post00/drift.py" region="compose" title="Apply one step to a pose" >}}

The plan is two long sides of 40 steps, two short sides of 20 steps, and four 90° corners of 6 steps each. The random seed is fixed, so the run is the same every time.

{{< code file="slam/post00/drift.py" region="simulate" title="Drive the loop, true and noisy" >}}

```bash
python3 drift.py
```

```text {title="Output"}
steps: 144, path length: 72.0 m
true end - true start: 0.000 m
dead-reckoning error at end: 1.73 m (2.4% of the path)
largest error along the path: 1.78 m
heading error at end: 3.3 deg
error after 1/4, 1/2, 3/4, all of the loop: [0.45 0.52 1.13 1.73]
saved drift.png
```

![Left: the grey true rectangle-shaped loop and the orange dead-reckoned path, which ends 1.73 m away from the start. Right: position error against distance driven, rising from 0 to about 1.75 m](/images/slam/post00/drift.png)

*Left: the true path (grey) and the dead-reckoned path (orange). The robot is really back at the start, but it believes it is 1.73 m away. Right: the error grows as the robot drives.*

The robot drove 72 m and ended 1.73 m off, 2.4% of the distance. Two things are worth noticing.

* **The error never shrinks on its own.** Nothing in dead reckoning can notice a mistake, so each new error lands on top of the old ones. After a quarter of the loop the error is 0.45 m, after three quarters 1.13 m.
* **Heading errors are the dangerous ones.** A 2 cm error in one step stays 2 cm. A 0.5° error in heading tilts *every step after it*. The heading at the end is off by only 3.3°, yet that is enough to bend whole sides of the loop, as the plot shows. This is why the error curve bends upward in the second half.

Every odometry source drifts like this, and visual odometry is no exception: chain camera-to-camera motion estimates long enough and the path walks away from the truth. Better sensors make the curve flatter, but they do not make it stop rising.

## 5. Loop Closure: One Edge Fixes a Lot

Now the robot arrives back at the start and *recognises* it: "I have seen this corner before." This gives one new measurement: the last pose and the first pose are at the same place. In the graph, it is one more edge, from the last node back to the first. It is called a **loop closure**.{{< sidenote >}}How does a robot recognise a place? In visual SLAM, by comparing the current image with all the old ones, quickly. ORB-SLAM2 does this with a bag of words, see section 6.{{< /sidenote >}}

One edge against 144 odometry edges. Can it help much? Let us solve it and see.

To keep it simple, we keep only the positions \(p_k = (x_k, y_k)\), and freeze each odometry step at its world-frame direction from the dead-reckoned path. Then every measurement is **linear** in the unknowns:

$$
p_{k+1} - p_k = d_k \quad \text{(odometry)}, \qquad p_{144} - p_0 = z \quad \text{(loop closure)}, \qquad p_0 = 0 \quad \text{(prior)} .
$$

The prior pins the first position. Without it, we could move the whole path anywhere and every measurement would still fit.{{< sidenote >}}This freedom is called the **gauge**. Every SLAM problem has it: measurements are relative, so something has to fix where the map starts. Post 05 of the optimization series meets it as a singular matrix.{{< /sidenote >}} We stack every equation as a row of \(Ax = b\), divide each row by its noise \(\sigma\) so that trusted measurements count more, and let NumPy minimise \(\lVert Ax - b \rVert^2\). This is exactly the linear least squares of [post 01a of the optimization series](../../numerical-optimization/post01a-linear-least-squares/).

{{< code file="slam/post00/loop_closure.py" region="build" title="Build A x = b" >}}

{{< code file="slam/post00/loop_closure.py" region="solve" title="Solve it" >}}

The loop-closure measurement is "you are back at \((0, 0)\)", with 5 cm of noise:

{{< code file="slam/post00/loop_closure.py" region="loop" title="With and without the loop" >}}

```bash
python3 loop_closure.py
```

```text {title="Output"}
loop-closure measurement z = [0.017 0.041] m (truth: [0 0])
odometry only          A is 290 x 290:  RMS error 0.93 m, end error 1.73 m, max error 1.78 m
odometry + 1 loop edge A is 292 x 290:  RMS error 0.40 m, end error 0.04 m, max error 0.79 m
correction per odometry edge: 1.20 cm (min 1.20, max 1.20), 1.73 m in total
RMS error reduced by a factor of 2.3
saved loop_closure.png
```

![Left: true path in grey, odometry-only path in orange ending away from the start, a dashed pink loop-closure edge joining its two ends, and the corrected blue path which closes at the start. Right: position error along the path, orange rising to 1.75 m and blue staying below 0.8 m and returning to almost zero at the end](/images/slam/post00/loop_closure.png)

*Left: odometry only (orange), the loop-closure edge (dashed pink), and the least-squares answer with that edge (blue). Right: the error along the path for both.*

Read the output line by line.

* **Without the loop**, \(A\) is square: 290 equations for 290 unknowns. Every equation can be met exactly, so least squares gives back plain dead reckoning, error and all. (The script checks this.) There is nothing to average, because nothing disagrees.
* **With the loop**, there are 2 more rows. Now the measurements disagree: the odometry says "you ended 1.73 m away", the loop closure says "you are back at the start". Least squares finds the compromise. The loop edge is much more certain than 144 odometry steps added together, so the end moves almost all the way home: from 1.73 m to 0.04 m.
* **The correction is shared.** All odometry edges have the same weight, so each one takes the same small share: 1.20 cm. Many tiny changes add up to 1.73 m. One edge at the end of the loop moved *every* pose on it.
* The RMS error over the whole path drops from 0.93 m to 0.40 m, a factor of 2.3.{{< sidenote >}}RMS = root mean square: square every error, take the mean, take the square root. One number for "how wrong is the whole path".{{< /sidenote >}}

The blue path is not perfect. Its largest error is still 0.79 m, in the middle of the loop. The reason is the linear shortcut: we froze every heading, so the solver could only *shift* positions, never *rotate* the parts of the path that were bent by heading errors. A real pose graph has headings as unknowns too, and then the problem is **nonlinear**: it needs Gauss-Newton or Levenberg-Marquardt, as in the [2D pose-graph benchmark](../../numerical-optimization/post05a-pose-graph-residuals-and-jacobians/) of the optimization series. ORB-SLAM2 does the same in 3D.

{{< code file="slam/post00/loop_closure.py" title="Full loop-closure program (needs drift.py next to it)" >}}

The lesson stays the same in the nonlinear case: **odometry alone can only drift; recognising a place gives the solver a way to pull the error back out.** This is why loop closing is in every serious SLAM system.

## 6. The ORB-SLAM2 Pipeline

[ORB-SLAM2](https://arxiv.org/abs/1610.06475) (Mur-Artal and Tardós, IEEE Transactions on Robotics, 2017) works with monocular, stereo and RGB-D cameras. It is a **feature-based, keyframe-based, graph-optimization** system, and the [original code](https://github.com/raulmur/ORB_SLAM2) is open source (GPLv3). Here is how its parts fit together for a stereo camera.

<img src="/images/slam/post00/orbslam2_pipeline.svg" alt="Block diagram: a stereo frame goes into Thread 1 Tracking (ORB features, stereo matching, match to the map, find the camera pose, new keyframe?), which sends keyframes to Thread 2 Local Mapping (insert keyframe, create new map points, local bundle adjustment, delete bad points and redundant keyframes), which sends keyframes to Thread 3 Loop Closing (have I been here, check the geometry, fuse the two ends, pose graph optimization, then full BA in thread 4). All threads read and write the shared Map. Loop Closing uses the Place recognition database, which Tracking also uses for relocalization" class="center">

*The stereo ORB-SLAM2 pipeline. The front-end runs on every frame; the back-end runs only on keyframes.*

**Front-end vs back-end.** The **front-end** turns raw images into measurements: it finds features, matches them, and estimates the current camera pose. It must be fast, because it runs on every frame. The **back-end** takes those measurements and solves the big least-squares problem of section 2, over many poses and points. It is slower, so it runs in the background on a smaller set of frames.

**Features.** ORB-SLAM2 detects **ORB** features: corners found by the FAST detector, each described by a 256-bit binary code.{{< sidenote >}}ORB = Oriented FAST and Rotated BRIEF. FAST finds corners; BRIEF describes the patch around each corner as 256 yes/no brightness tests. Comparing two binary codes means counting differing bits, which is very fast.{{< /sidenote >}} The same features are used for tracking, mapping, relocalization and loop closing. That is the "ORB" in the name.

**Keyframes.** Not every frame is kept. A frame becomes a **keyframe** when it sees enough new things, or when tracking starts to get weak. The map is made only of keyframes and the 3D map points they see. This keeps the back-end's problem size tied to *how much of the world we have seen*, not to *how long we have been running*.

**Thread 1: Tracking.** For each stereo frame: extract ORB features in both images, match them left to right to get a depth for each, match them to map points, and optimise the camera pose alone against those points. Then decide whether to make a keyframe.

**Thread 2: Local Mapping.** For each new keyframe: create new map points, and run **local bundle adjustment**: refine the new keyframe, its neighbours, and the points they see, together.{{< sidenote >}}Bundle adjustment (BA) adjusts camera poses and 3D points at the same time, so that every point projects onto the pixel where it was seen. The name comes from the "bundles" of light rays from each camera.{{< /sidenote >}} It also deletes points that turn out to be bad, and keyframes that add nothing new.

**Thread 3: Loop Closing.** For each new keyframe: ask "have I been here before?" If a candidate is found, check the geometry, fuse the duplicate map points at the two ends, and run a **pose graph optimization**, the 3D, nonlinear version of section 5. After that, a fourth thread runs a full bundle adjustment over the whole map.

**Place recognition.** "Have I been here?" must be answered in milliseconds, against thousands of keyframes. ORB-SLAM2 uses a **bag of words**: each keyframe is summarised by which "visual words" (clusters of similar ORB descriptors) it contains, like describing a book by which words it uses and how often.{{< sidenote >}}The vocabulary of visual words is learned offline from many images, once. At run time, turning a keyframe into its word list is a quick tree lookup.{{< /sidenote >}} The same database helps Tracking when it gets lost: find the keyframes that look most like the current image and try to localize against them. That is **relocalization**.

## 7. What ORB-SLAM2 Teaches, and What It Does Not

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

## 8. Why From Scratch, and the Plan

Reading the original code teaches you *what* it does. Writing it yourself teaches you *why*. Every block of ORB-SLAM2 hides small decisions: a threshold, a grid size, an order of operations. They look arbitrary until you leave one out and watch tracking fail. We want to find those moments ourselves, and measure them.

So we re-implement ORB-SLAM2 from scratch, in C++23, stereo only, on EuRoC. We do not copy the original code. Where the paper and the code disagree, we follow the code and say so. Every block is tested on synthetic data first, and every claim is backed by a number from a real run.

The plan:

* **Posts 00b and 00b2:** a tour of ORB-SLAM2 and EuRoC, and how we measure error against ground truth.
* **Posts 01a to 03:** the camera. The pinhole model, lens distortion, then stereo rectification and depth.
* **Then:** ORB features, stereo matching, tracking, bag of words, local mapping, relocalization and loop closing.

By the end, the 72 m toy loop of this post will have become a drone flying through a machine hall, and the 290-unknown linear solve will have become a nonlinear graph with thousands of poses and points.

## Key Takeaways

* SLAM builds a map and finds the camera in it at the same time, because each needs the other.
* The state is poses (where and which way) plus landmarks (points in the world). Measurements are odometry and observations. Solving SLAM is least squares over that graph.
* A single camera cannot know the scale of the world. A stereo camera can, from its known baseline: \(Z = f b / d\).
* Odometry alone drifts: 1.73 m after 72 m in our demo, and the error never shrinks on its own. Heading errors hurt most.
* One loop-closure edge moved every pose: the end error fell from 1.73 m to 0.04 m and the RMS error from 0.93 m to 0.40 m, with plain linear least squares. Real SLAM solves the nonlinear version.
* ORB-SLAM2 = front-end (Tracking) + back-end (Local Mapping, Loop Closing) on keyframes, plus bag-of-words place recognition. It is the classic core, not the whole field.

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
- q: 'In the drift demo, the end error was 1.73 m but the heading error only 3.3°. Why do small heading errors matter so much?'
  options:
    - 'A heading error tilts every step that comes after it, so it adds up over distance.'
    - 'Heading errors are measured in degrees, which are larger numbers than metres.'
    - 'The demo had more noise on heading than on position.'
  answer: 0
  explain: 'A 2 cm position error stays 2 cm. A heading error rotates the rest of the path, so its effect grows with every metre driven.'
- q: 'Without the loop-closure edge, why does least squares give back exactly the dead-reckoned path?'
  options:
    - 'Because the solver did not converge.'
    - 'Because with 290 equations and 290 unknowns every equation can be met exactly: nothing disagrees, so there is nothing to average.'
    - 'Because the prior on the first pose is too strong.'
  answer: 1
  explain: 'Least squares only has work to do when measurements disagree. The loop-closure edge is the first measurement that contradicts the chained odometry.'
- q: 'In ORB-SLAM2, which thread runs on every camera frame?'
  options:
    - 'Local Mapping.'
    - 'Loop Closing.'
    - 'Tracking.'
    - 'Full bundle adjustment.'
  answer: 2
  explain: 'Tracking is the front-end: it runs on every frame and decides which frames become keyframes. Local Mapping and Loop Closing only see keyframes.'
{{< /quiz >}}

**Next:** [Post 00b: ORB-SLAM2 Tour, EuRoC, and the T_BS Trap](../post00b-orb-slam2-tour-euroc-and-error/)
