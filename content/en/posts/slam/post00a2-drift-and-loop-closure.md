---
title: "Post 00a2: Drift and Loop Closure, in Numbers"
date: 2026-12-14T09:05:00+03:00
weight: 2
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

In [post 00a](../post00a-what-is-slam/) we saw why SLAM is a chicken-and-egg problem, what it estimates (poses and landmarks, linked by odometry and observations into one least-squares problem), and why this series uses a stereo camera: its known baseline gives a map in metres. This post shows two problems in numbers, with two small Python demos: why small errors grow into big ones (**drift**), and how one **loop closure** pulls the whole path back.

The demos are plain Python with NumPy and Matplotlib. Every number in this post comes from running them.

## What We Will Learn

* Why small errors grow into big ones (drift), shown on a 72 m loop.
* How one loop closure pulls the whole path back, solved with plain linear least squares.

---

## 1. Drift: Small Errors Add Up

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

## 2. Loop Closure: One Edge Fixes a Lot

Now the robot arrives back at the start and *recognises* it: "I have seen this corner before." This gives one new measurement: the last pose and the first pose are at the same place. In the graph, it is one more edge, from the last node back to the first. It is called a **loop closure**.{{< sidenote >}}How does a robot recognise a place? In visual SLAM, by comparing the current image with all the old ones, quickly. ORB-SLAM2 does this with a bag of words, see [post 00a3](../post00a3-the-orb-slam2-pipeline-and-the-plan/).{{< /sidenote >}}

One edge against 144 odometry edges. Can it help much? Let us solve it and see.

To keep it simple, we keep only the positions \(p_k = (x_k, y_k)\), and freeze each odometry step at its world-frame direction from the dead-reckoned path. Then every measurement is **linear** in the unknowns:

$$
p_{k+1} - p_k = d_k \quad \text{(odometry)}, \qquad p_{144} - p_0 = z \quad \text{(loop closure)}, \qquad p_0 = 0 \quad \text{(prior)} .
$$

The prior pins the first position. Without it, we could move the whole path anywhere and every measurement would still fit.{{< sidenote >}}This freedom is called the **gauge**. Every SLAM problem has it: measurements are relative, so something has to fix where the map starts. [Post 05b of the optimization series](../../numerical-optimization/post05b-sparsity-gauge-and-a-fair-comparison/#6-gauge-freedom-fixing-the-first-pose) meets it as a singular matrix.{{< /sidenote >}} We stack every equation as a row of \(Ax = b\), divide each row by its noise \(\sigma\) so that trusted measurements count more, and let NumPy minimise \(\lVert Ax - b \rVert^2\). This is exactly the linear least squares of [post 01a of the optimization series](../../numerical-optimization/post01a-linear-least-squares/).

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

## Key Takeaways

* Odometry alone drifts: 1.73 m after 72 m in our demo, and the error never shrinks on its own. Heading errors hurt most.
* One loop-closure edge moved every pose: the end error fell from 1.73 m to 0.04 m and the RMS error from 0.93 m to 0.40 m, with plain linear least squares. Real SLAM solves the nonlinear version.

{{< quiz >}}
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
- q: 'With the loop edge, the end error falls to 0.04 m, but the largest error is still 0.79 m, in the middle of the loop. Why?'
  options:
    - 'One loop edge is too little information to move the middle of the path; it only corrects the poses near the end.'
    - 'The loop-closure measurement has 5 cm of noise, and least squares spreads that noise over every pose of the loop.'
    - 'The linear shortcut froze every heading, so the solver could only shift positions, not rotate the parts of the path that heading errors had bent.'
  answer: 2
  explain: 'The one edge did move every pose (1.20 cm per odometry edge). What it cannot fix here are the bends: a real pose graph also has the headings as unknowns, and then the problem is nonlinear and needs Gauss-Newton or Levenberg-Marquardt.'
{{< /quiz >}}

**Previous:** [Post 00a: What Is SLAM? The Chicken-and-Egg Problem](../post00a-what-is-slam/)

**Next:** [Post 00a3: The ORB-SLAM2 Pipeline and the Plan of the Series](../post00a3-the-orb-slam2-pipeline-and-the-plan/)
