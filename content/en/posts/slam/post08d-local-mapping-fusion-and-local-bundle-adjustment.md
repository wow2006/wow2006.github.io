---
title: "Post 08d: Local Mapping, Fusion and Local Bundle Adjustment"
date: 2026-12-16T15:20:00+03:00
weight: 37
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - local-mapping
  - bundle-adjustment
  - orb-slam2
  - python
  - cpp
---

[Post 08c](../post08c-local-mapping-triangulation-and-checks/) made new points by triangulation. Two jobs of local mapping are left that change what is already in the map. First, the new points and the old ones may describe the **same** 3D point twice; **fusion** merges them. Second, every point and every keyframe pose is still the result of a single measurement, a stereo depth or a motion-only optimization. **Local bundle adjustment** moves the nearby keyframes and their points together so that all the observations agree. This post sets the problem up; [post 08e](../post08e-local-mapping-schur-complement-and-what-bundle-adjustment-gains/) shows how it is solved in milliseconds and what it gains.

## What We Will Learn

* How **fusion** (`SearchInNeighbors`) finds duplicate points by projecting them into the neighbouring keyframes.
* What local bundle adjustment optimizes and what it holds **fixed**, and why the keyframes and the points are optimized together.
* How outliers are handled: the **Huber** kernel first, then a **chi-square** gate and a plain second round.
* How the Levenberg-Marquardt iterations are set up.

---

## 1. Fusion: One Point, Not Two

Where do duplicates come from? Keypoints that did not get matched to an existing point produce a new one, either from the stereo depth when the keyframe is created or by triangulation (posts 08b and 08c). But a point of the neighbouring keyframes may be right there, only missed by the tracker's search windows. The same 3D point then exists twice, with its observations split between the two copies.

`SearchInNeighbors` looks in both directions in a set of **target keyframes**: the 10 best covisible neighbours of the new keyframe, plus the 5 best neighbours of each of those (up to 60 keyframes). It projects the points of the new keyframe into each target, and then the points of all targets into the new keyframe. The same function does both (`ORBmatcher::Fuse`), and for a point and a keyframe it works like the matching of the tracker (post 06a2), with a stricter view test:

1. The point must be in front of the camera and project inside the image, at a distance within its range (between 0.8 of the minimum and 1.2 of the maximum), seen from less than 60 degrees from its normal.
2. The candidate keypoints are those within a window of \(3 \times\) the scale of the predicted pyramid level, and at that level or one finer.
3. The keypoint must be within the reprojection chi-square limit (5.991 mono, 7.8 stereo), and its descriptor within a Hamming distance of 50 from the point's. The closest one wins; there is no ratio test.
4. If the winning keypoint **already has a map point**, the two points are one: the one with fewer observations is replaced by the other (`MapPoint::Replace`, which moves all its observations over). If not, the point just gets a new observation.

{{< code file="slam/post08/mapper.py" region="search_in_neighbors" title="SearchInNeighbors" >}}

After the merge, the descriptors and normals of the keyframe's points are recomputed, since they have new observations, and the covisibility graph is updated.

In the run with all stages, fusion looked at 1,426 target keyframes (about 13 per new keyframe), fused 15,836 points and removed **8,195 duplicates**, about 75 per keyframe. That is nearly as many as the 8,384 points that triangulation made, and it is why the two stages go together: triangulation makes points for keypoints that have none, fusion joins the copies that the neighbours already had.

## 2. Local Bundle Adjustment

### What a bundle is

Let \(T_k\) be the pose of keyframe \(k\) and \(\mathbf{X}_j\) the position of point \(j\). If keyframe \(k\) sees point \(j\) at pixel \(\mathbf{u}_{kj}\), the **reprojection error** is the difference between that pixel and the projection \(\pi(T_k, \mathbf{X}_j)\) of the point. For a stereo keypoint it has three components, with the right image column. **Bundle adjustment** chooses all poses and all points to make the sum of the squared errors as small as possible:

\[
\min_{\{T_k\},\{\mathbf{X}_j\}} \sum_{(k,j)} \rho\!\left( \bigl\| \mathbf{u}_{kj} - \pi(T_k, \mathbf{X}_j) \bigr\|^2_{\Sigma_{kj}} \right)
\]

where \(\Sigma_{kj}\) is the noise of the keypoint, which grows with the pyramid level (\(1.2^{2 \cdot level}\) pixels\(^2\)), and \(\rho\) is a robust function. In [post 06b](../post06b-tracking-pose-optimization/) we did the same with the points fixed: the tracker moved one pose. Here the poses of the neighbours and the points move too.

### Why together

Because the errors of the poses and the points are linked. If the points are wrong, then every pose that is fitted to them is wrong in the same way, and the other way round. The tracker fits each pose to points that came from the stereo depth of a keyframe, with an error that grows with the square of the distance; the point error is shared by every pose that tracks it. A point seen from 5 keyframes is also a constraint on the 5 poses: its 5 lines of sight must meet. Only when the points and the poses are free together can all those constraints be used.

### What is optimized and what is fixed

Optimizing the whole map would grow with the map. So `Optimizer::LocalBundleAdjustment` takes a part of it:

* **Local keyframes**: the new keyframe and every keyframe covisible with it. Their poses are free (except keyframe 0, which anchors the map).
* **Local points**: all the points that those keyframes see. Their positions are free.
* **Fixed keyframes**: any other keyframe that sees a local point. Their poses are *constants*; they only contribute observations. Without them, the problem would have only the observations of the local keyframes and could drift as a block in the world. With them, it is tied to the map outside.

{{< code file="slam/post08/mapper.py" region="ba_problem" title="The local problem" >}}

In our run (108 calls) the median problem had 19 local and 32 fixed keyframes, 2,896 points and 11,360 observations.

### Outliers: a kernel first, then a gate

An observation may be wrong: a mismatch that survived the checks, a keypoint that is on a moving object. Squared error gives it a pull that grows with the square of the error. Two defences, as in 06b, in two rounds:

1. **Round 1, 5 iterations, with the Huber kernel.** Beyond \(\delta = \sqrt{5.991}\) (mono) or \(\sqrt{7.815}\) (stereo), in units of the keypoint's \(\sigma\), the cost grows only linearly: a bad observation pulls with a constant force, instead of a growing one.
2. **The gate.** Observations whose squared error is still above the chi-square limit (5.991 mono, 7.815 stereo), or whose point ended up behind the camera, are marked outliers and left out.
3. **Round 2, 10 iterations, no kernel, no outliers.** Plain least squares on the clean observations.

Afterwards the outliers are **erased**: the keyframe forgets the point, and the point forgets the keyframe (and if its weighted count of observations drops to 2 or less, a stereo observation counting 2 as in post 08a, the point is thrown away).

### The optimizer

Both rounds use Levenberg-Marquardt: a Gauss-Newton step with a damping term \(\lambda\) added to the diagonal, which makes the step shorter (and more like gradient descent) when the last step made the cost worse, and longer when it improved. We start with \(\lambda = 10^{-4}\), divide it by 3 after a good step and multiply it by 4 after a bad one. Each iteration has to solve the **normal equations** \(H\,\Delta = -\mathbf{g}\), where \(H = J^T W J\) collects the error derivatives of all observations. The size of \(H\) is what the next post is about.

{{< code file="slam/post08/mapping_common.py" region="local_ba" title="Local bundle adjustment: two rounds of Levenberg-Marquardt" >}}

## 3. Common Bugs

* **Not fixing anything.** Every pose and point is free and nothing ties them to the world: the system has no unique solution: the whole map and all poses can move or rotate together (6 directions, the *gauge*; a monocular camera would have a seventh, the scale, but the stereo baseline fixes it). The first keyframe stays fixed, and the keyframes outside the local set are fixed too.
* **Dropping the Huber kernel in round 1.** A single mismatch then pulls a pose and the gate afterwards may see it as an inlier.
* **A weight that ignores the pyramid level.** A keypoint at level 4 is located with an error about \(1.2^4 \approx 2\) times larger than one at level 0, so its weight must be \(1/1.2^{2 \cdot 4}\) of the weight of a level-0 keypoint, or it dominates the cost.
* **Forgetting to erase the outliers.** They keep coming back in the next bundle adjustment, and the same bad observation is paid for every time.
* **Fusing without checking the view angle and the distance range.** A point seen from behind a wall or from far outside its range projects near some keypoint by chance, and gets merged with the wrong point.

## Key Takeaways

* Fusion projects the points of a keyframe into its neighbours (10 best covisible and 5 best neighbours of each) and merges a point with the one already on the matched keypoint, keeping the one with more observations. In our run it removed 8,195 duplicates.
* Local bundle adjustment frees the poses of the new keyframe and its covisible keyframes and the points they see, and fixes the other keyframes that see those points, so the result stays tied to the map.
* Poses and points are optimized together because their errors are shared.
* Outliers are handled in two rounds: Huber first, then a chi-square gate and a plain round.

{{< quiz >}}
- q: 'Why are some keyframes fixed in local bundle adjustment?'
  options:
    - 'To make the computation faster, by removing them from the sum.'
    - 'They are not local, but they see local points: their observations constrain the points and tie the result to the rest of the map, so only their poses are held constant.'
    - 'Because their poses are exact.'
  answer: 1
  explain: 'The fixed keyframes still contribute observations. Only their poses are constants. Without them the local problem could drift as a block.'
- q: 'A point of the new keyframe is projected into a neighbour and lands near a keypoint that already has another map point, with a similar descriptor. What does Fuse do?'
  options:
    - 'It keeps both points.'
    - 'It replaces the point with fewer observations by the other one and moves its observations over.'
    - 'It deletes both.'
  answer: 1
  explain: 'The two points stand for the same 3D point. Merging keeps the one that is better supported, so no observation is lost.'
- q: 'An observation with a large error is in the sum. How is it handled in the first round?'
  options:
    - 'It is erased at once.'
    - 'The Huber kernel makes its cost grow only linearly beyond sqrt(5.991) or sqrt(7.815) in units of sigma, so it pulls with a limited force. After the round, the chi-square gate decides whether it is an outlier.'
    - 'Its weight is set to zero.'
  answer: 1
  explain: 'Erasing is only done after the second round and the gate. In the first round the kernel limits the influence of the observation without removing it.'
{{< /quiz >}}

**Previous:** [Post 08c: Local Mapping, Triangulation and Its Checks](../post08c-local-mapping-triangulation-and-checks/)

**Next:** [Post 08e: Local Mapping, the Schur Complement and What Bundle Adjustment Gains](../post08e-local-mapping-schur-complement-and-what-bundle-adjustment-gains/)
