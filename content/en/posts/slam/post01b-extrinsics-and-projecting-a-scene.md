---
title: "Post 01b: Extrinsics, Placing the Camera in the World"
date: 2026-12-14T11:30:00+03:00
weight: 4
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - computer-vision
  - camera-model
  - python
---

In [post 01a](../post01a-the-pinhole-camera/) we built the pinhole camera: divide a camera point by its depth, then let \(K\) turn it into a pixel. But there, every point was already given in the camera frame. Map points live in the world, and the camera moves through it.

This post moves world points into the camera with the **extrinsics**, then projects a whole scene. We check our code against OpenCV, see what goes wrong with points behind the camera, and compare zooming with walking closer. At the end, we look at the C++ code that does the same thing.

All code is plain Python with NumPy, Matplotlib and OpenCV. Numbers come from running these scripts or from the EuRoC calibration files.

## What We Will Learn

* How extrinsics move a point from the world into the camera.
* Why points behind the camera must be rejected, and why zooming is not the same as walking closer.
* How our C++ code projects a map point, and why a real lens is not a pinhole.

## Table of Contents

1. Extrinsics: From the World to the Camera.
2. Demo: Projecting a Scene.
3. In Our C++ Code.
4. A Real Lens Is Not a Pinhole.

---

## 1. Extrinsics: From the World to the Camera

So far, points were given in the camera frame. Map points live in a fixed **world frame**, and the camera moves through it. First we move each point into the camera frame, with a rotation and a translation:

$$
\mathbf{p}_c = R\, \mathbf{p}_w + \mathbf{t}.
$$

\(R\) is a 3 × 3 rotation matrix and \(\mathbf{t}\) a 3-vector. Together they are the camera's **pose**, \(T_{cw} = [R \mid \mathbf{t}]\): "from world to camera".{{< sidenote >}}Read the subscripts right to left: \(T_{cw}\) takes a point in \(w\) and gives it in \(c\). Its inverse, \(T_{wc}\), places the camera in the world.{{< /sidenote >}} \(R\) and \(\mathbf{t}\) store 12 numbers but have only 6 degrees of freedom: 3 for rotation and 3 for translation ([post 01c](../post01c-rotations-and-so3/) explains why). They are the **extrinsics**. Unlike \(K\), they change every frame; tracking estimates them.

* **The rows of \(R\) are the camera's axes, written in world coordinates.** Row 1 is the camera's x (right), row 2 its y (down), row 3 its z (forward).
* **\(\mathbf{t}\) is not the camera's position.** The camera center \(\mathbf{C}\) is the world point that lands on \((0, 0, 0)\): \(R\mathbf{C} + \mathbf{t} = 0\), so \(\mathbf{C} = -R^\top \mathbf{t}\).

The full chain, from a world point to a pixel:

$$
\mathbf{p}_w
\;\xrightarrow{\ R,\ \mathbf{t}\ }\;
\mathbf{p}_c = \begin{pmatrix} X \\ Y \\ Z \end{pmatrix}
\;\xrightarrow{\ \div Z\ }\;
\begin{pmatrix} x \\ y \end{pmatrix}
\;\xrightarrow{\ K\ }\;
\begin{pmatrix} u \\ v \end{pmatrix}.
$$

Post 02 inserts the lens between the second and the third arrow. In code, each arrow is one line:

{{< code file="slam/post01/pinhole.py" region="chain" title="The chain: world to camera to normalized to pixel" >}}

In our C++ code, a pose is a `Sophus::SE3d` from [Sophus](https://github.com/strasdat/Sophus), a "C++ implementation of Lie Groups using Eigen".{{< sidenote >}}SE(3) is the set of all rigid motions in 3D: rotation plus translation. Treating it as a *Lie group* gives a clean way to make small changes to a pose during optimization. That comes in the optimizer posts; here, `tcw * p` simply computes \(R\mathbf{p} + \mathbf{t}\).{{< /sidenote >}} For this post, all we need is that it holds \(R\) and \(\mathbf{t}\).

## 2. Demo: Projecting a Scene

The scene is a ground grid and three boxes in a world frame with z up, in metres. Box A is a 1 m cube 3 m ahead, B is 2 m tall at 7 m, C is at 10 m. The camera stands 1.2 m up and looks ahead and a bit down. A `look_at` helper in `pinhole.py` builds \(R\) and \(\mathbf{t}\). The camera uses the EuRoC `cam0` intrinsics.

{{< code file="slam/post01/project_scene.py" region="scene" title="The scene and the camera pose" >}}

Each edge is sampled as 100 points. `project` rejects points behind the camera and cuts points outside the image, setting them to NaN so the plotted line breaks:

{{< code file="slam/post01/pinhole.py" region="project" title="Project, reject Z <= 0, cut outside the image" >}}

To check our code, we compare it with `cv2.projectPoints` and zero distortion. OpenCV wants an axis-angle rotation, so we convert \(R\) first:{{< sidenote >}}An *axis-angle vector* (OpenCV calls it a rotation vector) stores a rotation as an axis, with the angle as its length. `cv2.Rodrigues` converts between it and \(R\).{{< /sidenote >}}

{{< code file="slam/post01/project_scene.py" region="opencv" title="Compare with cv2.projectPoints" >}}

Full scene script: [`project_scene.py`](https://github.com/wow2006/wow2006.github.io/blob/main/assets/code/slam/post01/project_scene.py).

```bash
python3 project_scene.py $EUROC/V1_02_medium/mav0/cam0/sensor.yaml .
```

```text
one point through the chain (box A, top front-left corner):
  world      p_w = [-1.1  2.5  1. ]
  camera     p_c = R p_w + t = [-1.1    -0.0993  2.506 ]
  normalized (x, y) = (-0.4389, -0.0396)
  pixel      (u, v) = (165.89, 230.26)
  K p_c = [415.7292 577.0291   2.506 ], divided by its last entry = (165.89, 230.26)

6600 sample points: 1151 behind the camera (Z <= 0), 451 in front but outside the image, 4998 kept
without the Z > 0 test, 674 of the 1151 points behind the camera land INSIDE the image
  example: world [ 0. -8.  0.] -> camera [ 0.      2.1446 -7.8   ] -> pixel (367.2, 122.6)

OpenCV 5.1.0: cv2.projectPoints vs ours, 5449 points in front, zero distortion: max |diff| = 5.82e-11 px
  cv2.projectPoints on the example point behind the camera -> (367.2, 122.6): no rejection, the check is our job

zoom vs moving closer
  original                               A: 188.6 px at 3.06 m   B:  81.5 px at 6.97 m   B / A = 0.432
  zoom: 2 x focal length                 A: 377.3 px at 3.06 m   B: 163.0 px at 6.97 m   B / A = 0.432
  move 1.23 m closer, same focal length  A: 377.3 px at 1.83 m   B: 103.4 px at 5.74 m   B / A = 0.274
  zoom: every pixel offset from (cx, cy) doubles exactly, max error 1.8e-12 px

saved scene_projection.png, behind_camera.png, zoom_vs_dolly.png
```

![Left: top view of the scene, a ground grid with boxes A, B and C ahead of a camera marked by a triangle, two dashed lines showing the horizontal field of view, and the grid behind the camera marked orange. Right: the rendered 752 by 480 image, with the grid in perspective and the three boxes as wireframes, A large and near, B and C smaller](/images/slam/post01/scene_projection.png)

*Left: the scene from above. The dashed lines are the left and right edges of the field of view, 78.68 degrees apart. Right: what the camera sees.*

**The chain, step by step.** The top front-left corner of box A is at \((-1.1, 2.5, 1.0)\) in the world. In the camera it is 2.506 m ahead, 1.1 m to the left (negative \(X\)) and a little above the axis (negative \(Y\), since y points down). Dividing by depth and applying \(K\) gives pixel \((165.89, 230.26)\).

**We match OpenCV.** Over 5449 points in front of the camera, our pixels differ from `cv2.projectPoints` by at most \(5.82 \times 10^{-11}\) px: rounding, nothing else.

**Points behind the camera.** 1151 of the 6600 points are behind the camera, on the floor at our back. Their \(Z\) is negative, so the division flips the signs of \(x\) and \(y\). Without the \(Z > 0\) test, 674 of them fall *inside* the image. The floor 8 m behind us and 1.2 m below shows up at pixel \((367.2, 122.6)\), in the upper half, like a ceiling in front of us:

![Two renders of the same image. Left, with the Z greater than 0 test: the grid and three boxes. Right, without it: the same plus an orange grid in the upper part of the image, the floor behind the camera mirrored into a ceiling](/images/slam/post01/behind_camera.png)

*Right: the floor behind the camera, in orange, projected without the \(Z > 0\) test.*

`cv2.projectPoints` returns the same ghost pixel, because it rejects nothing. The check is our job. In SLAM a ghost is worse than a crash: tracking would match a map point that is really behind the drone. (At \(Z = 0\) the division gives infinity or NaN. Testing `Z > 0` rejects both.)

**Points outside the image.** 451 points are in front but outside the 752 × 480 rectangle. `project` cuts them. Tracking simply does not search for a map point that projects outside the image.

**Zoom is not the same as walking closer.** Both make box A bigger. We zoom by doubling \(f_x\) and \(f_y\), then walk forward until box A is as wide as in the zoomed image (a bisection finds the distance):

{{< code file="slam/post01/project_scene.py" region="zoom" title="Zoom, and the walk that gives the same box size" >}}

![Three renders: the original image; the zoomed image, where everything is twice as large; and the image after walking 1.23 m closer, where box A has the same size as in the zoomed image but B and C are much smaller](/images/slam/post01/zoom_vs_dolly.png)

*Same box A, different pictures. Zooming scales everything. Walking closer changes the perspective.*

* **Zoom** doubles box A (188.6 to 377.3 px) and box B (81.5 to 163.0 px). The ratio B / A stays at 0.432. Zooming changes only \(K\): a pure image scaling that tells us nothing about depth.
* **Walking 1.23 m closer** gives box A the same 377.3 px, but box B only grows to 103.4 px, and B / A drops to 0.274. A moves from 3.06 m to 1.83 m, B from 6.97 m to 5.74 m. Near things grow faster than far things. That change in perspective is **parallax**, and it carries depth information.

The depths shown are those of the box centers. The width of box A is set by its near face, which is closer than its center, so the width grows faster than 3.06 / 1.83 suggests.

Filmmakers call this the "dolly zoom". For SLAM the lesson matches [section 5 of post 01a](../post01a-the-pinhole-camera/#5-going-back-a-pixel-is-a-ray): depth comes from moving the camera or from a second camera, never from changing \(K\).

## 3. In Our C++ Code

Our re-implementation follows the same model. A rectified stereo camera is a plain struct, `orb::StereoCamera`, with `fx`, `fy`, `cx`, `cy` and `bf`. There is no skew and no distortion term, because images are rectified before they reach it. Here is an excerpt from our own C++23 code, not from the original ORB-SLAM2: `project`, `unproject`, and the projection search, which moves a map point into the camera, tests \(Z > 0\), projects it and cuts it at the image bounds:

Our C++ repository is not public yet. We will link it here when it is.

<!-- TODO: add repo link once the repo is confirmed public. The excerpt is from src/core/stereo_camera.cpp and src/features/projection_matching.cpp. -->

```cpp
// src/core/stereo_camera.cpp
Eigen::Vector2d StereoCamera::project(const Eigen::Vector3d& pCam) const noexcept {
  const double invZ = 1.0 / pCam.z();
  return {fx * pCam.x() * invZ + cx, fy * pCam.y() * invZ + cy};
}

Eigen::Vector3d StereoCamera::unproject(double u, double v, double depth) const noexcept {
  return {(u - cx) * depth / fx, (v - cy) * depth / fy, depth};
}

// src/features/projection_matching.cpp, inside the loop over map points
const Eigen::Vector3d pointCam = target.tcw * candidates.pointsW[c];
if (!(pointCam.z() > 0.0)) continue;  // behind the camera (negated test also rejects NaN)

const Eigen::Vector2d uv = target.camera.project(pointCam);
const auto u = static_cast<float>(uv.x());
const auto v = static_cast<float>(uv.y());
// Negated "inside" test: also rejects NaN.
const bool inside = u >= bounds.minX && u < bounds.maxX && v >= bounds.minY && v < bounds.maxY;
if (!inside) continue;
```

It maps onto the Python one to one. `project` is `normalized_to_pixel(camera_to_normalized(p))`. Its header says "the caller guarantees z > 0", so the check lives in the caller. `target.tcw * p` is \(R\mathbf{p}_w + \mathbf{t}\). The same struct has `projectStereo`, which adds \(u_\text{right} = u_\text{left} - bf / Z\), and `depth(disparity)`, which returns \(bf / d\) and refuses \(d \le 0\). For the original system's design, see the [ORB-SLAM2 paper](https://arxiv.org/abs/1610.06475).

## 4. A Real Lens Is Not a Pinhole

A real camera uses a lens, because a hole small enough for a sharp image lets in almost no light. The pinhole model keeps straight lines straight. A real lens does not: it bends rays more near the edges, so lines come out curved. Post 02b measures this for EuRoC `cam0`: up to 95.57 px in the corners. That is the topic of [post 02](../post02-lens-distortion/).

Before that, [post 01c](../post01c-rotations-and-so3/) opens a black box of this post: the rotation \(R\) inside the pose.

## Key Takeaways

* The pose \(T_{cw} = [R \mid \mathbf{t}]\) moves world points into the camera: \(\mathbf{p}_c = R\mathbf{p}_w + \mathbf{t}\). The camera center is \(-R^\top \mathbf{t}\).
* Always reject \(Z \le 0\): without the test, 674 floor points behind our camera landed inside the image. `cv2.projectPoints` does not do this for you. Our projection matched it to \(5.82 \times 10^{-11}\) px.
* Zooming scales the image; moving changes the perspective. Only moving reveals depth.

{{< quiz >}}
- q: 'A camera pose is \(T_{cw} = [R \mid \mathbf{t}]\), so \(\mathbf{p}_c = R\mathbf{p}_w + \mathbf{t}\). Where is the camera center in the world?'
  options:
    - 'At \(\mathbf{t}\).'
    - 'At \(-\mathbf{t}\).'
    - 'At \(-R^\top \mathbf{t}\).'
  answer: 2
  explain: 'The camera center is the world point that lands on \((0, 0, 0)\) in the camera: \(R\mathbf{C} + \mathbf{t} = 0\), so \(\mathbf{C} = -R^\top \mathbf{t}\). \(\mathbf{t}\) is where the world origin lands in the camera frame (set \(\mathbf{p}_w = 0\)), not the position of the camera.'
- q: 'Why must a projection function reject points with \(Z \le 0\)?'
  options:
    - 'Because the division by \(Z\) is slow for negative numbers.'
    - 'Because those points always land outside the image.'
    - 'Because the division flips their signs, so a point behind the camera can land inside the image as a ghost.'
  answer: 2
  explain: 'In the demo, 674 floor points behind the camera landed inside the image, as a mirrored ceiling. `cv2.projectPoints` returned the same ghost pixels; the test is our job.'
- q: 'We double \(f_x\) and \(f_y\) (zoom) and leave the camera where it is. What happens to the image?'
  options:
    - 'Every pixel offset from \((c_x, c_y)\) doubles: a pure scaling, with no change in perspective.'
    - 'Near objects grow more than far objects.'
    - 'The image is the same as after walking half the distance to the scene.'
  answer: 0
  explain: 'Zoom changes only \(K\). The ratio of the box widths stayed at 0.432. Walking closer changed it to 0.274, because near points grow faster than far ones.'
{{< /quiz >}}

**Previous:** [Post 01a: The Pinhole Camera, From a 3D Point to a Pixel](../post01a-the-pinhole-camera/)

**Next:** [Post 01c: Rotations and SO(3)](../post01c-rotations-and-so3/)
