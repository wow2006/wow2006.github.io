---
title: "Post 01: The Pinhole Camera, From a 3D Point to a Pixel"
date: 2026-12-14T11:00:00+03:00
weight: 3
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

Every visual SLAM system rests on one small function: take a 3D point, return the pixel where the camera sees it. Tracking uses it to predict where map points appear. Bundle adjustment uses it to measure pose error. Stereo matching uses its inverse. If this function is wrong, everything built on it is wrong too.

This post builds that function from scratch: the **pinhole camera**. We start with a box with a hole in it, end with the full chain from a world point to a pixel, and use the real calibration of the EuRoC MAV dataset. At the end, we look at the C++ code that does the same thing.

All code is plain Python with NumPy, Matplotlib and OpenCV. Numbers come from running these scripts or from the EuRoC calibration files.

## What We Will Learn

* Why a tiny hole makes an image, and how similar triangles give \(x = f X / Z\).
* The camera frame of OpenCV and ORB-SLAM2: x right, y down, z forward.
* What normalized coordinates are, and why the series uses them.
* What the intrinsic matrix \(K\) holds, and the field of view of EuRoC `cam0`: 78.68 by 55.37 degrees.
* Why a pixel gives a ray, not a point, and how a second camera brings the depth back.
* How extrinsics move a point from the world into the camera.
* Why points behind the camera must be rejected, and why zooming is not the same as walking closer.

## Table of Contents

1. The Pinhole Idea.
2. The Camera Frame.
3. Normalized Coordinates.
4. Intrinsics: The Matrix K.
5. Going Back: A Pixel Is a Ray.
6. Extrinsics: From the World to the Camera.
7. Demo: Projecting a Scene.
8. In Our C++ Code.
9. A Real Lens Is Not a Pinhole.

---

## 1. The Pinhole Idea

Take a dark box with a tiny hole in one wall. Light from a scene point reaches the back wall along one path only: the straight line through the hole. So every scene point lights up one spot on the back wall, and the wall shows a picture. This is the *camera obscura*, the whole idea of the pinhole camera.

<img src="/images/slam/post01/pinhole_box.svg" alt="Side view of a pinhole camera: an orange arrow of height Y at depth Z on the left, a ray from its tip through the pinhole of a grey box to the back wall at distance f, where the image is a short upside-down orange arrow; a dashed blue virtual image plane at distance f in front of the pinhole holds the same short arrow upright" class="center">

*Side view. The ray from the tip of the object passes through the pinhole and hits the back wall. The blue plane in front of the hole holds the same picture, upright.*

The ray makes two triangles that share the angle at the hole. The big one has the object's height \(Y\) and depth \(Z\). The small one has the image height \(y\) and the distance \(f\) from the hole to the wall, the **focal length**. The triangles are similar,{{< sidenote >}}*Similar triangles* have the same angles, so the ratios of their sides are equal.{{< /sidenote >}} so:

$$
\frac{y}{f} = \frac{Y}{Z} \quad\Longrightarrow\quad y = f\,\frac{Y}{Z}, \qquad \text{and in the same way} \qquad x = f\,\frac{X}{Z}.
$$

This one division by \(Z\) is the heart of perspective. Things twice as far away look half as big. Parallel rails meet at the horizon, because their distance apart stays fixed while \(Z\) grows without limit.

One detail. The image on the back wall is **upside down** and mirrored. So we use a **virtual image plane** at the same distance \(f\) *in front* of the hole. The picture is upright, and the signs in the formula stay simple. Every SLAM code uses this virtual plane, and so do we.

## 2. The Camera Frame

We need axes to write \(X\), \(Y\) and \(Z\). The **camera frame** has its origin at the pinhole, the *camera center*. OpenCV and ORB-SLAM2 use:

* **x points right** in the image,
* **y points down** in the image,
* **z points forward**, along the optical axis, into the scene.

<img src="/images/slam/post01/camera_frame.svg" alt="Oblique 3D sketch: the camera center with x pointing right, y pointing down and z pointing forward through the middle of a blue image plane; the z axis pierces the plane at the principal point (cx, cy); pixel axes u and v start at pixel (0, 0) in the top-left corner of the plane; an orange dashed ray from the camera center to a point P = (X, Y, Z) crosses the plane at (x, y, 1) = (X/Z, Y/Z, 1)" class="center">

*The camera frame. The image plane is drawn at \(Z = 1\), the size of the EuRoC image in normalized coordinates (section 4). Pixels count from the top-left corner: u to the right, v down.*

This is a right-handed frame: x cross y gives z.{{< sidenote >}}*Right-handed*: point the fingers of your right hand along x and curl them toward y; your thumb points along z.{{< /sidenote >}} "y down" looks odd if you come from OpenGL, but it matches the pixels: rows count from the top, so v grows downward. No sign flips anywhere. Points in front have \(Z > 0\). Section 7 covers \(Z \le 0\).

<iframe src="/demos/slam/post01/pinhole3d.html" title="3D pinhole and camera frame" style="width:100%;height:520px;border:0" loading="lazy"></iframe>

*Interactive 3D view: move the point and watch its ray, its projection on the image plane and the pixel readout. Needs internet access to load Three.js.*

## 3. Normalized Coordinates

Set \(f = 1\) in the formula from section 1:

$$
x = \frac{X}{Z}, \qquad y = \frac{Y}{Z}.
$$

These are the **normalized coordinates**: where the ray crosses a plane at distance 1 in front of the camera. They have no unit and know nothing about the sensor. \(x\) is the tangent of the sideways angle: \(x = 1\) is 45 degrees to the right.

We like them for three reasons:

* **They are camera-independent.** Two cameras that look along the same ray give the same \((x, y)\).
* **The numbers are small,** around \(\pm 1\). That is good for numerical work.
* **Lens distortion acts here**, before anything turns into pixels. See [post 02](../post02-lens-distortion/).

## 4. Intrinsics: The Matrix K

A sensor counts pixels from the top-left corner. Two steps take normalized coordinates to pixels \((u, v)\):

1. **Scale** by the focal length in pixels: \(f_x\) for u and \(f_y\) for v. {{< sidenote >}}\(f_x\) and \(f_y\) differ when pixels are not exactly square. In practice, calibration estimates both, and they come out a little different anyway.{{< /sidenote >}}
2. **Shift** by the **principal point** \((c_x, c_y)\): the pixel where the optical axis hits the sensor. Without the shift, the axis would land on pixel \((0, 0)\), in the corner.

$$
u = f_x\, x + c_x, \qquad v = f_y\, y + c_y.
$$

The four numbers \(f_x, f_y, c_x, c_y\) are the **intrinsics**: they describe the camera itself, not where it is. We collect them in a 3 × 3 matrix \(K\), the *camera matrix*. Use **homogeneous coordinates** for this: write \((x, y)\) as \((x, y, 1)\). Then the shift becomes a matrix product:

$$
\begin{pmatrix} u \\ v \\ 1 \end{pmatrix}
= K \begin{pmatrix} x \\ y \\ 1 \end{pmatrix},
\qquad
K = \begin{pmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{pmatrix}.
$$

Multiply it out, and the first row gives \(f_x x + c_x\): scale and shift in one step. The 0 in the top row is the **skew**, nonzero only if pixel rows and columns are not at right angles. Modern sensors have 0, and OpenCV, EuRoC and ORB-SLAM2 all assume it.

Since \((x, y, 1) = (X, Y, Z) / Z\), we can feed the camera point straight into \(K\) and divide at the end:{{< sidenote >}}In homogeneous coordinates, \((a, b, c)\) and \((s a, s b, s c)\) name the same 2D point for any \(s \ne 0\). To read it, divide by the last entry.{{< /sidenote >}}

$$
K \begin{pmatrix} X \\ Y \\ Z \end{pmatrix} = Z \begin{pmatrix} u \\ v \\ 1 \end{pmatrix}.
$$

That is the whole pinhole model: multiply by \(K\), divide by the last entry.

**EuRoC's real numbers.** We read `mav0/cam0/sensor.yaml` from the local `V1_02_medium` download, the same file post 02 uses:

```yaml
rate_hz: 20
resolution: [752, 480]
camera_model: pinhole
intrinsics: [458.654, 457.296, 367.215, 248.375] #fu, fv, cu, cv
```

EuRoC writes \(f_u, f_v, c_u, c_v\); that is our \(f_x, f_y, c_x, c_y\). In normalized coordinates: the left edge is at \(x = (0 - c_x)/f_x\), the right edge at \(x = (W - c_x)/f_x\). The principal point is off-center, so we take the two halves separately:

{{< code file="slam/post01/euroc_intrinsics.py" region="fov" title="Field of view from K" >}}

{{< code file="slam/post01/pinhole.py" title="pinhole.py: the shared camera model" >}}

{{< code file="slam/post01/euroc_intrinsics.py" title="Full intrinsics script" >}}

```bash
python3 euroc_intrinsics.py $EUROC/V1_02_medium/mav0/cam0/sensor.yaml
```

```text
resolution = 752 x 480
K =
 [[458.654   0.    367.215]
 [  0.    457.296 248.375]
 [  0.      0.      1.   ]]
fy / fx = 0.9970
image center (375.5, 239.5), principal point - center = (-8.285, +8.875) px

image edges in normalized coordinates: x in [-0.800636, +0.838944], y in [-0.543138, +0.506510]
horizontal FOV = 38.68 (left) + 39.99 (right) = 78.68 deg
vertical   FOV = 28.51 (up)   + 26.86 (down)  = 55.37 deg
diagonal corner (0, 0): x = -0.800636, y = -0.543138, angle to the axis = 44.05 deg
one pixel at the image center = 7.50 arcmin
```

What the numbers say:

* **The focal length is about 458 pixels.** The camera is fairly wide-angle: **78.68 degrees** across and **55.37 degrees** up and down. The corner pixel is 44.05 degrees off the axis.
* **\(f_y / f_x = 0.9970\).** The pixels are square to within 0.3 %.
* **The principal point is off-center** by 8.3 px to the left and 8.9 px down. So the image sees 38.68 degrees to the left of the axis but 39.99 degrees to the right. Code that assumes \(c_x = W/2\) is wrong by several pixels.
* **One pixel near the center covers 7.50 arcminutes**, about an eighth of a degree.
* The edges in normalized coordinates, \(x\) from \(-0.80\) to \(+0.84\), bound this image. Post 02 bends a grid over about this same field of view.

These are the angles of the *pinhole model*. Post 02 shows that the real lens fits an even wider view into the image.

## 5. Going Back: A Pixel Is a Ray

Projection throws one number away. Double both \(X\) and \(Z\) in \(u = f_x X / Z + c_x\), and \(u\) does not change. So the inverse of a pixel is not a point but a **ray**:

$$
\begin{pmatrix} X \\ Y \\ Z \end{pmatrix} = Z \begin{pmatrix} (u - c_x)/f_x \\ (v - c_y)/f_y \\ 1 \end{pmatrix} = Z\, K^{-1} \begin{pmatrix} u \\ v \\ 1 \end{pmatrix}, \qquad Z > 0 \text{ unknown}.
$$

Only if someone tells us the depth \(Z\) do we get a point. This is **unprojection**:

{{< code file="slam/post01/pinhole.py" region="unproject" title="Unprojection: pixel plus depth to a 3D point" >}}

The script below unprojects one pixel at five depths, then asks where the *second* camera, `cam1`, would see those points.

{{< code file="slam/post01/unproject.py" title="Full unprojection script" >}}

```bash
python3 unproject.py $EUROC/V1_02_medium/mav0/cam0/sensor.yaml \
    $EUROC/V1_02_medium/mav0/cam1/sensor.yaml
```

```text
pixel (600, 100) -> ray through (x, y, 1) = [ 0.5075 -0.3245  1.    ], 31.06 deg from the optical axis
   depth Z [m]   point (X, Y, Z) [m]              projects back to (u, v)
     0.5         [ 0.2538 -0.1622  0.5   ]        (600.000000, 100.000000)
     1.0         [ 0.5075 -0.3245  1.    ]        (600.000000, 100.000000)
     2.0         [ 1.0151 -0.6489  2.    ]        (600.000000, 100.000000)
     4.0         [ 2.0302 -1.2978  4.    ]        (600.000000, 100.000000)
     8.0         [ 4.0603 -2.5957  8.    ]        (600.000000, 100.000000)

cam1 center in the cam0 frame: [ 0.1101 -0.0002  0.0009] m, baseline b = 0.1101 m
angle between the two optical axes: 0.81 deg

ideal stereo pair, fx = 458.654 px, b = 0.1101 m, bf = fx * b = 50.488 px m
   depth Z [m]   u_left    u_right   disparity d [px]   bf / d [m]
     0.5          600.0     499.0     100.975           0.500
     1.0          600.0     549.5      50.488           1.000
     2.0          600.0     574.8      25.244           2.000
     4.0          600.0     587.4      12.622           4.000
     8.0          600.0     593.7       6.311           8.000
```

The first table is the problem: five depths, one pixel. A single image cannot tell them apart, so a single camera cannot know **scale**, as post 00a showed.

The fix is a second camera. Both `sensor.yaml` files give the pose in the body frame (`T_BS`), so we can place `cam1` in the `cam0` frame. It sits **0.1101 m** away, almost exactly along \(+x\), to the right. A camera shifted by \(b\) along \(x\) sees the point \((X, Y, Z)\) at \(X - b\), so its pixel moves left by

$$
d = u_\text{left} - u_\text{right} = \frac{f_x\, b}{Z}
\qquad\Longrightarrow\qquad
Z = \frac{f_x\, b}{d} = \frac{bf}{d}.
$$

The shift \(d\) is the **disparity**: large for near points (100.975 px at 0.5 m), small for far ones (6.311 px at 8 m). Dividing \(bf\) by it gives back the depth exactly. ORB-SLAM2 stores the product as one number, `bf`.

<img src="/images/slam/post01/ray_depth.svg" alt="Top view, not to scale: a left and a right camera a baseline b apart. Three points Z1, Z2, Z3 at different depths lie on one ray from the left camera, so they all hit the same spot on the left image line; dashed lines from each point to the right camera hit its image line at three different spots" class="center">

*One ray, two cameras. The left camera cannot tell \(Z_1\), \(Z_2\) and \(Z_3\) apart. The right camera can.*

There is a catch. The table used an **ideal** pair: same \(K\), axes exactly parallel. The real optical axes are 0.81 degrees apart, and `cam1` has its own intrinsics. ORB-SLAM2's EuRoC settings give `bf = 47.906` for *rectified* images, with a new focal length of 435.205 px. How to make a real pair ideal is the topic of post 03a.

## 6. Extrinsics: From the World to the Camera

So far, points were given in the camera frame. Map points live in a fixed **world frame**, and the camera moves through it. First we move each point into the camera frame, with a rotation and a translation:

$$
\mathbf{p}_c = R\, \mathbf{p}_w + \mathbf{t}.
$$

\(R\) is a 3 × 3 rotation matrix and \(\mathbf{t}\) a 3-vector. Together they are the camera's **pose**, \(T_{cw} = [R \mid \mathbf{t}]\): "from world to camera".{{< sidenote >}}Read the subscripts right to left: \(T_{cw}\) takes a point in \(w\) and gives it in \(c\). Its inverse, \(T_{wc}\), places the camera in the world.{{< /sidenote >}} These six numbers are the **extrinsics**. Unlike \(K\), they change every frame; tracking estimates them.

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

## 7. Demo: Projecting a Scene

The scene is a ground grid and three boxes in a world frame with z up, in metres. Box A is a 1 m cube 3 m ahead, B is 2 m tall at 7 m, C is at 10 m. The camera stands 1.2 m up and looks ahead and a bit down. A `look_at` helper in `pinhole.py` builds \(R\) and \(\mathbf{t}\). The camera uses the EuRoC `cam0` intrinsics.

{{< code file="slam/post01/project_scene.py" region="scene" title="The scene and the camera pose" >}}

Each edge is sampled as 100 points. `project` rejects points behind the camera and cuts points outside the image, setting them to NaN so the plotted line breaks:

{{< code file="slam/post01/pinhole.py" region="project" title="Project, reject Z <= 0, cut outside the image" >}}

To check our code, we compare it with `cv2.projectPoints` and zero distortion. OpenCV wants an axis-angle rotation, so we convert \(R\) first:{{< sidenote >}}An *axis-angle vector* (or Rodrigues vector) stores a rotation as an axis, with the angle as its length. `cv2.Rodrigues` converts between it and \(R\).{{< /sidenote >}}

{{< code file="slam/post01/project_scene.py" region="opencv" title="Compare with cv2.projectPoints" >}}

{{< code file="slam/post01/project_scene.py" title="Full scene script" >}}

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

Filmmakers call this the "dolly zoom". For SLAM the lesson matches section 5: depth comes from moving the camera or from a second camera, never from changing \(K\).

## 8. In Our C++ Code

Our re-implementation follows the same model. A rectified stereo camera is a plain struct, `orb::StereoCamera`, with `fx`, `fy`, `cx`, `cy` and `bf`. There is no skew and no distortion term, because images are rectified before they reach it. Here is an excerpt from our own C++23 code, not from the original ORB-SLAM2: `project`, `unproject`, and the projection search, which moves a map point into the camera, tests \(Z > 0\), projects it and cuts it at the image bounds:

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

## 9. A Real Lens Is Not a Pinhole

A real camera uses a lens, because a hole small enough for a sharp image lets in almost no light. The pinhole model keeps straight lines straight. A real lens does not: it bends rays more near the edges, so lines come out curved. Post 02 measures this for EuRoC `cam0`: up to 95.57 px in the corners. That is the topic of [post 02](../post02-lens-distortion/).

## Key Takeaways

* A pinhole camera divides by depth: \(x = X/Z\), \(y = Y/Z\). Then \(K\) scales by \(f_x, f_y\) and shifts by \((c_x, c_y)\): \(u = f_x x + c_x\), \(v = f_y y + c_y\).
* The camera frame of OpenCV and ORB-SLAM2 is x right, y down, z forward. Points in front have \(Z > 0\).
* EuRoC `cam0`: 752 × 480, \(f_x = 458.654\), \(f_y = 457.296\), \((c_x, c_y) = (367.215, 248.375)\): a 78.68 by 55.37 degree pinhole field of view, with the principal point 8.3 px and 8.9 px off-center.
* A pixel gives a ray. Only a known depth gives a point. A second camera 0.1101 m to the right turns depth into disparity: \(Z = bf / d\).
* The pose \(T_{cw} = [R \mid \mathbf{t}]\) moves world points into the camera: \(\mathbf{p}_c = R\mathbf{p}_w + \mathbf{t}\). The camera center is \(-R^\top \mathbf{t}\).
* Always reject \(Z \le 0\): without the test, 674 floor points behind our camera landed inside the image. `cv2.projectPoints` does not do this for you. Our projection matched it to \(5.82 \times 10^{-11}\) px.
* Zooming scales the image; moving changes the perspective. Only moving reveals depth.

{{< quiz >}}
- q: 'In the OpenCV / ORB-SLAM2 camera frame, a point has \(X = 0\), \(Y = -1\), \(Z = 4\). Where does it appear in the image?'
  options:
    - 'Below the principal point, because \(Y\) is negative.'
    - 'Above the principal point, because y points down, so negative \(Y\) is up.'
    - 'Nowhere, because it is behind the camera.'
  answer: 1
  explain: 'y points down, so \(Y < 0\) means up. \(v = f_y \cdot (-1/4) + c_y\) is smaller than \(c_y\), and v counts from the top. \(Z = 4 > 0\), so the point is in front.'
- q: 'A pixel \((u, v)\) and the matrix \(K\) are known. What can we compute?'
  options:
    - 'The 3D point, because \(K\) is invertible.'
    - 'Only the ray from the camera center through \(K^{-1}(u, v, 1)\); the depth along it is unknown.'
    - 'The 3D point, but only if the pixel is near the principal point.'
  answer: 1
  explain: 'Projection divides by \(Z\), so every point on the ray gives the same pixel. A depth (from stereo, a depth sensor or triangulation) picks one point on the ray.'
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
- q: 'We shrink the EuRoC images to half size (376 × 240). What happens to the intrinsics?'
  options:
    - 'Nothing: intrinsics describe the lens, not the image.'
    - '\(f_x, f_y, c_x, c_y\) all halve, and the field of view stays the same.'
    - 'Only \(c_x\) and \(c_y\) halve; the focal lengths are in millimetres and stay the same.'
  answer: 1
  explain: 'The intrinsics are in pixels, and every pixel is now twice as big. The angles, like \(\arctan(c_x / f_x)\), do not change. (The distortion coefficients of post 02 also stay the same: they live in normalized coordinates.)'
{{< /quiz >}}

**Previous:** [Post 00b: ORB-SLAM2 Tour, EuRoC, and How We Measure Error](../post00b-orb-slam2-tour-euroc-and-error/)

**Next:** [Post 01b: Rotations, SO(3) and SE(3), the Pose Math We Need](../post01b-rotations-so3-and-se3/)
