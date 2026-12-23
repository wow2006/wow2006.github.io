---
title: "Post 01a: The Pinhole Camera, From a 3D Point to a Pixel"
date: 2026-12-14T11:00:00+03:00
weight: 3
aliases:
  - /posts/slam/post01-the-pinhole-camera/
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

This post and the next one build that function from scratch: the **pinhole camera**. This part starts with a box with a hole in it and ends with a pixel as a ray, using the real calibration of the EuRoC MAV dataset that [post 00b](../post00b-orb-slam2-tour-euroc-and-error/) introduced. [Post 01b](../post01b-extrinsics-and-projecting-a-scene/) adds the camera pose, projects a whole scene, and shows the C++ code that does the same thing.

All code is plain Python with NumPy, Matplotlib and OpenCV. Numbers come from running these scripts or from the EuRoC calibration files.

## What We Will Learn

* Why a tiny hole makes an image, and how similar triangles give \(x = f X / Z\).
* The camera frame of OpenCV and ORB-SLAM2: x right, y down, z forward.
* What normalized coordinates are, and why the series uses them.
* What the intrinsic matrix \(K\) holds, and the field of view of EuRoC `cam0`: 78.68 by 55.37 degrees.
* Why a pixel gives a ray, not a point, and how a second camera brings the depth back.

## Table of Contents

1. The Pinhole Idea.
2. The Camera Frame.
3. Normalized Coordinates.
4. Intrinsics: The Matrix K.
5. Going Back: A Pixel Is a Ray.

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

One detail. The image on the back wall is **upside down** and left-right swapped: a 180 degree turn of the picture, not a mirror image. So we use a **virtual image plane** at the same distance \(f\) *in front* of the hole. The picture is upright, and the signs in the formula stay simple. Every SLAM code uses this virtual plane, and so do we.

## 2. The Camera Frame

We need axes to write \(X\), \(Y\) and \(Z\). The **camera frame** has its origin at the pinhole, the *camera center*. OpenCV and ORB-SLAM2 use:

* **x points right** in the image,
* **y points down** in the image,
* **z points forward**, along the optical axis, into the scene.

<img src="/images/slam/post01/camera_frame.svg" alt="Oblique 3D sketch: the camera center with x pointing right, y pointing down and z pointing forward through the middle of a blue image plane; the z axis pierces the plane at the principal point (cx, cy); pixel axes u and v start at pixel (0, 0) in the top-left corner of the plane; an orange dashed ray from the camera center to a point P = (X, Y, Z) crosses the plane at (x, y, 1) = (X/Z, Y/Z, 1)" class="center">

*The camera frame. The image plane is drawn at \(Z = 1\), the size of the EuRoC image in normalized coordinates (section 4). Pixels count from the top-left corner: u to the right, v down.*

This is a right-handed frame: x cross y gives z.{{< sidenote >}}*Right-handed*: point the fingers of your right hand along x and curl them toward y; your thumb points along z.{{< /sidenote >}} "y down" looks odd if you come from OpenGL, but it matches the pixels: rows count from the top, so v grows downward. No sign flips anywhere. Points in front have \(Z > 0\). [Post 01b, section 2](../post01b-extrinsics-and-projecting-a-scene/#2-demo-projecting-a-scene) covers \(Z \le 0\).

<iframe src="/demos/slam/post01/pinhole3d.html" title="3D pinhole and camera frame" style="width:100%;height:520px;border:0" loading="lazy"></iframe>

*Interactive 3D view: move the point and watch its ray, its projection on the image plane and the pixel readout. Needs internet access to load Three.js.*

## 3. Normalized Coordinates

Set \(f = 1\) in the formula from section 1:

$$
x = \frac{X}{Z}, \qquad y = \frac{Y}{Z}.
$$

These are the **normalized coordinates**: where the ray crosses a plane at distance 1 in front of the camera. They have no unit and know nothing about the sensor. \(x\) is the tangent of the sideways angle: \(x = 1\) is 45 degrees to the right.

We like them for three reasons:

* **They are camera-independent.** Two cameras at the same pose but with different lenses or sensors give the same \((x, y)\) for the same point.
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

EuRoC writes \(f_u, f_v, c_u, c_v\); that is our \(f_x, f_y, c_x, c_y\). In normalized coordinates: the left edge is at \(x = (0 - c_x)/f_x\), the right edge at \(x = (W - c_x)/f_x\).{{< sidenote >}}We treat the image as spanning \(u = 0\) to \(W\), the outer edges of the pixels. OpenCV puts pixel centers at whole numbers (that is why the script's image center is \((W-1)/2 = 375.5\)), so its edges are at \(-0.5\) and \(W - 0.5\). That changes each angle by less than 0.1 degree.{{< /sidenote >}} The principal point is off-center, so we take the two halves separately:

{{< code file="slam/post01/euroc_intrinsics.py" region="fov" title="Field of view from K" >}}

The shared camera model: [`pinhole.py`](https://github.com/wow2006/wow2006.github.io/blob/main/assets/code/slam/post01/pinhole.py).

Full intrinsics script: [`euroc_intrinsics.py`](https://github.com/wow2006/wow2006.github.io/blob/main/assets/code/slam/post01/euroc_intrinsics.py).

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

Full unprojection script: [`unproject.py`](https://github.com/wow2006/wow2006.github.io/blob/main/assets/code/slam/post01/unproject.py).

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

So far, every point was given in the camera frame. [Post 01b](../post01b-extrinsics-and-projecting-a-scene/) starts from points in the world.

## Key Takeaways

* A pinhole camera divides by depth: \(x = X/Z\), \(y = Y/Z\). Then \(K\) scales by \(f_x, f_y\) and shifts by \((c_x, c_y)\): \(u = f_x x + c_x\), \(v = f_y y + c_y\).
* The camera frame of OpenCV and ORB-SLAM2 is x right, y down, z forward. Points in front have \(Z > 0\).
* EuRoC `cam0`: 752 × 480, \(f_x = 458.654\), \(f_y = 457.296\), \((c_x, c_y) = (367.215, 248.375)\): a 78.68 by 55.37 degree pinhole field of view, with the principal point 8.3 px and 8.9 px off-center.
* A pixel gives a ray. Only a known depth gives a point. A second camera 0.1101 m to the right turns depth into disparity: \(Z = bf / d\).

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
- q: 'We shrink the EuRoC images to half size (376 × 240). What happens to the intrinsics?'
  options:
    - 'Nothing: intrinsics describe the lens, not the image.'
    - '\(f_x, f_y, c_x, c_y\) all halve, and the field of view stays the same.'
    - 'Only \(c_x\) and \(c_y\) halve; the focal lengths are in millimetres and stay the same.'
  answer: 1
  explain: 'The intrinsics are in pixels, and every pixel is now twice as big. The angles, like \(\arctan(c_x / f_x)\), do not change. Exactly, with pixel centers at whole numbers as in OpenCV, \(c_x\) becomes \((c_x + 0.5)/2 - 0.5\), a quarter pixel less than \(c_x/2\). This quarter pixel matters when you scale coordinates between pyramid levels. (The distortion coefficients of post 02 also stay the same: they live in normalized coordinates.)'
{{< /quiz >}}

**Previous:** [Post 00b: ORB-SLAM2 Tour, EuRoC, and How We Measure Error](../post00b-orb-slam2-tour-euroc-and-error/)

**Next:** [Post 01b: Extrinsics, Placing the Camera in the World](../post01b-extrinsics-and-projecting-a-scene/)
