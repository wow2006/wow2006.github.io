---
title: "Post 03b: Depth from Disparity, bf / d and the Close Points Rule"
date: 2026-12-15T10:00:00+03:00
weight: 20
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - computer-vision
  - stereo
  - depth
  - orb-slam2
  - python
  - cpp
---

In posts [03a](../post03a-stereo-rectification/) to [03a4](../post03a4-rectifying-a-real-pair/) we rectified the pair. After that, the match of every left pixel lies on the same row of the right image, so the search becomes a walk along one row, and what remains to measure is the horizontal shift between the two matches. That shift, the disparity, is the only thing we need from the pair to get a depth. Here we turn it into depth in metres, check how fast the error grows with distance, and look at the close/far border that ORB-SLAM2 uses. Every number comes from running the Python scripts, or from the EuRoC.yaml file where we say so.

## What We Will Learn

* Why depth is \(bf / d\), and the value of `bf` for EuRoC: 48.0208 px·m with our rectification, 47.9064 with the settings file.
* Why the depth error grows with \(Z^2\), and what one pixel of disparity costs at 1 m, 10 m and 20 m.
* Where ORB-SLAM2 draws the line between close and far points: 3.853 m for EuRoC, with `ThDepth = 35` in the settings file and 40 in the paper text.
* Our own C++ depth code, and the bugs that most often break stereo depth.

---

## 1. Depth from Disparity

In a rectified pair, both cameras have the same \(K_{\text{new}}\) (focal length \(f\), principal point \(c_x, c_y\)), look the same way, and the right one sits \(b\) to the right of the left one. Seen from above:

<img src="/images/slam/post03/disparity.svg" alt="Top-down sketch: left and right camera on a horizontal baseline b, image planes drawn at distance f in front of them, a point X at depth Z, and rays from X to both cameras; u_L and u_R mark where the rays cross the image planes, measured from each optical axis" class="center">

*Similar triangles: the farther the point, the closer its two image positions.*

A point at \((X, Y, Z)\) in left-camera coordinates is at \((X - b, Y, Z)\) in right-camera coordinates. Project both with the pinhole model of post 01a:

$$
u_L = f \frac{X}{Z} + c_x, \qquad u_R = f \frac{X - b}{Z} + c_x .
$$

Subtract, and \(X\) and \(c_x\) cancel:

$$
d = u_L - u_R = \frac{f\, b}{Z} \qquad\Longleftrightarrow\qquad Z = \frac{f\, b}{d}.
$$

\(c_x\) cancels only because it is the same in both images: that is what `CALIB_ZERO_DISPARITY` is for. ORB-SLAM2 keeps the product \(f b\) as one number, `bf` (`Camera.bf` in the settings file). In [`Frame::ComputeStereoMatches`](https://github.com/raulmur/ORB_SLAM2/blob/master/src/Frame.cc), the depth is one line: `mvDepth[iL]=mbf/disparity;`. For EuRoC, `bf` is 48.0208 px·m with our rectification and 47.9064 with the settings file.

{{< code file="slam/post03/depth_disparity.py" region="depth" title="Depth and its error" >}}

**How good is that depth?** The disparity comes from pixel positions, so it has an error of about a pixel, or a fraction with subpixel refinement.{{< sidenote >}}ORB-SLAM2 refines the right coordinate below one pixel by *patch correlation*: it slides a small window along the row and fits a parabola to the best scores. Post 05 covers stereo matching.{{< /sidenote >}} How much does an error \(\delta d\) move the depth? Take the derivative of \(Z = bf/d\):

$$
\left|\frac{\partial Z}{\partial d}\right| = \frac{bf}{d^2} = \frac{Z^2}{bf}
\qquad\Longrightarrow\qquad
\delta Z \approx \frac{Z^2}{bf}\, \delta d .
$$

The error grows with the **square** of the depth. Twice as far, four times the error.

{{< code file="slam/post03/depth_disparity.py" region="close" title="The close/far border" >}}

{{< code file="slam/post03/depth_disparity.py" title="Full depth script" >}}

```bash
python3 depth_disparity.py $EUROC/V1_02_medium/mav0 1403715563912143104 .
```

```text
f = 436.2443 px, b = 0.110078 m, bf = 48.0208 px*m
   Z [m]   disparity [px]   depth error for 1 px   for 0.25 px
    0.50        96.04            0.005 m         0.001 m
    1.00        48.02            0.021 m         0.005 m
    2.00        24.01            0.083 m         0.021 m
    3.85        12.46            0.309 m         0.077 m
    5.00         9.60            0.521 m         0.130 m
   10.00         4.80            2.082 m         0.521 m
   20.00         2.40            8.330 m         2.082 m
exact check at Z = 10 m: bf/(d - 1) - bf/d = 2.630 m (the slope rule gives 2.082 m)

ThDepth = 35 baselines -> close/far border at 3.853 m (disparity 12.46 px = f / 35)
paper value 40 baselines -> 4.403 m (disparity 10.91 px)
smallest allowed depth in ORB-SLAM2's stereo search: b = 0.110 m (largest disparity f = 436.2 px)

real matches in this frame: 158, disparity 11.1 to 24.1 px, depth 1.99 to 4.32 m, median 2.73 m
close (Z < 3.85 m): 147, far: 11

saved depth_disparity.png
```

![Left: depth versus disparity, a hyperbola falling steeply below 10 px of disparity, with the matches of this frame on it between about 11 and 24 px, and a dashed line at 3.85 m. Right: depth error versus depth for a disparity error of 1 px and 0.25 px, both parabolas, reaching about 8.3 m and 2.1 m at 20 m, with a dashed line at 3.85 m](/images/slam/post03/depth_disparity.png)

*Left: \(Z = bf/d\), with the 158 matches of our frame. Right: the depth error for a 1 px and a 0.25 px disparity error.*

The table says it plainly:

* **At 1 m, a full pixel of disparity error costs 2.1 cm.** At 2 m, 8.3 cm.
* **At 10 m, the same pixel costs 2.08 m**, and the slope rule is even too kind: the exact error for \(d - 1\) is 2.63 m. At 20 m (disparity 2.4 px), a pixel is 8.33 m.
* **Subpixel accuracy helps a lot but does not change the shape**: 0.25 px divides every error by 4, and it still grows with \(Z^2\).

**Close and far points.** ORB-SLAM2 turns this into a rule. The paper (section III-A) calls a stereo keypoint **close** if its depth is less than 40 times the baseline, and **far** otherwise. Close points have a reliable depth and can be made into map points from a single frame; they give scale and translation. Far points give accurate rotation, but are made into map points only when several views support them. The settings file (`EuRoC.yaml`) sets **`ThDepth = 35`**, not 40, and [`Tracking.cc`](https://github.com/raulmur/ORB_SLAM2/blob/master/src/Tracking.cc) reads it and computes `mThDepth = mbf*(float)fSettings["ThDepth"]/fx;`, that is \(35\, b\). Two places use it:

* **New keyframes and map points.** Stereo points are sorted by depth, and points closer than `mThDepth` become map points; beyond it, only until there are 100.
* **The keyframe decision.** `NeedNewKeyFrame` counts the close points (`mvDepth[i]>0 && mvDepth[i]<mThDepth`) that are tracked and not tracked. When too few close points are tracked, a new keyframe brings fresh ones.

For EuRoC, the border is \(35 \times 0.110078 = 3.853\) m, at a disparity of 12.46 px. With the paper's 40, it would be 4.403 m. At the border, one pixel of disparity error is 0.309 m of depth, about 8 %. Note that the border in *pixels* is just \(f / 35\): it does not depend on the baseline at all.

In our frame, the room is close: disparities from 11.1 to 24.1 px, depths from 1.99 to 4.32 m (median 2.73 m). 147 of the 158 matches are close, 11 are far.

The same code also sets the other end of the range. `ComputeStereoMatches` searches disparities from 0 to `mbf/minZ`, with `minZ = mb`, the baseline. Points closer than one baseline (0.110 m) are not searched at all, so the right-image search window is at most \(f = 436.2\) px wide. A disparity that comes out at 0 or below after refinement is set to 0.01 px: a point very far away, not an error.

## 2. In Our C++ Code

Our re-implementation follows ORB-SLAM2's EuRoC setup: it reads the rectification from the settings file and does not call `stereoRectify`. Here are a few short excerpts from our own C++23 code. Post 02e showed how the rectifier builds its maps from `K`, `D`, `R` and the left 3 × 3 block of `P`. The `R` and `P` come straight from `LEFT.*` and `RIGHT.*`:

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/core/config.cpp, src/core/stereo_camera.cpp, src/map/frame.cpp and src/features/stereo_matching.cpp. -->

```cpp
// core/config.cpp, read_side(): one camera of the pair, prefix "LEFT" or "RIGHT"
side.K = to_eigen<3, 3>(reader.matrix(prefix + ".K", 3, 3));
side.R = to_eigen<3, 3>(reader.matrix(prefix + ".R", 3, 3));
side.P = to_eigen<3, 4>(reader.matrix(prefix + ".P", 3, 4));
```

The rectified camera is a plain struct with `fx`, `fy`, `cx`, `cy` and `bf`. Depth is section 1 in one line, plus a guard:

```cpp
// core/stereo_camera.cpp
std::optional<double> StereoCamera::depth(double disparity) const noexcept {
  // Written as a positive test so that NaN is rejected too.
  if (!(disparity > 0.0)) {
    return std::nullopt;
  }
  return bf / disparity;
}
```

The close/far border is set per frame from the settings factor, and the stereo search uses the same disparity range as ORB-SLAM2:

```cpp
// map/frame.cpp, buildFrame()
frame.thDepth = params.thDepthFactor * camera.baseline();

// features/stereo_matching.cpp
// Disparity range: from 0 (infinitely far) to bf / minDepth with minDepth = baseline.
const float minDisparity = 0.0F;
const auto maxDisparity = static_cast<float>(camera.bf / camera.baseline());
```

So for the C++ code, `bf` is 47.9064 and \(f\) is 435.2047, both from `EuRoC.yaml`, and the border is still 3.853 m: it depends only on the baseline, which is the same in both versions.

One honest limit of this post: the Python measurement in post 03a4 (section 1) checks **OpenCV's** rectification computed from the same calibration, in Python. The "EuRoC.yaml R and P" line uses the same inputs and the same OpenCV function as our C++ rectifier, but it is not the output of our C++ code. Checking that output directly is a job for the C++ tests.

## 3. Common Bugs

Stereo bugs often give images that look fine and depths that are quietly wrong. Check these first.

**1. Swapping left and right.** In EuRoC, `cam0` is left and `cam1` is right. Swap them, and every disparity \(u_L - u_R\) turns negative, so every depth is negative or rejected. A quick test: in a rectified pair, almost all matches must have \(u_L > u_R\). Ours had 0 out of 158 the other way.

**2. The wrong direction of the relative transform.** `stereoRectify` wants \(x_{\text{right}} = R\, x_{\text{left}} + T\), which is \(T_{c_1 c_0} = T_{B c_1}^{-1} T_{B c_0}\). Its translation must point to the *negative* \(x\) side, \((-0.110, 0, 0)\) m. With the inverse, OpenCV happily returns a rectification, but with `P2[0, 3] = +46.5081`, so `bf` is negative:

```text
bug, inverse transform: P2[0, 3] = +46.5081, so bf = -46.5081
```

**3. Using the raw \(K\) after rectification.** The rectified images have their own camera matrix, the left 3 × 3 block of \(P_1\). Projection, unprojection and `bf` must all use it. Mixing in the raw \(f_x = 458.654\) with our rectified images makes every depth 5.14 % too large, and every unprojected point lands in the wrong direction:

```text
bug, raw fx instead of the rectified f: bf = 50.4876, every depth +5.14 %
```

**4. The wrong image size.** OpenCV sizes are `(width, height)`; NumPy shapes are `(height, width)`. Pass `img.shape` to `stereoRectify`, and you get a valid-looking but wrong camera:

```text
bug, size given as (height, width): f = 420.0806, cx = 422.1916, cy = 196.3472
```

The same rule as in post 02e holds: the maps are built for one size. Scale the images and you must scale \(K\), rectify again and rebuild the maps.

**5. The sign of the disparity.** With `CALIB_ZERO_DISPARITY`, \(d = u_L - u_R\) is positive for every point in front of the cameras, and \(u_R = u_L - bf / Z\). So the search for a match in the right image goes to the **left** of \(u_L\), from \(u_L - d_{\max}\) to \(u_L\). Search to the right, or compute \(u_R - u_L\), and nothing matches, or worse, wrong things match. Without the flag, the two principal points differ (354.96 and 373.93 px in our run). The disparity is then off by a constant, about 19 px, so \(bf / d\) is wrong in a way that is not constant: the error is worst for far points, where \(d\) is small.

The bug lines in this section come from the `rectify_calib.py` run in post 03a3 (section 1).

## Key Takeaways

* Depth is \(Z = bf / d\). For EuRoC, `bf` is 48.0208 (ours) or 47.9064 (`EuRoC.yaml`). The depth error grows with \(Z^2\): 2.1 cm per pixel at 1 m, 2.08 m per pixel at 10 m.
* ORB-SLAM2 treats points closer than `ThDepth` = 35 baselines as close (the paper says 40): 3.853 m for EuRoC, at a disparity of 12.46 px.
* Keep it consistent: the camera matrix and `bf` used for depth must come from the same `P` that built the maps.

{{< quiz >}}
- q: 'A stereo point is at 10 m in EuRoC (\(bf \approx 48\)). Its disparity is off by 1 px. About how wrong is its depth?'
  options:
    - 'About 2 cm, like at 1 m.'
    - 'About 20 cm: the error grows linearly with depth.'
    - 'About 2 m: the error grows with \(Z^2\).'
  answer: 2
  explain: '\(\delta Z \approx Z^2 \delta d / bf = 100 / 48 \approx 2.08\) m. The exact value for \(d - 1\) is even larger, 2.63 m. That is why far points are not trusted for depth.'
- q: 'Where does ORB-SLAM2 put the border between close and far stereo points?'
  options:
    - 'At 35 times the baseline in the settings file (40 in the paper text): 3.853 m for EuRoC.'
    - 'At 40 times the baseline in the code: 4.403 m for EuRoC.'
    - 'At a fixed 5 m for every camera.'
  answer: 0
  explain: '`Tracking.cc` computes `mThDepth = mbf*ThDepth/fx`, and `EuRoC.yaml` sets `ThDepth: 35`. The paper text says 40. In pixels, the border is \(f / 35 = 12.46\) px of disparity.'
{{< /quiz >}}

**Previous:** [Post 03a4: Rectifying a Real EuRoC Pair, Measured](../post03a4-rectifying-a-real-pair/)

**Next:** [Post 04a: ORB Keypoints, FAST, the Pyramid and the Cell Grid](../post04a-orb-keypoints/)
