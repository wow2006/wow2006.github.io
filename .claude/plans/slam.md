# SLAM "ORB-SLAM2 from Scratch" Series — Plan (2026)

Location: `content/en/posts/slam/` · code: `assets/code/slam/<post>/` (Python scripts) · figures: `static/images/slam/<post>/` · demos: `static/demos/slam/<post>/`
Last updated: 2026-12-22

Goal: re-implement ORB-SLAM2 (stereo only, C++23) on EuRoC, block by block. Where paper and code disagree, follow the code and say so. Every block is tested on synthetic data first; every claim is backed by a measured number.

## 1. Current state

Posts 00a to 06b are published (`draft: false`) in English and Arabic (`content/ar/posts/slam/`); 04a to 06b were published on 2026-12-22. `hugo` (no drafts) and `hugo --buildDrafts` must both build clean. Every post ends with a `{{< quiz >}}`.

| Weight | File | Title | Covers | Status |
|---|---|---|---|---|
| 1 | `post00a-what-is-slam.md` | What Is SLAM? | Chicken-and-egg, poses/landmarks, sensors and scale, drift, loop closure, ORB-SLAM2 pipeline, why from scratch | published, EN + AR |
| 2 | `post00b-orb-slam2-tour-euroc-and-error.md` | ORB-SLAM2 Tour, EuRoC, Error | Tour, EuRoC dataset, the T_BS trap, ATE/RPE, timestamps and file formats | published, EN + AR |
| 3 | `post01-the-pinhole-camera.md` | The Pinhole Camera | Camera frame, normalized coords, K, pixel as ray, extrinsics, 3D demo | published, EN + AR |
| 4 | `post01b-rotations-so3-and-se3.md` | Rotations, SO(3), SE(3) | Exp map, quaternions, 6-number update, averaging demo | published, EN + AR |
| 5 | `post02-lens-distortion.md` | Lens Distortion | Radial/tangential model, EuRoC numbers, undistorting points and images | published, EN + AR |
| 6 | `post03a-stereo-rectification.md` | Stereo Rectification | Epipolar geometry, rectification, EuRoC stereo calibration | published, EN + AR |
| 7 | `post03b-depth-from-disparity.md` | Depth from Disparity | `bf/d`, error growth, close/far border | published, EN + AR |
| 8 | `post04a-orb-keypoints.md` | ORB Keypoints | FAST, image pyramid and budgets, FAST per cell, quadtree | published, EN + AR |
| 9 | `post04b-orb-descriptors.md` | ORB Descriptors | Intensity-centroid angle, rBRIEF, blur, Hamming distance | published, EN + AR |
| 10 | `post05a-stereo-row-search.md` | Stereo Matching: Row Search and Sub-Pixel | Row search (band, level, disparity range, Hamming), SAD window and parabola sub-pixel disparity, one keypoint followed through | published, EN + AR |
| 11 | `post05b-stereo-depth.md` | Stereo Matching: Median Test and Depth | SAD median test, depth per keypoint on a real frame, check against dense SGBM | published, EN + AR |
| 12 | `post06a-tracking-motion-model-and-search.md` | Tracking: Motion Model and Search by Projection | Poses, constant-velocity guess, where the points land, search by projection (window, level, right image, Hamming, one-to-one, orientation), one point followed through | published, EN + AR |
| 13 | `post06b-tracking-pose-optimization.md` | Tracking: Motion-Only BA and Outliers | Reprojection error, Gauss-Newton on SE(3), Huber, chi-square rounds, 60 steps against ground truth, keyframes and local map | published, EN + AR |

Posts 04a and 04b share one code folder, `assets/code/slam/post04/` (the scripts of posts 05 to 09 import `orb_common.py` from `../post04`, so keep the name). Their C++ excerpts live in `assets/code/slam/post04/cpp/` and are embedded with the `code` shortcode. Figures: `static/images/slam/post04/`.

Post 05 was split the same way (2026-12-22): 05a is the search and the sub-pixel refinement, 05b the median test, the real-frame run and the SGBM check. Both share `assets/code/slam/post05/` and `static/images/slam/post05/`. `stereo_demo.py` makes `stereo_depth.png` and `sad_parabola.png`; `stereo_figures.py` makes `row_search.png`, `sad_slide.png`, `parabola_idea.png` and `median_test.png`, all for the same keypoint (index 886, level 4).

Post 06 was split the same way (2026-12-22): 06a is the motion model and the search by projection, 06b the pose optimization, the 60-step run against ground truth and keyframes. Both share `assets/code/slam/post06/` and `static/images/slam/post06/`. `track_demo.py` makes `step_errors.png`; `track_figures.py` makes `prediction_offsets.png`, `search_window.png`, `orientation_hist.png` (06a) and `residual.png`, `huber.png`, `outlier_rounds.png` (06b), all for one step (timestamp 1403715563912143104 to the next frame, velocity from the frame before) and one point (keypoint 572 of the last frame, level 2). Keypoint 886 of post 05 gets no match in that step, so 06 follows another point.

## 2. Planned (from post 00a)

"Then: ORB features, stereo matching, tracking, bag of words, local mapping, relocalization and loop closing."

- 07 Bag of words (weight 14; 08 to 10 take 15 to 17)
- 08 Local mapping
- 09 Relocalization
- 10 Loop closing

Code folders `assets/code/slam/post07` to `post10` already exist; the posts do not. Post 06b (EN and AR) names posts 07, 08 and 10 as plain text marked "(coming soon)" / "(قريبًا)", including its "Next" line; turn them back into links (`../post07-bag-of-words/`, `../post08-local-mapping/`, `../post10-loop-closing/`) when those posts are published.

## 3. Open items

- [ ] **Repo links.** TODO comments in 00b, 01b (x2), 02, 03b, 05a, 05b, 06a, 06b (and AR 01): link `orb_slam2_learning` once it is public.
- [ ] **Pasted C++.** Posts 01, 01b, 02, 03b, 05a, 05b, 06a and 06b still paste fenced C++ excerpts, against the `CLAUDE.md` rule. Post 04a/04b moved theirs to `assets/code/slam/post04/cpp/`. Pick one rule for all posts.
- [ ] **EuRoC licence.** ETH Research Collection says "In Copyright - Non-Commercial Use Permitted". TODO comments in 00b, 02, 03a: confirm the blog counts as non-commercial before publishing the EuRoC-derived figures. 04a's figures (`static/images/slam/post04/`) come from the same frame and carry the same credit line.
- [x] **Arabic versions.** 00a to 06b done and published with the English ones. Wrap embedded English terms with `{{< en >}}`.
- [x] **Numbering.** Files use 00a/00b/01/01b/02/03a/03b/04a/04b/05a/05b/06a/06b with integer weights 1 to 13 in reading order (Hugo takes integer weights). Planned posts 07 to 10 take weights 14 to 17. Dates increase with reading order, one unique timestamp per post.
- [x] **03b's "Next" link** to 04a works now that 04a is published (EN and AR).
- [x] **Links to numerical-optimization post05.** EN and AR 00a and 01b link `numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/`. They were plain text marked "(coming soon)" / "(قريبًا)" while that post was a draft (`cb7443d`), and are links again since it was published (2026-12-22): EN and AR both use the relative `../../numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/`, so the Arabic posts reach the Arabic post 05 (no "(بالإنجليزية)"). On 2026-12-22 the optimization post 05 was split into 05a/05b/05c (15-minute rule); all four links now point at `../../numerical-optimization/post05a-pose-graph-residuals-and-jacobians/` (the start of the benchmark: pose graph, residual, box-plus update), and 01b's text reads "its post 05a" / "مقالها 05أ". The gauge sidenote in 00a still says "Post 05" in plain text (gauge freedom is in 05b).
- [ ] `tags` and `series: ["slam"]` are consistent across posts; keep it that way.
- [ ] **Reading time over 15 minutes.** Site rule since 2026-12-22 (`CLAUDE.md`; `layouts/partials/extra-head.html` warns at build time). Hugo `.ReadingTime`, EN/AR: 00a 27/24, 00b 23/21, 01 36/34, 01b 21/19, 02 38/36, 03a 30/29, 04a 19/18, 06a 16/15, 06b 22/20. Split each into parts (as the optimization series did), not trimmed. Not done yet.

## 4. Conventions specific to this series

- Code lives in `assets/code/slam/<post>/` and is embedded with the `code` shortcode; a missing file or region fails the build.
- Figures come from the scripts in the same folder (`static/images/slam/<post>/`).
- Do not commit `__pycache__/` (ignored in `.gitignore`).
- Technical claims about ORB-SLAM2 come from the source (`orb_slam2_learning` excerpts), not memory.
