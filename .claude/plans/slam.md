# SLAM "ORB-SLAM2 from Scratch" Series — Plan (2026)

Location: `content/en/posts/slam/` · code: `assets/code/slam/<post>/` (Python scripts) · figures: `static/images/slam/<post>/` · demos: `static/demos/slam/<post>/`
Last updated: 2026-12-20

Goal: re-implement ORB-SLAM2 (stereo only, C++23) on EuRoC, block by block. Where paper and code disagree, follow the code and say so. Every block is tested on synthetic data first; every claim is backed by a measured number.

## 1. Current state

Posts 00a to 03b are published (`draft: false`) in English and Arabic (`content/ar/posts/slam/`). Posts 04a to 06 are `draft: true`; 04a and 04b have Arabic drafts, 05 and 06 are English only. `hugo --buildDrafts` must build clean. Every post ends with a `{{< quiz >}}`.

| Weight | File | Title | Covers | Status |
|---|---|---|---|---|
| 1 | `post00a-what-is-slam.md` | What Is SLAM? | Chicken-and-egg, poses/landmarks, sensors and scale, drift, loop closure, ORB-SLAM2 pipeline, why from scratch | published, EN + AR |
| 2 | `post00b-orb-slam2-tour-euroc-and-error.md` | ORB-SLAM2 Tour, EuRoC, Error | Tour, EuRoC dataset, the T_BS trap, ATE/RPE, timestamps and file formats | published, EN + AR |
| 3 | `post01-the-pinhole-camera.md` | The Pinhole Camera | Camera frame, normalized coords, K, pixel as ray, extrinsics, 3D demo | published, EN + AR |
| 4 | `post01b-rotations-so3-and-se3.md` | Rotations, SO(3), SE(3) | Exp map, quaternions, 6-number update, averaging demo | published, EN + AR |
| 5 | `post02-lens-distortion.md` | Lens Distortion | Radial/tangential model, EuRoC numbers, undistorting points and images | published, EN + AR |
| 6 | `post03a-stereo-rectification.md` | Stereo Rectification | Epipolar geometry, rectification, EuRoC stereo calibration | published, EN + AR |
| 7 | `post03b-depth-from-disparity.md` | Depth from Disparity | `bf/d`, error growth, close/far border | published, EN + AR |
| 8 | `post04a-orb-keypoints.md` | ORB Keypoints | FAST, image pyramid and budgets, FAST per cell, quadtree | draft, EN + AR |
| 9 | `post04b-orb-descriptors.md` | ORB Descriptors | Intensity-centroid angle, rBRIEF, blur, Hamming distance | draft, EN + AR |
| 10 | `post05-stereo-matching.md` | Stereo Matching | Row search, SAD and parabola sub-pixel disparity, median test, depth per keypoint | draft, EN |
| 11 | `post06-tracking-and-pose-optimization.md` | Tracking | Constant-velocity guess, search by projection, motion-only BA, keyframes | draft, EN |

Posts 04a and 04b share one code folder, `assets/code/slam/post04/` (the scripts of posts 05 to 09 import `orb_common.py` from `../post04`, so keep the name). Their C++ excerpts live in `assets/code/slam/post04/cpp/` and are embedded with the `code` shortcode. Figures: `static/images/slam/post04/`.

## 2. Planned (from post 00a)

"Then: ORB features, stereo matching, tracking, bag of words, local mapping, relocalization and loop closing."

- 07 Bag of words
- 08 Local mapping
- 09 Relocalization
- 10 Loop closing

Code folders `assets/code/slam/post07` to `post10` already exist; the posts do not. Post 06 already links `../post07-bag-of-words/`.

## 3. Open items

- [ ] **Repo links.** TODO comments in 00b, 01b (x2), 02, 03b, 05, 06 (and AR 01): link `orb_slam2_learning` once it is public.
- [ ] **Pasted C++.** Posts 01, 01b, 02, 03b, 05 and 06 still paste fenced C++ excerpts, against the `CLAUDE.md` rule. Post 04a/04b moved theirs to `assets/code/slam/post04/cpp/`. Pick one rule for all posts.
- [ ] **EuRoC licence.** ETH Research Collection says "In Copyright - Non-Commercial Use Permitted". TODO comments in 00b, 02, 03a: confirm the blog counts as non-commercial before publishing the EuRoC-derived figures. 04a's figures (`static/images/slam/post04/`) come from the same frame and carry the same credit line.
- [ ] **Arabic versions.** 00a to 03b done. 04a and 04b have Arabic drafts (`draft: true`); publish them with the English ones. Mirror 05 and 06 when they are published; wrap embedded English terms with `{{< en >}}`. AR 03b's "Next" now links the Arabic `../post04a-orb-keypoints/`, a draft, so it is dead on the live site until AR 04a is published (same as the EN 03b item below). AR 04b's "Next" links the English post 05 with "(بالإنجليزية)"; switch it when AR 05 exists.
- [x] **Numbering.** Files use 00a/00b/01/01b/02/03a/03b/04a/04b/05/06 with integer weights 1 to 11 in reading order (Hugo takes integer weights). Planned posts 07 to 10 take weights 12 to 15. Dates increase with reading order, one unique timestamp per post.
- [ ] **03b's "Next" link** points to 04a, which is still a draft, so the link is dead on the live site until 04a is published.
- [ ] `tags` and `series: ["slam"]` are consistent across posts; keep it that way.

## 4. Conventions specific to this series

- Code lives in `assets/code/slam/<post>/` and is embedded with the `code` shortcode; a missing file or region fails the build.
- Figures come from the scripts in the same folder (`static/images/slam/<post>/`).
- Do not commit `__pycache__/` (ignored in `.gitignore`).
- Technical claims about ORB-SLAM2 come from the source (`orb_slam2_learning` excerpts), not memory.
