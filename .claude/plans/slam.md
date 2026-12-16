# SLAM "ORB-SLAM2 from Scratch" Series — Plan (2026)

Location: `content/en/posts/slam/` · code: `assets/code/slam/<post>/` (Python scripts) · figures: `static/images/slam/<post>/` · demos: `static/demos/slam/<post>/`
Last updated: 2026-12-16

Goal: re-implement ORB-SLAM2 (stereo only, C++23) on EuRoC, block by block. Where paper and code disagree, follow the code and say so. Every block is tested on synthetic data first; every claim is backed by a measured number.

## 1. Current state

All posts are `draft: true`, English only, and `hugo --buildDrafts` builds clean. Every post ends with a `{{< quiz >}}`.

| Weight | File | Title | Covers |
|---|---|---|---|
| 1 | `post00a-what-is-slam.md` | What Is SLAM? | Chicken-and-egg, poses/landmarks, sensors and scale, drift, loop closure, ORB-SLAM2 pipeline, why from scratch |
| 2 | `post00b-orb-slam2-tour-euroc-and-error.md` | ORB-SLAM2 Tour, EuRoC, Error | Tour, EuRoC dataset, the T_BS trap, ATE/RPE, timestamps and file formats |
| 3 | `post01-the-pinhole-camera.md` | The Pinhole Camera | Camera frame, normalized coords, K, pixel as ray, extrinsics, 3D demo |
| 3.5 | `post01b-rotations-so3-and-se3.md` | Rotations, SO(3), SE(3) | Exp map, quaternions, 6-number update, averaging demo |
| 4 | `post02-lens-distortion.md` | Lens Distortion | Radial/tangential model, EuRoC numbers, undistorting points and images |
| 5 | `post03a-stereo-rectification.md` | Stereo Rectification | Epipolar geometry, rectification, EuRoC stereo calibration |
| 6 | `post03b-depth-from-disparity.md` | Depth from Disparity | `bf/d`, error growth, close/far border |

## 2. Planned (from post 00a)

"Then: ORB features, stereo matching, tracking, bag of words, local mapping, relocalization and loop closing."

- **04 ORB features** (03b already links `../post04-orb-features/`)
- 05 Stereo matching
- 06 Tracking
- 07 Bag of words
- 08 Local mapping
- 09 Relocalization
- 10 Loop closing

Order and split are provisional; revise when each post is scoped.

## 3. Open items

- [ ] **Repo links.** TODO comments in 00b, 01, 01b (x2), 02, 03b: link `orb_slam2_learning` once it is public.
- [ ] **EuRoC licence.** ETH Research Collection says "In Copyright - Non-Commercial Use Permitted". TODO comments in 00b, 02, 03a: confirm the blog counts as non-commercial before publishing the EuRoC-derived figures.
- [ ] **Arabic versions.** None yet (`content/ar/posts/slam/`). Mirror the English posts; wrap embedded English terms with `{{< en >}}`.
- [ ] **Numbering.** Files use 00a/00b/01/01b/02/03a/03b with weights 1/2/3/3.5/4/5/6. Renumbering means filenames, weights, and every "Next" link.
- [ ] **Post 04** does not exist, so 03b's "Next" link is dead.
- [ ] `tags` and `series: ["slam"]` are consistent across posts; keep it that way.

## 4. Conventions specific to this series

- Code lives in `assets/code/slam/<post>/` and is embedded with the `code` shortcode; a missing file or region fails the build.
- Figures come from the scripts in the same folder (`static/images/slam/<post>/`).
- Do not commit `__pycache__/` (ignored in `.gitignore`).
- Technical claims about ORB-SLAM2 come from the source (`orb_slam2_learning` excerpts), not memory.
