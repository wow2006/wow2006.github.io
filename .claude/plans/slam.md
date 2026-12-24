# SLAM "ORB-SLAM2 from Scratch" Series — Plan (2026)

Location: `content/en/posts/slam/` · code: `assets/code/slam/<post>/` (Python scripts) · figures: `static/images/slam/<post>/` · demos: `static/demos/slam/<post>/`
Last updated: 2026-12-24

Goal: re-implement ORB-SLAM2 (stereo only, C++23) on EuRoC, block by block. Where paper and code disagree, follow the code and say so. Every block is tested on synthetic data first; every claim is backed by a measured number.

## 1. Current state

Posts 00a to 06b are published (`draft: false`) in English and Arabic (`content/ar/posts/slam/`); 04a to 06b were published on 2026-12-22. On 2026-12-23 the old post 01 was split into 01a/01b and the old post 01b into 01c/01d (15-minute rule), and post 01e (Lie-group Jacobians) was added between 01d and 02. `hugo` (no drafts) and `hugo --buildDrafts` must both build clean. Every post ends with a `{{< quiz >}}`.

| Weight | File | Title | Covers | Status |
|---|---|---|---|---|
| 1 | `post00a-what-is-slam.md` | What Is SLAM? | Chicken-and-egg, poses/landmarks, sensors and scale, drift, loop closure, ORB-SLAM2 pipeline, why from scratch | published, EN + AR |
| 2 | `post00b-orb-slam2-tour-euroc-and-error.md` | ORB-SLAM2 Tour, EuRoC, Error | Tour, EuRoC dataset, the T_BS trap, ATE/RPE, timestamps and file formats | published, EN + AR |
| 3 | `post01a-the-pinhole-camera.md` | The Pinhole Camera, From a 3D Point to a Pixel | Pinhole idea, camera frame, normalized coords, K with the EuRoC numbers, pixel as ray, stereo | published, EN + AR |
| 4 | `post01b-extrinsics-and-projecting-a-scene.md` | Extrinsics, Placing the Camera in the World | Extrinsics, scene demo (Z > 0, zoom vs dolly), our C++ code, a real lens is not a pinhole | published, EN + AR |
| 5 | `post01c-rotations-and-so3.md` | Rotations and SO(3) | Rotation matrix, SO(3), axis-angle, exp/log, Lie algebra, quaternions | published, EN + AR |
| 6 | `post01d-poses-se3-and-small-updates.md` | Poses, SE(3) and Small Updates | SE(3), the six-number update, averaging and rotating-frame demos, our C++ code, common mistakes | published, EN + AR |
| 7 | `post01e-derivatives-on-so3-and-se3.md` | Derivatives on SO(3) and SE(3), the Jacobians an Optimizer Needs | Left/right derivative on SO(3) and SE(3), the adjoint (J_right = J_left Ad_T), the 2x6 reprojection Jacobian for the post 01b point, finite-difference checks through exp, the wrong-side bug demo, step-size V plot | published, EN + AR |
| 8 | `post02-lens-distortion.md` | Lens Distortion | Radial/tangential model, EuRoC numbers, undistorting points and images | published, EN + AR |
| 9 | `post03a-stereo-rectification.md` | Stereo Rectification | Epipolar geometry, rectification, EuRoC stereo calibration | published, EN + AR |
| 10 | `post03b-depth-from-disparity.md` | Depth from Disparity | `bf/d`, error growth, close/far border | published, EN + AR |
| 11 | `post04a-orb-keypoints.md` | ORB Keypoints | FAST, image pyramid and budgets, FAST per cell, quadtree | published, EN + AR |
| 12 | `post04b-orb-descriptors.md` | ORB Descriptors | Intensity-centroid angle, rBRIEF, blur, Hamming distance | published, EN + AR |
| 13 | `post05a-stereo-row-search.md` | Stereo Matching: Row Search and Sub-Pixel | Row search (band, level, disparity range, Hamming), SAD window and parabola sub-pixel disparity, one keypoint followed through | published, EN + AR |
| 14 | `post05b-stereo-depth.md` | Stereo Matching: Median Test and Depth | SAD median test, depth per keypoint on a real frame, check against dense SGBM | published, EN + AR |
| 15 | `post06a-tracking-motion-model-and-search.md` | Tracking: Motion Model and Search by Projection | Poses, constant-velocity guess, where the points land, search by projection (window, level, right image, Hamming, one-to-one, orientation), one point followed through | published, EN + AR |
| 16 | `post06b-tracking-pose-optimization.md` | Tracking: Motion-Only BA and Outliers | Reprojection error, Gauss-Newton on SE(3), Huber, chi-square rounds, 60 steps against ground truth, keyframes and local map | published, EN + AR |
| 17 | `post07a-bag-of-words-vocabulary-tree.md` | Bag of Words: Visual Words and the Vocabulary Tree | Why a fingerprint, visual words, k-means with bitwise majority, vocabulary tree, own 9,991-word vocabulary, ORBvoc stats (k=10, L=6, 971,814 words), word fuzziness (17 % same word), C++ `lookup` | draft, EN + AR |
| 18 | `post07b-bag-of-words-tf-idf-and-score.md` | Bag of Words: tf-idf and the Score | tf-idf, sparse BowVector, L1 score = histogram overlap, pair scores on V1_01_easy, score against vocabulary size (100 to 971,814 words), C++ `transform` and `score` | draft, EN + AR |
| 19 | `post07c-bag-of-words-database-and-places.md` | Bag of Words: the Database and Recognising Places | Inverted file, 0.8 filter, same/near ground-truth definition, recognition table for 6 vocabularies, precision/recall, vocabulary-dependent thresholds, C++ `KeyFrameDatabase` | draft, EN + AR |
| 20 | `post07d-bag-of-words-direct-index-and-limits.md` | Bag of Words: the Direct Index and What It Cannot Do | Direct index, `SearchByBoW`, levels-up trade-off table, GT epipolar check, failure cases (near miss, wrong place), what BoW cannot do, C++ `searchByBoW` | draft, EN + AR |

Posts 01a and 01b share `assets/code/slam/post01/` and `static/images/slam/post01/` (and `static/demos/slam/post01/`); posts 01c and 01d share `assets/code/slam/post01b/` and `static/images/slam/post01b/`. Post 01e has its own `assets/code/slam/post01e/` (`jacobians.py`, `verify_jacobians.py`, `fd_step_plot.py`; they import `lie.py` from `../post01b` and `pinhole.py` from `../post01`) and `static/images/slam/post01e/fd_step_size.png`. The folder names come from before the split (old post01 and post01b); keep them. Aliases in 01a and 01c keep the old URLs `/posts/slam/post01-the-pinhole-camera/` and `/posts/slam/post01b-rotations-so3-and-se3/` working (EN and AR).

Posts 04a and 04b share one code folder, `assets/code/slam/post04/` (the scripts of posts 05 to 09 import `orb_common.py` from `../post04`, so keep the name). Their C++ excerpts live in `assets/code/slam/post04/cpp/` and are embedded with the `code` shortcode. Figures: `static/images/slam/post04/`.

Post 05 was split the same way (2026-12-22): 05a is the search and the sub-pixel refinement, 05b the median test, the real-frame run and the SGBM check. Both share `assets/code/slam/post05/` and `static/images/slam/post05/`. `stereo_demo.py` makes `stereo_depth.png` and `sad_parabola.png`; `stereo_figures.py` makes `row_search.png`, `sad_slide.png`, `parabola_idea.png` and `median_test.png`, all for the same keypoint (index 886, level 4).

Post 06 was split the same way (2026-12-22): 06a is the motion model and the search by projection, 06b the pose optimization, the 60-step run against ground truth and keyframes. Both share `assets/code/slam/post06/` and `static/images/slam/post06/`. `track_demo.py` makes `step_errors.png`; `track_figures.py` makes `prediction_offsets.png`, `search_window.png`, `orientation_hist.png` (06a) and `residual.png`, `huber.png`, `outlier_rounds.png` (06b), all for one step (timestamp 1403715563912143104 to the next frame, velocity from the frame before) and one point (keypoint 572 of the last frame, level 2). Keypoint 886 of post 05 gets no match in that step, so 06 follows another point.

Post 07 (written 2026-12-24) was split into four parts, 07a to 07d, all sharing `assets/code/slam/post07/` and `static/images/slam/post07/` (draft dates 2026-12-16T14:10 to 14:40, after 06b). Weights 17 to 20, so **posts 08 to 10 must now take weights 21 to 23**. Code: `bow.py` (k-majority, `Vocabulary.train/descend`, `bow_vector`, `score`, `Database`, ORBvoc loader), `place_common.py` (ground-truth same/near, `evaluate`), `train_vocabulary.py`, `orbvoc_stats.py`, `place_recognition.py`, `direct_index.py`, `failure_cases.py`, `word_stability.py` and the figure scripts `tree_figure.py`, `word_patches.py`, `score_figure.py`; `cache_features.py` and `seq_gt.py` (formats unchanged: posts 08 to 10 import `cache_features.load_frame` and `seq_gt.GroundTruth`). C++ excerpts in `assets/code/slam/post07/cpp/`. Feature caches and trained vocabularies live outside the repo, in WSL `~/slamcache/` (V1_02, V1_03, V2_01, V2_02 at step 10, V1_01_easy at step 2, `ORBvoc.npz`, `vocab_all_L2..L5.npz`, `vocab_otherroom.npz`); V2_03_difficult was not cached (its cam1 images are missing in the local copy). Key numbers: 849 training images, 1,002,166 descriptors; on V1_01_easy with ORBvoc the best candidate is near the query for 90 % of 239 revisit queries (recall 0.62 at precision 0.9, threshold 0.024); the direct index at 4 levels up uses 1.2 % of the brute-force comparisons.

## 2. Planned (from post 00a)

"Then: ORB features, stereo matching, tracking, bag of words, local mapping, relocalization and loop closing."

- 07 Bag of words (done as 07a to 07d, weights 17 to 20; 08 to 10 take 21 to 23)
- 08 Local mapping
- 09 Relocalization
- 10 Loop closing

Code folders `assets/code/slam/post08` to `post10` already exist; the posts do not. Post 06b (EN and AR) names posts 07, 08 and 10 as plain text marked "(coming soon)" / "(قريبًا)", including its "Next" line; when 07a to 07d are published, turn the 07 mentions into links to `../post07a-bag-of-words-vocabulary-tree/` (06b was deliberately left untouched when 07 was written), and the 08 and 10 ones when those are published. 07d (EN and AR) ends with "Post 08: Local Mapping (coming soon)" as plain text; link it when 08 exists.

## 3. Open items

- [ ] **Repo links.** TODO comments in 00b, 01b, 01c, 01d, 02, 03b, 05a, 05b, 06a, 06b (and AR 01b): link `orb_slam2_learning` once it is public.
- [ ] **Pasted C++.** Posts 01b, 01d, 02, 03b, 05a, 05b, 06a and 06b still paste fenced C++ excerpts, against the `CLAUDE.md` rule. Post 04a/04b moved theirs to `assets/code/slam/post04/cpp/`. Pick one rule for all posts.
- [ ] **EuRoC licence.** ETH Research Collection says "In Copyright - Non-Commercial Use Permitted". TODO comments in 00b, 02, 03a: confirm the blog counts as non-commercial before publishing the EuRoC-derived figures. 04a's figures (`static/images/slam/post04/`) come from the same frame and carry the same credit line.
- [x] **Arabic versions.** 00a to 06b done and published with the English ones. Wrap embedded English terms with `{{< en >}}`.
- [x] **Numbering.** Files use 00a/00b/01a/01b/01c/01d/01e/02/03a/03b/04a/04b/05a/05b/06a/06b with integer weights 1 to 16 in reading order (Hugo takes integer weights). Planned posts 07 to 10 take weights 17 to 20. Dates increase with reading order, one unique timestamp per post.
- [x] **03b's "Next" link** to 04a works now that 04a is published (EN and AR).
- [x] **Links to numerical-optimization post05.** EN and AR 00a and 01b (now 01d) link `numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/`. They were plain text marked "(coming soon)" / "(قريبًا)" while that post was a draft (`cb7443d`), and are links again since it was published (2026-12-22): EN and AR both use the relative `../../numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/`, so the Arabic posts reach the Arabic post 05 (no "(بالإنجليزية)"). On 2026-12-22 the optimization post 05 was split into 05a/05b/05c (15-minute rule); all four links now point at `../../numerical-optimization/post05a-pose-graph-residuals-and-jacobians/` (the start of the benchmark: pose graph, residual, box-plus update), and 01d's text (formerly 01b) reads "its post 05a" / "مقالها 05أ". The gauge sidenote in 00a still says "Post 05" in plain text (gauge freedom is in 05b).
- [ ] **Post 07 open points.** Not verified: what data the shipped `ORBvoc.txt` was trained on (the ORB-SLAM paper only says "a large set of images"); why 90,608 of its words have weight 0; the DBoW2 T-RO 2012 paper (only the source code was read); that the C++ and the Python bag-of-words vectors agree on a real frame (not compared). The epipolar check of 07d uses ground-truth poses with a 5 px tolerance (2 px rejected good matches; the cause, calibration or timing, was not isolated). Possible issue in the C++ repo: `kBowNnRatio = 0.6` in `src/features/bow_matching.hpp` has a comment saying the original uses 0.6 for relocalization and loop closing, but the original passes 0.75 (our tracker does pass 0.75); the 07d text says so. The test vocabularies were trained partly in the room of the test sequence (07c shows the effect). `<!-- TODO(author) -->` repo-link comments are in each part's C++ section.
- [ ] `tags` and `series: ["slam"]` are consistent across posts; keep it that way.
- [ ] **Reading time over 15 minutes.** Site rule since 2026-12-22 (`CLAUDE.md`; `layouts/partials/extra-head.html` warns at build time). Hugo `.ReadingTime`, EN/AR: 00a 27/24, 00b 23/21, 02 38/36, 03a 30/29, 04a 19/18, 06a 16/15, 06b 22/20. Post 07a to 07d read 15/12, 13/11, 14/12, 15/13 (EN/AR), at the limit: any addition needs an equal cut. Split each into parts (as the optimization series did), not trimmed. Done for 01 and 01b (now 01a to 01d, 2026-12-23); the others are not done yet. Post 01e (added 2026-12-23) reads 15/14 (EN/AR), at the limit: any addition to it needs an equal cut.

## 4. Conventions specific to this series

- Code lives in `assets/code/slam/<post>/` and is embedded with the `code` shortcode; a missing file or region fails the build.
- Figures come from the scripts in the same folder (`static/images/slam/<post>/`).
- Do not commit `__pycache__/` (ignored in `.gitignore`).
- Technical claims about ORB-SLAM2 come from the source (`orb_slam2_learning` excerpts), not memory.
