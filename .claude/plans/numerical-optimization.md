# Numerical Optimization "Least Squares from Scratch" Series — Plan (2026)

Location: `content/en/posts/numerical-optimization/` (AR: `content/ar/posts/numerical-optimization/`) · code: `assets/code/optimization/<post>/` (Python scripts; note the folder is `optimization`, not `numerical-optimization`) · figures: `static/images/numerical-optimization/<post>/` · tools: `static/tools/line-fit-explorer/`, `static/tools/range-only-explorer/`
Last updated: 2026-12-24

Goal: least squares from the problem statement to a 2D pose-graph benchmark: the cost, weights and constraints, the linear case (normal equations), linearization, then three iterative methods (Gradient Descent, Gauss-Newton, Levenberg-Marquardt) compared on one pose graph. The SLAM series (`slam.md`) builds on it.

## 1. Current state

All 14 posts (00a to 05c) are published (no `draft` key) in English and Arabic, each with a quiz. Posts 02 to 05 (EN + AR) were published on 2026-12-22; the same day, to meet the 15-minute reading-time rule (section 4), 00b, 02, 03, 04 and 05 were split into parts (00b/00c, 02a/02b, 03a/03b, 04a/04b, 05a/05b/05c). `hugo` (no drafts) and `hugo --buildDrafts` must both build clean.

Min = Hugo `.ReadingTime`, measured 2026-12-24 with `hugo --buildDrafts` while the review edits were still landing, so approximate (±1).

| # | File | Title | EN | AR | Weight | Min (EN/AR) | Code folder |
|---|---|---|---|---|---|---|---|
| 00a | `post00a-the-least-squares-problem.md` | The Least-Squares Problem, Words and Cost | published | published | 1 | 14/13 | `optimization/post00/` |
| 00b | `post00b-weights-and-constraints.md` | Weights and Constraints | published | published | 2 | 8/7 | `optimization/post00/` |
| 00c | `post00c-a-first-fit-and-notation.md` | A First Fit and the Series Notation | published | published | 3 | 11/10 | `optimization/post00/` |
| 01a | `post01a-linear-least-squares.md` | Linear Least Squares and the Normal Equations | published | published | 4 | 13/12 | `optimization/post01/` |
| 01b | `post01b-nonlinear-least-squares.md` | Nonlinear Least Squares and Linearization | published | published | 5 | 11/10 | `optimization/post01/` |
| 02a | `post02a-gradient-descent.md` | Gradient Descent and the Line Search | published | published | 6 | 10/9 | `optimization/post02/` |
| 02b | `post02b-why-gradient-descent-zig-zags.md` | Why Gradient Descent Zig-Zags | published | published | 7 | 11/10 | `optimization/post02/` |
| 03a | `post03a-gauss-newton-derived.md` | Gauss-Newton, Derived | published | published | 8 | 11/10 | `optimization/post03/` |
| 03b | `post03b-gauss-newton-in-practice.md` | Gauss-Newton in Practice | published | published | 9 | 13/12 | `optimization/post03/` |
| 04a | `post04a-levenberg-marquardt.md` | Levenberg-Marquardt, Damping and the Gain Ratio | published | published | 10 | 13/12 | `optimization/post04/` |
| 04b | `post04b-levenberg-marquardt-in-practice.md` | Levenberg-Marquardt in Practice | published | published | 11 | 13/12 | `optimization/post04/` |
| 05a | `post05a-pose-graph-residuals-and-jacobians.md` | A 2D Pose Graph, Residuals and Jacobians | published | published | 12 | 13/12 | `optimization/post05/` |
| 05b | `post05b-sparsity-gauge-and-a-fair-comparison.md` | Sparsity, Gauge Freedom and a Fair Comparison | published | published | 13 | 11/10 | `optimization/post05/` |
| 05c | `post05c-pose-graph-benchmark-gd-gn-lm.md` | Pose-Graph Benchmark Results: GD vs GN vs LM | published | published | 14 | 12/11 | `optimization/post05/` |

Split points (sections keep their numbers across parts, as in 00b and 01b; 01a = 1-4, 01b = 5-8 since 2026-12-24): 00b = sections 4-5, 00c = 6-7; 02a = 1-4, 02b = 5-6; 03a = 1-5, 03b = 6-9; 04a = 1-7 (+ References), 04b = 8-10; 05a = 1-4, 05b = 5-7, 05c = 8-13. Before the split (Hugo `.ReadingTime`, EN/AR): 00b 16/15, 02 17/16, 03 20/19, 04 22/21, 05 40/38. The old 00b URL (`post00b-weights-constraints-and-a-first-fit/`, live since `2604cf9`) is an `aliases` redirect to the new 00b in EN and AR (the AR alias is written without `/ar`; Hugo adds the language prefix). 02 to 05 were never pushed, so their old slugs have no aliases.

Totals: 14 published (EN + AR). AR coverage 14/14.

Code (`assets/code/optimization/`): post00 `covariance.py`, `line_fit.py`, `robot_topview.py`; post01 `figures.py`, `linear_vs_nonlinear.py`; post02 `gradient_descent.py`; post03 `gauss_newton.py`; post04 `levenberg_marquardt.py`; post05 `pose_graph.py`.

Figures (`static/images/numerical-optimization/`): post00 (8 files), post01 (5), post02 (3), post03 (6, incl. Wikimedia `gauss.jpg`, `newton.jpg`, `newton_iteration.svg`, `newton_vs_gradient_descent.svg`), post04 (4), post05 (5). Wikimedia images are credited in the posts (CC BY-SA 3.0 link in the text).

Interactive tools: `line-fit-explorer` (embedded in 00c), `range-only-explorer` (`linearization.html` embedded in 01b, EN and AR).

### History (git)

- `fa34859` 2026-11-11 Add numerical optimization series (all EN posts, Python sources, figures; drafts)
- `2604cf9` 2026-11-11 Publish numerical-optimization 00a/00b with line-fit explorer (AR 00a/00b out of draft)
- `cf59d38` 2026-11-15 Split post 01 into linear (01a) and nonlinear (01b) parts
- `1007748` 2026-11-15 Renumber the series for the split (weights of 02 to 05 shifted to 5 to 8)
- `190eff2` 2026-11-15 Add range-only localization explorer
- `fc29352` 2026-11-16 Publish post01 (01a and 01b, EN and AR)
- `d641c01` 2026-12-21 Give Arabic headings with shortcodes stable ids
- `cb7443d` 2026-12-22 Unlink unpublished numerical-optimization posts (see section 2)
- `aa21496` 2026-12-22 Split long numerical-optimization posts into parts (15-minute reading-time rule: 00b into 00b/00c, 02, 03, 04 into a/b, 05 into 05a/05b/05c, EN + AR, weights 1 to 14, inbound links updated; post 05 "four figures" fixed to five)
- `2c9b69e` 2026-12-22 Publish numerical-optimization posts 02-05 in English and Arabic (Arabic 02 to 05, quizzes for 02 to 05, post 05 code moved into regions, links of section 2 restored, 00b date moved to 09:30)
- `d2f08a9` 2026-12-22 Link SLAM posts to the numerical-optimization series
- `0b5da6a` 2026-12-22 Fix GD iteration count and case B end point in num-opt post 03b
- `fe3af37` 2026-12-22 Unify Arabic terms for contour lines and line search
- (uncommitted) 2026-12-24 Full EN + AR review, see section 5

`CLAUDE.md` says these posts were fact-checked against external source repos. No commit message names those repos, so they are not recorded here; don't change technical claims casually.

## 2. Links to restore

Commit `cb7443d` turned links to unpublished drafts into plain text marked "(coming soon)" / "(قريبًا)". Restore them as each target is published. All restored on 2026-12-22, when 02 to 05 were published together. After the split the same day, the links point at the new parts: 01b "Next" goes to `../post02a-gradient-descent/`, and the four SLAM links go to `../../numerical-optimization/post05a-pose-graph-residuals-and-jacobians/` (the start of the benchmark; EN 01b's text now says "its post 05a", AR "مقالها 05أ"). The checklist items below keep their original wording for history.

- [x] **When post 02 (Gradient Descent) is published:** (done: EN and AR use `../post02-gradient-descent/`) the "Next" line of 01b, line ~211.
  - EN `content/en/posts/numerical-optimization/post01b-nonlinear-least-squares.md`: `**Next:** [Post 02: Gradient Descent](../post02-gradient-descent/)`
  - AR `content/ar/posts/numerical-optimization/post01b-nonlinear-least-squares.md`: with an Arabic post 02, use the relative form the other AR posts use: `**التالي:** [المقال 02: النزول التدرّجي](../post02-gradient-descent/)`. Without one, link the English post: `**التالي:** [المقال 02: النزول التدرّجي](/posts/numerical-optimization/post02-gradient-descent/) (بالإنجليزية)` (the form before `cb7443d`).
- [x] **When post 05 (pose-graph benchmark) is published:** (done: EN and AR use `../../numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/`, so AR reaches the AR post 05, no "(بالإنجليزية)"; `slam.md` ticked) SLAM 00a (~line 191) and 01b (~line 175), EN and AR. Same note in `slam.md` section 3 ("Links to numerical-optimization post05"); tick both.
  - EN `content/en/posts/slam/post00a-what-is-slam.md`: `as in the [2D pose-graph benchmark](../../numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/) of the optimization series`
  - EN `content/en/posts/slam/post01b-rotations-so3-and-se3.md`: `See [its post 05](../../numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/).`
  - AR `content/ar/posts/slam/post00a-what-is-slam.md`: `كما في [مقارنة مخطط الوضعيات ثنائي الأبعاد](/posts/numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/) (بالإنجليزية) في سلسلة التحسين`
  - AR `content/ar/posts/slam/post01b-rotations-so3-and-se3.md`: `انظر [مقالها 05](/posts/numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/) (بالإنجليزية).`
  - If an Arabic post 05 exists by then, link `/ar/posts/numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/` (or `../../numerical-optimization/...`) and drop "(بالإنجليزية)".
- [x] **When any of 02 to 05 is published, re-check "(coming soon)" / "(قريبًا)".** `grep -rn -E "coming soon|\(قريبًا\)" content` (note that `تقريبًا`, "approximately", also matches a bare `قريبًا`). Today the mentions that point at this series are exactly the six above: EN+AR num-opt 01b:211, EN+AR SLAM 00a:191, EN+AR SLAM 01b:175. (SLAM 06b's "(coming soon)" points at SLAM posts 07/08/10, see `slam.md`.) Re-checked 2026-12-22: the only mentions left are the four in EN and AR SLAM 06b (lines 37, 240, 257, 285), all SLAM.
- [x] **Optional: plain-text forward references.** (2026-12-24: being turned into links in the review pass, EN + AR; SLAM 00a's gauge sidenote now links num-opt 05b.) The published posts name later posts in plain text, never as links: EN 00a lines 18, 64; 00b (sections 4 and 5) and 00c (the notation table); 01a line 124; 01b lines 70, 144, 201 (same places in AR, as "المقال 0N"). After the split, "post 02" to "post 05" in plain text name the whole post (all its parts). SLAM 00a's gauge sidenote (line ~157) says "Post 05 of the optimization series". These are fine as text; link them only if wanted once the targets are live.
- Drafts 02 to 05 already link each other with relative `../postNN-.../` links (Previous/Next and in-text). Those work once both ends are published; check them when publishing one at a time (e.g. 02's "Next" to 03 is dead until 03 is out).

## 3. Open items

- [x] **Arabic versions of 02 to 05.** Done and published (2026-12-22). Wrap embedded English terms with `{{< en >}}`; give headings that contain a shortcode an explicit `{#id}` matching the English heading (see `d641c01`). Glossary conventions: `slam-ar-glossary.md`.
- [x] **Quizzes.** Every post, 00a to 05c, EN and AR, ends with a `{{< quiz >}}` (4 to 7 questions). At the split, each question moved to the part that covers it, and new ones (testing claims in that part only) were added so every part has at least 4; AR keeps the same order and answer indices.
- [x] **Pasted code in post 05.** Done: moved into regions `gauge` and `scipy_check` of `pose_graph.py`. Two fenced ```` ```python ```` excerpts (lines ~177 and ~258: the `jac` override and the `least_squares` reference call), against the `CLAUDE.md` rule. Move them into `assets/code/optimization/post05/pose_graph.py` regions, or decide they are short enough to stay.
- [x] **Dates.** Unique, increasing in reading order, same in EN and AR: 00a 09:00, 00b 09:30 (was 09:00), 00c 09:45, 01a 10:00, 01b 10:30, 02a 11:00, 02b 11:30, 03a 12:00, 03b 12:30, 04a 13:00, 04b 13:30, 05a 14:00, 05b 14:30, 05c 15:00, all on 2026-11-10 (+03:00). Permalinks carry no date (no `[permalinks]` in `hugo.toml`), so changing 00b broke no URL.
- [x] **Publishing checklist** (the one used for SLAM 04a to 06b), per post (done for 02 to 05 on 2026-12-22; prod and drafts builds clean, no internal 404s):
  1. Set `draft: false` (or remove the key) in EN and AR.
  2. Turn links to posts that are still unwritten or drafts into plain text marked "(coming soon)" / "(قريبًا)"; restore the links in section 2 whose targets are now live.
  3. Build in production mode (`hugo`, no `--buildDrafts`) with 0 errors and 0 warnings; `hugo --buildDrafts` must also stay clean (missing `code` files/regions or a bad quiz `answer` index fail the build).
  4. Check internal links on the built site (no 404s: Previous/Next, cross-series links into SLAM, `/tools/...` iframes, images).
  5. Update this plan (table, section 2) and `slam.md` if the SLAM links changed.

- [x] **Post 03 section 6 (now in 03b, line 49), "GD needed about 17 iterations for the same drop".** (done 2026-12-22: "about 33" / "نحو 33" in EN and AR 03b; no other num-opt post, quiz or Key Takeaways repeats the claim.) The drop is two orders of magnitude of the *cost gap*, and post 02 says GD keeps ~87% of the cost gap per step (0.871 predicted, 0.865 measured). That gives \(\ln 100 / \ln(1/0.87) \approx 33\) iterations; the GD output agrees (cost gap 4.387e-3 at iter 50, 2.838e-6 at 100, 1.489e-12 at 200: about 16 iterations per order of magnitude, so ~32 per two). 17 iterations is one order of magnitude. Fix "17" to "about 33" in EN and AR 03b (line 49), after re-checking.
- [x] **Post 05 says the program "writes the four figures"** (done 2026-12-22: "the five figures" / "الأشكال الخمسة", now 05c line 135; no other mention of four figures). (EN and AR line 306). `pose_graph.py` saves five PNGs: `pose_graph_schematic.png`, `trajectories_easy.png`, `costs_easy.png`, `trajectories_hard.png`, `costs_hard.png` (all five are used in the post). Change to "five" in EN and AR.
- [x] **Post 03 case B output block (now 03b, line 89).** (done 2026-12-22: the diverged end point in the output block is now `final x = …, F = …` (other lines match a fresh run); the text, Key Takeaways in 03b and the same claim in 04b section 9 now say "tens of millions of meters away or more", EN and AR, and 03b notes that the end point depends on floating-point rounding.) A fresh run (numpy/scipy from `uv`, 2026-12-22) ends at `x = [74541538.7288 -4310967.9071], F = 1.115e+16`; the post shows `[2.57386613e+08 -1.48854377e+07], F = 1.32939e+17` and says "2.6 × 10^8 m away". The run diverges, so the end point depends on rounding (the first eight costs match; numpy switches to e-notation only above 1e8, hence the different look). Either re-run and paste, or say "more than 10^7 m away".
- [x] **AR terminology, not unified.** (done 2026-12-22: "خطوط الكفاف" (indefinite "خطوط كفاف") in AR num-opt 03a and AR SLAM 02; "البحث الخطي" in AR 05b ("البحث الخطي بالتراجع") and 05c; glossary updated.) "contour lines": glossary and AR 03 (alt text) use "خطوط تساوٍ", AR 00b, 01b, 02a and 04a use "خطوط الكفاف" / "كفاف". "line search": AR 02a/02b and 04a use "البحث الخطي", AR 05b (line 72) and 05c (quiz, line 153) use "بحث الخط". Pick one each and update the posts and `slam-ar-glossary.md`.

## 4. Conventions specific to this series

- Code lives in `assets/code/optimization/<post>/` and is embedded with the `code` shortcode (`file="optimization/post01/linear_vs_nonlinear.py" region="taylor"`); a missing file or region fails the build, in EN and AR.
- Figures come from the scripts in the same code folder; third-party figures (Wikimedia) carry a credit line and licence link.
- `series: ["numerical-optimization"]`, `weight` = reading order (1 to 14), `math: true` on every post (KaTeX).
- Every post reads in at most 15 minutes (Hugo `.ReadingTime`, which counts rendered code and quizzes too; `layouts/partials/extra-head.html` warns at build time). A longer post is split into parts (a/b, or a/b/c) at a section boundary, never trimmed: each part gets What We Will Learn, Table of Contents, Key Takeaways, its own quiz and Previous/Next; section numbers continue across parts; a cross-reference to a section in another part becomes a link. Aim for 14 minutes or less, for margin.
- Post 05's full program (`pose_graph.py`, 457 lines, about 12 minutes of `.ReadingTime` on its own) cannot be embedded in any part under 15 minutes, so 05c section 13 links it on GitHub instead of embedding it (the only content change of the split). Every region the posts show is still embedded.
- Arabic posts link each other with relative `../postNN-.../` links (00a uses the absolute `/ar/posts/numerical-optimization/...`); links to English-only posts use `/posts/...` plus "(بالإنجليزية)".
- Technical claims were fact-checked against external sources; keep them unless re-checked.

## 5. Review 2026-12-24 (uncommitted)

Full EN + AR review of all 14 posts (00a to 05c). Fixes:

- **02b, line-fit GD demo:** stops on \(\lVert g \rVert_\infty < 10^{-5}\) (was \(10^{-8}\), where rounding stalls the runs first). Iterations: raw 1601 → 1331, centered 67 → 54, so "about 25 times" fewer (was 24). `gradient_descent.py` asserts that both runs stopped on the gradient rule.
- **LM stop rule:** `levenberg_marquardt.py` gained a relative cost-decrease stop, `tol_f = 1e-12`, explained in 04a section 6. Case B: LM 28 (25 accepted) → 21 (18 accepted); case A unchanged, 13 (10 accepted).
- **04b:** corrected the "cost goes up" explanation.
- **05a:** Key Takeaways sign fixed: the residual is predicted − measured.
- **05b:** J's stored vs true non-zeros (9990 / 6654).
- **05c:** GD rotation 43° → 39°; per-run alternating costs; "Next" links the SLAM series.
- **01b:** sections renumbered 5 to 8 (continuing 01a's 1 to 4); anchors changed, e.g. `#5-a-nonlinear-problem-range-only-localization`. No inbound anchored links existed; the comment in `static/tools/range-only-explorer/linearization.js` now says section 8.
- **00a:** weighted-cost note and Key Takeaways.
- **`robot_topview.py`:** opens files as utf-8.
- **Quizzes:** giveaway pass (options that gave the answer away reworded).
- **Arabic:** terminology and grammatical gender unified (GN feminine, GD masculine, heading = التوجّه, post labels 00أ/01ب); new terms added to `slam-ar-glossary.md` ("Numerical optimization foundations").
- **Forward references:** plain-text "post 0N" mentions turned into links (section 2). SLAM 00a2's gauge sidenote now links 05b section 6 (EN + AR). The AR link uses 05b's auto id `#6-حرية-المرجع-تثبيت-الوضعية-الأولى`, so keep that heading text or give it an explicit `{#id}` and update SLAM AR 00a2.
