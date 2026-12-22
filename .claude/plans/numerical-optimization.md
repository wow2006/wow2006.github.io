# Numerical Optimization "Least Squares from Scratch" Series — Plan (2026)

Location: `content/en/posts/numerical-optimization/` (AR: `content/ar/posts/numerical-optimization/`) · code: `assets/code/optimization/<post>/` (Python scripts; note the folder is `optimization`, not `numerical-optimization`) · figures: `static/images/numerical-optimization/<post>/` · tools: `static/tools/line-fit-explorer/`, `static/tools/range-only-explorer/`
Last updated: 2026-12-22

Goal: least squares from the problem statement to a 2D pose-graph benchmark: the cost, weights and constraints, the linear case (normal equations), linearization, then three iterative methods (Gradient Descent, Gauss-Newton, Levenberg-Marquardt) compared on one pose graph. The SLAM series (`slam.md`) builds on it.

## 1. Current state

Posts 00a to 01b are published (`draft: false`, i.e. no `draft` key) in English and Arabic. Posts 02 to 05 exist in English only, as `draft: true`, with code and figures already in place. `hugo` (no drafts) and `hugo --buildDrafts` must both build clean.

| # | File | Title | EN | AR | Weight | Code folder |
|---|---|---|---|---|---|---|
| 00a | `post00a-the-least-squares-problem.md` | The Least-Squares Problem, Words and Cost | published | published | 1 | `optimization/post00/` |
| 00b | `post00b-weights-constraints-and-a-first-fit.md` | Weights, Constraints and a First Fit | published | published | 2 | `optimization/post00/` |
| 01a | `post01a-linear-least-squares.md` | Linear Least Squares and the Normal Equations | published | published | 3 | `optimization/post01/` |
| 01b | `post01b-nonlinear-least-squares.md` | Nonlinear Least Squares and Linearization | published | published | 4 | `optimization/post01/` |
| 02 | `post02-gradient-descent.md` | Gradient Descent | draft | missing | 5 | `optimization/post02/` |
| 03 | `post03-gauss-newton.md` | Gauss-Newton | draft | missing | 6 | `optimization/post03/` |
| 04 | `post04-levenberg-marquardt.md` | Levenberg-Marquardt | draft | missing | 7 | `optimization/post04/` |
| 05 | `post05-pose-graph-benchmark-gd-gn-lm.md` | A 2D Pose-Graph Benchmark: GD vs GN vs LM | draft | missing | 8 | `optimization/post05/` |

Totals: 4 published (EN + AR), 4 drafts (EN only, no AR). AR coverage 4/8.

Code (`assets/code/optimization/`): post00 `covariance.py`, `line_fit.py`, `robot_topview.py`; post01 `figures.py`, `linear_vs_nonlinear.py`; post02 `gradient_descent.py`; post03 `gauss_newton.py`; post04 `levenberg_marquardt.py`; post05 `pose_graph.py`.

Figures (`static/images/numerical-optimization/`): post00 (8 files), post01 (5), post02 (3), post03 (6, incl. Wikimedia `gauss.jpg`, `newton.jpg`, `newton_iteration.svg`, `newton_vs_gradient_descent.svg`), post04 (4), post05 (5). Wikimedia images are credited in the posts (CC BY-SA 3.0 link in the text).

Interactive tools: `line-fit-explorer` (embedded in 00b), `range-only-explorer` (`linearization.html` embedded in 01b, EN and AR).

### History (git)

- `fa34859` 2026-11-11 Add numerical optimization series (all EN posts, Python sources, figures; drafts)
- `2604cf9` 2026-11-11 Publish numerical-optimization 00a/00b with line-fit explorer (AR 00a/00b out of draft)
- `cf59d38` 2026-11-15 Split post 01 into linear (01a) and nonlinear (01b) parts
- `1007748` 2026-11-15 Renumber the series for the split (weights of 02 to 05 shifted to 5 to 8)
- `190eff2` 2026-11-15 Add range-only localization explorer
- `fc29352` 2026-11-16 Publish post01 (01a and 01b, EN and AR)
- `d641c01` 2026-12-21 Give Arabic headings with shortcodes stable ids
- `cb7443d` 2026-12-22 Unlink unpublished numerical-optimization posts (see section 2)

`CLAUDE.md` says these posts were fact-checked against external source repos. No commit message names those repos, so they are not recorded here; don't change technical claims casually.

## 2. Links to restore

Commit `cb7443d` turned links to unpublished drafts into plain text marked "(coming soon)" / "(قريبًا)". Restore them as each target is published.

- [ ] **When post 02 (Gradient Descent) is published:** the "Next" line of 01b, line ~211.
  - EN `content/en/posts/numerical-optimization/post01b-nonlinear-least-squares.md`: `**Next:** [Post 02: Gradient Descent](../post02-gradient-descent/)`
  - AR `content/ar/posts/numerical-optimization/post01b-nonlinear-least-squares.md`: with an Arabic post 02, use the relative form the other AR posts use: `**التالي:** [المقال 02: النزول التدرّجي](../post02-gradient-descent/)`. Without one, link the English post: `**التالي:** [المقال 02: النزول التدرّجي](/posts/numerical-optimization/post02-gradient-descent/) (بالإنجليزية)` (the form before `cb7443d`).
- [ ] **When post 05 (pose-graph benchmark) is published:** SLAM 00a (~line 191) and 01b (~line 175), EN and AR. Same note in `slam.md` section 3 ("Links to numerical-optimization post05"); tick both.
  - EN `content/en/posts/slam/post00a-what-is-slam.md`: `as in the [2D pose-graph benchmark](../../numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/) of the optimization series`
  - EN `content/en/posts/slam/post01b-rotations-so3-and-se3.md`: `See [its post 05](../../numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/).`
  - AR `content/ar/posts/slam/post00a-what-is-slam.md`: `كما في [مقارنة مخطط الوضعيات ثنائي الأبعاد](/posts/numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/) (بالإنجليزية) في سلسلة التحسين`
  - AR `content/ar/posts/slam/post01b-rotations-so3-and-se3.md`: `انظر [مقالها 05](/posts/numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/) (بالإنجليزية).`
  - If an Arabic post 05 exists by then, link `/ar/posts/numerical-optimization/post05-pose-graph-benchmark-gd-gn-lm/` (or `../../numerical-optimization/...`) and drop "(بالإنجليزية)".
- [ ] **When any of 02 to 05 is published, re-check "(coming soon)" / "(قريبًا)".** `grep -rn -E "coming soon|\(قريبًا\)" content` (note that `تقريبًا`, "approximately", also matches a bare `قريبًا`). Today the mentions that point at this series are exactly the six above: EN+AR num-opt 01b:211, EN+AR SLAM 00a:191, EN+AR SLAM 01b:175. (SLAM 06b's "(coming soon)" points at SLAM posts 07/08/10, see `slam.md`.)
- [ ] **Optional: plain-text forward references.** The published posts name later posts in plain text, never as links: EN 00a lines 18, 64; 00b lines 50, 77, 87, 91, 161 to 163; 01a line 124; 01b lines 70, 144, 201 (same places in AR, as "المقال 0N"). SLAM 00a's gauge sidenote (line ~157) says "Post 05 of the optimization series". These are fine as text; link them only if wanted once the targets are live.
- Drafts 02 to 05 already link each other with relative `../postNN-.../` links (Previous/Next and in-text). Those work once both ends are published; check them when publishing one at a time (e.g. 02's "Next" to 03 is dead until 03 is out).

## 3. Open items

- [ ] **Arabic versions of 02 to 05.** None exist. Wrap embedded English terms with `{{< en >}}`; give headings that contain a shortcode an explicit `{#id}` matching the English heading (see `d641c01`). Glossary conventions: `slam-ar-glossary.md`.
- [ ] **Quizzes.** 00a to 01b (EN and AR) end with a `{{< quiz >}}`; 02 to 05 have none. Add one per post before publishing, as in the SLAM series.
- [ ] **Pasted code in post 05.** Two fenced ```` ```python ```` excerpts (lines ~177 and ~258: the `jac` override and the `least_squares` reference call), against the `CLAUDE.md` rule. Move them into `assets/code/optimization/post05/pose_graph.py` regions, or decide they are short enough to stay.
- [ ] **Dates.** 00a and 00b share the timestamp `2026-11-10T09:00:00+03:00`; give each post a unique, increasing timestamp in reading order (as in SLAM).
- [ ] **Publishing checklist** (the one used for SLAM 04a to 06b), per post:
  1. Set `draft: false` (or remove the key) in EN and AR.
  2. Turn links to posts that are still unwritten or drafts into plain text marked "(coming soon)" / "(قريبًا)"; restore the links in section 2 whose targets are now live.
  3. Build in production mode (`hugo`, no `--buildDrafts`) with 0 errors and 0 warnings; `hugo --buildDrafts` must also stay clean (missing `code` files/regions or a bad quiz `answer` index fail the build).
  4. Check internal links on the built site (no 404s: Previous/Next, cross-series links into SLAM, `/tools/...` iframes, images).
  5. Update this plan (table, section 2) and `slam.md` if the SLAM links changed.

## 4. Conventions specific to this series

- Code lives in `assets/code/optimization/<post>/` and is embedded with the `code` shortcode (`file="optimization/post01/linear_vs_nonlinear.py" region="taylor"`); a missing file or region fails the build, in EN and AR.
- Figures come from the scripts in the same code folder; third-party figures (Wikimedia) carry a credit line and licence link.
- `series: ["numerical-optimization"]`, `weight` = reading order (1 to 8), `math: true` on every post (KaTeX).
- Arabic posts link each other with relative `../postNN-.../` links (00a uses the absolute `/ar/posts/numerical-optimization/...`); links to English-only posts use `/posts/...` plus "(بالإنجليزية)".
- Technical claims were fact-checked against external sources; keep them unless re-checked.
