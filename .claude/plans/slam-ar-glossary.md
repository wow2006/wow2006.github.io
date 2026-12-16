# SLAM series: English to Arabic terminology map

Single source of truth for Arabic translations of the SLAM series. Read it before translating any post, and add every new term here in the same commit as the post.

Compiled from the translator reports for posts 00a, 00b, 01 and 01b. It has not been re-checked against the Arabic text word by word, so when a term here disagrees with a published Arabic post, fix the post or this file, not both differently.

## Rules

1. One English term maps to one Arabic term across the whole series. One Arabic word must not stand for two different English concepts (see "Open conflicts").
2. First use in a post: Arabic term followed by the English in `{{< en >}}...{{< /en >}}`, unless the English is the common form (ORB-SLAM2, EuRoC, ATE, SE(3)).
3. English names, file names, identifiers, commands, math and printed output stay English and untouched. Math is never wrapped in `{{< en >}}`.
4. "شيفرة" is reserved for source code. Use "رمز" for a code in the information sense (binary code, BRIEF).
5. Output blocks: title "الناتج" only if the English block has a title. Do not add titles the English does not have.
6. Section references: "القسم 5". Keep list labels such as (a), (b), (c) in English when they match program output.
7. Units: م، سم، مم، هرتز، ميلي ثانية، نانوثانية، ميلي راديان. Write "3 × 3" in Arabic prose.
8. Posts with no Arabic version: link to the English page and add "(بالإنجليزية)".
9. `layouts/shortcodes/en.html` has no trailing newline, so punctuation after `{{< /en >}}` renders glued. Do not put a space before punctuation in the source.

## Open conflicts (decide once, then update posts)

| Arabic | English meanings | Where | Current handling | Recommendation |
|---|---|---|---|---|
| المعايرة | gauge (00a sidenote, from the existing "تثبيت المعايرة (gauge fixing)" in the numerical-optimization series) and calibration (00a quiz, 00b "المعايرة الخارجية") | 00a, 00b | English added in parentheses at both sites | Keep "المعايرة" for calibration only. Pick a different word for gauge site-wide (for example "المعيار" or "حرية المرجع"), then update the numerical-optimization posts and 00a in one pass. Until then, always write the English next to either use. |
| الرباعي | quaternion | 00b, 01b | Used consistently | OK. Plural "الرباعيات". |
| إعادة الإسقاط | reprojection (error) | 01 | Used for "خطأ إعادة الإسقاط" only | Do not use it for "projecting a matrix back onto SO(3)". That one is "إسقاط المصفوفة مجددًا على SO(3)". |

## SLAM concepts

| English | Arabic | First used |
|---|---|---|
| SLAM | SLAM (English, in `en`) | 00a |
| localization | التموضع | 00a |
| mapping | رسم الخرائط | 00a |
| state | الحالة | 00a |
| pose | وضعية | 00a |
| rigid pose | الوضعية الصلبة | 01b |
| landmark | مَعلم / معالم | 00a |
| feature | سمة | 00a |
| map point | نقطة خريطة | 00a |
| odometry | قياس الحركة | 00a |
| visual odometry | قياس الحركة البصري | 00a |
| observation | مشاهدة | 00a |
| drift | الانجراف | 00a |
| dead reckoning | الملاحة التقديرية | 00a |
| loop closure / loop closing | إغلاق الحلقة / إغلاق الحلقات | 00a |
| place recognition | التعرّف على الأماكن | 00a |
| relocalization | إعادة التموضع | 00a |
| prior | المعلومة المسبقة | 00a |
| gauge | المعايرة (see Open conflicts) | 00a |
| scale ambiguity | غموض المقياس | 00a |
| front-end / back-end | الواجهة الأمامية / الواجهة الخلفية | 00a |
| tracking | التتبّع | 00a |
| local mapping | رسم الخرائط المحلي | 00a |
| thread | خيط (تنفيذ) | 00a |
| keyframe | إطار مفتاحي | 00a |
| covisibility graph | مخطط الرؤية المشتركة | 00a |
| bundle adjustment | ضبط الحزم | 00a |
| pose graph optimization | تحسين مخطط الوضعيات | 00a |
| bag of words | حقيبة الكلمات | 00a |
| descriptor | واصف | 00a |
| binary code (BRIEF) | رمز ثنائي | 00a |

## Cameras, stereo, geometry

| English | Arabic | First used |
|---|---|---|
| stereo | مجسّم / الكاميرا المجسّمة | 00a |
| monocular | أحادية | 00a |
| baseline | خط القاعدة | 00a |
| disparity | التفاوت | 00a |
| rectification | التقويم | 00a |
| pinhole camera | الكاميرا ذات الثقب | 00a |
| camera obscura | الغرفة المظلمة | 01 |
| focal length | البعد البؤري | 01 |
| principal point | النقطة الرئيسية | 01 |
| virtual image plane | مستوى الصورة الافتراضي | 01 |
| optical axis | المحور البصري | 01 |
| camera center | مركز الكاميرا | 01 |
| camera frame | إطار الكاميرا | 01 |
| world frame | إطار العالم | 01 |
| body frame | إطار الجسم | 00b |
| coordinate frame | إطار إحداثي | 00b |
| right-handed | يميني | 01 |
| handedness | اليدوية | 01 |
| normalized coordinates | الإحداثيات المُطبَّعة | 01 |
| homogeneous coordinates | الإحداثيات المتجانسة | 01 |
| camera matrix | مصفوفة الكاميرا | 01 |
| intrinsics / extrinsics | المعاملات الداخلية / الخارجية | 00b |
| calibration | المعايرة (always with the English at first use) | 00b |
| extrinsic calibration | المعايرة الخارجية (extrinsic calibration) | 00b |
| skew | معامل الانحراف | 01 |
| field of view | مجال الرؤية | 01 |
| arcminute | دقيقة قوسية | 01 |
| projection | الإسقاط | 01 |
| unprojection | الإسقاط العكسي | 01 |
| ray | شعاع | 01 |
| scale (verb) | التحجيم | 01 |
| parallax | اختلاف المنظر | 01 |
| zoom (optical) | التكبير البصري | 01 |
| walking closer | الاقتراب مشيًا | 01 |
| dolly zoom | left in English | 01 |
| bisection | التنصيف | 01 |
| reprojection error | خطأ إعادة الإسقاط | 01 |
| lever arm | ذراع الإزاحة | 00b |

## Rotations and Lie theory

| English | Arabic | First used |
|---|---|---|
| rotation matrix | مصفوفة الدوران | 01b |
| axis-angle | المحور والزاوية | 01b |
| Rodrigues vector | متجه رودريغز | 01b |
| quaternion | الرباعي (plural الرباعيات) | 00b |
| Euler angles | زوايا أويلر | 01b |
| Lie group | زمرة لي | 01b |
| Lie algebra | جبر لي | 01b |
| SO(3) | الزمرة المتعامدة الخاصة SO(3) | 01b |
| SE(3) | الزمرة الإقليدية الخاصة SE(3) | 01b |
| hat map | تطبيق القبعة | 01b |
| skew-symmetric | متخالفة التماثل | 01b |
| exponential map | التطبيق الأسي | 01b |
| log map | التطبيق اللوغاريتمي | 01b |
| tangent space | الفضاء المماسي | 01b |
| left perturbation | اضطراب أيسر | 01b |
| right perturbation | اضطراب أيمن (derive from the left one, check the post) | 01b |
| identity | المصفوفة المحايدة | 01b |
| determinant | المحدِّد | 01b |
| reflection | الانعكاس | 01b |
| Taylor series | متسلسلة تايلور | 01b |
| Jacobian | المصفوفة اليعقوبية | 01b (from numerical-optimization) |
| residual | باقٍ / البواقي | 01b (from numerical-optimization) |

## Evaluation and datasets (post 00b)

| English | Arabic |
|---|---|
| ground truth | الحقيقة المرجعية |
| alignment | المحاذاة |
| spread (check) | التشتّت |
| offset | الفارق |
| sequence | متتالية |
| mistake (as opposed to error) | غلطة |
| median | الوسيط |
| ATE, RPE, EuRoC, evo, Vicon | stay English, in `en` |

## Lens distortion, rectification and depth (posts 02, 03a, 03b)

| English | Arabic | First used |
|---|---|---|
| lens distortion | تشوّه العدسة | 02 (already in 01 prose) |
| distortion | التشوّه | 02 |
| radial distortion | التشوّه القطري (from نصف القطر; not "شعاعي", because شعاع = ray) | 02 |
| tangential distortion | التشوّه المماسي | 02 |
| decentering distortion | تشوّه اللاتمركز | 02 |
| radial-tangential model (radtan) | النموذج القطري المماسي; `radtan` stays code | 02 |
| Brown-Conrady model | نموذج Brown-Conrady (name in `en`) | 02 |
| barrel / pincushion distortion | التشوّه البرميلي / التشوّه الوسادي | 02 |
| distortion coefficients | معاملات التشوّه | 02 |
| factor (radial factor \(1 + k_1 r^2 + \dots\), error ratio per iteration) | العامل (keep "معامل" for coefficient) | 02 |
| undistortion | إزالة التشوّه | 02 |
| equidistant (fisheye) model | نموذج تساوي المسافة (equidistant)، أي نموذج عين السمكة (fisheye) | 02 |
| forward model / inverse model | النموذج الأمامي / النموذج العكسي | 02 |
| forward mapping / backward mapping | التعيين الأمامي / التعيين العكسي (not "رسم الخرائط", that is SLAM mapping) | 02 |
| maps (map_x, map_y lookup tables) | جداول التعيين (never "خرائط", reserved for the SLAM map) | 02 |
| remap | إعادة التعيين | 02 |
| output / new camera matrix | مصفوفة الكاميرا الناتجة / الجديدة | 02 |
| alpha (rectification crop) | `alpha` stays code; described as موازنة بين القصّ والحواف السوداء | 02 |
| crop | القصّ | 02 |
| black borders | الحواف السوداء | 02 |
| valid pixels / valid pixel ROI | البكسلات الصالحة / منطقة البكسلات الصالحة (ROI) | 02 (ROI not used yet) |
| rectifier | المقوِّم | 02 |
| rectifying rotation | دوران التقويم | 02 |
| projection matrix P | مصفوفة الإسقاط P | 02 |
| stereo rectification | التقويم المجسّم (verb يقوّم، adjective مقوَّم) | 03a |
| epipolar geometry | الهندسة القطبية | 03a |
| epipolar line | الخط القطبي | 03a |
| epipole | القطب | 03a |
| epipolar plane | المستوى القطبي | 03a |
| epipolar constraint | القيد القطبي | 03a |
| fundamental matrix | المصفوفة الأساسية | 03a |
| homography | التحويل الإسقاطي (homography) | 03a |
| relative pose | الوضعية النسبية | 03a |
| Q matrix | المصفوفة Q | 03a |
| reprojection to 3D (what Q does) | الإسقاط العكسي إلى ثلاثة أبعاد (not "إعادة الإسقاط", see Open conflicts) | chosen; 03a describes it without the term |
| CALIB_ZERO_DISPARITY | stays code | 03a |
| depth | العمق | 01; with `en` at first use in 03b |
| bf | `bf` stays code; unit بكسل·م | 01; 03b |
| close / far points | النقاط القريبة / النقاط البعيدة | 03b |
| close/far border | الحدّ بين القريب والبعيد | 03b |
| ThDepth | stays code | 03b |
| subpixel refinement | التنقيح دون البكسلي (refine = ينقّح; not "التحسين", which is optimization) | 03b |
| patch correlation | ترابط الرقع | 03b |

## Features, matching and numerics (posts 02, 03a, 03b)

| English | Arabic | First used |
|---|---|---|
| keypoint | نقطة مفتاحية / النقاط المفتاحية | 02 |
| detector | الكاشف | 02 |
| match / stereo matching | مطابقة / المطابقة المجسّمة | 01; 03a |
| inlier / outlier | مطابقة متوافقة / قيمة شاذة | 03a |
| ratio test (Lowe's) | اختبار النسبة (لـ Lowe) | 03a |
| closed form | صيغة مغلقة | 02 |
| fixed point / fixed-point iteration | النقطة الثابتة / تكرار النقطة الثابتة | 02 |
| linear convergence | التقارب الخطي | 02 |
| termination criteria (OpenCV) | معايير التوقف | 02 |
| bilinear interpolation | الاستيفاء الثنائي الخطي | 02 |
| chord | الوتر | 02 |
| regex | تعبير نمطي | 02 |
| class (C++) | صنف | 02 |
| main loop (program) | الحلقة الرئيسية للبرنامج (always with "للبرنامج", to keep it apart from loop closure) | 02 |
| rings (in a figure) | دوائر (not "حلقات") | 02 |
| contour lines | خطوط تساوٍ | 02 |
| percentile (95th) | المئين (المئين 95) | 03a |
| histogram | مدرّج تكراري | 03a |
| derivative | المشتقة | 03b (from numerical-optimization) |
| parabola / hyperbola | قطع مكافئ / قطع زائد | 03b |
