# SLAM series: English to Arabic terminology map

Single source of truth for Arabic translations of the SLAM series. Read it before translating any post, and add every new term here in the same commit as the post.

Compiled from the translator reports for posts 00a, 00b, 01 and 01b (01e terms added 2026-12-23). It has not been re-checked against the Arabic text word by word, so when a term here disagrees with a published Arabic post, fix the post or this file, not both differently.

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
10. Post labels in Arabic prose use Arabic part letters: 00أ، 01ب، 08و (not 01a). URLs and file names stay unchanged.

## Open conflicts (decide once, then update posts)

| Arabic | English meanings | Where | Current handling | Recommendation |
|---|---|---|---|---|
| المعايرة | gauge (00a sidenote, from the existing "تثبيت المعايرة (gauge fixing)" in the numerical-optimization series) and calibration (00a quiz, 00b "المعايرة الخارجية") | 00a, 00b | **Resolved 2026-12-24.** "المعايرة" is calibration only. Gauge is "حرية المرجع" (gauge freedom, the free choice of reference frame) and "تثبيت المرجع" (gauge fixing). Changed in one pass: SLAM 00a, 08d (was "حرية المعايرة"), 10e and 10f (were "المقياس الإحداثي", the same concept: one anchored keyframe removes the free directions), and numerical-optimization 00b, 05a, 05b (title, list, heading 6, text, quiz), 05c. | Follow it in new posts. 10e's "مع تثبيت إطار الحلقة مرجعًا" = "with the loop keyframe fixed as the gauge". |
| الرباعي | quaternion | 00b, 01b | Used consistently | OK. Plural "الرباعيات". |
| إعادة الإسقاط | reprojection (error) | 01 | Used for "خطأ إعادة الإسقاط" only | Do not use it for "projecting a matrix back onto SO(3)". That one is "إسقاط المصفوفة مجددًا على SO(3)". |
| زاوية / ركن | corner (FAST feature), geometric corner, turn in a path, and angle | 00a, 00b, 01, 02, 03a, 04a, 04b | **Resolved.** Rule: "ركن / أركان" (masculine) only for a *feature corner*, a point a detector such as FAST finds (or a corner seen as a visual landmark). "زاوية / زوايا" (feminine) for the geometric corner of an image, box, pixel grid or room, for a turn in a path, and for angle. Changed: 00a:116 "وأربعة أركان" → "وأربع زوايا" (turn in the path); 00b:27 "جِد الزوايا" → "جِد الأركان"; 02:211 "نشاهد زاوية ... ستراها" → "نشاهد ركنًا ... ستراه" (an observed feature point); 02:330 "زوايا زائفة" → "أركانًا زائفة"; 03a:91 "زوايا زائفة" → "أركانًا زائفة". 00a:48, 62, 147, 207 keep "ركن" (landmarks/features). All other "زاوية" in 01 and 02 are image, pixel or box corners or angles and stay. 04a/04b use "ركن / أركان" for FAST corners and "زاوية" for orientation. | Follow the rule in new posts. Watch agreement: "أركانًا زائفة" (أفعال takes tanween), "زوايا" is diptote. |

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
| gauge (freedom) / gauge fixing | حرية المرجع / تثبيت المرجع (not "المعايرة", which is calibration; see Open conflicts) | 00a |
| cache (the stored ORB features of post 07, reused by posts 08 to 10) | الذاكرة المؤقتة, `{{< en >}}(cache){{< /en >}}` at first use in each post; not مخزن / مخبأ / ذاكرة ("ذاكرة" alone stays memory) | 08a |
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
| rotation vector (OpenCV's name for the axis-angle vector) | متجه الدوران | 01, 01b |
| Rodrigues vector (axis times tan(θ/2), not the rotation vector) | متجه رودريغز | 01b |
| gimbal lock | قفل المحاور | 01b |
| adjoint (of a pose) | مصفوفة المرافق | 01b |
| Karcher mean (iterative mean on SO(3)) | متوسط كارشر | 01b |
| pan (camera rotation about the vertical) | دوران أفقي | 01b |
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
| right perturbation | اضطراب أيمن; 01e says التحديث الأيمن for the right update | 01b |
| identity | المصفوفة المحايدة | 01b |
| determinant | المحدِّد | 01b |
| reflection | الانعكاس | 01b |
| Taylor series | متسلسلة تايلور | 01b |
| Jacobian | المصفوفة اليعقوبية | 01b (from numerical-optimization) |
| residual | باقٍ / البواقي | 01b (from numerical-optimization) |
| left / right derivative (of a function of a pose) | المشتقة اليسرى / المشتقة اليمنى | 01e |
| left / right update | التحديث الأيسر / التحديث الأيمن (01d's "اضطراب أيسر" names the same left step) | 01e |
| left / right Jacobian of SO(3) (J_l, J_r) | المصفوفتان اليعقوبيتان اليسرى واليمنى للزمرة SO(3) | 01e |
| analytic Jacobian | المصفوفة اليعقوبية التحليلية | 01e |
| cross product | الضرب الاتجاهي | 01e |
| first order (approximation) | الرتبة الأولى | 01e |
| central / forward differences | الفروق المركزية / الفروق الأمامية (short for الفروق المنتهية المركزية / الأمامية) | 01e |
| truncation error | خطأ الاقتطاع | 01e |
| rounding error | أخطاء التقريب (as in num-opt 02) | 01e |
| (IMU) preintegration | التكامل المسبق | 01e |
| deliberate bug | الخلل المتعمَّد | 01e |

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
| contour lines | خطوط الكفاف (indefinite: خطوط كفاف) | 02 |
| percentile (95th) | المئين (المئين 95) | 03a |
| histogram | مدرّج تكراري | 03a |
| derivative | المشتقة | 03b (from numerical-optimization) |
| parabola / hyperbola | قطع مكافئ / قطع زائد | 03b |

## ORB features (posts 04a, 04b)

| English | Arabic | First used |
|---|---|---|
| corner (feature) | ركن / أركان (feature corners only; geometric corners and angles are "زاوية", see Open conflicts) | 04a |
| corner detector | كاشف الأركان | 04a |
| FAST, BRIEF, rBRIEF, ORB, XOR | stay English, in `en` | 04a, 04b |
| fingerprint (of a patch) | بصمة | 04a |
| extractor (ORB extractor) | المستخرِج | 04a |
| intensity | الشدّة | 04a |
| brightness / bright / dark | السطوع / أسطع / أعتم | 04a, 04b |
| threshold | العتبة (from 00a) | 04a |
| global threshold | عتبة عامة | 04a |
| fallback threshold | العتبة الاحتياطية | 04a |
| non-maximum suppression | كبت القيم غير العظمى | 04a |
| response (corner score) | الاستجابة؛ corner score = درجة الركن | 04a |
| edge (image structure) | حافة | 04a |
| image border | حدود الصورة (not "حافة", which is edge) | 04a |
| margin (the 19 px border) | الهامش | 04a |
| flat / smooth / textured region | منطقة مسطّحة / ملساء / غنية بالنسيج | 04a |
| image pyramid | هرم الصور | 04a |
| (pyramid) level / coarse level | مستوى / مستوى خشن | 04a |
| scale (of a keypoint, pyramid scale) | المقياس | 04a |
| `octave` | stays code | 04a |
| geometric series | متسلسلة هندسية | 04a |
| budget (keypoints per level) | الميزانية | 04a |
| share (of the budget) | حصة | 04a |
| cell / grid | خلية / الشبكة | 04a |
| valid area | المنطقة الصالحة | 04a |
| quadtree | الشجرة الرباعية | 04a |
| box (quadtree node) | صندوق | 04a |
| split (a box) | يقسم / قسمة | 04a |
| (full) round | جولة (كاملة) | 04a |
| spread (of keypoints) | التشتّت (as in 00b); verb: يوزّع | 04a |
| spacing / nearest-neighbour distance | التباعد / المسافة إلى أقرب نقطة | 04a |
| cluster (verb) | تتكتّل | 04a |
| tracker | المتتبّع | 04a |
| rotation invariance / rotation invariant | الثبات تحت الدوران / ثابت تحت الدوران | 04a, 04b |
| determinism | الحتمية | 04a |
| synthetic images | صور اصطناعية | 04a |
| roll (camera) | الدوران حول المحور البصري (English "roll" in `en` at first use) | 04b |
| orientation | التوجّه | 04b |
| intensity centroid | مركز ثقل الشدّة | 04b |
| centroid | مركز الثقل | 04b |
| moments (image) | العزوم | 04b |
| circular patch | الرقعة الدائرية | 04b |
| half-width | نصف العرض | 04b |
| counter-clockwise | عكس اتجاه عقارب الساعة | 04b |
| sampling pattern / fixed / rotated pattern | النمط / النمط الثابت / النمط المُدار | 04b |
| learned (pairs, tests) | مُتعلَّمة | 04b |
| sample (noun) | عيّنة | 04b |
| bit / byte | بت / بايت | 00a; 04b |
| blur / blurred / smooth (verb) | التمويه / مموّه / ينعّم | 04b |
| sharp (level, not blurred) | الحادّ | 04b |
| Gaussian (kernel) / Gaussian noise | نواة غاوسية / ضجيج غاوسي | 04b |
| noise | الضجيج | 04b |
| grey levels | مستويات رمادية | 04b |
| Hamming distance | مسافة هامنغ | 04b |
| popcount / bit count | `popcount` in `en` / عدّ البتات | 04b |
| binary descriptor | واصف ثنائي | 04b |

## Numerical optimization (num-opt posts 02 to 05)

Terms from the Arabic numerical-optimization posts 02 to 05 that the SLAM posts may reuse. "First used" names the num-opt post. Terms already listed above (Jacobian, residual, pose, odometry, drift, loop closure, ground truth, median, linear convergence, derivative) are not repeated.

| English | Arabic | First used |
|---|---|---|
| gradient descent (GD) | النزول التدرّجي | num-opt 02 |
| steepest descent | النزول الأشد انحدارًا | num-opt 02 |
| step size | حجم الخطوة | num-opt 02 |
| line search | البحث الخطي ("backtracking line search": البحث الخطي بالتراجع) | num-opt 02 |
| backtracking | التراجع | num-opt 02 |
| Armijo condition | شرط أرميخو | num-opt 02 |
| eigenvalue / eigenvalues | قيمة ذاتية / القيم الذاتية | num-opt 02 |
| Hessian | المصفوفة الهيسية | num-opt 01a; with `en` in 02 |
| condition number | عدد الشرط | num-opt 01a |
| chain rule | قاعدة السلسلة | num-opt 02 |
| dot product | الضرب النقطي | num-opt 02 |
| finite differences / central finite differences | الفروق المنتهية / الفروق المنتهية المركزية | num-opt 01b; 05 |
| double precision | الدقة المضاعفة | num-opt 02 |
| rounding (error) | أخطاء التقريب | num-opt 02 |
| whiten / whitening | نبيّض / التبييض | num-opt 02; 05 |
| block-diagonal (matrix) | مصفوفة قطرية كتلية | num-opt 02 |
| preconditioning | التكييف المسبق | num-opt 02 (prose); with `en` in 04 |
| input centering | توسيط المدخل | num-opt 02 |
| Gauss-Newton (GN) | غاوس-نيوتن / طريقة غاوس-نيوتن | num-opt 02 |
| Levenberg-Marquardt (LM) | ليفنبرغ-ماركوارت / طريقة ليفنبرغ-ماركوارت | num-opt 02 |
| Newton's method / Newton-Raphson | طريقة نيوتن / طريقة نيوتن-رافسون | num-opt 03 |
| quadratic convergence (converge quadratically) | التقارب التربيعي (تتقارب تقاربًا تربيعيًّا) | num-opt 03 |
| positive semi-definite | موجبة شبه التحديد | num-opt 03 |
| singular (matrix) | منفردة | num-opt 04 |
| damping / damping parameter | التخميد / معامل التخميد | num-opt 04 |
| damped normal equations | المعادلات الناظمية المخمَّدة | num-opt 04 |
| gain ratio | نسبة الكسب | num-opt 04 |
| trust region / trust-region methods | منطقة الثقة / طرائق منطقة الثقة | num-opt 04 |
| wrong basins | الوديان الخاطئة | num-opt 04 |
| global (convergence) | عامّ | num-opt 04 |
| overshoot | تجاوز الهدف | num-opt 05 |
| pose graph | مخطط وضعيات | num-opt 05 (SLAM 00a has "تحسين مخطط الوضعيات") |
| edge (graph) | حافة (also "edge" of an image in 04a; context tells them apart) | num-opt 05 |
| gauge freedom / gauge fixing | حرية المرجع / تثبيت المرجع (was حرية المعايرة / تثبيت المعايرة until 2026-12-24; see Open conflicts) | num-opt 05; 00b |
| local minimum | قيمة صغرى محلية | num-opt 05 |
| sparse | متناثرة | num-opt 01a; with `en` in 05 |
| fill-reducing ordering | ترتيب يقلّل الامتلاء | num-opt 05 |
| angle wrapping | التفاف الزاوية | num-opt 05 |
| manifold | متعدّد الطيّات | num-opt 05 |
| special Euclidean group | الزمرة الإقليدية الخاصة | num-opt 05 (as SE(3) in SLAM 01b) |
| robust cost functions | دوال تكلفة متينة | num-opt 05 |
| chi-squared (variable) | (متغيّر) كاي تربيع | num-opt 05 |
| wall time | الزمن الفعلي | num-opt 05 |
| scan matching | مطابقة المسح | num-opt 05 |
| wheel encoders | مُرمِّزات العجلات | num-opt 05 |
| convex relaxations / chordal relaxations | الاسترخاءات المحدّبة / الاسترخاءات الوترية | num-opt 05 |
| Manhattan world | «عالم مانهاتن» | num-opt 05 |

Note: "contour lines" is "خطوط الكفاف" (indefinite "خطوط كفاف", "contour map" خريطة كفاف) everywhere, SLAM and num-opt (unified 2026-12-22; "خطوط تساوٍ" is no longer used).

## Numerical optimization foundations (num-opt posts 00a to 05c)

Added 2026-12-24 after the full EN + AR review of the 14 num-opt posts; these are the terms the Arabic posts now use consistently. Already in the tables above and not repeated: condition number (عدد الشرط), identity (المصفوفة المحايدة; never "مصفوفة الوحدة"), double precision (الدقة المضاعفة), factor العامل vs coefficient معامل (row "factor" in Lens distortion), refine ينقّح vs optimize يحسّن (row "subpixel refinement"), gradient descent (النزول التدرّجي), wrong basins.

Grammar:
- Gauss-Newton / GN is feminine (it is a "طريقة"): "غاوس-نيوتن تتقارب", "غاوس-نيوتن الصرفة". Levenberg-Marquardt / LM likewise.
- Gradient descent / GD is masculine (it is "النزول التدرّجي"): "النزول التدرّجي يتعرّج", "GD يحتاج".
- Post labels in Arabic prose use Arabic part letters: 00أ، 00ب، 01ب، 05ج (not 01a). File names and URLs stay as they are.

| English | Arabic | First used |
|---|---|---|
| least squares | المربعات الصغرى | num-opt 00a |
| cost function | دالة التكلفة | num-opt 00a |
| objective / loss (function) | دالة الهدف / دالة الخسارة | num-opt 00a |
| measurement model | نموذج القياس | num-opt 00a |
| beacon | منارة | num-opt 00a |
| range (measured distance to a beacon) | مسافة | num-opt 00a |
| bearing (direction to a beacon) | زاوية الاتجاه | num-opt 00a |
| heading (θ of a robot pose) | التوجّه (not "الاتجاه", which would collide with bearing; same word as orientation in 04b) | num-opt 00a |
| covariance / covariance matrix | التغاير / مصفوفة التغاير | num-opt 00b |
| variance | التباين | num-opt 00b |
| standard deviation | الانحراف المعياري | num-opt 00b |
| information matrix | مصفوفة المعلومات | num-opt 00b |
| ellipse (uncertainty ellipse) | القطع الناقص | num-opt 00b |
| soft / hard constraint | قيد مرن / قيد صارم | num-opt 00b |
| equality / inequality constraint | قيد مساواة / قيد متباينة | num-opt 00b |
| optimizer | المُحسِّن | num-opt 00b |
| solver | أداة الحل | num-opt 00b |
| transpose | المنقول | num-opt 00b |
| cross terms | حدود متقاطعة | num-opt 00b |
| gradient | التدرّج | num-opt 00a |
| fit (noun; to fit = يلائم) | ملاءمة | num-opt 00a |
| slope / intercept | الميل / المقطع الصادي | num-opt 00c |
| normal equations | المعادلات الناظمية | num-opt 00c |
| Cholesky factorization | تحليل تشوليسكي | num-opt 01a |
| conditioning / well-conditioned / badly conditioned | الاشتراط / جيدة الاشتراط / سيئة الاشتراط | num-opt 01a |
| singular value(s) | القيمة المفردة / القيم المفردة | num-opt 01a |
| symmetric / positive definite | متماثلة / موجبة التحديد | num-opt 01a |
| lower- / upper-triangular | مثلثية سفلى / مثلثية عليا | num-opt 01a |
| orthonormal | متعامدة ومعيارية | num-opt 01a |
| linearization | التقريب الخطي | num-opt 01a |
| unit vector | متجه الوحدة | num-opt 01b |
| coordinate descent | النزول الإحداثي | num-opt 01b |
| range-only localization | التموضع بالمسافات وحدها | num-opt 01b |
| trilateration | التثليث بالمسافات (keep apart from triangulation = التثليث, SLAM 00a) | num-opt 01b |
| exact vs accurate | مضبوط vs دقيق | num-opt 01b |
| initial guess | التخمين الأولي | num-opt 01b |
| valley / basin (of the cost) | الوادي for both | num-opt 01b |
| orders of magnitude | رتب عشرية | num-opt 00b |
| learning rate | معدّل التعلّم | num-opt 02a |
| pure GN (no damping, no line search) | غاوس-نيوتن الصرفة | num-opt 03a |
| drop a term (from a sum or a Hessian) | إسقاط حدّ (careful: "إسقاط" is also projection; make the context clear, e.g. "نُسقط الحدّ الثاني من المجموع") | num-opt 03a |
| (random) seed | البذرة العشوائية | num-opt 05c |
| (noise) sweep | مسح (الضجيج) (not "مطابقة المسح", which is scan matching) | num-opt 05a |
| tolerance (stopping) | حدود السماح | num-opt 05c |
| RMS / RMSE | جذر متوسط المربعات (RMS in `en`) | num-opt 05c |

## Bag of words (SLAM post 07a to 07d)

Added 2026-12-24 with posts 07a to 07d. "bag of words", "place recognition", "relocalization", "loop closing", "descriptor", "histogram", "threshold", "sparse" are in the tables above.

| English | Arabic | First used |
|---|---|---|
| fingerprint (of an image) | بصمة | 07a |
| visual word | كلمة بصرية | 07a |
| vocabulary | المعجم | 07a |
| vocabulary tree | شجرة المعجم | 07a |
| clustering / cluster (noun) | العنقدة / عنقود | 07a (the cluster centre = مركز العنقود) |
| k-means / k-means++ | `k-means` / `k-means++` in `en` | 07a |
| bitwise majority vote | التصويت بالأغلبية على كل بت | 07a |
| branching factor, level, depth, leaf, node, root (of the tree) | معامل التفرّع، مستوى، عمق، ورقة، عقدة، جذر | 07a |
| words are fuzzy | الكلمات غير ثابتة | 07a |
| tf-idf / tf / idf | `tf-idf` in `en`; تكرار الكلمة / مقلوب تكرار الوثائق with `en` | 07b |
| (BoW) score | الدرجة | 07b (corner score stays درجة الركن; L1 score = درجة L1) |
| L1 norm | معيار L1 | 07b |
| overlap (of histograms) | التداخل | 07b |
| inverted file | الملف المقلوب | 07c |
| direct index (DBoW2 feature vector) | الفهرس المباشر (متجه السمات) | 07d |
| database (of keyframes) | قاعدة البيانات | 07c |
| candidate | مرشَّح | 07c |
| revisit (query with a place seen before) | عودة (إلى مكان) | 07c |
| precision / recall | الدقة / الاستدعاء (with `en` at first use; "الدقة" also appears in "double precision" = الدقة المضاعفة, context tells them apart) | 07c |
| grey zone (between same place and different place) | المنطقة الرمادية | 07c |
| near miss | إخفاق قريب | 07d |
| brute force | القوة الغاشمة | 07d |
| epipolar line (from ground-truth poses) | الخط القطبي (already above) | 07d |
| vector (BoW) | متجه | 07b |

## Local mapping (SLAM post 08a to 08f)

Added 2026-12-24 with posts 08a to 08f. "keyframe", "covisibility graph", "map point", "bundle adjustment", "parallax", "epipolar line", "epipole", "reprojection error", "inlier / outlier", "ratio test", "Hamming distance", "Levenberg-Marquardt", "normal equations (المعادلات الناظمية)", "block-diagonal", "Huber", "chi-squared", "triangulation" (التثليث, 00a) are in the tables above. Part letters in titles: أ ب ج د هـ و (08أ to 08و).

| English | Arabic | First used |
|---|---|---|
| local mapping (the thread) | رسم الخرائط المحلي | 00a, 08a |
| culling (map points, keyframes) | التنقية / تُنقّى (a point or keyframe is removed); "استُبعدت" for culled points in prose | 08a |
| recent (map) points | النقاط الحديثة | 08a |
| found ratio / visible / found | نسبة العثور / مرئية / معثور عليها | 08a |
| weighted observations | مشاهدات موزونة | 08a |
| normal (of a map point) | الناظم | 08a |
| fusion / fuse (duplicate points) | الدمج / يدمج; duplicates = نقاط مكرّرة | 08d |
| target keyframes | إطارات مفتاحية هدف | 08d |
| local / fixed / free keyframes | إطارات مفتاحية محلية / ثابتة / حرة | 08d |
| gate (chi-square gating) | الفرز بكاي تربيع (as in 06b) | 08d |
| epipolar search | البحث القطبي | 08b |
| scale consistency | اتساق المقياس | 08c |
| DLT (direct linear transform) | التحويل الخطي المباشر `{{< en >}}(DLT, direct linear transform){{< /en >}}` at first use, DLT in `en` after | 08c |
| Schur complement | مكمّل شور | 08e |
| gauge (in BA) | حرية المرجع `{{< en >}}(gauge){{< /en >}}` (see Open conflicts: المعايرة) | 08d |
| mapper (the local mapping code, ours or ORB-SLAM2's) | راسم الخرائط (masculine, construct form: "راسمَ الخرائط", "لراسم الخرائط"; "our mapper" = "راسم الخرائط عندنا"; "the mapper of post 08" = "راسم الخرائط من المقال 08"); `{{< en >}}(mapper){{< /en >}}` at first use. Replaced "المرسم" (24 uses in 08a, 08c, 08e, 08f, 09a, 10d, 10f) on 2026-12-24 | 08a |
| ablation (stages switched on and off) | تجارب الإيقاف / `{{< en >}}(ablation){{< /en >}}` at first use | 08a, 08f |
| redundant (keyframe) | زائد | 08f |
| start frame | إطار بداية | 08f |

## Relocalization (SLAM post 09a to 09e)

Added 2026-12-24 with posts 09a to 09e. "relocalization" (إعادة التموضع), "keyframe", "candidate", "inverted file", "direct index", "ratio test", "inlier / outlier", "Gauss-Newton", "Huber", "chi-squared", "ground truth", "ATE", "histogram", "noise" are in the tables above. Part letters in titles: أ ب ج د هـ (09أ to 09هـ).

| English | Arabic | First used |
|---|---|---|
| lost (tracking), the `LOST` state | ضاع التتبّع / الحالة `LOST` | 09a |
| gap (frames removed or lost) | فجوة | 09a |
| query (frame used as the query) | الاستعلام | 09a (also 07c) |
| covisible neighbours | الجيران المشتركون في الرؤية | 09a |
| group (of a keyframe and its neighbours) | مجموعة | 09a |
| accumulated score | الدرجة المتراكمة | 09a |
| PnP (perspective-n-point) | PnP (`{{< en >}}perspective-n-point{{< /en >}}` at first use) | 09b |
| minimal set / minimal sample | المجموعة الدنيا / العيّنة الدنيا | 09b, 09c |
| hypothesis (a pose from a minimal sample) | فرضية | 09b |
| control points (EPnP) | نقاط التحكّم | 09b |
| barycentric weights | الأوزان المركزية | 09b |
| null space | الفضاء الصفري | 09b |
| rigid motion / rigid alignment | الحركة الصلبة / المحاذاة الصلبة | 09b |
| RANSAC (random sample consensus) | RANSAC (الإجماع على عيّنة عشوائية, with `en` at first use) | 09c |
| refit (re-estimate on the inliers) | إعادة الملاءمة | 09c |
| gate (inlier limit that decides acceptance) | البوابة | 09c, 09d |
| search by projection | البحث بالإسقاط (as in 06a) | 09d |
| new place (not in the map) | مكان جديد / مكان ليس في الخريطة | 09e |
| confident wrong answer | جواب خاطئ واثق | 09e |

## Loop closing (SLAM post 10a to 10g)

Added 2026-12-24 with posts 10a to 10g. "loop closing" (إغلاق الحلقات), "drift" (الانجراف), "keyframe", "covisibility graph", "candidate", "bag of words", "score", "pose graph", "bundle adjustment", "RANSAC", "inlier / outlier", "Huber", "chi-squared", "gauge", "ground truth", "ATE", "Jacobian", "Levenberg-Marquardt", "eigenvalue", "quaternion", "closed form", "fusion / fuse", "culling", "scale ambiguity", "monocular", "stereo", "thread" are in the tables above. Part letters in titles: أ ب ج د هـ و ز (10أ to 10ز).

| English | Arabic | First used |
|---|---|---|
| loop candidate | مرشَّح حلقة | 10a |
| covisibility consistency (3 keyframes in a row) | اتساق الرؤية المشتركة | 10a |
| consistent group | مجموعة متسقة | 10a |
| similarity transform (Sim3) | تحويل التشابه `{{< en >}}(Sim3){{< /en >}}` at first use, Sim3 in `en` after | 10a |
| fixed scale (`fixScale`) | المقياس الثابت (`fixScale` stays code) | 10b |
| Horn's method | طريقة هورن | 10b |
| centroid (of a point set) | مركز الثقل (as in 04b) | 10b |
| scale drift | انجراف المقياس | 10b |
| minimal sample (3 points) | العيّنة الدنيا (as in 09c) | 10b |
| guided search (search by Sim3) | البحث الموجَّه بالتحويل | 10c |
| refinement (of the Sim3) | تنقيح التحويل (as in 03b: ينقّح) | 10c |
| false loop | حلقة زائفة | 10c |
| loop correction | تصحيح الحلقة | 10e |
| corrected pose | الوضعية المصحَّحة | 10e |
| spanning tree | الشجرة الممتدة `{{< en >}}(spanning tree){{< /en >}}` | 10e |
| essential graph | المخطط الأساسي `{{< en >}}(essential graph){{< /en >}}` | 10e |
| strong covisibility edge | حافة رؤية مشتركة قوية | 10e |
| loop edge | حافة الحلقة | 10e |
| relative pose constraint | قيد الوضعية النسبية | 10e |
| global bundle adjustment | ضبط الحزم العام `{{< en >}}(global bundle adjustment){{< /en >}}` | 10f |
| merge (the result of the global BA into the map) | دمج نتيجة الضبط العام | 10f |
| ablation | تجارب الإيقاف (as in 08) | 10f |
| localization-only mode | وضع التموضع فقط | 10g |
| loop connections (new covisibility links made by the correction) | وصلات الحلقة | 10e |
| attempt (a consistent candidate looked at by the Sim3 stage) | محاولة | 10d |
| gauge (as used for the pose graph) | تثبيت المرجع `{{< en >}}(gauge){{< /en >}}` at first use, حرية المرجع for the freedom itself (was المقياس الإحداثي until 2026-12-24; same concept as 08d, see Open conflicts) | 10e |
| online trajectory (the pose the tracker had at every frame) | المسار أثناء التشغيل | 10g |
| initializer (monocular) | المُهيِّئ | 10g |
| Horn's closed form | صيغة هورن المغلقة | 10b |

## GStreamer series and the gstreamer-hpp post

Added 2026-12-24. The GStreamer posts have no glossary of their own; keep their terms here.

| English | Arabic | First used |
|---|---|---|
| codec | المِرماز (plural المَراميز), `{{< en >}}(codec){{< /en >}}` at first use. Only for the codec itself (H.264, VP9, AV1, "container vs codec"). Encoding the action stays "الترميز" ("سرعة الترميز", "ترميز الفيديو", "بترميز H.264"), the encoder stays "المرمِّز", the decoder "مفكّك الترميز". Replaced 15 uses of "الترميز / ترميزات" meaning codec in post02 and post04 on 2026-12-24; the gstreamer-hpp post had none | 02 |
