---
title: "المقال 06: تشغيل ملف فيديو باستخدام GStreamer بلغتي C++20 وRust"
date: 2026-07-25T12:28:10+03:00
toc: false
images:
series: ["gstreamer"]
tags:
  - gstreamer
  - linux
  - cpp
  - rust
---

في المقال 04 شغّلنا ملف فيديو بخط معالجة واحد من `gst-launch-1.0`:

```bash
gst-launch-1.0 filesrc location=big_buck_bunny_720p_h264.mov ! decodebin ! videoconvert ! autovideosink
```

يعمل هذا الأمر ذو السطر الواحد لأن `gst-launch-1.0` يربط خرج `decodebin` نيابةً عنا فور ظهوره. وقد شرح المقال 05 بالضبط ما هذا الخرج: منفذ {{< en >}}Sometimes{{< /en >}} يُنشأ أثناء التشغيل حين يتعرّف `decodebin` على محتوى الحاوية. وخارج `gst-launch-1.0` لا شيء يربط منفذ {{< en >}}Sometimes{{< /en >}} تلقائيًا، بل على التطبيق أن يفعل ذلك.

في هذا المقال نبني خط المعالجة نفسه مباشرةً فوق واجهة {{< en >}}GStreamer{{< /en >}} البرمجية، أولًا بـ{{< en >}}C++20{{< /en >}} ثم بـ{{< en >}}Rust{{< /en >}}، ونربط منفذ `decodebin` بأنفسنا.

استخدم المقال 03 واجهة {{< en >}}GStreamer{{< /en >}} البرمجية بلغة {{< en >}}C{{< /en >}} الخالصة من ملف `.cpp`، وحرّر كل شيء يدويًا بـ{{< en >}}unref{{< /en >}} بعد الانتهاء منه. كان خط المعالجة ذاك ثابتًا تمامًا، فكان لكل استدعاء `gst_object_unref` مكان واحد واضح غير مشروط. أما خط المعالجة هذا فليس ثابتًا: منفذ يظهر في منتصف العمل، وعنصر قد يفشل إنشاؤه، وربط قد يفشل. لذا تعتمد جهة {{< en >}}C++{{< /en >}} هذه المرة على `std::unique_ptr` وإضافتين أخريين من {{< en >}}C++20{{< /en >}} لتصعّب الخطأ في مسارات الفشل هذه. والمزيد عن ذلك في [إدارة أعمار الكائنات](#managing-object-lifetimes).

## المتطلبات {#prerequisites}

إذا اتبعت المقال 03، فأدواتك جاهزة للغتين. ويستخدم هذا المقال الملف نفسه `big_buck_bunny_720p_h264.mov` الذي نزّلناه في المقال 04، فنزّله الآن إن لم يكن لديك.

## شيفرة المشروع {#project-source-code}

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post06/cpp/main.cpp" region="create-project" link="false" >}}

{{< code file="gstreamer/post06/cpp/main.cpp" region="code" link="false" >}}

ترجِمه وشغّله:

{{< code file="gstreamer/post06/cpp/main.cpp" region="build-run" link="false" >}}
{{< /tab >}}

{{< tab "Rust" >}}
{{< code file="gstreamer/post06/rust/src/main.rs" region="create-project" link="false" >}}

{{< code file="gstreamer/post06/rust/src/main.rs" region="code" link="false" >}}

لا نحتاج إلى أي حزم {{< en >}}(crates){{< /en >}} جديدة غير ما أضافه المقال 03، فـ`pad-added` جزء من الحزمة الأساسية `gstreamer`. شغّله:

{{< code file="gstreamer/post06/rust/src/main.rs" region="build-run" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

## إنشاء العناصر {#creating-the-elements}

أربعة عناصر هذه المرة، أي عنصر واحد أكثر من سلسلة المقال 03: `filesrc` و`decodebin` و`videoconvert` و`autovideosink`. و`decodebin` هو الذي يؤدي العمل المثير للاهتمام: يقرأ الحاوية، ويجد مسار {{< en >}}H.264{{< /en >}} داخلها، ويعثر على مفكّك ترميز له، ثم يعرض النتيجة المفكوكة على منفذ ينشئه بعد أن يستقر كل ذلك.

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post06/cpp/main.cpp" region="code-create-elements" link="false" >}}
{{< /tab >}}
{{< tab "Rust" >}}
{{< code file="gstreamer/post06/rust/src/main.rs" region="code-create-elements" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

## ربط ما يمكن ربطه مسبقًا {#linking-what-we-can-upfront}

من الوصلات الثلاث في خط المعالجة هذا، يمكن إنشاء اثنتين فقط قبل أن يبدأ خط المعالجة بالعمل. منفذ المصدر في `filesrc` ومنفذ الوجهة في `decodebin` كلاهما من نوع {{< en >}}Always{{< /en >}}، فهذا الربط ثابت، وكذلك الحال مع `videoconvert` و`autovideosink`. أما *خرج* `decodebin` فهو منفذ {{< en >}}Sometimes{{< /en >}} الوحيد في السلسلة، لذا هو الربط الوحيد الذي لا نستطيع إنشاءه بعد:

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post06/cpp/main.cpp" region="code-link-elements" link="false" >}}
{{< /tab >}}
{{< tab "Rust" >}}
{{< code file="gstreamer/post06/rust/src/main.rs" region="code-link-elements" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

بعد ذلك يبدو خط المعالجة هكذا: `filesrc → decodebin` في جهة، و`videoconvert → autovideosink` في الجهة الأخرى، وبينهما فجوة لا تُغلق إلا حين يبدأ خط المعالجة بنقل البيانات.

## ربط المنفذ الديناميكي في {{< en >}}decodebin{{< /en >}} {#connecting-decodebins-dynamic-pad}

يطلق `decodebin` الإشارة `pad-added` كلما عرض منفذًا جديدًا، أي مرة لكل مسار أوّلي {{< en >}}(elementary stream){{< /en >}} يجده. ويحتوي `big_buck_bunny_720p_h264.mov` على مسار فيديو {{< en >}}H.264{{< /en >}} ومسار صوت {{< en >}}AAC{{< /en >}}، فتُستدعى الدالة الراجعة أدناه مرتين، ولا نريد أن نتصرّف إلا مع مسار الفيديو، تمامًا كما فعل خط معالجة `gst-launch-1.0` في المقال 04 ضمنيًا.

قبل كتابة الدالة الراجعة، نحتاج إلى منفذ الوجهة في `videoconvert`، وهو ما سنربط به في النهاية، وإلى وصل الإشارة نفسه:

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post06/cpp/main.cpp" region="code-decoder-signal" link="false" >}}
{{< /tab >}}
{{< tab "Rust" >}}
{{< code file="gstreamer/post06/rust/src/main.rs" region="code-decoder-signal" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

داخل الدالة الراجعة، نقرأ الإمكانيات المتفاوَض عليها للمنفذ الجديد لنقرّر إن كان هو المسار الذي نريده، فنربطه إن كان كذلك، ونتركه وشأنه إن لم يكن:

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post06/cpp/main.cpp" region="code-pad-added" link="false" >}}
{{< /tab >}}
{{< tab "Rust" >}}
{{< code file="gstreamer/post06/rust/src/main.rs" region="code-pad-added" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

(الشيفرة الكاملة أعلاه تفحص نتيجة الربط بدلًا من تجاهلها؛ وقد اختصرناها هنا لسهولة القراءة.) شغّل أيًّا من النسختين على الملف التجريبي، وستُستدعى الدالة الراجعة مرتين:

```
Dynamic pad created, type: video/x-raw
Dynamic pad created, type: audio/x-raw
```

يُربط الأول فقط. أما الثاني فيُترك معلّقًا عن قصد: فـ`multiqueue` الداخلي في `decodebin` يُسقط بيانات المنافذ التي لم يصلها أحد بدلًا من أن يعطّل المسارات الموصولة، فيُهمَل مسار الصوت بصمت بدلًا من أن يوقف التشغيل.

ولفحص «هل هو مربوط مسبقًا» أهمية لسبب أدقّ أيضًا: استدعاء `gst_pad_link` على منفذ وجهة مربوط مسبقًا خطأ، ولا شيء يمنع الإشارة من أن تُطلق مجددًا لأسباب لا علاقة لها بمسارينا، كمسار فيديو ثانٍ أو إطلاق مكرر، لذا يستحق الاحتياط له حتى هنا.

## إدارة أعمار الكائنات {#managing-object-lifetimes}

كان لخط معالجة المقال 03 شكل واحد يتقرّر بالكامل عند البدء، فكان لكل `gst_object_unref` مكان واحد واضح غير مشروط. أما خط المعالجة هذا فينشئ خمسة كائنات بعدّاد مراجع {{< en >}}(reference-counted){{< /en >}} قبل أن نعرف إن كانت كلها ستنجح، ويصل إشارة في الوسط، وفيه ثلاث نقاط منفصلة للعودة المبكرة. ومطابقة كل منها باستدعاء التنظيف اليدوي الصحيح هي بالضبط نوع المحاسبة الذي يسهل إتقانه مرة وإفساده في المرة الثانية التي يلمس فيها أحدٌ الدالة.

`std::unique_ptr` مع دالة حذف مخصّصة صغيرة {{< en >}}(custom deleter){{< /en >}} يحوّل هذه المحاسبة إلى شيء يفرضه المترجِم بدلًا من شيء علينا تذكّره:

```cpp
struct ElementDeleter {
    void operator()(GstElement* element) const noexcept {
        if (element) gst_object_unref(element);
    }
};
using ElementPtr = std::unique_ptr<GstElement, ElementDeleter>;
```

تعيد `gst_element_factory_make` القيمة `nullptr` عند الفشل، بسبب إضافة غائبة أو خطأ إملائي في اسم المصنع، وكل `ElementPtr` أعلاه يحوّل ذلك تلقائيًا إلى استدعاء للمُهدِّم {{< en >}}(destructor){{< /en >}} عند العودة المبكرة. وتأخذ `gst_bin_add_many` ملكية كل ما نعطيها، فبمجرد إضافة عنصر بنجاح، تسلّم `.release()` تلك الملكية بنظافة بدلًا من أن تترك خلفها مؤشرًا مالكًا معلّقًا:

```cpp
gst_bin_add_many(GST_BIN(pipeline.get()), source.release(), decoder.release(),
                  convert.release(), sink.release(), nullptr);
```

ومن تلك النقطة يصبح مُهدِّم `pipeline` نفسه استدعاء التنظيف الوحيد الباقي في البرنامج، فتحرير خط المعالجة يتسلسل إلى كل عنصر يملكه. و`std::string_view::starts_with` و`std::format`، وكلتاهما جديدة في {{< en >}}C++20{{< /en >}}، هما الإضافتان الأخريان اللتان تؤديان عملًا حقيقيًا هنا: الأولى تستبدل `g_str_has_prefix` بشيء يُقرأ كجملة، والثانية تستبدل التنسيق على طريقة `printf` بشيء يُفحص وقت الترجمة.

تحصل {{< en >}}Rust{{< /en >}} على الأمان المكافئ من الملكية و`Drop` مباشرةً، دون حاجة إلى نوع مغلِّف؛ ولم يحتج شيء أعلاه إلى واحد. والموضع الوحيد الذي تطلب فيه {{< en >}}Rust{{< /en >}} تفكيرًا أكثر هو بالضبط الموضع الذي لا تحتاج فيه {{< en >}}C++{{< /en >}} إلى ذلك: ما الذي يُسمح للإغلاق {{< en >}}(closure){{< /en >}} الخاص بـ`pad-added` أن يلتقطه. فـ`decodebin` مملوك لـ`pipeline`، و`decodebin` سيملك هذا الإغلاق بعد وصله؛ لذا فإغلاق يلتقط مرجعًا قويًا إلى `pipeline` نفسه سينشئ دورة مراجع لا يستطيع عدّاد المراجع أن يراها، ولن يُحرَّر أيٌّ من الكائنات الثلاثة المعنية أبدًا. أما `convert_sink_pad` فليست فيه هذه المشكلة، لأنه لا شيء في تلك الدورة يحمل مرجعًا إليه، ولهذا يلتقط الإغلاقُ المنفذَ لا خطَّ المعالجة.

## تشغيله {#running-it}

تعطي النسختان النتيجة نفسها التي أعطاها خط معالجة `gst-launch-1.0` في المقال 04: تُفتح نافذة ويُعرض {{< en >}}Big Buck Bunny{{< /en >}} بصمت، لأننا لم نربط فرعًا للصوت قط.

```bash
./gstreamer-play-file big_buck_bunny_720p_h264.mov
# Dynamic pad created, type: video/x-raw
# Dynamic pad created, type: audio/x-raw
# End of stream
```

## الخلاصة {#summary}

- أعدنا بناء خط المعالجة `filesrc ! decodebin ! videoconvert ! autovideosink` من المقال 04 فوق واجهة {{< en >}}GStreamer{{< /en >}} البرمجية، بـ{{< en >}}C++20{{< /en >}} وبـ{{< en >}}Rust{{< /en >}}.
- `filesrc → decodebin` و`videoconvert → autovideosink` وصلتان ثابتتان تُنشآن مسبقًا؛ أما خرج `decodebin` فمنفذ {{< en >}}Sometimes{{< /en >}} (المقال 05)، لذا يُربط من دالة راجعة لـ`pad-added`.
- تفحص الدالة الراجعة الإمكانيات المتفاوَض عليها لكل منفذ جديد ولا تربط إلا `video/x-raw`، مطابِقةً ما فعله خط معالجة `gst-launch-1.0` في المقال 04 تلقائيًا. ولا يعطّل منفذ الصوت غير المربوط شيئًا، لأن `multiqueue` الداخلي في `decodebin` يُسقط بيانات المنافذ التي لم يصلها أحد.
- في {{< en >}}C++20{{< /en >}}، يستبدل `std::unique_ptr` مع دوال حذف مخصّصة صغيرة استدعاءات `gst_object_unref` اليدوية، وتسلّم `.release()` الملكية إلى مجموعة العناصر {{< en >}}(bin){{< /en >}} بنظافة، وتنظّف `std::string_view::starts_with` و`std::format` موضعين كانا استدعاءات {{< en >}}C{{< /en >}} عادية.
- في {{< en >}}Rust{{< /en >}}، يعطي `Drop` الأمان نفسه دون مغلِّف، لكن على إغلاق `pad-added` أن يتجنّب التقاط `pipeline` نفسه، لتجنّب دورة مراجع لا يستطيع عدّ المراجع في {{< en >}}GObject{{< /en >}} اكتشافها.

## تمارين {#exercises}

1. وسّع خط المعالجة ليشغّل مسار صوت {{< en >}}AAC{{< /en >}} أيضًا: أنشئ `audioconvert ! audioresample ! autoaudiosink`، وأضفها إلى خط المعالجة، واربط المنفذ الثاني الذي تتجاهله الدالة الراجعة حاليًا.
2. أدخل عنصر `queue` بين `decodebin` و`videoconvert`. ما الذي يتغيّر في الخيط {{< en >}}(thread){{< /en >}} الذي تعمل عليه الدالة الراجعة؟
3. وجّه البرنامج إلى ملف لا يحتوي إلا على مسار صوتي، وانظر ماذا تفعل كل لغة حين لا يُربط فرع الفيديو أبدًا.
4. في {{< en >}}C++{{< /en >}}، أضف عبارة `requires` إلى `ElementDeleter` وأخواتها حتى لا يمكن إنشاء قالب دالة الحذف بنوع لا يعرف فعلًا كيف يحرّره، وهو استخدام أول صغير وآمن لمفهوم {{< en >}}(concept){{< /en >}} من {{< en >}}C++20{{< /en >}}.

القادم: توجيه مسار صوت {{< en >}}AAC{{< /en >}} هذا كما ينبغي. وفي مقال لاحق، تجربة `gst-discoverer-1.0`، وهي ما زالت على القائمة منذ المقال 04، قبل أن نبني خط المعالجة لا بعده.
