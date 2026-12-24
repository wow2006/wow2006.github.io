---
title: "المقال 07: إضافة الصوت إلى ملف الفيديو باستخدام GStreamer بلغتي C++20 وRust"
date: 2026-07-28T22:15:03+03:00
toc: false
images:
series: ["gstreamer"]
tags:
  - gstreamer
  - linux
  - cpp
  - rust
---

شغّل المقال 06 الملف `big_buck_bunny_720p_h264.mov` بلا صوت. في الملف مسار صوت {{< en >}}AAC{{< /en >}}، وقد فكّ `decodebin` ترميزه، ثم رمته الدالة الراجعة لـ`pad-added`:

```cpp
if (!pad_type.starts_with("video/x-raw") || gst_pad_is_linked(convert_sink)) {
    return;
}
```

كانت تلك العودة المبكرة هي السبب الوحيد لغياب الصوت. لم يكن في خط المعالجة أي نقص آخر في دعم الصوت؛ بل ببساطة لم يكن هناك فرع صوتي يرتبط به المنفذ. وهذا المقال يضيف واحدًا: سلسلة وجهة ثانية، ودالة راجعة تختار الوجهة بحسب ما يحمله المنفذ بدلًا من رفض كل ما ليس فيديو.

هذا هو التمرين 1 من المقال 06، محلولًا باللغتين.

## المتطلبات {#prerequisites}

إعداد المقال 06 يبقى كما هو: الأدوات نفسها، والملف نفسه `big_buck_bunny_720p_h264.mov`. لا تحتاج جهة {{< en >}}Rust{{< /en >}} إلى حزم جديدة، ولا تحتاج جهة {{< en >}}C++{{< /en >}} إلى وحدة `pkg-config` جديدة. فـ`audioconvert` و`autoaudiosink` موجودان في `gst-plugins-base` و`gst-plugins-good`، وقد ثبّتهما سابقًا في المقال 00.

## شيفرة المشروع {#project-source-code}

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post07/cpp/main.cpp" region="create-project" link="false" >}}

{{< code file="gstreamer/post07/cpp/main.cpp" region="code" link="false" >}}

ترجِمه وشغّله:

{{< code file="gstreamer/post07/cpp/main.cpp" region="build-run" link="false" >}}
{{< /tab >}}

{{< tab "Rust" >}}
{{< code file="gstreamer/post07/rust/src/main.rs" region="create-project" link="false" >}}

{{< code file="gstreamer/post07/rust/src/main.rs" region="code" link="false" >}}

شغّله:

{{< code file="gstreamer/post07/rust/src/main.rs" region="build-run" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

## إنشاء العناصر {#creating-the-elements}

ستة عناصر الآن بدلًا من أربعة. `filesrc` و`decodebin` كما هما، وما زال المساران يتشاركانهما: يفصل `decodebin` الحاوية ويفكّ ترميز المسارين الأوّليين *كليهما* سواء استهلكناهما أم لا. الجديد أن الذيل الوحيد `videoconvert → autovideosink` يصبح ذيلين مستقلين:

- `videoconvert → autovideosink`
- `audioconvert → autoaudiosink`

لاحظ الأسماء في نسخة {{< en >}}C++{{< /en >}}: فـ`video_convert` و`audio_convert` ليسا للزينة. تبحث الدالة الراجعة عن العناصر بأسمائها أثناء التشغيل، وسنصل إلى ذلك أدناه.

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post07/cpp/main.cpp" region="code-create-elements" link="false" >}}
{{< /tab >}}
{{< tab "Rust" >}}
{{< code file="gstreamer/post07/rust/src/main.rs" region="code-create-elements" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

يؤدي `audioconvert` في جهة الصوت العمل نفسه الذي يؤديه `videoconvert` في جهة الفيديو: التفاوض على تنسيق تستطيع الوجهة قبوله فعلًا. يعطينا `decodebin` ما ينتجه مفكّك ترميز {{< en >}}AAC{{< /en >}} أيًّا كان، بتنسيق عيّنات وترتيب قنوات وتشابك {{< en >}}(interleaving){{< /en >}} معيّن، بينما يريد جهاز الإخراج شيئًا محددًا خاصًّا به. فيقع `audioconvert` بينهما ويوفّق بين الاثنين.

## ربط ما يمكن ربطه مسبقًا {#linking-what-we-can-upfront}

ثلاث وصلات ثابتة هذه المرة بدلًا من اثنتين، واحدة لكل زوج من منافذ {{< en >}}Always{{< /en >}}:

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post07/cpp/main.cpp" region="code-link-elements" link="false" >}}
{{< /tab >}}
{{< tab "Rust" >}}
{{< code file="gstreamer/post07/rust/src/main.rs" region="code-link-elements" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

قبل أن يبدأ خط المعالجة، لدينا `filesrc → decodebin` في جهة، وذيلان غير موصولين في الجهة الأخرى. والفجوتان تُغلقان من الدالة الراجعة نفسها.

## ربط المنافذ الديناميكية في {{< en >}}decodebin{{< /en >}} {#connecting-decodebins-dynamic-pads}

أجابت الدالة الراجعة في المقال 06 عن سؤال بنعم أو لا: هل هذا المنفذ فيديو؟ أما هذه فتجيب عن سؤال توجيه: إلى *أيّ* فرع ينتمي هذا المنفذ؟ الإشارة نفسها، والإطلاقان نفسهما، لكن الإطلاقين كليهما يؤديان عملًا الآن.

وصل الإشارة هو الموضع الذي تفترق فيه اللغتان، لذا يستحق أن ننظر إليه مباشرةً:

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post07/cpp/main.cpp" region="code-decoder-signal" link="false" >}}
{{< /tab >}}
{{< tab "Rust" >}}
{{< code file="gstreamer/post07/rust/src/main.rs" region="code-decoder-signal" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

تعطي {{< en >}}C++{{< /en >}} الدالةَ الراجعة خطَّ المعالجة وتتركها تجد المحوّل الصحيح باسمه؛ أما {{< en >}}Rust{{< /en >}} فتلتقط منفذَي الوجهة كليهما في الإغلاق وتختار بينهما. والطريقتان صحيحتان، وانظر [طريقتان للوصول إلى المحوّل الصحيح](#two-ways-to-reach-the-right-converter) لتعرف لماذا انتهتا مختلفتين.

الدالة الراجعة نفسها:

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post07/cpp/main.cpp" region="code-pad-added" link="false" >}}
{{< /tab >}}
{{< tab "Rust" >}}
{{< code file="gstreamer/post07/rust/src/main.rs" region="code-pad-added" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

الشكل واحد في اللغتين: اقرأ الإمكانيات، وخذ نوع الوسائط من البنية الأولى، وحوّله إلى منفذ وجهة، وانسحب عند أي شيء لا نعرفه، ثم اربط. وللفرع `else { return; }` أهميته: فـ`decodebin` سيعطيك عن طيب خاطر منفذ ترجمة أو نص موقَّت من حاوية فيها واحد، وربط ذلك بـ`audioconvert` يفشل عند التفاوض على الإمكانيات لا عند `gst_pad_link`، وهذا خطأ أصعب قراءةً بكثير.

وفحص «هل هو مربوط مسبقًا»، الذي وصفه المقال 06 بأنه تفصيل دقيق، صار الآن يحمل عبئًا حقيقيًا. فملف فيه مساران صوتيان يطلق `pad-added` مرتين بـ`audio/x-raw`، ومنفذ الوجهة في `audioconvert` منفذ {{< en >}}Always{{< /en >}}، فلا يمكن ربط إلا واحد منهما بالضبط. ودون هذا الحارس، تعيد محاولة الربط الثانية `GST_PAD_LINK_WAS_LINKED` وتطبع خطأً مع أن الملف صالح للتشغيل تمامًا. ومعه يفوز المسار الأول وتُتجاهل البقية.

## طريقتان للوصول إلى المحوّل الصحيح {#two-ways-to-reach-the-right-converter}

تمرّر {{< en >}}C++{{< /en >}} خطَّ المعالجة `pipeline` على أنه `user_data` للدالة الراجعة، وتستدعي `gst_bin_get_by_name` لجلب المحوّل:

```cpp
const ElementPtr converter{
    gst_bin_get_by_name(GST_BIN(pipeline), converter_name)};
```

تعيد `gst_bin_get_by_name` *مرجعًا جديدًا*، ولهذا تذهب النتيجة مباشرةً إلى `ElementPtr`: فالبحث يزيد عدّاد المراجع، ونسيان التحرير المقابل هنا يسرّب عنصرًا لكل منفذ، داخل دالة راجعة، وهو أسوأ مكان ممكن للتسريب. و`ElementPtr` يجعل الأمر خارج دائرة القرار.

أما {{< en >}}Rust{{< /en >}} فتلتقط المنفذين مباشرةً:

```rust
decoder.connect_pad_added(move |_decoder, src_pad| {
    on_pad_added(src_pad, &video_sink_pad, &audio_sink_pad);
});
```

هذا هو القيد نفسه من المقال 06 دون تغيير: الإغلاق مملوك لـ`decodebin`، المملوك لـ`pipeline`، فإغلاق يلتقط `pipeline` سيغلق دورة مراجع لا يستطيع عدّ المراجع في {{< en >}}GObject{{< /en >}} أن يراها. والتقاط منفذَي الوجهة يتفادى ذلك، وهو أرخص على أي حال: لا بحث بالاسم على خيط التدفق {{< en >}}(streaming thread){{< /en >}}. وتستطيع {{< en >}}C++{{< /en >}} أن تلتقط المنفذين بالطريقة نفسها ببنية صغيرة في `user_data`؛ لكننا عرضنا البحث بالاسم هنا لأنه النمط الذي ستصادفه باستمرار في شيفرة {{< en >}}GStreamer{{< /en >}} الموجودة بلغة {{< en >}}C{{< /en >}}، ولأنه يتّسع لدوال راجعة تحتاج إلى الوصول إلى عناصر لم تُعطَ لها مسبقًا.

وتدفع نسخة {{< en >}}C++{{< /en >}} ثمن هذه المرونة: فـ`gst_bin_get_by_name` يمرّ على أبناء مجموعة العناصر مقارنًا السلاسل النصية، وخطأ إملائي في `"audio_convert"` يصبح `nullptr` وقت التشغيل لا خطأ ترجمة. أما المنفذان الملتقطان في {{< en >}}Rust{{< /en >}} فيُفحصان حين تعمل `main`، قبل أن يتحرك خط المعالجة أصلًا.

## تشغيله {#running-it}

```bash
./gstreamer-play-file big_buck_bunny_720p_h264.mov
# Dynamic pad created, type: video/x-raw
# Dynamic pad created, type: audio/x-raw
# End of stream
```

السطران نفسهما كما في المقال 06، لكن هذه المرة يُربط المنفذان كلاهما، ويُعرض {{< en >}}Big Buck Bunny{{< /en >}} بالصوت.

ويبقى الصوت والصورة متزامنين دون أن نفعل شيئًا، وهذا يستحق التوقف عنده. فالوجهتان كلتاهما تعملان على ساعة خط المعالجة نفسها، والفرعان كلاهما يحملان الطوابع الزمنية نفسها التي وضعها `decodebin` على المخازن المؤقتة، فتعرض كل وجهة مخازنها حين يحين وقت عرضها. التزامن ليس شيئًا يرتّبه التطبيق؛ بل ينتج من الساعة والطوابع الزمنية.

## الخلاصة {#summary}

- كان الصوت يُفكّ ترميزه أصلًا في المقال 06؛ وكانت `return` في الدالة الراجعة عند المنافذ التي ليست فيديو هي كل ما يفصلنا عن الصوت.
- فرعا وجهة الآن: `videoconvert → autovideosink` و`audioconvert → autoaudiosink`، وكلاهما مربوط ربطًا ثابتًا مسبقًا، وكلاهما ينتظر منفذ {{< en >}}Sometimes{{< /en >}} من `decodebin`.
- توجّه الدالة الراجعة لـ`pad-added` المنافذَ بحسب نوع الوسائط في إمكانيات المنفذ بدلًا من تصفيتها لنوع واحد، وتعود مبكرًا عند أي شيء ليس `video/x-raw` ولا `audio/x-raw`.
- يمنع حارس «هل هو مربوط مسبقًا» المسارَ الصوتي الثاني من إنتاج خطأ `GST_PAD_LINK_WAS_LINKED` زائف.
- تصل {{< en >}}C++{{< /en >}} إلى المحوّل بـ`gst_bin_get_by_name` (مرجع جديد، فاحفظه في `ElementPtr`)؛ وتلتقط {{< en >}}Rust{{< /en >}} منفذَي الوجهة في الإغلاق، مع بقائها متجنّبةً التقاط `pipeline` الذي سيكوّن دورة مراجع.
- تزامن الصوت والصورة يأتي مجانًا من ساعة خط المعالجة المشتركة والطوابع الزمنية لمفكّك الترميز.

## تمارين {#exercises}

1. ضع `queue` بين `decodebin` وكل محوّل. شغّل ملفًا يتشابك فيه الصوت والفيديو تشابكًا سيئًا وقارن، فهذا هو الفرق بين خيط واحد يدفع الفرعين وخيطين يفعلان ذلك كلٌّ على حدة.
2. استبدل `autoaudiosink` بـ`audioresample ! autoaudiosink`، وشغّل ملفًا لا يدعم جهاز الإخراج معدل عيّناته أصلًا. كيف يبدو الخطأ دون `audioresample`؟
3. عالج `no-more-pads` إضافةً إلى `pad-added`، وأبلغ عن الفروع التي رُبطت في النهاية حين يعلن `decodebin` انتهاءه. شغّله على ملف صوتي فقط.
4. استخدم `GST_DEBUG_DUMP_DOT_DIR` لتفريغ رسم خط المعالجة بعد أن تُطلق `pad-added` مرتين، وانظر ما الذي بناه `decodebin` فعلًا داخل نفسه لكل فرع.
