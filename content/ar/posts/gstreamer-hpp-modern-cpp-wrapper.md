---
title: "gstreamer.hpp: لغة C++ الحديثة مع GStreamer دون الشيفرة المتكررة"
date: 2026-07-23T10:00:00+03:00
toc: false
images:
tags:
  - gstreamer
  - linux
  - cpp
---

## أهداف التعلّم {#learning-objectives}

في نهاية هذا المقال، يُفترض أن تستطيع:

- أن تفهم لماذا وُجدت {{< en >}}gstreamer.hpp{{< /en >}} وما المشكلة التي تحلّها مقارنةً بالواجهة البرمجية الخام بلغة {{< en >}}C{{< /en >}}.
- أن تميّز الطبقتين: مقابض `gst::` غير المالكة، وأنواع `gst::raii::` المالكة.
- أن تستخدم `nonstd::expected` لمعالجة الأخطاء دون فحص مؤشرات خام أو التقاط استثناءات.
- أن تبني خط معالجة باستخدام اللغة التصريحية الصغيرة {{< en >}}(DSL){{< /en >}} في `gst::PipelineDesc`.
- أن تضيف {{< en >}}gstreamer.hpp{{< /en >}} إلى مشروع {{< en >}}CMake{{< /en >}} خاص بك.

## من أين جاءت {#where-it-came-from}

بدأت هذه المكتبة شيئًا مختلفًا تمامًا.

كنت أبني في عملي خطوط معالجة استدلال بـ{{< en >}}NVIDIA DeepStream{{< /en >}}، من النوع الذي يستقبل بثّ الكاميرات، ويشغّل نماذج كشف الأجسام على المعالج الرسومي، ويدفع البيانات الوصفية نحو المصبّ لمزيد من المعالجة. و{{< en >}}DeepStream{{< /en >}} مبنية فوق {{< en >}}GStreamer{{< /en >}}، فكان كل خط معالجة أكتبه يعني مصارعة واجهتين برمجيتين معًا: واجهة {{< en >}}GStreamer{{< /en >}} الخام بلغة {{< en >}}C{{< /en >}} لطبقة النقل، وواجهة إضافات {{< en >}}DeepStream{{< /en >}} لجانب الذكاء الاصطناعي.

واجهة {{< en >}}C{{< /en >}} صالحة للعمل، لكنها لا تصمد جيدًا مع كبر الحجم. فكل دالة تعيد مؤشرًا خامًا أو `gboolean`. وتعود الأخطاء في معاملات خرج من نوع `GError**`. ولكل مورد تنشئه استدعاء تحرير {{< en >}}(unref){{< /en >}} مختلف، ونسيان أحدها تسريب صامت. ولا شيء آمن من حيث الأنواع: تُضبط خصائص العناصر بأسمائها كسلاسل نصية، وخطأ إملائي وقت التشغيل يعطيك صمتًا بدلًا من خطأ ترجمة.

لذا كتبت **{{< en >}}deepstream.hpp{{< /en >}}**، وهي مغلِّف {{< en >}}C++{{< /en >}} مكوّن من ترويسات فقط {{< en >}}(header-only){{< /en >}} يغطي بدائيات {{< en >}}GStreamer{{< /en >}} وطبقة إضافات {{< en >}}DeepStream{{< /en >}} معًا تحت ملف تضمين واحد.

وفي منتصف الطريق تقريبًا لاحظت شيئًا: نصف المكتبة الخاص بـ{{< en >}}GStreamer{{< /en >}} لم يكن يعتمد على {{< en >}}DeepStream{{< /en >}} إطلاقًا. فمجال الأسماء `gst::`، بمقابضه ومغلِّفات {{< en >}}RAII{{< /en >}} وأنواع الأخطاء واللغة الصغيرة لخطوط المعالجة، يُترجَم ويعمل على أي جهاز مثبّت عليه {{< en >}}GStreamer{{< /en >}}، دون حاجة إلى معالج رسومي من {{< en >}}NVIDIA{{< /en >}}.

هذه الملاحظة هي التي قادت إلى الفصل. فأصبحت طبقة {{< en >}}GStreamer{{< /en >}} مكتبة **{{< en >}}gstreamer.hpp{{< /en >}}** في مستودع مستقل. وصارت {{< en >}}deepstream.hpp{{< /en >}} تضمّها كوحدة فرعية {{< en >}}(submodule){{< /en >}} وتبني طبقة `ds::` فوقها. ومن يحتاج إلى {{< en >}}GStreamer{{< /en >}} فقط يحصل على مكتبة لا تجلب ترويسات خاصة بـ{{< en >}}NVIDIA{{< /en >}} ولا تشترط وجود بيئة تشغيل {{< en >}}DeepStream{{< /en >}}.

## كيف تبدو الواجهة الخام {#what-the-raw-api-looks-like}

قبل أن نعرض ما تقدّمه {{< en >}}gstreamer.hpp{{< /en >}}، يفيد أن نرى المشكلة التي تحلّها. هذا تطبيق {{< en >}}GStreamer{{< /en >}} أدنى بلغة {{< en >}}C{{< /en >}} مباشرةً:

```cpp
#include <gst/gst.h>

int main(int argc, char* argv[]) {
  gst_init(&argc, &argv);

  GError* error = nullptr;
  GstElement* pipeline = gst_parse_launch("videotestsrc ! autovideosink", &error);
  if (!pipeline) {
    g_printerr("Error: %s\n", error->message);
    g_error_free(error);
    return EXIT_FAILURE;
  }

  gst_element_set_state(pipeline, GST_STATE_PLAYING);

  GstBus* bus = gst_element_get_bus(pipeline);
  GstMessage* msg = gst_bus_timed_pop_filtered(
      bus, GST_CLOCK_TIME_NONE,
      (GstMessageType)(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));

  if (msg) gst_message_unref(msg);
  gst_object_unref(bus);
  gst_element_set_state(pipeline, GST_STATE_NULL);
  gst_object_unref(pipeline);

  return EXIT_SUCCESS;
}
```

كل مسار خروج يحتاج إلى التنظيف اليدوي نفسه. فوّت `unref` واحدًا في مسار الخطأ وسيكون لديك تسريب. والتحويل إلى `GstMessageType` ضروري لأن قيم التعداد لا تعرّف `operator|`. ولا سبيل إلى معرفة نجاح `gst_parse_launch` وقت الترجمة دون فحص المؤشر.

## تصميم الطبقتين {#the-two-layer-design}

تحاكي {{< en >}}gstreamer.hpp{{< /en >}} نموذج الطبقتين المستخدم في `vulkan.hpp`:

```
gst::          — non-owning typed handles, free functions, enums, DSL descriptors
gst::raii::    — owning move-only wrappers, implicitly convertible to the layer above
```

طبقة `gst::` رقيقة. يحمل `gst::Element` مؤشرًا `GstElement*` لكنه لا يملكه، فهو قابل للنسخ البسيط وآمن للتمرير. وتأخذ الدوال الحرة هذه المقابض وتعيد `nonstd::expected<T, E>` بدلًا من مؤشرات خام.

أما طبقة `gst::raii::` فتغلّف الأنواع نفسها مع الملكية. فـ`gst::raii::Pipeline` يحمل العنصر، ويستدعي `gst_object_unref` في مُهدِّمه، ولا يقبل إلا النقل {{< en >}}(move-only){{< /en >}}. والأهم أنه يتحوّل ضمنيًا إلى `gst::Pipeline`، فكل دالة حرة تقبل `gst::Pipeline` تقبل أيضًا `gst::raii::Pipeline`، ولا تحتاج أبدًا إلى `.get()` لتستدعي الطبقة الأدنى.

## معالجة الأخطاء بـ{{< en >}}expected{{< /en >}} {#error-handling-with-expected}

المثال نفسه مكتوبًا بـ{{< en >}}gstreamer.hpp{{< /en >}}:

```cpp
#include <gstreamer.hpp>

int main(int argc, char* argv[]) {
  gst::init(std::span(argv, static_cast<size_t>(argc)));

  auto pipeline = gst::parse_launch("videotestsrc ! autovideosink");
  if (!pipeline) {
    fmt::print(stderr, "Failed to parse pipeline: {}\n", pipeline.error()->message);
    return EXIT_FAILURE;
  }

  if (auto state = gst::element_set_state(*pipeline, GST_STATE_PLAYING); !state) {
    fmt::print(stderr, "Failed to play: {}\n", state.error());
    return EXIT_FAILURE;
  }

  auto bus = gst::element_get_bus(*pipeline);
  if (!bus) return EXIT_FAILURE;

  auto msg = gst::bus_timed_pop_filtered(
      *bus, GST_CLOCK_TIME_NONE,
      gst::MessageType::Error | gst::MessageType::EOS);

  gst::element_set_state(*pipeline, GST_STATE_NULL);
  return EXIT_SUCCESS;
}
```

تغيّرت بضعة أشياء:

- تعيد `gst::parse_launch` النوع `nonstd::expected<gst::Element, gst::ErrorPtr>`. وتحمل قيمة الخطأ `GError` مغلَّفًا في `unique_ptr` يستدعي `g_error_free` عند تهديمه، فلا تحرير يدوي.
- `gst::MessageType` تعداد أعلام {{< en >}}(flags){{< /en >}} قوي الأنواع. والمعامل `|` معرَّف، فيُترجَم `gst::MessageType::Error | gst::MessageType::EOS` دون تحويل.
- تعيد `gst::element_set_state` النوع `nonstd::expected<void, std::string>`، فيصبح فشل تغيير الحالة صريحًا.
- لا توجد استدعاءات `gst_object_unref` يدوية لأن `parse_launch` أعادت هنا مقبضًا غير مالك. والنسخة المالكة على بعد ملف تضمين واحد.

## امتلاك الموارد بطبقة {{< en >}}RAII{{< /en >}} {#owning-resources-with-the-raii-layer}

حين تريد تنظيفًا تلقائيًا، انتقل إلى `gstreamer_raii.hpp`:

```cpp
#include <gstreamer_raii.hpp>

int main(int argc, char* argv[]) {
  gst::init(std::span(argv, static_cast<size_t>(argc)));

  auto pipeline = gst::raii::parse_launch(
      "videotestsrc pattern=snow ! video/x-raw,width=1280,height=720 ! autovideosink");
  if (!pipeline) {
    fmt::print(stderr, "Failed to create pipeline.\n");
    return EXIT_FAILURE;
  }

  gst::element_set_state(*pipeline, GST_STATE_PLAYING);

  GMainLoop* loop = g_main_loop_new(nullptr, FALSE);
  g_main_loop_run(loop);    // runs until something calls g_main_loop_quit(loop)
  g_main_loop_unref(loop);  // the loop is plain GLib, not a gst::raii type

  // destructor calls gst_object_unref — nothing to clean up
  return EXIT_SUCCESS;
}
```

تعيد `gst::raii::parse_launch` النوع `nonstd::expected<gst::raii::Pipeline, gst::ErrorPtr>`. ويستدعي مُهدِّم `Pipeline` الدالة `gst_object_unref`. فصار كل مسار خروج آمنًا، بما في ذلك الاستثناءات، لأن {{< en >}}C++{{< /en >}} تضمن تشغيل المُهدِّمات.

المثال مختصر عمدًا: لا شيء يستدعي `g_main_loop_quit()`، فيبقى يعمل حتى توقف البرنامج. والبرنامج الحقيقي يُنهي الحلقة من مراقب للناقل {{< en >}}(bus watch){{< /en >}} عند {{< en >}}EOS{{< /en >}} أو عند خطأ (`gst::bus_add_watch`)؛ وعندها فقط تُنفَّذ الأسطر التي بعد `g_main_loop_run` ويعمل المُهدِّم.

## اللغة الصغيرة لخطوط المعالجة {#the-pipeline-dsl}

لخطوط المعالجة المبنية من عناصر منفردة لا من سلسلة تشغيل نصية، توفّر المكتبة لغة صغيرة تصريحية {{< en >}}(DSL){{< /en >}} مبنية على `gst::PipelineDesc` و`gst::Node`:

```cpp
auto result = gst::build(gst::PipelineDesc{
    gst::Node{"videotestsrc", "src"}.prop("pattern", 0),
    gst::Node{"videoconvert"},
    gst::Node{"autovideosink"},
});

if (!result) {
    fmt::print(stderr, "Build failed: {}\n", result.error());
    return EXIT_FAILURE;
}

// result.value() is a gst::raii::Pipeline
gst::element_set_state(*result, GST_STATE_PLAYING);
```

تنشئ `gst::build()` كل عنصر عبر `gst_element_factory_make`، وتضبط الخصائص، وتضيف العناصر كلها إلى خط معالجة جديد، وتربطها من اليسار إلى اليمين. وإذا فشلت خطوة، كاسم مصنع غير معروف أو عنصرين لا يمكن ربطهما (إمكانيات غير متوافقة)، فإنها تعيد سلسلة خطأ فورًا. وعند النجاح تحصل على `gst::raii::Pipeline` مملوك.

يقبل الاستدعاء `.prop()` قيمة من النوع `gst::PropertyValue`، وهو `std::variant` من الأنواع التي تستخدمها خصائص {{< en >}}GStreamer{{< /en >}} فعلًا: `bool` و`int32_t` و`uint32_t` و`int64_t` و`uint64_t` و`double` و`std::string`. وما يفحصه المترجم هو نوع {{< en >}}C++{{< /en >}}: فـ`.prop()` مقيّدة بمفهوم {{< en >}}(concept){{< /en >}}، لذا لا تُترجَم قيمة لا يمكن أن تصير `PropertyValue` (بنية، أو `enum class`، أو حاوية). أما مطابقة هذا النوع لنوع الخاصية فلا تُفحص، لا وقت الترجمة ولا وقت التشغيل: تمرّر `gst::build()` القيمة إلى `g_object_set`، التي تقرؤها بنوع الخاصية نفسه. فقيمة `int` لخاصية نصية تُترجَم، وتنجح `build()` رغم ذلك، والنتيجة سلوك غير معرَّف. ووقت التشغيل لا يُنبَّه إلا على اسم خاصية غير موجود، بتحذير من {{< en >}}GLib{{< /en >}}.

## الدروس التعليمية {#tutorials}

يأتي المستودع بـ25 درسًا تعليميًا عاملًا على ثلاثة مستويات صعوبة. ويبني كل درس خط المعالجة نفسه بثلاث طرق: {{< en >}}C{{< /en >}} الخام، ومغلِّفات `gst::raii`، واللغة الصغيرة `gst::PipelineDesc`، لتقارن الطرق الثلاث على مسائل متطابقة.

```
tutorials/
├── easy/       HelloWorld, VideoFilePlayer, WebcamViewer, AudioPlayer,
│               CapsAndFilters, ElementByHand, StatesAndSeeking, PipelineBuilder
├── medium/     DynamicPipeline, EventsAndQueries, BuffersAndMemory, ClocksAndSync,
│               CPUVideoProcessing, ImageCapture, PipelineInspector,
│               RTSPClient, TagsAndMetadata, VideoRecorder
└── hard/       CustomPlugin, CustomSourceSink, EncodeProfiles,
                MultiCameraViewer, NetClockSync, RTSPServer, TestingElements
```

يتضمّن المستوى الصعب دروسًا تنزل إلى ما تحت واجهة {{< en >}}gstreamer.hpp{{< /en >}}: كتابة صنف فرعي من `GstBaseTransform`، واختبار وحدة لعنصر مخصّص باستخدام `GstHarness`، ومزامنة خطوط المعالجة بين الأجهزة باستخدام `GstNetClock`. وتنزل هذه الدروس إلى واجهة {{< en >}}C{{< /en >}} الخام حيث لا يغطي المغلِّف، وتسمّي ملفات {{< en >}}README{{< /en >}} هذه الفجوة صراحةً.

## البدء {#getting-started}

المكتبة مكوّنة من ترويسات فقط. انسخ المستودع، ثم وجّه {{< en >}}CMake{{< /en >}} إليه:

```cmake
add_subdirectory(third_party/gstreamer.hpp)
target_link_libraries(my_target PRIVATE gstreamer::hpp)
```

متطلبات البناء: {{< en >}}CMake 3.20+{{< /en >}}، ومترجِم {{< en >}}C++20{{< /en >}}، و{{< en >}}GStreamer{{< /en >}} مع مكوّن الفيديو. أما `expected-lite` و`fmt` فمضمّنتان كوحدات فرعية ولا تحتاجان إلى تثبيت منفصل.

```bash
git clone --recurse-submodules https://github.com/wow2006/gstreamer.hpp
cmake -B build -S .
cmake --build build
ctest --test-dir build
```

ينجح 146 اختبارًا في بناء نظيف.

## الخلاصة {#summary}

بدأت {{< en >}}gstreamer.hpp{{< /en >}} نصفًا خاصًّا بـ{{< en >}}GStreamer{{< /en >}} من مغلِّف أكبر لـ{{< en >}}DeepStream{{< /en >}}. وحين اتضح أن ذلك النصف لا يعتمد على {{< en >}}DeepStream{{< /en >}} إطلاقًا، استخرجته في مكتبة مستقلة لتنفع كل من يكتب خطوط معالجة {{< en >}}GStreamer{{< /en >}} بلغة {{< en >}}C++{{< /en >}}، لا من يشغّل أحمال استدلال {{< en >}}NVIDIA{{< /en >}} فقط.

تعطيك المكتبة ملكية {{< en >}}RAII{{< /en >}} مع `gst::raii::*`، ومعالجة أخطاء مبنية على `nonstd::expected` في كل دالة يمكن أن تفشل، وتعدادات وأعلامًا قوية الأنواع حيث يستخدم {{< en >}}GStreamer{{< /en >}} أعدادًا صحيحة وتحويلات، ولغة صغيرة تصريحية لخطوط المعالجة تستبدل حلقة الإنشاء والإضافة والربط باستدعاء واحد لـ`gst::build()`. وصُمّمت الطبقتان لتُمزجا بحرية: فالأنواع المالكة وغير المالكة تتحوّل إلى بعضها ضمنيًا، فتستطيع اعتماد المغلِّف تدريجيًا بدلًا من إعادة كتابة قاعدة شيفرة كاملة دفعة واحدة.

## تمارين {#exercises}

1. انسخ المستودع وشغّل `ctest`. تحقّق من نجاح الاختبارات الـ146 كلها على جهازك.
2. ابنِ الدرس `HelloWorld` وقارن `main.cpp` و`main_raii.cpp` و`main_view.cpp` جنبًا إلى جنب. عُدّ أسطر شيفرة التنظيف في كل منها.
3. اكتب خط معالجة باستخدام `gst::PipelineDesc` يلتقط من كاميرا ويب ويكتب في ملف. ماذا يحدث حين تعطي اسم مصنع غير موجود؟
4. أضف استدعاء `.prop()` إلى `gst::Node` ومرّر قيمة من نوع خاطئ. ما الخطأ الذي تحصل عليه، وفي أي مرحلة؟
5. اختر أي درس من المستوى المتوسط وتتبّع كيف يتحوّل نوع `gst::raii::` إلى مقبض `gst::` حين يُمرَّر إلى دالة حرة.
