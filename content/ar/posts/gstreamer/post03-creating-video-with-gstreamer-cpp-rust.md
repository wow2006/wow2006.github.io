---
title: "المقال 03: إنشاء فيديو باستخدام GStreamer ولغتي C++ وRust"
date: 2026-06-15T19:22:31+03:00
aliases:
  - /posts/post03-creating-video-with-gstreamer-cpp-rust/
toc: false
images:
series: ["gstreamer"]
tags:
  - gstreamer
  - linux
  - cpp
  - rust
---

في المقال السابق أنشأنا ملف فيديو {{< en >}}MKV{{< /en >}} يحتوي على فيديو مرمَّز بـ{{< en >}}H.264{{< /en >}} باستخدام `gst-launch-1.0`.

الأداة `gst-launch-1.0` ممتازة لتجربة خطوط المعالجة والتحقق من الأفكار، لكن التطبيقات الحقيقية تستخدم واجهة {{< en >}}GStreamer{{< /en >}} البرمجية مباشرة. في هذا المقال سنبني خط المعالجة نفسه بلغة {{< en >}}C++{{< /en >}}، في أول خطوة نحو تطوير تطبيقات وسائط متعددة باستخدام {{< en >}}GStreamer{{< /en >}}.

## المتطلبات {#prerequisites}

إذا تابعت المقالات السابقة في هذه السلسلة، فحزم التشغيل مثبّتة لديك بالفعل. لكن استدعاء الواجهة البرمجية من برنامجنا يحتاج إلى شيئين إضافيين.

الأول ملفات الترويسة للتطوير {{< en >}}(development headers){{< /en >}}، وهي ما يقرؤه `pkg-config` عند الترجمة. والثاني الإضافات التي يطلبها خط المعالجة فعلًا: `x264enc` موجود في `plugins-ugly`، و`h264parse` موجود في `plugins-bad`. وصف المقال 00 كلتيهما بأنهما اختياريتان، وهما كذلك لتجارب `gst-launch-1.0`، لكن خط المعالجة هذا لن يعمل بدونهما. فإذا غاب عنصر، تعيد `gst_element_factory_make` ببساطة `NULL` ويتوقف البرنامج عند `Failed to create elements`.

### لغة {{< en >}}C++{{< /en >}} {#c}

{{< tabs >}}
{{< tab "Ubuntu" >}}
```bash
sudo apt-get install -y gcc pkg-config curl \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly
```
{{< /tab >}}
{{< tab "Fedora" >}}
```bash
sudo dnf install -y gcc pkgconf-pkg-config curl \
    gstreamer1-devel \
    gstreamer1-plugins-base-devel \
    gstreamer1-plugins-bad-free \
    gstreamer1-plugins-ugly
```
{{< /tab >}}
{{< tab "Arch" >}}
```bash
sudo pacman -S --needed gcc pkgconf curl \
    gstreamer \
    gst-plugins-base \
    gst-plugins-bad \
    gst-plugins-ugly
```
{{< /tab >}}
{{< /tabs >}}

### لغة {{< en >}}Rust{{< /en >}} {#rust}

ترتبط روابط {{< en >}}Rust{{< /en >}} بحزم تطوير {{< en >}}GStreamer{{< /en >}} نفسها المذكورة أعلاه، فثبّتها أولًا.

```bash
sudo apt-get install -y rustc cargo
```

## شيفرة المشروع {#project-source-code}

{{< tabs >}}
{{< tab "C++" >}}
```bash
mkdir gstreamer-cpp
cd gstreamer-cpp
code main.cpp
```

اكتب ما يلي في `main.cpp`

{{< code file="gstreamer/post03/cpp/main.cpp" >}}

ثم شغّل الشيفرة بـ

```bash
g++ main.cpp -o gstreamer-cpp `pkg-config --cflags --libs gstreamer-1.0`
./gstreamer-cpp
```
{{< /tab >}}
{{< tab "Rust" >}}
```bash
cargo new gstreamer-rust
cd gstreamer-rust
cargo add gstreamer
code src/main.rs
```

اكتب ما يلي في `src/main.rs`

{{< code file="gstreamer/post03/rust/src/main.rs" >}}

يكتب الأمر `cargo add gstreamer` الاعتمادية نيابةً عنك، فيجب أن يبدو ملف `Cargo.toml` هكذا:

{{< code file="gstreamer/post03/rust/Cargo.toml" >}}

ثم شغّل الشيفرة بـ

```bash
cargo run
```
{{< /tab >}}
{{< /tabs >}}

## تهيئة {{< en >}}GStreamer{{< /en >}} {#initializing-gstreamer}

أول ما يجب أن يفعله أي تطبيق {{< en >}}GStreamer{{< /en >}} هو تهيئة المكتبة باستدعاء `gst_init`.

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post03/cpp/main.cpp" region="init" link="false" >}}
{{< /tab >}}
{{< tab "Rust" >}}
{{< code file="gstreamer/post03/rust/src/main.rs" region="init" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

تهيّئ هذه الدالة البنية الداخلية لـ{{< en >}}GStreamer{{< /en >}} وتجهّز المكتبة للاستخدام. ويجب استدعاؤها قبل أي واجهة أخرى من واجهات {{< en >}}GStreamer{{< /en >}}.

## إنشاء خط المعالجة {#creating-a-pipeline}

خط المعالجة {{< en >}}(pipeline){{< /en >}} هو الحاوية العليا التي تضم كل العناصر التي يستخدمها التطبيق.

من الناحية التقنية، `GstPipeline` نوع متخصص من `GstBin` يضيف وظائف أخرى، مثل إدارة الحالات وإدارة الساعة وناقل الرسائل {{< en >}}(bus){{< /en >}}.

يمكن إنشاء خط معالجة بـ:

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post03/cpp/main.cpp" region="pipeline" link="false" >}}
{{< /tab >}}
{{< tab "Rust" >}}
{{< code file="gstreamer/post03/rust/src/main.rs" region="pipeline" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

بعد ذلك ننشئ العناصر التي يحتاجها تطبيقنا، كما فعلنا سابقًا مع `gst-launch-1.0`.

## إضافة العناصر إلى خط المعالجة {#adding-elements-to-the-pipeline}

بعد إنشاء العناصر، يجب إضافتها إلى خط المعالجة.

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post03/cpp/main.cpp" region="add" link="false" >}}
{{< /tab >}}
{{< tab "Rust" >}}
{{< code file="gstreamer/post03/rust/src/main.rs" region="add" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

في هذه المرحلة يملك خط المعالجة هذه العناصر ويديرها، لكنه لا يعرف بعدُ كيف تتصل ببعضها.

## ربط العناصر {#linking-elements}

لربط العناصر معًا نستخدم `gst_element_link_many`. وهي تعيد ما إذا رُبطت السلسلة كلها بنجاح، لذا يستحق ناتجها الفحص لا التجاهل.

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post03/cpp/main.cpp" region="link" link="false" >}}
{{< /tab >}}
{{< tab "Rust" >}}
{{< code file="gstreamer/post03/rust/src/main.rs" region="link" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

تربط هذه الدالة المنافذ {{< en >}}(pads){{< /en >}} بين العناصر، فتتدفق البيانات من عنصر إلى الذي يليه.

## ضبط خصائص العناصر {#configuring-element-properties}

تعرض عناصر كثيرة خصائص قابلة للضبط تتحكم في سلوكها.

يستخدم برنامجنا اثنتين منها. الخاصية `num-buffers` في `videotestsrc` تجعل المصدر ينتج 90 إطارًا بالضبط ثم يتوقف، وهذا يعطينا فيديو مدته ثلاث ثوانٍ بمعدل 30 إطارًا في الثانية. والخاصية `location` في `filesink` تحدّد مكان كتابة الملف.

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post03/cpp/main.cpp" region="properties" link="false" >}}
{{< /tab >}}
{{< tab "Rust" >}}
{{< code file="gstreamer/post03/rust/src/main.rs" region="properties" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

لاحظ اختلاف الأسلوب بين اللغتين. في {{< en >}}C++{{< /en >}} ننشئ العنصر أولًا ثم نضبطه بعد ذلك بـ`g_object_set`، وهذا ممكن لأن معظم عناصر {{< en >}}GStreamer{{< /en >}} مبنية فوق نظام الأنواع {{< en >}}GObject{{< /en >}}. أما روابط {{< en >}}Rust{{< /en >}} فتتيح ضبط الخصائص على الباني {{< en >}}(builder){{< /en >}} قبل إنشاء العنصر، فيتلقى `filesink` قيمة `location` لحظة إنشائه لا في خطوة منفصلة.

للعنصر `videotestsrc` خصائص أكثر بكثير من التي نستخدمها هنا. فالخاصية `pattern` مثلًا تغيّر نمط الاختبار المولَّد، وتستحق التجربة.

## تشغيل خط المعالجة {#starting-the-pipeline}

بعد إنشاء كل العناصر وضبطها وربطها، نبدأ تشغيل خط المعالجة بتغيير حالته إلى `PLAYING`.

{{< tabs >}}
{{< tab "C++" >}}
{{< code file="gstreamer/post03/cpp/main.cpp" region="play" link="false" >}}
{{< /tab >}}
{{< tab "Rust" >}}
{{< code file="gstreamer/post03/rust/src/main.rs" region="play" link="false" >}}
{{< /tab >}}
{{< /tabs >}}

حين يدخل خط المعالجة الحالة `PLAYING`، تبدأ البيانات بالتدفق خلاله ويبدأ التطبيق أداء مهمته.

## انتظار الرسائل {#waiting-for-messages}

أثناء التشغيل يرسل {{< en >}}GStreamer{{< /en >}} رسائل عبر ناقل الرسائل {{< en >}}(bus){{< /en >}}. ومن الرسائل الشائعة:

* `EOS` (نهاية التدفق {{< en >}}End of Stream{{< /en >}})
* `ERROR`
* `WARNING`
* `STATE_CHANGED`

تستمع التطبيقات عادةً إلى هذه الرسائل لمراقبة خط المعالجة والاستجابة للأحداث.

لن نتعمّق في ناقل الرسائل في هذا المقال. فهو موضوع مهم يستحق مقالًا مستقلًا لاحقًا في هذه السلسلة.

## الخلاصة {#summary}

تعلّمنا في هذا المقال البنية الأساسية لتطبيق {{< en >}}GStreamer{{< /en >}}:

1. تهيئة {{< en >}}GStreamer{{< /en >}} بـ`gst_init`.
2. إنشاء خط معالجة.
3. إنشاء العناصر المطلوبة.
4. إضافة العناصر إلى خط المعالجة.
5. ربط العناصر معًا.
6. ضبط خصائص العناصر عند الحاجة.
7. تشغيل خط المعالجة.
8. مراقبة الرسائل عبر ناقل الرسائل.

هذه الخطوات أساس كل تطبيق {{< en >}}GStreamer{{< /en >}} تقريبًا، مهما بلغ تعقيده.

## تمارين {#exercises}

### التمرين 1 {#exercise-1}

اكتب برنامجًا يعرض فيديو تجريبيًا باستخدام خط المعالجة التالي:

```text
videotestsrc ! autovideosink
```

### التمرين 2 {#exercise-2}

جرّب قيمًا مختلفة للخاصية `pattern` في `videotestsrc` ولاحظ كيف تتغيّر المخرجات.

### التمرين 3 {#exercise-3}

أنشئ ملف فيديو {{< en >}}MKV{{< /en >}} باستخدام خط المعالجة نفسه من المقال السابق، لكن نفّذه هذه المرة بلغة {{< en >}}C++{{< /en >}} بدلًا من `gst-launch-1.0`.

### التمرين 4 {#exercise-4}

أضف معالجة للأخطاء بالاستماع إلى رسائل `ERROR` على ناقل الرسائل وطباعة تفاصيل الخطأ في الطرفية.
