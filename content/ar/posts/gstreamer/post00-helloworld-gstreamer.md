---
title: "الجزء 00: مرحبًا بالعالم مع GStreamer"
date: 2026-06-05T17:54:49+03:00
aliases:
  - /posts/post00-helloworld-gstreamer/
toc: false
images:
series: ["gstreamer"]
tags:
  - gstreamer
  - linux
---

في هذه السلسلة سنقدّم مدخلًا مبسّطًا ومناسبًا للمبتدئين إلى عالم {{< en >}}GStreamer{{< /en >}}.

{{< en >}}GStreamer{{< /en >}} إطار عمل قوي ومفتوح المصدر للوسائط المتعددة، يُستخدم لبناء تطبيقات بث الوسائط. ويتيح للمطورين إنشاء **خطوط معالجة {{< en >}}(pipelines){{< /en >}}** تعالج الصوت والفيديو وغيرهما من بيانات الوسائط المتعددة، وتحوّلها وتنقلها.

سيكون تركيزي الأساسي في هذه السلسلة على معالجة الفيديو. وبما أن {{< en >}}GStreamer{{< /en >}} مبني فوق مكتبة {{< en >}}GLib{{< /en >}}، فسأوضّح أيضًا الفرق بين واجهات {{< en >}}GStreamer{{< /en >}} البرمجية وواجهات {{< en >}}GLib{{< /en >}} كلما ظهرت. وفهم هذا الفرق مبكرًا يجنّبك كثيرًا من الالتباس عند قراءة الأمثلة والوثائق.

## ماذا سنتعلم؟ {#what-we-will-learn}

في هذا المقال سنتناول:

* كيفية تثبيت {{< en >}}GStreamer{{< /en >}}.
* كيفية التأكد من أن {{< en >}}GStreamer{{< /en >}} يعمل بشكل صحيح.
* كيفية استخدام `gst-launch-1.0`.
* كيفية عرض فيديو بسيط باستخدام خط معالجة في {{< en >}}GStreamer{{< /en >}}.

## المحتويات {#table-of-contents}

1. تثبيت {{< en >}}GStreamer{{< /en >}}.
2. التحقق من تثبيت {{< en >}}GStreamer{{< /en >}}.
3. عرض فيديو بسيط.
4. تمرين.

---

## 1. تثبيت {{< en >}}GStreamer{{< /en >}} {#1-install-gstreamer}

قبل كتابة أي شيفرة، نحتاج إلى تثبيت {{< en >}}GStreamer{{< /en >}} وإضافاته {{< en >}}(plugins){{< /en >}}.

### {{< en >}}Ubuntu{{< /en >}} {#ubuntu}

```bash
sudo apt update

sudo apt install \
    gstreamer1.0-tools \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good
```

يثبّت هذا الأمر ما يلي:

| الحزمة             | الوصف                                                         |
| ------------------ | ------------------------------------------------------------- |
| gstreamer1.0-tools | أدوات سطر الأوامر مثل `gst-launch-1.0`                        |
| plugins-base       | الإضافات الأساسية التي تستخدمها معظم التطبيقات                |
| plugins-good       | إضافات عالية الجودة يصونها مشروع {{< en >}}GStreamer{{< /en >}} |
| plugins-bad        | إضافات تجريبية أو أقل نضجًا `يمكنك تخطّيها`                    |
| plugins-ugly       | إضافات عليها قيود ترخيص `يمكنك تخطّيها`                        |

---

## 2. التحقق من تثبيت {{< en >}}GStreamer{{< /en >}} {#2-validate-gstreamer-installation}

أبسط طريقة للتحقق من التثبيت هي عرض رقم الإصدار.

```bash
gst-launch-1.0 --version
```

مثال على المخرجات (على {{< en >}}Ubuntu 26.04{{< /en >}}):

```text
gst-launch-1.0 version 1.28.2
GStreamer 1.28.2
https://launchpad.net/ubuntu/+source/gstreamer1.0
```

إذا ظهر لك رقم الإصدار، فقد ثُبّت {{< en >}}GStreamer{{< /en >}} بشكل صحيح.

ويمكنك أيضًا فحص أي إضافة باستخدام:

```bash
gst-inspect-1.0 videotestsrc
```

يعرض هذا الأمر معلومات عن العنصر `videotestsrc`.

**العنصر {{< en >}}(element){{< /en >}}** هو وحدة البناء في خط المعالجة في {{< en >}}GStreamer{{< /en >}}.

أمثلة:

* مصدر فيديو {{< en >}}(video source){{< /en >}}
* مفكّك ترميز فيديو {{< en >}}(video decoder){{< /en >}}
* مرمِّز فيديو {{< en >}}(video encoder){{< /en >}}
* وجهة فيديو {{< en >}}(video sink){{< /en >}}
* مصدر شبكي {{< en >}}(network source){{< /en >}}

سنناقش العناصر بالتفصيل في المقالات القادمة.

---

## 3. عرض فيديو بسيط {#3-display-a-simple-video}

من أكثر الأدوات فائدة لتعلّم {{< en >}}GStreamer{{< /en >}} الأداة `gst-launch-1.0`.

فهي تتيح لنا إنشاء خطوط المعالجة وتشغيلها مباشرة من سطر الأوامر دون كتابة أي شيفرة.

لنعرض نمط اختبار {{< en >}}(test pattern){{< /en >}}:

```bash
gst-launch-1.0 videotestsrc ! autovideosink
```

من المفترض أن تظهر نافذة فيها أشرطة ملوّنة متحركة.

يتكوّن خط المعالجة من عنصرين:

```text
videotestsrc -> autovideosink
```

حيث:

* `videotestsrc` يولّد إطارات فيديو تجريبية.
* `autovideosink` يختار تلقائيًا جهاز إخراج فيديو مناسبًا.

يربط الرمز `!` عنصرين معًا، وهو يشبه الأنبوب {{< en >}}(pipe){{< /en >}} في {{< en >}}bash{{< /en >}}.

خط المعالجة في {{< en >}}GStreamer{{< /en >}} هو في جوهره رسم بياني {{< en >}}(graph){{< /en >}} من العناصر المترابطة.

```text
+--------------+      +---------------+
| videotestsrc | ---> | autovideosink |
+--------------+      +---------------+
```

تتدفق البيانات من اليسار إلى اليمين.

### التشغيل بلا توقف {#running-forever}

يولّد `videotestsrc` الإطارات افتراضيًا بلا توقف.

اضغط:

```text
Ctrl+C
```

لإيقاف خط المعالجة.

---

## ماذا حدث؟ {#understanding-what-happened}

مع أن خط المعالجة هذا بسيط جدًا، فإنه يوضّح البنية الأساسية لـ{{< en >}}GStreamer{{< /en >}}:

1. مصدر {{< en >}}(source){{< /en >}} يولّد البيانات.
2. تتدفق البيانات عبر خط المعالجة.
3. وجهة {{< en >}}(sink){{< /en >}} تستهلك البيانات.

ومعظم خطوط المعالجة في التطبيقات الحقيقية تتبع النمط نفسه.

```text
Source -> Processing -> Sink
```

على سبيل المثال:

```text
Camera -> Decoder -> AI Inference -> Display
```

أو

```text
File -> Decoder -> Encoder -> Network Stream
```

ومع تقدّم السلسلة، سنستبدل العناصر البسيطة تدريجيًا بمكوّنات أكثر تقدّمًا.

---

## 4. تمرين {#4-exercise}

جرّب الأوامر التالية ولاحظ الفروق.

اعرض نمط اختبار مختلفًا:

```bash
gst-launch-1.0 videotestsrc pattern=ball ! autovideosink
```

اعرض 100 مخزن مؤقت {{< en >}}(buffer){{< /en >}} فقط:

```bash
gst-launch-1.0 videotestsrc num-buffers=100 ! autovideosink
```

اعرض معلومات تصحيح مفصّلة:

```bash
GST_DEBUG=2 gst-launch-1.0 videotestsrc ! autovideosink
```

أسئلة:

1. ماذا يحدث عند استخدام `num-buffers=100`؟
2. كم نمطًا متاحًا في `videotestsrc`؟
3. ما المعلومات الإضافية التي تظهر عند تفعيل `GST_DEBUG=2`؟

---

## الخلاصة {#summary}

في هذا المقال تعلّمنا:

* ما هو {{< en >}}GStreamer{{< /en >}}.
* كيفية تثبيته.
* كيفية التحقق من التثبيت.
* كيفية استخدام `gst-launch-1.0`.
* كيفية إنشاء أبسط خط معالجة فيديو ممكن وتشغيله.
