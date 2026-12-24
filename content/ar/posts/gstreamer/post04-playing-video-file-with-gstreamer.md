---
title: "المقال 04: تشغيل ملف فيديو باستخدام GStreamer"
date: 2026-06-19T22:09:06+03:00
aliases:
  - /posts/post04-playing-video-file-with-gstreamer/
toc: false
images:
series: ["gstreamer"]
tags:
  - gstreamer
  - linux
---

في المقال السابق أنشأنا فيديو {{< en >}}H.264{{< /en >}} مخزّنًا داخل حاوية {{< en >}}MKV{{< /en >}} باستخدام `videotestsrc`. وهذا مفيد لتعلّم أساسيات {{< en >}}GStreamer{{< /en >}}، لكن التطبيقات الحقيقية تعالج عادةً ملفات وسائط موجودة.

في هذا المقال سنتعلم كيف نحمّل ملف فيديو ونشغّله باستخدام {{< en >}}GStreamer{{< /en >}}.

## المحتويات {#contents}

* تنزيل فيديو تجريبي
* فحص ملف الوسائط
* تشغيل الفيديو باستخدام {{< en >}}GStreamer{{< /en >}}
* فهم `filesrc`
* فهم `decodebin`
* فهم `videoconvert`
* التعرّف على المنافذ الديناميكية {{< en >}}(dynamic pads){{< /en >}}

---

## تنزيل فيديو تجريبي {#download-a-sample-video}

سنستخدم الفيديو التجريبي المعروف **{{< en >}}Big Buck Bunny{{< /en >}}**.

يمكنك تنزيله بالمتصفح أو من سطر الأوامر:

> مهم: حجم ملف الفيديو `398M`. ولك أن تنزّل أي فيديو {{< en >}}H264{{< /en >}} آخر.

```bash
curl -o big_buck_bunny_720p_h264.mov \
https://download.blender.org/peach/bigbuckbunny_movies/big_buck_bunny_720p_h264.mov
```

---

## فحص ملف الوسائط {#inspect-the-media-file}

قبل بناء خط المعالجة، من المفيد أن نفهم محتويات ملف الوسائط.

افتح الملف بـ{{< en >}}VLC{{< /en >}} واعرض:

```text
Tools → Codec Information
```

أو اضغط:

```text
Ctrl + J
```

من المفترض أن ترى معلومات مشابهة لما يلي:

```text
Stream 0: (Video)
    Codec: H264 - MPEG-4 AVC (part 10) (avc1)
    Resolution: 1280x720
    Frame Rate: 24 FPS

Stream 1: (Audio)
    Codec: MPEG AAC Audio (mp4a)
    Bitrate: 448 kb/s
    Sample Rate: 48000 Hz
    Bits Per Sample: 16
```

يحتوي الملف على مسارين {{< en >}}(streams){{< /en >}}:

1. فيديو {{< en >}}H.264{{< /en >}}
2. صوت {{< en >}}AAC{{< /en >}}

> ملف {{< en >}}MOV{{< /en >}} صيغة حاوية وسائط متعددة طوّرتها {{< en >}}Apple{{< /en >}} ضمن إطار {{< en >}}QuickTime{{< /en >}}. ومثل {{< en >}}MP4{{< /en >}} و{{< en >}}MKV{{< /en >}}، يمكنه أن يحتوي على عدة مسارات، مثل الفيديو والصوت والترجمات والبيانات الوصفية. وصيغة الحاوية شيء منفصل عن المَراميز {{< en >}}(codecs){{< /en >}} المخزّنة داخلها.

---

## تشغيل الفيديو {#playing-the-video}

لنبدأ بخط معالجة بسيط في {{< en >}}GStreamer{{< /en >}}:

```bash
gst-launch-1.0 \
filesrc location=big_buck_bunny_720p_h264.mov \
! decodebin \
! videoconvert \
! autovideosink
```

يفتح هذا الأمر نافذة فيديو ويبدأ التشغيل.

ومع أن الملف المصدر يحتوي على مسار صوتي، فإن خط المعالجة هذا يعرض مسار الفيديو فقط.

---

## فهم خط المعالجة {#understanding-the-pipeline}

### `filesrc` {#filesrc}

يقرأ `filesrc` البايتات الخام من ملف على القرص.

```text
File
  ↓
filesrc
```

في هذه المرحلة لا يعرف {{< en >}}GStreamer{{< /en >}} إن كان الملف يحتوي على فيديو أو صوت أو ترجمات أو أي نوع آخر من البيانات.

---

### `decodebin` {#decodebin}

`decodebin` من أكثر العناصر فائدة في {{< en >}}GStreamer{{< /en >}}.

فهو تلقائيًا:

1. يكتشف صيغة الحاوية.
2. ينشئ عنصر الفصل {{< en >}}(demuxer){{< /en >}} المناسب.
3. ينشئ مفكّكات الترميز {{< en >}}(decoders){{< /en >}} المطلوبة.
4. يعرض المسارات بعد فك ترميزها.

ولملف {{< en >}}MOV{{< /en >}} الذي لدينا، ينشئ `decodebin` داخليًا عناصر مشابهة لما يلي:

```text
MOV File
    ↓
qtdemux
 ├─ H264 Stream
 └─ AAC Stream

H264 Stream
    ↓
H264 Decoder
    ↓
Raw Video
```

وبذلك لا يعود خرج `decodebin` بيانات {{< en >}}H.264{{< /en >}} مضغوطة، بل إطارات فيديو خامًا.

---

### `videoconvert` {#videoconvert}

تحتاج وجهات الفيديو {{< en >}}(video sinks){{< /en >}} غالبًا إلى تنسيقات بكسل محددة.

يحوّل `videoconvert` تلقائيًا بين التنسيقات عند الحاجة.

```text
Raw Video
    ↓
videoconvert
    ↓
Compatible Raw Video
```

واستخدام `videoconvert` يجعل خطوط المعالجة أسهل نقلًا بين المنصات وواجهات الرسوميات الخلفية.

---

### `autovideosink` {#autovideosink}

يختار `autovideosink` تلقائيًا عنصر إخراج فيديو مناسبًا لنظامك.

وقد يختار داخليًا وجهات مختلفة بحسب نظام التشغيل.

```text
Raw Video
    ↓
autovideosink
    ↓
Screen
```

---

## المنافذ الديناميكية {#dynamic-pads}

بخلاف `filesrc` و`videoconvert`، لا يعرف `decodebin` مسبقًا كم مسارًا في الملف.

فقد يحتوي الملف على:

* فيديو فقط
* صوت فقط
* فيديو وصوت
* عدة مسارات صوتية
* ترجمات

لهذا ينشئ `decodebin` منافذ الخرج {{< en >}}(pads){{< /en >}} ديناميكيًا بعد تحليل الملف.

```text
decodebin
 ├─ video pad
 └─ audio pad
```

عند استخدام `gst-launch`، يتولّى {{< en >}}GStreamer{{< /en >}} هذه المنافذ الديناميكية تلقائيًا.

أما عند كتابة تطبيقات بـ{{< en >}}C++{{< /en >}} أو {{< en >}}Rust{{< /en >}}، فعلينا الاستماع إلى الإشارة `pad-added` وربط المنافذ بأنفسنا.

وسيكون هذا موضوعًا مهمًا في المقالات القادمة.

---

## الخلاصة {#summary}

تعلّمنا في هذا المقال كيف نشغّل ملف فيديو موجودًا باستخدام {{< en >}}GStreamer{{< /en >}}.

وتعرّفنا على:

* `filesrc` لقراءة الملفات.
* `decodebin` للفصل وفك الترميز تلقائيًا.
* `videoconvert` لتحويل تنسيق البكسل.
* `autovideosink` لعرض الفيديو.
* المنافذ الديناميكية التي ينشئها `decodebin`.

في مقال لاحق سنستخدم `gst-discoverer-1.0` لفحص ملفات الوسائط واستكشاف مساراتها مباشرة من سطر الأوامر.

---

## تمارين {#exercises}

1. استبدل `autovideosink` بوجهة فيديو خاصة بمنصتك.
2. شغّل خط المعالجة على ملفات وسائط مختلفة ولاحظ سلوك `decodebin`.
3. استخدم `gst-inspect-1.0 decodebin` لمعرفة المزيد عن خصائصه.
4. جرّب تشغيل ملف لا يحتوي إلا على صوت ولاحظ ما يحدث.

---

## أسئلة {#questions}

1. ما الفرق بين الحاوية {{< en >}}(container){{< /en >}} والمِرماز {{< en >}}(codec){{< /en >}}؟
2. لماذا نحتاج إلى `decodebin` في خط المعالجة هذا؟
3. ما المشكلة التي يحلّها `videoconvert`؟
4. لماذا ينشئ `decodebin` المنافذ ديناميكيًا؟
5. لماذا يُتجاهَل مسار الصوت {{< en >}}AAC{{< /en >}} في خط المعالجة الذي بنيناه؟
