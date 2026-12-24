---
title: "مرحبًا بالعالم مع OpenGL"
date: 2020-03-01T19:27:40+03:00
toc: false
images:
tags:
  - cmake
  - cpp
  - opengl
  - sdl2
---

في هذا المقال سننشئ تطبيقًا بسيطًا يهيّئ {{< en >}}OpenGL{{< /en >}} ويمسح المخزن المؤقت {{< en >}}(buffer){{< /en >}} باللون الأحمر.

### ماذا سنتعلم؟ {#what-we-will-learn}

- إنشاء نافذة {{< en >}}SDL2{{< /en >}} بسيطة.
- إنشاء سياق {{< en >}}OpenGL{{< /en >}} {{< en >}}(context){{< /en >}}.
- مسح مخزن {{< en >}}OpenGL{{< /en >}} المؤقت.

### المحتويات {#table-of-contents}

- [مقدمة](#introduction)
- [إنشاء نافذة {{< en >}}SDL2{{< /en >}}](#window)
- [إنشاء سياق {{< en >}}OpenGL{{< /en >}}](#context)
- [حلقة الرسم الرئيسية](#rendering_loop)
- [حدث الخروج](#event)
- [مسح المخزن المؤقت](#clear)
- [التنظيف](#cleanup)
- [الخاتمة](#conclusion)

![النتيجة النهائية][FinalResult]

---

### مقدمة: <a name="introduction"/> {#introduction}

> {{< en >}}OpenGL®{{< /en >}} هي أوسع واجهات الرسوميات ثنائية وثلاثية الأبعاد انتشارًا في الصناعة، وتوصل آلاف التطبيقات إلى مجموعة واسعة من منصات الحاسوب. [المصدر][khronos]

{{< en >}}OpenGL{{< /en >}} **واجهة برمجية للرسوميات ثلاثية الأبعاد متعددة المنصات**، تساعدك على إنشاء تطبيقات تستخدم عتاد الرسوميات. والمفهوم الأساسي في رسوميات الحاسوب هو تحويل البيانات ثلاثية الأبعاد إلى بيانات ثنائية الأبعاد، أي في جوهره تحويل النماذج ثلاثية الأبعاد إلى صور ثنائية الأبعاد.

نحتاج إلى نافذة نرسم عليها الصور المُصيَّرة. ومع أنه يمكن استخدام الواجهات الأصلية لنظام التشغيل (مثل {{< en >}}Windows API{{< /en >}} أو {{< en >}}X11{{< /en >}}) لإنشاء النوافذ، فإن إطار عمل متعدد المنصات مثل **{{< en >}}SDL2{{< /en >}}** يبسّط الأمور.

> {{< en >}}Simple DirectMedia Layer (SDL){{< /en >}} مكتبة تطوير متعددة المنصات، صُمّمت لتوفير وصول منخفض المستوى إلى الصوت ولوحة المفاتيح والفأرة وعصا التحكم وعتاد الرسوميات عبر {{< en >}}OpenGL{{< /en >}} و{{< en >}}Direct3D{{< /en >}}. [المصدر][SDL2]

---

### إنشاء نافذة {{< en >}}SDL2{{< /en >}}: <a name="window"/> {#create-sdl2-window}

أولًا، نحتاج إلى تهيئة {{< en >}}SDL2{{< /en >}} قبل أي استدعاء لدوالها. تتكوّن {{< en >}}SDL2{{< /en >}} من أنظمة فرعية كثيرة، لكننا لا نحتاج الآن إلا إلى تهيئة نظام **الفيديو**. [المصدر][SDL_Systems]

```cpp
if (SDL_Init(SDL_INIT_VIDEO) != 0) {
    std::cerr << "Cannot initialize SDL2\n";
    return EXIT_FAILURE;
}
```

لننشئ الآن نافذة {{< en >}}SDL2{{< /en >}}. [المصدر][SDL_Window]

```cpp
const auto width = 640U;
const auto height = 480U;
auto pWindow = SDL_CreateWindow("HelloWorld!", SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED, width, height, SDL_WINDOW_OPENGL);
if (pWindow == nullptr) {
    std::cerr << "Cannot create SDL2 window\n";
    return EXIT_FAILURE;
}
```

---

### إنشاء سياق {{< en >}}OpenGL{{< /en >}}: <a name="context"/> {#create-opengl-context}

بعد ذلك نحتاج إلى إنشاء سياق {{< en >}}OpenGL{{< /en >}} مرتبط بنافذة {{< en >}}SDL2{{< /en >}}.

```cpp
SDL_GLContext context = SDL_GL_CreateContext(pWindow);
```

يكفي هذا السطر الواحد في الوقت الحالي.

---

### حلقة الرسم الرئيسية: <a name="rendering_loop"/> {#main-rendering-loop}

لنُبقي التطبيق يعمل، ننشئ **حلقة رسم رئيسية {{< en >}}(main rendering loop){{< /en >}}**.

```cpp
bool bRunning = true;
while (bRunning) {
}
```

في هذه المرحلة يدخل التطبيق **حلقة لا نهائية** ولا يستطيع الخروج. نحتاج إلى معالجة أحداث المستخدم لنخرج من التطبيق.

---

### حدث الخروج: <a name="event"/> {#quit-event}

يجب أن نسحب أحداث {{< en >}}SDL{{< /en >}} من الطابور ونعالج حدث الخروج.

```cpp
SDL_Event event;
while (SDL_PollEvent(&event) > 0) {
    switch (event.type) {
    case SDL_QUIT:
        bRunning = false;
        break;
    }
}
```

---

### مسح المخزن المؤقت: <a name="clear"/> {#clear-buffer}

لنمسح الآن مخزن {{< en >}}OpenGL{{< /en >}} المؤقت. سنضبط لون المسح على **الأحمر**، ثم نبادل المخزنين المؤقتين لعرض النتيجة.

```cpp
//           R, G, B, A
glClearColor(1, 0, 0, 1);  
glClear(GL_COLOR_BUFFER_BIT);
SDL_GL_SwapWindow(pWindow);
```

---

### التنظيف: <a name="cleanup"/> {#cleanup}

أخيرًا، نحتاج إلى تحرير الموارد بحذف سياق {{< en >}}OpenGL{{< /en >}} ونافذة {{< en >}}SDL2{{< /en >}}، ثم إنهاء {{< en >}}SDL2{{< /en >}}.

```cpp
SDL_GL_DeleteContext(context);
SDL_DestroyWindow(pWindow);
SDL_Quit();
```

---

### الخاتمة <a name="conclusion"/> {#conclusion}

بنينا في هذا المقال تطبيق {{< en >}}OpenGL{{< /en >}} بسيطًا يستخدم {{< en >}}SDL2{{< /en >}} لإنشاء نافذة، وإنشاء سياق {{< en >}}OpenGL{{< /en >}}، ومسح المخزن المؤقت باللون الأحمر. ومررنا على الخطوات الأساسية: إعداد نافذة {{< en >}}SDL2{{< /en >}}، وتهيئة {{< en >}}OpenGL{{< /en >}}، ومعالجة الأحداث، ومسح المخزن المؤقت، وهي الأساس لبرمجة {{< en >}}OpenGL{{< /en >}} الأكثر تقدّمًا.

وهذه مجرد البداية: من هنا يمكنك استكشاف تقنيات رسم أكثر تعقيدًا، والمُظلِّلات {{< en >}}(shaders){{< /en >}}، والنماذج ثلاثية الأبعاد. ومع أساسيات {{< en >}}OpenGL{{< /en >}} و{{< en >}}SDL2{{< /en >}} صار لديك ما تبني عليه تطبيقات الرسوميات الخاصة بك. برمجة سعيدة!

تجد الشيفرة المصدرية على {{< en >}}GitHub{{< /en >}}: [الشيفرة المصدرية][SourceCode].

[FinalResult]: /images/clear-opengl-buffer/clear-opengl-buffer.png  
[khronos]: https://www.khronos.org/opengl/  
[SDL2]: https://wiki.libsdl.org/Introduction  
[SDL_Systems]: https://wiki.libsdl.org/SDL_Init  
[SDL_Window]: https://wiki.libsdl.org/SDL_CreateWindow  
[SourceCode]: https://github.com/wow2006/GraphicsDemos/blob/master/opengl/fixedPipelineOpenGLSDL.cpp
