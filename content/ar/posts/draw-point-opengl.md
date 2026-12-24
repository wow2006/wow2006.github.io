---
title: "إعداد OpenGL 4.6 باستخدام glbinding"
date: 2024-10-21T19:27:40+03:00
draft: true
toc: false
images:
tags:
  - cmake
  - cpp
  - opengl
  - glbinding
---

في هذا المقال سنرسم نقطة في {{< en >}}OpenGL 4.6{{< /en >}} باستخدام {{< en >}}SDL2{{< /en >}} و{{< en >}}glbinding{{< /en >}}.
وهو مدخل مناسب للمبتدئين إلى برمجة {{< en >}}OpenGL{{< /en >}} الحديثة بلغة {{< en >}}C++{{< /en >}}.

### ماذا ستتعلم؟ {#what-youll-learn}

- كيف تُعِدّ {{< en >}}OpenGL 4.6{{< /en >}} باستخدام {{< en >}}SDL2{{< /en >}}.
- لماذا {{< en >}}glbinding{{< /en >}} خيار جيد.
- كيف تفعّل وضع التصحيح {{< en >}}(debug mode){{< /en >}} في {{< en >}}OpenGL{{< /en >}}.

### المحتويات {#table-of-contents}

### 