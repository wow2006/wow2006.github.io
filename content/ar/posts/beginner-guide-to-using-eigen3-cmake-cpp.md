---
title: "دليل المبتدئين لاستخدام Eigen3 مع CMake في C++"
date: 2019-08-14T19:27:40+03:00
toc: false
images:
tags:
  - cmake
  - cpp
  - eigen
  - vcpkg
---

{{< en >}}Eigen3{{< /en >}} مكتبة {{< en >}}C++{{< /en >}} قوية ومتعددة الاستخدامات للجبر الخطي، ما يجعلها خيارًا ممتازًا للحوسبة العلمية والرسوميات ثلاثية الأبعاد وأي تطبيق يتعامل مع المصفوفات والمتجهات. يشرح هذا الدليل كيف تثبّت {{< en >}}Eigen3{{< /en >}}، وتُعِدّ مشروعًا بسيطًا باستخدام {{< en >}}CMake{{< /en >}}، وتكتب مثالًا أساسيًا بـ{{< en >}}Eigen3{{< /en >}} في {{< en >}}C++{{< /en >}}.

### المحتويات {#table-of-contents}

1. [تثبيت {{< en >}}Eigen3{{< /en >}}](#install)
2. [إعداد {{< en >}}CMake{{< /en >}}](#cmake)
3. [إنشاء مثال بسيط بـ{{< en >}}Eigen3{{< /en >}}](#example)

في نهاية هذا المقال سيكون لديك مشروع صغير يُترجَم ويشغّل مثالًا أساسيًا باستخدام {{< en >}}Eigen3{{< /en >}}. ويستغرق المقال نحو 10 دقائق للقراءة والتطبيق.

---

### 1. تثبيت {{< en >}}Eigen3{{< /en >}}<a name="install"/> {#1-installing-eigen3}

قبل البدء بكتابة الشيفرة، تحتاج إلى تثبيت {{< en >}}Eigen3{{< /en >}} على نظامك. إليك الطريقة على منصات مختلفة:

#### {{< en >}}Ubuntu 18.04{{< /en >}} {#ubuntu-1804}

على {{< en >}}Ubuntu{{< /en >}}، تثبيت {{< en >}}Eigen3{{< /en >}} سهل بالأمر التالي:

```bash
sudo apt install libeigen3-dev -y
```

#### {{< en >}}Arch Linux{{< /en >}} {#arch-linux}

إذا كنت تستخدم {{< en >}}Arch Linux{{< /en >}}، فيمكنك تثبيتها عبر `pacman`:

```bash
sudo pacman -S eigen --noconfirm
```

#### {{< en >}}Windows{{< /en >}} باستخدام {{< en >}}vcpkg{{< /en >}} {#windows-using-vcpkg}

لمستخدمي {{< en >}}Windows{{< /en >}}، ننصح باستخدام `vcpkg` لتثبيت {{< en >}}Eigen3{{< /en >}}:

```bash
vcpkg install eigen3
```

بعد التثبيت تصبح جاهزًا لإعداد مشروعك باستخدام {{< en >}}CMake{{< /en >}}.

---

### 2. إعداد {{< en >}}CMake{{< /en >}}<a name="cmake"/> {#2-setting-up-cmake}

الآن وقد ثُبّتت {{< en >}}Eigen3{{< /en >}}، لننشئ بنية مشروع بسيطة ونُعِدّ {{< en >}}CMake{{< /en >}} لاستخدام {{< en >}}Eigen3{{< /en >}}.

#### الخطوة 1: إنشاء مجلد المشروع {#step-1-create-the-project-directory}

ابدأ بإنشاء مجلد مشروع جديد ومجلداته الفرعية:

```bash
mkdir eigen3_tutorial/{src,build} -p
cd eigen3_tutorial/src
touch CMakeLists.txt main.cpp
```

ينشئ هذا بنية مجلدات فيها مجلد `src` لشيفرتك المصدرية، ومجلد `build` يولّد فيه {{< en >}}CMake{{< /en >}} الملفات اللازمة لترجمة مشروعك.

#### الخطوة 2: إنشاء `CMakeLists.txt` {#step-2-create-the-cmakeliststxt}

في المجلد `src`، افتح الملف `CMakeLists.txt` وأضف المحتوى التالي:

```cmake
cmake_minimum_required(VERSION 3.9)
project(eigen3_tutorial CXX)

find_package(Eigen3 REQUIRED)

add_executable(
  eigen3_tutorial
  main.cpp
)

target_link_libraries(
  eigen3_tutorial
  PRIVATE
  Eigen3::Eigen
)
```

يبحث إعداد {{< en >}}CMake{{< /en >}} هذا عن مكتبة {{< en >}}Eigen3{{< /en >}} ويربطها بمشروعك، فيضمن أن تُضمَّن {{< en >}}Eigen3{{< /en >}} بشكل صحيح في عملية البناء.

#### الخطوة 3: إنشاء `main.cpp` {#step-3-create-the-maincpp}

لننشئ الآن ملف `main.cpp` بسيطًا:

```cpp
int main(int argc, char* argv[]) {
  return 0;
}
```

هذه الدالة `main` الفارغة مجرد عنصر نائب. وبعد قليل سنضيف مثالًا صغيرًا يستخدم {{< en >}}Eigen3{{< /en >}}.

---

### 3. إنشاء مثال بسيط بـ{{< en >}}Eigen3{{< /en >}}<a name="example"/> {#3-creating-a-simple-eigen3-example}

لنعدّل `main.cpp` ليتضمّن مثالًا أساسيًا بـ{{< en >}}Eigen3{{< /en >}}. في هذا المثال سننشئ متجهًا ونطبع منقوله {{< en >}}(transpose){{< /en >}} في الطرفية.

حدّث الملف `main.cpp` بالشيفرة التالية:

```cpp
#include <iostream>

#include <Eigen/Core>

int main(int argc, char* argv[]) {
  Eigen::Vector3d vec3;
  vec3 << 1, 2, 3;

  std::cout << vec3.transpose() << '\n';
  return 0;
}
```

#### الشرح {#explanation}

- نضمّن الترويسة `<Eigen/Core>` لنستخدم الوظائف الأساسية في {{< en >}}Eigen{{< /en >}}.
- ننشئ متجهًا ثلاثي الأبعاد (`Eigen::Vector3d`)، ونسند إليه القيم 1 و2 و3، ثم نطبع منقول هذا المتجه في الطرفية.

#### الخطوة 4: بناء المشروع وتشغيله {#step-4-build-and-run-the-project}

انتقل إلى المجلد `build` ونفّذ الأوامر التالية لترجمة المشروع وتشغيله:

```bash
cd ../build
cmake ../src
make
./eigen3_tutorial
```

إذا كان كل شيء مُعدًّا بشكل صحيح، فسترى المخرجات التالية:

```
1 2 3
```

---

### الخاتمة {#conclusion}

لقد ثبّتّ {{< en >}}Eigen3{{< /en >}} للتو، وأعددت مشروع {{< en >}}CMake{{< /en >}} بسيطًا، وكتبت مثالًا أساسيًا في {{< en >}}C++{{< /en >}} باستخدام {{< en >}}Eigen3{{< /en >}}. {{< en >}}Eigen3{{< /en >}} قوية جدًا، وهذا الدليل أساس تنطلق منه. ويمكنك الآن استكشاف عمليات أكثر تعقيدًا واستخدام {{< en >}}Eigen3{{< /en >}} في مشاريعك.
