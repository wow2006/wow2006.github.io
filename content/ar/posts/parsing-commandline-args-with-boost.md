---
title: "تحليل معاملات سطر الأوامر في C++: دليل باستخدام Boost"
date: 2019-08-15T19:27:40+03:00
toc: false
images:
tags:
  - cmake
  - cpp
  - boost
  - vcpkg
---

تحليل معاملات سطر الأوامر ميزة أساسية في كثير من التطبيقات. فهو يتيح لك تمرير المعلومات إلى برنامجك أثناء تشغيله دون كتابتها ثابتةً في الشيفرة. يقدّم هذا الدليل طريقة تحليل معاملات سطر الأوامر في {{< en >}}C++{{< /en >}}، بدءًا بمثال ساذج، ثم ينتقل إلى أسلوب أكثر تطورًا باستخدام مكتبة `program-options` من {{< en >}}Boost{{< /en >}}.

### المحتويات {#table-of-contents}

- [مقدمة](#introduction)
- [مثال ساذج لتحليل سطر الأوامر](#naive)
- [مقدمة إلى `program-options` من {{< en >}}Boost{{< /en >}}](#boost)
- [مثال على `program-options` من {{< en >}}Boost{{< /en >}}](#boost-example)
- [مثال متقدّم على `program-options` من {{< en >}}Boost{{< /en >}}](#adv-boost-example)

---

### 1. مقدمة<a name="introduction"/> {#1-introduction}

في {{< en >}}C++{{< /en >}} تُمرَّر معاملات سطر الأوامر إلى الدالة `main` عبر `argc` و`argv`:

- **`argc`**: عدد المعاملات الممرَّرة إلى البرنامج (بما فيها اسم البرنامج). وهو دائمًا أكبر من 1 أو يساويه.
- **`argv`**: مصفوفة من السلاسل النصية بأسلوب {{< en >}}C{{< /en >}} (`char*`) تمثّل معاملات سطر الأوامر. و`argv[0]` عادةً اسم البرنامج أو مساره الكامل.

### 2. مثال ساذج لتحليل سطر الأوامر<a name="naive"/> {#2-naive-command-line-parsing-example}

لنبدأ بمثال أساسي يفحص عدد المعاملات الممرَّرة ويستخرج اسمَي ملفين: ملف دخل وملف خرج.

```cpp
#include <iostream>

int main(int argc, char* argv[]) {
  if (argc != 3) {
    std::cerr << "Usage:\n\t" << argv[0] << " input_file output_file\n";
    return EXIT_FAILURE;
  }

  const std::string inputFileName  = argv[1];
  const std::string outputFileName = argv[2];

  std::cout << inputFileName << ", " << outputFileName << '\n';

  return EXIT_SUCCESS;
}
```

هذا أسلوب بسيط ومباشر، لكنه يفتقر إلى مرونة محلّلات المعاملات المتقدمة وميزاتها. فهو مثلًا لا يتعامل مع المعاملات ذات الشرطات (مثل `--help`)، ولا مع المعاملات الاختيارية، ولا مع التحقق من صحة المعاملات.

### 3. مقدمة إلى `program-options` من {{< en >}}Boost{{< /en >}}<a name="boost"/> {#3-introduction-to-boost-program-options}

توفّر مكتبة `program-options` من {{< en >}}Boost{{< /en >}} طريقة قوية ومرنة لتحليل معاملات سطر الأوامر في {{< en >}}C++{{< /en >}}. فهي تتيح لك:

- استخدام المعاملات ذات الشرطة الواحدة (`-i`) والشرطتين (`--input`).
- تحديد المعاملات الإلزامية.
- التحقق من أنواع المعاملات تلقائيًا.
- تجميع المعاملات المترابطة معًا لتنظيم أفضل.

ومع أن استخدام {{< en >}}Boost{{< /en >}} قد يبدو مبالغة في البرامج الصغيرة، فإنه يوفّر وظائف مفيدة كثيرة توفّر الوقت وتجعل شيفرتك أمتن في المشاريع الأكبر.

#### تثبيت `program-options` من {{< en >}}Boost{{< /en >}}: {#installing-boost-program-options}

- **{{< en >}}Ubuntu{{< /en >}}**:

  ```bash
  sudo apt install libboost-program-options-dev -y
  ```

- **{{< en >}}Arch Linux{{< /en >}}**:

  ```bash
  sudo pacman -S boost
  ```

- **{{< en >}}Windows{{< /en >}} (عبر {{< en >}}vcpkg{{< /en >}})**:

  ```bash
  vcpkg install boost:x86-windows
  ```

### 4. مثال على `program-options` من {{< en >}}Boost{{< /en >}}<a name="boost-example"/> {#4-boost-program-options-example}

لنعدّل مثالنا الساذج ليستخدم `program-options` من {{< en >}}Boost{{< /en >}} في تحليل معاملَي ملف الدخل وملف الخرج.

#### إعداد {{< en >}}CMake{{< /en >}} {#cmake-configuration}

هذا ملف `CMakeLists.txt` لبناء المشروع مع {{< en >}}Boost{{< /en >}}:

```cmake
cmake_minimum_required(VERSION 3.9)
project(naive-boost-example CXX)

find_package(Boost COMPONENTS program_options REQUIRED)

add_executable(
  naive-boost-example
  naive-boost-example.cpp
)

target_link_libraries(
  naive-boost-example
  PUBLIC
  Boost::program_options
)
```

#### شيفرة مثال {{< en >}}Boost{{< /en >}} {#boost-example-code}

```cpp
#include <iostream>

#include <boost/program_options.hpp>

int main(int argc, char* argv[]) {
  std::string input, output;
  using namespace boost::program_options;

  try {
    options_description desc{"Options"};
    desc.add_options()
      ("help,h", "Help screen")
      ("input,i", value<std::string>(&input)->required(), "Input file")
      ("output,o", value<std::string>(&output)->required(), "Output file");

    variables_map vm;
    store(parse_command_line(argc, argv, desc), vm);

    if (vm.count("help")) {
      std::cout << desc << '\n';
      return EXIT_SUCCESS;
    }

    notify(vm); // Validates the required options
  } catch (const error &ex) {
    std::cerr << ex.what() << '\n';
    return EXIT_FAILURE;
  }

  std::cout << input << ", " << output << '\n';
  return EXIT_SUCCESS;
}
```

#### نقاط أساسية {#key-points}

- يتيح لك `options_description` تعريف خيارات سطر الأوامر المتوقعة.
- يخزّن `variables_map` الخيارات بعد تحليلها.
- تتحقق الدالة `notify()` من توفير كل الخيارات الإلزامية، وترمي خطأً إن لم تكن كذلك.

### 5. مثال متقدّم على `program-options` من {{< en >}}Boost{{< /en >}}<a name="adv-boost-example"/> {#5-advanced-boost-program-options-example}

لنتقدّم الآن خطوة أخرى بإضافة تجميع المعاملات. فقد تريد مثلًا فصل معاملات معالجة الصور عن الخيارات العامة.

#### شيفرة مثال {{< en >}}Boost{{< /en >}} المتقدّم {#advanced-boost-example-code}

```cpp
#include <iostream>

#include <boost/program_options.hpp>

int main(int argc, char* argv[]) {
  std::string input, output, calibration;
  using namespace boost::program_options;

  try {
    options_description general_desc{"General options"};
    general_desc.add_options()
      ("calib,c", value<std::string>(&calibration)->required(), "Calibration file");

    options_description image_desc{"Image options"};
    image_desc.add_options()
      ("input,i", value<std::string>(&input)->required(), "Input file")
      ("output,o", value<std::string>(&output)->required(), "Output file");

    options_description all_desc{"All options"};
    all_desc.add(general_desc).add(image_desc);
    all_desc.add_options()
      ("help,h", "Help screen")
      ("help-module", value<std::string>(), "Help for specific module");

    variables_map vm;
    store(parse_command_line(argc, argv, all_desc), vm);

    if (vm.count("help")) {
      std::cout << all_desc << '\n';
      return EXIT_SUCCESS;
    }

    if (vm.count("help-module")) {
      const auto module = vm["help-module"].as<std::string>();
      if (module == "general") {
        std::cout << general_desc << '\n';
      } else if (module == "image") {
        std::cout << image_desc << '\n';
      }
      return EXIT_SUCCESS;
    }

    notify(vm); // Validate the required options
  } catch (const error &ex) {
    std::cerr << ex.what() << '\n';
    return EXIT_FAILURE;
  }

  std::cout << input << ", " << output << '\n';
  return EXIT_SUCCESS;
}
```

---

### الخاتمة {#conclusion}

بدأنا في هذا الدليل بطريقة بسيطة للتعامل مع معاملات سطر الأوامر، ثم طوّرناها إلى حل متين ومرن باستخدام `program-options` من {{< en >}}Boost{{< /en >}}. وتوفّر هذه المكتبة ميزات واسعة تجعل تحليل المعاملات أسهل وأيسر صيانة، خصوصًا في المشاريع الأكبر ذات الخيارات المعقدة.
