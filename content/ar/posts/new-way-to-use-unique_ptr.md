---
title: "طريقة جديدة لاستخدام unique_ptr"
date: 2024-11-16T16:35:38+02:00
toc: false
images:
tags:
  - cpp
  - smart_pointers
---

في المقال السابق كتبنا صنف `unique_ptr` بسيطًا لنوضّح كيف تعمل آليته الداخلية. ومن الجوانب المهمة في `unique_ptr` دالة الحذف {{< en >}}(deleter){{< /en >}}، التي ذكرتها باختصار سابقًا. وفي هذا المقال سنركّز على دالة الحذف بالتفصيل. ولنبدأ بمراجعة تعريفها القياسي [1]

```cpp
template<
    class T,
    class Deleter = std::default_delete<T>
> class unique_ptr;
```

دالة الحذف كيان قابل للاستدعاء {{< en >}}(callable){{< /en >}} يعمل على مؤشر من نوع القالب المحدد. وهي تستخدم افتراضيًا المعامل `delete` لتحرير الذاكرة المحجوزة. لكن الميزة الأساسية في `unique_ptr` مرونته، إذ يتيح للمستخدمين استبدال دالة الحذف الافتراضية بأخرى مخصّصة.

فمثلًا، تخيّل قاعدة شيفرة تدير الملفات باستخدام `fopen` و`fclose` بدلًا من `std::fstream`، لأن صاحب الشيفرة يفضّل هذا الأسلوب لسبب غير معلوم:

```cpp
FILE* handle = fopen("sample", "r");
if (nullptr == handle) {
    return -1;
}
// Perform operations
fclose(handle);
```

وباستغلال تقنية {{< en >}}RAII (Resource Acquisition Is Initialisation){{< /en >}} القوية، يستطيع المطورون استخدام `unique_ptr` لإدارة موارد غير الذاكرة، مثل المقابس {{< en >}}(sockets){{< /en >}} والملفات واتصالات قواعد البيانات، مع ضمان تنظيفها كما ينبغي عند نهاية النطاق.

وإليك كيف نكيّف المثال السابق ليستخدم `unique_ptr`:

```cpp
#include <cstdio>
#include <memory>

int main() {
    using Handler = std::unique_ptr<FILE, decltype(&fclose)>;
    auto fileHandler = Handler(fopen("sample", "r"), &fclose);
    if (!fileHandler) { // utilises the `operator bool`
        return -1;
    }
    // Perform operations
    return 0;
}
```

### استخدام دالة لامدا لتنفيذ دالة عند نهاية النطاق {#using-a-lambda-to-execute-a-function-at-scope-end}

يستطيع `unique_ptr` أيضًا استدعاء دالة حين يخرج من النطاق، وهذا مفيد خصوصًا لإدارة الموارد غير الذاكرة. وإليك مثالًا:

```cpp
#include <iostream>
#include <memory>

void end_of_scope(int* final_count) {
    std::cout << "Final count: " << *final_count << "\n";
}

int main() {
    using ScopeFunc = std::unique_ptr<int, decltype(&end_of_scope)>;
    int count = 100;
    ScopeFunc scope{&count, &end_of_scope};
    return 0;
}
```

### إدارة المصفوفات المحجوزة ديناميكيًا {#managing-dynamically-allocated-arrays}

يدعم `unique_ptr` المصفوفات المحجوزة ديناميكيًا، مع أن استخدام `std::string` أو `std::vector` يكون في الغالب أكثر عملية. لكن استخدام هذه الحاويات قد يكون مقيّدًا في بعض البيئات المضمَّنة {{< en >}}(embedded){{< /en >}}. وإليك مثالًا على إدارة مصفوفة محجوزة ديناميكيًا بـ`unique_ptr`:

```cpp
#include <iostream>
#include <memory>

int main() {
    std::unique_ptr<char[]> message{new char[]{"HelloWorld!"}};
    std::cout << message.get() << '\n';
    return 0;
}
```

ومع أن البدائل مثل `std::string` أو `std::vector` مفضّلة عمومًا لمثل هذه المهام، يبقى `unique_ptr` مع المصفوفات خيارًا صالحًا، خصوصًا في البيئات ذات الدعم المحدود للمكتبات.

وخلاصة القول، `unique_ptr` أداة متعددة الاستخدامات لإدارة الموارد المحجوزة ديناميكيًا، سواء كانت ذاكرة أو ملفات أو أنواعًا أخرى من الموارد، بفضل دالة الحذف القابلة للتخصيص.

[1]: https://en.cppreference.com/w/cpp/memory/unique_ptr "unique_ptr"
