---
title: "كتابة unique_ptr بسيط في C++"
date: 2024-11-06T00:06:27+02:00
toc: false
images:
tags:
  - cpp
  - smart_pointers
---

تشمل {{< en >}}C++{{< /en >}} الحديثة المعايير التي جاءت بعد {{< en >}}C++11{{< /en >}}، ومعها {{< en >}}C++11{{< /en >}} نفسه. وكان {{< en >}}C++11{{< /en >}} من أكبر التحديثات في تاريخ اللغة، إذ قدّم مجموعة واسعة من الميزات. وتنقسم هذه التحديثات عمومًا إلى فئتين: ميزات اللغة، وميزات المكتبة {{< en >}}(STL){{< /en >}}.

ومن أكثر الإضافات تأثيرًا في المكتبة القياسية لـ{{< en >}}C++{{< /en >}} المؤشرات الذكية {{< en >}}(smart pointers){{< /en >}}. ومع أن مكتبة {{< en >}}Boost{{< /en >}} هي التي قدّمت المؤشرات الذكية أولًا[1]، فقد أصبحت جزءًا من المعيار في {{< en >}}C++11{{< /en >}}. والجدير بالذكر أن `auto_ptr` أُهمل {{< en >}}(deprecated){{< /en >}} في {{< en >}}C++11{{< /en >}} وأُزيل في {{< en >}}C++17{{< /en >}} بسبب قيوده وسهولة إساءة استخدامه[2]. وسيركّز هذا المقال تحديدًا على تنفيذ `unique_ptr`.

قبل الغوص في التنفيذ، علينا أن نفهم لماذا نستخدم `unique_ptr` وكيف ومتى. {{< en >}}C++{{< /en >}} لغة تمنح المطورين حرية إدارة الذاكرة يدويًا. وهي توفّر نوعين من إدارة الذاكرة: المكدس {{< en >}}(stack){{< /en >}} والكومة {{< en >}}(heap){{< /en >}}. تُدار ذاكرة المكدس تلقائيًا من بيئة تشغيل {{< en >}}C{{< /en >}}، فيبدأ الحجز مع نطاق الدالة ويحدث التحرير حين ينتهي ذلك النطاق. أما ذاكرة الكومة فتحت سيطرة المبرمج. ولحجز ذاكرة على الكومة يمكن استخدام `malloc` أو `calloc` أو `realloc` من {{< en >}}C{{< /en >}}، أو في {{< en >}}C++{{< /en >}} يمكننا استخدام المعاملين `new` و`new[]`.

`تلميح: new معامل وليس دالة` [cppreference][3]

وبما أننا نركّز على {{< en >}}C++{{< /en >}}، فسنلتزم في هذا النقاش بالمعامل `new` للحجز على الكومة.

```cpp
#include <string>
// ...
std::string* name = new std::string;
delete name;
```

كما ترى، على المستخدم أن يحرّر الذاكرة يدويًا، وهذا معرّض جدًا للأخطاء. فنسيان تحرير الذاكرة، أو العودة من الدالة قبل حذفها، أو حدوث استثناء، كلها قد تؤدي إلى تسريبات في الذاكرة وسلوك غير معرَّف.

وهنا تتألق المؤشرات الذكية. فهي تتولى إدارة الذاكرة نيابةً عنك، وتحرّرها تلقائيًا حين لا تعود مطلوبة. فمثلًا، يمكن استبدال الشيفرة السابقة بـ:

```cpp
auto name = std::unique_ptr<std::string>(new std::string);
```

هنا يتحكم `name` في الذاكرة المحجوزة على الكومة، ويضمن تحريرها كما ينبغي حين يخرج `name` من النطاق.

ومبدأ إدارة ذاكرة الكومة بحسب عمر الكائن تقنية في {{< en >}}C++{{< /en >}} تُعرف باسم {{< en >}}RAII (Resource Acquisition Is Initialisation){{< /en >}}. وتضمن {{< en >}}RAII{{< /en >}} تنظيف الموارد، مثل الذاكرة الديناميكية، تلقائيًا حين يخرج الكائن المالك لها من النطاق.

لنكتب الآن صنفًا بسيطًا يدير الذاكرة داخل نطاق، وسنسمّيه `scope_ptr`.

```cpp
#include <cassert>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <utility>

template<typename Type>
class scope_ptr {
public:
    using pointer = Type*;
    using element_type = Type;

    /**
     * @brief Default constructor creating an empty scope_ptr.
     */
    scope_ptr() noexcept = default;

    /**
     * @brief Constructor taking ownership of a raw pointer.
     *
     * @param ptr Raw pointer to manage.
     * @throws Nothing.
     */
    explicit scope_ptr(pointer ptr) noexcept
        : mPtr{ptr} {
        static_assert(!std::is_array_v<Type>, "Arrays are not supported");
    }

    // Disable copy construction and assignment
    scope_ptr(const scope_ptr&) = delete;
    scope_ptr& operator=(const scope_ptr&) = delete;

    // Disable move construction and assignment
    scope_ptr(scope_ptr&&) = delete;
    scope_ptr& operator=(scope_ptr&&) = delete;

    /**
     * @brief Destructor that ensures the managed object is deleted.
     */
    ~scope_ptr() {
        reset();
    }

    /**
     * @brief Get the raw pointer without transferring ownership.
     *
     * @return pointer The raw pointer being managed.
     */
    [[nodiscard]] pointer get() const noexcept {
        return mPtr;
    }

    /**
     * @brief Dereference operator.
     *
     * @return Type& Reference to the managed object.
     * @throws Nothing.
     * @pre The pointer must not be null.
     */
    [[nodiscard]] Type& operator*() const noexcept {
        assert(mPtr != nullptr && "Dereferencing null pointer");
        return *mPtr;
    }

    /**
     * @brief Member access operator.
     *
     * @return pointer The raw pointer for member access.
     * @throws Nothing.
     * @pre The pointer must not be null.
     */
    [[nodiscard]] pointer operator->() const noexcept {
        assert(mPtr != nullptr && "Accessing member through null pointer");
        return mPtr;
    }

    /**
     * @brief Boolean conversion operator.
     *
     * @return true If the pointer is non-null.
     * @return false If the pointer is null.
     */
    [[nodiscard]] explicit operator bool() const noexcept {
        return mPtr != nullptr;
    }

    /**
     * @brief Release ownership of the pointer without deleting it.
     *
     * @return pointer The previously managed pointer.
     */
    [[nodiscard]] pointer release() noexcept {
        pointer temp = mPtr;
        mPtr = nullptr;
        return temp;
    }

    /**
     * @brief Reset the managed pointer, deleting the current object if any.
     *
     * @param ptr New pointer to manage (defaults to nullptr).
     */
    void reset(pointer ptr = nullptr) noexcept {
        if (mPtr != ptr) {
            delete mPtr;
            mPtr = ptr;
        }
    }

    /**
     * @brief Swap the managed pointer with another scope_ptr.
     *
     * @param other The other scope_ptr to swap with.
     */
    void swap(scope_ptr& other) noexcept {
        std::swap(mPtr, other.mPtr);
    }

private:
    pointer mPtr = nullptr;  ///< The managed pointer
};

/**
 * @brief Example usage of scope_ptr.
 */
auto main(int argc, char* argv[]) -> int {
    // Create a scope_ptr managing a string
    scope_ptr<std::string> ptr{new std::string};

    // Use the managed string
    ptr->append("HelloWorld!");

    // Return the size - ptr will be automatically deleted
    return static_cast<int>(ptr->size());
}
```

تعطّل هذه النسخة مُنشئَي النسخ والنقل ومعاملَي الإسناد كليهما، لتضمن الملكية الفريدة وتمنع سوء الاستخدام العَرَضي. ومع أن وظائف هذا التنفيذ محدودة، فإنه يوفّر أساسًا جيدًا لفهم كيف تعمل المؤشرات الذكية:

```cpp
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <string>
#include <type_traits>
#include <utility>

template <typename Type>
class unique_ptr final {
  // Ensure Type is not a reference type
  static_assert(!std::is_reference<Type>::value, "");
  // Ensure Type is not const-qualified
  static_assert(!std::is_const<Type>::value, "");

public:
  using Ptr = Type*;  ///< Alias for pointer to managed type
  using Ref = Type&;  ///< Alias for reference to managed type

  /**
   * @brief Default constructor initializing with nullptr
   */
  unique_ptr() = default;

  /**
   * @brief Constructor taking raw pointer ownership
   * @param ptr Raw pointer to manage
   */
  unique_ptr(Ptr ptr) : mPtr{ptr} {}

  // Disable copy operations to ensure unique ownership
  unique_ptr(const unique_ptr&) = delete;
  unique_ptr& operator=(const unique_ptr&) = delete;

  /**
   * @brief Move constructor
   * @param other Source unique_ptr to move from
   *
   * Transfers ownership from other to this instance
   */
  unique_ptr(unique_ptr&& other) { std::swap(other.mPtr, mPtr); }

  /**
   * @brief Move assignment operator
   * @param other Source unique_ptr to move from
   * @return Reference to this instance
   */
  unique_ptr& operator=(unique_ptr&& other) {
    std::swap(other.mPtr, mPtr);
    return *this;
  }

  /**
   * @brief Destructor that ensures managed resource is properly deleted
   */
  ~unique_ptr() { reset(); }

  /**
   * @brief Get the raw pointer
   * @return Raw pointer to managed object
   */
  Ptr get() const { return mPtr; }

  /**
   * @brief Boolean conversion operator
   * @return true if managing a non-null pointer
   */
  operator bool() const { return nullptr != mPtr; }

  /**
   * @brief Arrow operator for accessing member functions
   * @return Raw pointer to managed object
   */
  Ptr operator->() const { return mPtr; }

  /**
   * @brief Dereference operator
   * @return Reference to managed object
   * @throws Assertion failure if pointer is null
   */
  Ref operator*() const {
    assert(nullptr != mPtr);
    return *mPtr;
  }

  /**
   * @brief Releases ownership of managed pointer
   * @param ptr Optional new pointer to manage (defaults to nullptr)
   * @return Previously managed pointer
   */
  Ptr release(Ptr ptr = nullptr) {
    auto* temp = mPtr;
    mPtr = ptr;
    return temp;
  }

  /**
   * @brief Deletes currently managed object and sets pointer to nullptr
   */
  void reset() {
    if (nullptr != mPtr) {
      delete mPtr;
      mPtr = nullptr;
    }
  }

private:
  Ptr mPtr = nullptr;  ///< The managed pointer
};

/**
 * @brief Example usage of unique_ptr
 */
auto main(int argc, char *argv[]) -> int {
  unique_ptr<std::string> ptr{new std::string};
  ptr->append("HelloWorld!");

  std::cout << *ptr << '\n';

  return EXIT_SUCCESS;
}
```

يمثّل هذا التنفيذ الأوّلي أساسًا، وفيه دلالات النقل {{< en >}}(move semantics){{< /en >}} بالفعل: تنتقل الملكية من `unique_ptr` إلى آخر، ويبقى النسخ معطّلًا. ومع ذلك، تنقصه عدة ميزات تجعل المؤشرات الذكية الحديثة متينة.
فدعم دالة الحذف المخصّصة {{< en >}}(custom deleter){{< /en >}} غائب هنا. ودالة الحذف المخصّصة ضرورية عند التعامل مع موارد غير قياسية، مثل مقابض الملفات أو اتصالات الشبكة.

[1]: https://www.boost.org/doc/libs/1_65_0/libs/smart_ptr/doc/html/smart_ptr.html "boost smart_ptr"
[2]: https://en.cppreference.com/w/cpp/memory/auto_ptr "cppreference auto_ptr"
[3]: https://en.cppreference.com/w/cpp/memory/new/operator_new  "cppreference operator_new"
