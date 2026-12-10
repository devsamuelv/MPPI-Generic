# Miscellaneous utilities

Small single-purpose headers: Eigen↔CUDA vector conversion, file existence check, type-name printing, GoogleTest comparison helpers, and the CMake-templated version header.

**Source:** `include/mppi/utils/eigen_type_conversions.h`, `include/mppi/utils/file_utils.h`, `include/mppi/utils/type_printing.h`, `include/mppi/utils/test_helper.h`, `include/mppi/version.h.in`

## eigen_type_conversions.h
- `__device__ __host__ Eigen::Vector3f cudaToEigen(const float3& v)`
- `__device__ __host__ float3 EigenToCuda(const Eigen::Vector3f& v)`

Copy conversions between `float3` and `Eigen::Vector3f`. Oddity: defined non-`inline` in a header, so including it from more than one translation unit of the same binary causes duplicate-symbol link errors.

## file_utils.h
`inline bool fileExists(const std::string& name)` — `access(name, F_OK) != -1` (POSIX `<unistd.h>`; true for any existing path, including directories).

## type_printing.h
- `template <class T> std::string type_name()` — demangled name of `T` (via `abi::__cxa_demangle` except MSVC) with ` const`, ` volatile`, `&`, `&&` suffixes appended.
- `TYPE(a)` macro (if undefined) → `type_name<decltype(a)>()`. Handy to debug template deductions: `std::cout << TYPE(x) << "\n";`.

## test_helper.h (tests only; requires GoogleTest + Eigen)
Assertion helpers, all fatal (`ASSERT_*`) unless noted, each prints the failing index:

| Helper | Behaviour |
|---|---|
| `array_assert_float_eq(const std::vector<float>& known, compute, int size)` | sizes must equal `size` and each other; `ASSERT_FLOAT_EQ` per element |
| `array_assert_float_eq(float known, const std::vector<float>& compute, int size)` | every element equals scalar |
| `template<int size> array_assert_float_eq(std::array<float,size> known, compute)` | like above but NaN/inf-aware: NaN must match NaN, inf must match inf |
| `template<int size> array_assert_float_eq(float known, std::array<float,size>)` | scalar vs array |
| `template<int size> array_expect_float_eq(known, compute)` | non-fatal `EXPECT_FLOAT_EQ` (size check is fatal) |
| `template<int size> array_expect_near(known, compute, tol)` | non-fatal, absolute tolerance `tol` |
| `template<int size> array_assert_float_near(known, compute, tol)` | fatal, absolute tolerance |
| `template<class EIGEN_MAT> eigen_assert_float_eq(Ref<const M> known, compute)` | elementwise on raw `data()` (no shape check) |
| `template<class EIGEN_MAT> eigen_assert_float_near(known, compute, tol)` | tolerance is **relative**: `tol * known.data()[i]` (so a negative or zero `known` entry gives a negative/zero tolerance and likely fails) |

Because the template parameter is not deducible from `Eigen::Ref<const M>`, call as `eigen_assert_float_eq<Eigen::Matrix3f>(a, b)`.

## version.h.in
CMake `configure_file` template producing `mppi/version.h`:

```cpp
#define MPPI_GENERIC_VERSION        @PROJECT_VERSION@          // unquoted, e.g. 0.0.1 (not a valid C literal on its own)
#define MPPI_GENERIC_VERSION_STRING "@PROJECT_VERSION@"
#define MPPI_GENERIC_VERSION_MAJOR  @PROJECT_VERSION_MAJOR@
#define MPPI_GENERIC_VERSION_MINOR  @PROJECT_VERSION_MINOR@
#define MPPI_GENERIC_VERSION_PATCH  @PROJECT_VERSION_PATCH@
```
Values come from the `project(... VERSION x.y.z)` call in the root `CMakeLists.txt`. Prefer `MPPI_GENERIC_VERSION_STRING` and the numeric `MAJOR/MINOR/PATCH` macros in code. See [`../project/README.md`](../project/README.md) for the build.
