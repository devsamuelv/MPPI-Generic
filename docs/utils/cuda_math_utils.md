# cuda_math_utils.cuh

Small vector-math layer for CUDA built-in vector types (`float2/3/4`), generic aligned `type2<T>`/`type4<T>` structs for vectorised memory access, and the portable `__UNROLL` macro. All operators are `__host__ __device__ inline`, in the global namespace.

**Source:** `include/mppi/utils/cuda_math_utils.cuh`

## `__UNROLL(a)`
Defined if not already: `_Pragma("unroll")` under nvcc, `_Pragma("GCC unroll a")` under GCC. Used as `__UNROLL(4) for (...)`.

## `type4<T>` / `type2<T>`
```cpp
template <class T = float> struct __align__(4 * sizeof(T)) type4 { T x, y, z, w; T& operator[](int); const T& operator[](int) const; };
template <class T = float> struct __align__(2 * sizeof(T)) type2 { T x, y;     T& operator[](int); const T& operator[](int) const; };
```
Mirror `float4`/`float2` but for any `T`. Index operators `assert` the range (0–3 / 0–1). The alignment lets `reinterpret_cast<type4<T>*>(ptr)[i]` compile to a single wide load/store; used by `loadArrayParallel` and `gemm1` ([parallel_utils.md](parallel_utils.md), [matrix_mult_utils.md](matrix_mult_utils.md)). Callers must guarantee pointer alignment ($4\,\text{sizeof}(T)$ bytes) and that wide loads are $\le 16$ bytes.

## Operators (for `float2`, `float3`, `float4`)

Writing $v$ for a vector and $s$ for a scalar:

| Operation | Semantics |
|---|---|
| `v * s`, `s * v` | component-wise scale |
| `v + s`, `v - s`, `v / s` | scalar broadcast (note: `s + v`/`s - v` are **not** defined) |
| `a + b`, `a - b`, `a * b`, `a / b` | component-wise (Hadamard) |
| `v *= s`, `a += b` | in-place; `+=` for vector, `*=` for scalar |
| `-v` | negate |
| `a == b` | exact equality of all components |
| `dot(a,b)` | $a\cdot b=\sum_i a_ib_i$ |
| `norm(a)` | $\sqrt{a\cdot a}$ (`sqrtf`) |
| `cross(float2,float2)` | 2-D scalar cross $a_xb_y-a_yb_x$ |

## `createPartialCudaTuple<DATA_T>(r,g,b,a)`
Builds a `DATA_T` from the first components of an RGBA float tuple: specialisations for `float`, `float2`, `float3`, `float4`, and `int`, `int2`, `int3`, `int4` (casting with `static_cast<int>`). Used to build texture border values when a CUDA texture with border addressing has fewer channels (see [`../nn_and_textures/README.md`](../nn_and_textures/README.md)). Other types have no definition (link error).
