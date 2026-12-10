# parallel_utils.cuh

Compile-time selection of "which thread index/stride to use" so the same device routine can be parallelised over `threadIdx.x/y/z`, a combination, or the whole grid — and degrade to serial on the host. Plus a vectorised parallel array copy.

**Source:** `include/mppi/utils/parallel_utils.cuh`

Namespaces `mppi::p1` (one index) and `mppi::p2` (two indices).

## `p1::Parallel1Dir`

| Value | `p_index` | `p_step` |
|---|---|---|
| `THREAD_X/Y/Z` | `threadIdx.{x,y,z}` | `blockDim.{x,y,z}` |
| `THREAD_XY` | `threadIdx.x + blockDim.x*threadIdx.y` | `blockDim.x*blockDim.y` |
| `THREAD_XZ`, `THREAD_YX`, `THREAD_YZ`, `THREAD_ZX`, `THREAD_ZY` | analogous, first letter fastest-varying | product of the two block dims |
| `THREAD_XYZ` | `x + bx*(y + by*z)` | `bx*by*bz` |
| `GLOBAL_X/Y/Z` | `threadIdx.d + blockDim.d*blockIdx.d` | `gridDim.d*blockDim.d` |
| `NONE` | 0 | 1 (serial) |

`template <Parallel1Dir> __host__ __device__ void getParallel1DIndex(int& p_index, int& p_step)` sets both outputs. In host compilation (`!__CUDA_ARCH__`) every specialisation returns `0, 1`. The intended idiom is a strided loop:

$$ i = p_{index},\; p_{index}+p_{step},\; p_{index}+2p_{step},\dots < N $$

> **In words:** each parallel thread starts at its own index and jumps ahead by the total number of parallel workers, so together the threads cover all $N$ items exactly once.

```cpp
int idx, step;
mppi::p1::getParallel1DIndex<mppi::p1::Parallel1Dir::THREAD_Y>(idx, step);
for (int i = idx; i < N; i += step) out[i] = f(in[i]);
```
Callers must `__syncthreads()` themselves if other threads consume the result.

## `p2::Parallel2Dir` and `getParallel2DIndex`
Enum: `THREAD_XY, THREAD_XZ, THREAD_YZ, THREAD_YX, THREAD_ZX, THREAD_ZY, NONE`. `getParallel2DIndex<P_DIR>(p1_index, p2_index, p1_step, p2_step)` assigns first-named axis to `p1` (e.g. `THREAD_XY`: `p1 = threadIdx.x/blockDim.x`, `p2 = threadIdx.y/blockDim.y`). `NONE` → `0,0,1,1`. The explicit specialisations are `__device__`-only (host use falls into the generic template which returns `0,0,1,1`).

## `loadArrayParallel`
```cpp
template <Parallel1Dir P_DIR = THREAD_Y, class T = float>
__device__ void loadArrayParallel(T* __restrict__ a1, int off1, const T* __restrict__ a2, int off2, int N);
template <int N, Parallel1Dir P_DIR = THREAD_Y, class T = float>
__device__ void loadArrayParallel(T* a1, int off1, const T* a2, int off2);   // compile-time N
```
Copies `N` elements `a1[off1+i] = a2[off2+i]` cooperatively. Vectorisation is chosen at run time:

```mermaid
flowchart TD
  S["start"] --> A{"N % 4 == 0 and sizeof type4 <= 16<br/>and off1 % 4 == 0 and off2 % 4 == 0"}
  A -- yes --> V4["copy N/4 type4 elements, strided by p_step"]
  A -- no --> B{"N % 2 == 0 and sizeof type2 <= 16<br/>and off1 % 2 == 0 and off2 % 2 == 0"}
  B -- yes --> V2["copy N/2 type2 elements"]
  B -- no --> V1["scalar copy of N elements"]
```
Gotcha: the check is on element offsets, not on pointer alignment — the base pointers `a1`, `a2` must themselves be 16-byte aligned (e.g. shared-memory arrays declared with alignment) for the vector paths to be valid. `a1` and `a2` must not overlap (`__restrict__`). No implicit synchronisation.
