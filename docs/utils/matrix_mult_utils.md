# matrix_mult_utils.cuh

Small, statically sized dense linear-algebra kernels for use *inside* device code (operating on shared/global/local memory, column-major), also compilable on the host. Namespace `mppi::matrix_multiplication` (aliased `mppi::math::matrix`).

**Source:** `include/mppi/utils/matrix_mult_utils.cuh`

## Index helpers
| Function | Result |
|---|---|
| `unravelColumnMajor(index, num_rows)` | `int2(row = index % num_rows, col = index / num_rows)` |
| `unravelRowMajor(index, num_cols)` | `int2(row = index / num_cols, col = index % num_cols)` |
| `constexpr columnMajorIndex(row, col, num_rows)` | $\text{col}\cdot \text{num rows}+\text{row}$ |
| `constexpr rowMajorIndex(row, col, num_cols)` | $\text{row}\cdot \text{num cols}+\text{col}$ |

`enum class MAT_OP { NONE, TRANSPOSE }`. `devMatrix<M,N,T=float>` is a thin non-owning column-major view (`T* data`, `rows`, `cols`, `operator()(i,j) const`).

## `gemm1`
```cpp
template <int M, int K, int N, p1::Parallel1Dir P_DIR = THREAD_Y, class T = float>
__host__ __device__ void gemm1(const T* A, const T* B, T* C, T alpha = 1, T beta = 0,
                               MAT_OP A_OP = NONE, MAT_OP B_OP = NONE);
```
Computes

$$C \leftarrow \alpha\,\operatorname{op}(A)\operatorname{op}(B)+\beta C,$$

> **In words:** general matrix multiply: multiply $A$ and $B$ (each optionally transposed by $\operatorname{op}$), scale by $\alpha$, and add $\beta$ times the existing $C$. With $\alpha=1,\beta=0$ it is plain $C=AB$.

with $\operatorname{op}(A)\in\mathbb R^{M\times K}$, $\operatorname{op}(B)\in\mathbb R^{K\times N}$, $C\in\mathbb R^{M\times N}$ column-major. `A` is stored as $M\times K$ when `A_OP==NONE` (leading dim $M$) and as $K\times M$ column-major when `TRANSPOSE` (accessed via `rowMajorIndex(m,k,K)`); `B` is $K\times N$ (`NONE`, leading dim $K$) or $N\times K$ (`TRANSPOSE`, leading dim $N$).

Parallelisation: the $M\cdot N$ output elements are distributed over threads via `getParallel1DIndex<P_DIR>` (output `p` ↔ `(m,n)=unravelColumnMajor(p,M)`); each thread computes one dot product of length $K$:

$$C_{mn} = \alpha\sum_{k=0}^{K-1}\operatorname{op}(A)_{mk}\operatorname{op}(B)_{kn}+\beta C_{mn}.$$

> **In words:** each output entry is the dot product of row $m$ of $A$ with column $n$ of $B$, scaled by $\alpha$, plus $\beta$ times the old entry.

There is no tiling / shared-memory staging; cost is $O(MNK/\text{threads})$. Inner loop strategy (compile time/`K`-dependent):
- `K % 4 == 0` (and `sizeof(type4<T>) <= 16`) and not the (A `NONE`, B `TRANSPOSE`) combination: B (and A when transposed) are read 4 elements at a time through `type4<T>` loads (requires 16-byte-aligned data in those columns); 
- else `K % 2 == 0`: same with `type2<T>`;
- else scalar loop.
`beta == 0` is special-cased so `C` is never read (safe on uninitialised memory). `C` must not alias `A` or `B`. No synchronisation: callers `__syncthreads()` before reading `C` from other threads. On host, `P_DIR` is irrelevant (serial).

## `gemm2`
`template <int M,int K,int N, p2::Parallel2Dir P_DIR = THREAD_XY> __device__ void gemm2(const float* A, const float* B, float* C, float alpha=1, float beta=0)` — $C\leftarrow\alpha AB+\beta C$ (no transposes, `float` only), rows distributed over the first parallel axis and columns over the second. Unlike `gemm1`, it always reads `C`, so `beta=0` with NaN/uninitialised `C` yields NaN.

## `GaussJordanElimination`
```cpp
template <int M, int N, p1::Parallel1Dir P_DIR = THREAD_Y, class T = float>
__host__ __device__ void GaussJordanElimination(T* A);
```
In-place reduction of the column-major $M\times N$ matrix `A` to reduced row-echelon form. For each pivot row $i$: find a non-zero entry in column $i+\text{offset}$ (rows $\ge i$; exact `== 0` test, **no partial pivoting**, so ill-conditioned pivots are numerically unstable), swap rows, scale the row by $1/\text{pivot}$, then eliminate that column from every other row, $A_{r,:}\leftarrow A_{r,:}-A_{r,c}A_{i,:}$. If all remaining columns are zero it returns early. On device, `__syncthreads()` separates the normalise and eliminate phases, so **all threads of the block must call it** (no divergent calls); rows are distributed across `P_DIR` threads. Use for solving $[C\,|\,b]$ (solution in the last column) or inverting with $[C\,|\,I]$.

## `matMult1`
`template <Parallel1Dir P_DIR = NONE, int M,int K,int N, class T> void matMult1(const devMatrix<M,K,T>& A, const devMatrix<K,N,T>& B, devMatrix<M,N,T>& C)` — host-qualified wrapper calling `gemm1` with defaults (`alpha=1,beta=0`).

## Example
```cpp
// C(3x1) = R^T * v, inside a kernel, 3x3 matrix in shared memory
mppi::matrix_multiplication::gemm1<3,3,1,mppi::p1::Parallel1Dir::THREAD_Y>(
    R, v, out, 1.0f, 0.0f, mppi::matrix_multiplication::MAT_OP::TRANSPOSE);
__syncthreads();
```
