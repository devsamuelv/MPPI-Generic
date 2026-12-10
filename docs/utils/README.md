# Utilities (`include/mppi/utils/`)

General-purpose math, CUDA-parallelism, memory-management, logging and test helpers used throughout MPPI-Generic. The neural-network helpers, texture helpers and risk utilities live in sibling pages (see [`../nn_and_textures/README.md`](../nn_and_textures/README.md)).

**Source:** `include/mppi/utils/` (all files listed in the table below), `include/mppi/version.h.in`

| Page | Sources | Contents |
|---|---|---|
| [math_utils.md](math_utils.md) | `math_utils.h` | macros (`SQ`, `MPPI_ALIGN`), quaternion/DCM/Euler transforms, interpolation, integer helpers, inverse erf / normal CDF |
| [cuda_math_utils.md](cuda_math_utils.md) | `cuda_math_utils.cuh` | `float2/3/4` operators, `type2<T>`/`type4<T>`, `__UNROLL`, `createPartialCudaTuple` |
| [parallel_utils.md](parallel_utils.md) | `parallel_utils.cuh` | `p1::Parallel1Dir`, `p2::Parallel2Dir`, thread-index helpers, `loadArrayParallel` |
| [matrix_mult_utils.md](matrix_mult_utils.md) | `matrix_mult_utils.cuh` | `gemm1`, `gemm2`, `GaussJordanElimination`, `devMatrix`, index helpers |
| [managed_and_errors.md](managed_and_errors.md) | `managed.cuh`, `gpu_err_chk.cuh` | `Managed` base class, `HANDLE_ERROR`, `CudaCheckError`, cuFFT/cuRAND checks |
| [logger.md](logger.md) | `logger.hpp` | `mppi::util::MPPILogger`, `LOG_LEVEL`, colours |
| [angle_utils.md](angle_utils.md) | `angle_utils.cuh` | `angle_utils::normalizeAngle`, `shortestAngularDistance`, `interpolateEulerAngleLinear` |
| [numerical_integration.md](numerical_integration.md) | `numerical_integration.h`, `activation_functions.cuh` | `rk4integrate`; scalar activation functions (`mppi::nn`) |
| [misc_utils.md](misc_utils.md) | `eigen_type_conversions.h`, `file_utils.h`, `type_printing.h`, `test_helper.h`, `version.h.in` | small helpers, GoogleTest comparison helpers, version macros |

## Dependency graph

```mermaid
flowchart TD
  cuda_math["cuda_math_utils.cuh"] --> parallel["parallel_utils.cuh"]
  parallel --> matmul["matrix_mult_utils.cuh"]
  angle["angle_utils.cuh"] --> math["math_utils.h"]
  matmul --> math
  risk["risk_utils.cuh"] --> math
  math --> act["activation_functions.cuh"]
  gpu_err["gpu_err_chk.cuh"] --> managed["managed.cuh"]
  logger["logger.hpp"] --> managed
  managed --> models["dynamics / costs / samplers / feedback"]
```

Everything in `math_utils.h` that is `__host__ __device__` can be called from kernels as well as host code; helpers that touch `Eigen::Ref` are marked `__host__ __device__` but are effectively host-only (Eigen is not device-safe in general).
