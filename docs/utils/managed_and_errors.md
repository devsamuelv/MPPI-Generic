# Managed base class and CUDA error checking

`Managed` is the base class of every GPU-resident model (dynamics, costs, samplers, feedback controllers): it stores the CUDA stream, a logger and shared-memory requests, and provides the helper that clones a host object onto the device. `gpu_err_chk.cuh` provides the error-check macros used everywhere.

**Source:** `include/mppi/utils/managed.cuh`, `include/mppi/utils/gpu_err_chk.cuh`

## `Managed` (global namespace)

```mermaid
classDiagram
  class Managed {
    +cudaStream_t stream_ = 0
    +bool GPUMemStatus_ = false
    +Managed(cudaStream_t stream = 0)
    +bindToStream(stream)
    +setLogger(logger)
    +setLogLevel(level)
    +getLogger() MPPILoggerPtr
    +getGrdSharedSizeBytes() int
    +getBlkSharedSizeBytes() int
    #GPUSetup(T* host_ptr)$ T*
    #MPPILoggerPtr logger_
    #int SHARED_MEM_REQUEST_GRD_BYTES
    #int SHARED_MEM_REQUEST_BLK_BYTES
  }
  Managed <|-- Dynamics
  Managed <|-- Cost
  Managed <|-- SamplingDistribution
  Managed <|-- GPUFeedbackController
```

| Member | Semantics |
|---|---|
| `stream_` | stream the object's async copies/kernels use; default `0` (legacy default stream). |
| `GPUMemStatus_` | set to `true` by `GPUSetup` once a device copy exists; derived `freeCudaMem()` implementations are expected to reset it. |
| `Managed(cudaStream_t stream = 0)` | calls `bindToStream(stream)` (which synchronises the device!) and creates a fresh private `MPPILogger` (default level `WARNING`). |
| `bindToStream(stream)` | sets `stream_` then calls `cudaDeviceSynchronize()` — a full device sync, so don't call it in the control loop. Derived classes override it to also propagate the stream to children (e.g. `GPUSetup`/`paramsToDevice` copies use `stream_`). |
| `setLogger / getLogger / setLogLevel` | host only; share a logger across objects by passing the same `shared_ptr`. `setLogLevel` dereferences `logger_` (set in constructor). See [logger.md](logger.md). |
| `getGrdSharedSizeBytes()` / `getBlkSharedSizeBytes()` | `__host__ __device__`; bytes of dynamic shared memory this model requests **per block** (`SHARED_MEM_REQUEST_GRD_BYTES`) and **per rollout/thread-slot** (`SHARED_MEM_REQUEST_BLK_BYTES`). Derived classes set these protected members; kernels sum them over dynamics/cost/sampler/feedback to size the launch (see [`../core/README.md`](../core/README.md)). Note the in-source comments label them the other way round in the member docs vs. the names; check the kernel for the exact use. |
| `static T* GPUSetup(T* host_ptr)` (protected) | `cudaMalloc`s `sizeof(T)` bytes, async-copies `*host_ptr` (a bitwise copy, including the host's pointers!) to the device on `host_ptr->stream_`, `cudaDeviceSynchronize()`, sets `host_ptr->GPUMemStatus_ = true`, returns the device pointer. The `cudaMalloc` result is not error-checked. Derived classes call it from their public `GPUSetup()` and store the result in `model_d_`; they must then fix up device-side pointers (e.g. params) before use and later `cudaFree` it in `freeCudaMem()`. |

Standard model interface (comment in source): every derived class implements `GPUSetup`, `freeCudaMem`, `getParams/setParams`, `paramsToDevice`; optionally `printParams` and other printers.

Note: because `Managed` holds a `shared_ptr` and virtual-free but non-trivial members, device copies made by `GPUSetup` carry a (meaningless on device) host `logger_` pointer; never use the logger in device code.

## `gpu_err_chk.cuh`

Includes `cuda_runtime.h`, `cufft.h`, `curand.h`, `device_launch_parameters.h`.

| Item | Behaviour |
|---|---|
| `DEPRECATED` | portable deprecation attribute macro (`[[deprecated]]` for C++14+). |
| `void gpuAssert(cudaError_t code, const char* file, int line, bool abort=true)` | if `code != cudaSuccess`: prints `GPUassert: <cudaGetErrorString> <file> <line>` to `stderr` and `exit(code)` when `abort`. |
| `void __cudaCheckError(const char* file, int line)` | `cudaGetLastError()` then `cudaDeviceSynchronize()`; on failure prints and `exit(-1)`. The sync makes it expensive (catches asynchronous kernel errors). |
| `cufftGetErrorString(cufftResult&)`, `curandGetErrorString(curandStatus_t)` | map codes to messages (cuFFT codes differ for `CUDART_VERSION < 13000` vs. newer). |
| `cufftAssert`, `curandAssert` | same pattern as `gpuAssert` for cuFFT/cuRAND. |

Macros (wrap `__FILE__`/`__LINE__`):

| Macro | Usage |
|---|---|
| `HANDLE_ERROR(ans)` | `HANDLE_ERROR(cudaMemcpyAsync(...));` — checks a `cudaError_t`. |
| `CudaCheckError()` | place after a kernel launch: `kernel<<<...>>>(...); CudaCheckError();` (synchronises!). |
| `HANDLE_CUFFT_ERROR(ans)` | checks `cufftResult`. |
| `HANDLE_CURAND_ERROR(ans)` | checks `curandStatus_t`; used by the cuRAND-based samplers. |

All failure paths terminate the process (`exit`); there is no exception or error-return path.
