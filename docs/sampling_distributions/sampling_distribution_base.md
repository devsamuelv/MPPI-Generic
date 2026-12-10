# SamplingDistribution (base interface)

`SamplingDistribution` is the CRTP base class every sampler derives from. It owns the device buffer of control samples, the parameter struct, the device copy of the sampler, and defines the host/device interface that controllers and rollout kernels call.

**Source:** `include/mppi/sampling_distributions/sampling_distribution.cuh`, `include/mppi/sampling_distributions/sampling_distribution.cu` (the `.cu` is `#include`d at the bottom of the `.cuh` when `__CUDACC__` is defined)

## `SamplingParams<C_DIM>`

`struct alignas(float4) SamplingParams<C_DIM>` (all params structs are aligned to `float4` so the data following them in shared memory is aligned).

| Field | Type | Default | Meaning |
|---|---|---|---|
| `CONTROL_DIM` | `static const int` | `C_DIM` | control dimension |
| `use_same_noise_for_all_distributions` | `bool` | `true` | when $D>1$, all distributions get the same random draw (only the mean/std differ) |
| `num_rollouts` | `int` | `1` | $K$, samples per distribution |
| `num_timesteps` | `int` | `1` | $T$ |
| `num_distributions` | `int` | `1` | $D$ (2 for Tube/RMPPI: nominal + real) |
| `num_visualization_rollouts` | `int` | `0` | number of extra samples kept in `vis_control_samples_d_` for visualization |

Constructor: `SamplingParams(num_rollouts, num_timesteps, num_distributions = 1)`; also defaulted.

## Template parameters

```cpp
template <class CLASS_T, template <int> typename PARAMS_TEMPLATE, class DYN_PARAMS_T>
class SamplingDistribution : public Managed
```

* `CLASS_T` – the most-derived class (CRTP). Base calls `static_cast<CLASS_T&>(*this).paramsToDevice()`, `allocateCUDAMemoryHelper()`, `getSamplingDistributionName()`.
* `PARAMS_TEMPLATE` – a template `template<int C_DIM> struct ...` deriving from `SamplingParams<C_DIM>` (checked by `static_assert`). `SAMPLING_PARAMS_T = PARAMS_TEMPLATE<CONTROL_DIM>`.
* `DYN_PARAMS_T` – the dynamics' params type, only used for `ControlIndex`, `OutputIndex`, and `CONTROL_DIM = C_IND_CLASS(DYN_PARAMS_T, NUM_CONTROLS)`. Consequently a sampler is typically declared as `GaussianDistribution<MyDynamics::DYN_PARAMS_T>`.

Typedefs: `SAMPLING_T`, `ControlIndex`, `OutputIndex`, `TEMPLATED_DYN_PARAMS`, `SAMPLING_PARAMS_T`, `control_array = Eigen::Matrix<float, CONTROL_DIM, 1>`.

## Memory layout

`control_samples_d_` (device, `protected`) has `D * K * T * CONTROL_DIM` floats laid out as

$$
\text{index}(d,k,t,i) = \big((K\,d + k)\,T + t\big)\,m + i .
$$

> **In words:** the flat array position of the control for distribution $d$, rollout $k$, timestep $t$, control channel $i$. Control channels vary fastest, then time, then rollout, then distribution ($m$ = control dimension).

`vis_control_samples_d_` has the same layout with `num_visualization_rollouts` replacing $K$ and is (re)allocated on `vis_stream_` (public member, default `nullptr` i.e. default stream; set with `setVisStream`). A `distribution_index >= num_distributions` is silently mapped to distribution 0 in all accessors.

## Lifecycle

```mermaid
flowchart TD
    A["ctor: SHARED_MEM_REQUEST_GRD_BYTES = sizeof(SAMPLING_PARAMS_T)"] --> B["GPUSetup()"]
    B --> C["Managed::GPUSetup: copy *this to sampling_d_"]
    C --> D["allocateCUDAMemory: control_samples_d_, then derived allocateCUDAMemoryHelper"]
    D --> E["resizeVisualizationControlTrajectories"]
    E --> F["derived.paramsToDevice"]
    F --> G["setParams / setNumRollouts / setNumTimesteps ...: realloc if size changed + paramsToDevice"]
    G --> H["freeCudaMem: free all device buffers, GPUMemStatus_ = false"]
```

* `GPUSetup()` is idempotent (logs a debug message if already set up).
* The destructor calls `freeCudaMem()`; derived classes define their own `freeCudaMem()` that frees their buffers then calls `PARENT_CLASS::freeCudaMem()`. Note the base destructor calls the base `freeCudaMem` non-virtually.
* `setParams(params, synchronize=true)` reallocates if `num_timesteps`, `num_rollouts` or `num_distributions` changed (visualization buffer if `num_timesteps`, `num_visualization_rollouts` or `num_distributions` changed). Setters `setNumTimesteps`, `setNumRollouts`, `setNumDistributions`, `setNumVisRollouts` (default `synchronize = false`) do the same individually. Getters: `getParams()` (by value), `getNumTimesteps/Rollouts/VisRollouts/Distributions()` (`__host__ __device__`).
* `paramsToDevice(synchronize=true)` copies `params_` into `sampling_d_->params_` with `cudaMemcpyAsync` on `stream_`. Derived classes override it to also upload their own buffers (e.g. std-dev) and must call the parent version.
* `bindToStream` comes from [`Managed`](../utils/README.md); all async work uses `stream_`.

## Public API

### Host-side

| Method | Semantics |
|---|---|
| `getSamplingDistributionName()` | virtual, returns a string (used in logging) |
| `generateSamples(optimization_stride, iteration_num, gen, synchronize=true)` | **must be provided by derived class** (base declares it but defines no body). Fills `control_samples_d_` with $D\cdot K$ control sequences. `optimization_stride` = number of leading timesteps already executed (those entries are forced to the nominal mean); `iteration_num` is the MPPI iteration (used for std-dev decay); `gen` is the `curandGenerator_t` owned by the controller (the sampler never creates or seeds one). |
| `updateDistributionParamsFromDevice(weights_d, normalizer, dist_i, synchronize=false)` | **pure virtual**. Takes the weights (size $K$, already on GPU) and updates the distribution's mean. |
| `updateDistributionParamsFromHost(weights, normalizer, dist_i, synchronize=false)` | uploads Eigen weights to a temporary device buffer (`cudaMallocAsync` for CUDA > 11.2) and forwards to the device version |
| `setHostOptimalControlSequence(dst, dist_idx, synchronize=true)` | copy the current mean sequence ($T\cdot m$ floats) of the distribution to host memory |
| `copyImportanceSamplerToDevice(src, dist_idx, synchronize=true)` | upload a host sequence ($T\cdot m$) as the new mean (called by the controller after time-shifting the optimal sequence) |
| `computeLikelihoodRatioCost(u, sample_index, t, dist_idx, lambda=1, alpha=0)` | host version (Eigen) |
| `computeFeedbackCost(u_fb, t, dist_idx, lambda=1, alpha=0)` | host version, used by RMPPI |
| `getControlSample(k, t, dist, theta_d, output)` / `getVisControlSample(...)` | `__host__ __device__` pointer to the sample. Host version reads `params_`, device version reads params from the shared-memory `theta_d`. |
| `allocateCUDAMemory`, `allocateCUDAMemoryHelper`, `resizeVisualizationControlTrajectories` | allocation hooks; the Helper is the CRTP extension point for extra buffers |
| `setVisStream(stream)` | stream for visualization buffer |
| `sampling_d_` | public `CLASS_T*` device copy passed to kernels |

### Device-side (called from rollout kernels)

| Method | Semantics |
|---|---|
| `initializeDistributions(output, t_0, dt, theta_d)` | called once per block; default copies `params_` into the shared memory region `theta_d` (`*reinterpret_cast<SAMPLING_PARAMS_T*>(theta_d) = params_`). Derived samplers may precompute extra per-block state here. |
| `readControlSample(k, t, dist, control, theta_d, block_size, thread_index, output)` | cooperatively copies the `CONTROL_DIM` floats of sample $(d,k,t)$ into `control` (shared memory): threads with `thread_index, thread_index+block_size, ...` copy `float4` chunks if `CONTROL_DIM % 4 == 0`, `float2` if `% 2 == 0`, else scalars. Typical call: `block_size = blockDim.y`, `thread_index = threadIdx.y`. |
| `readVisControlSample(...)` | same for the visualization buffer |
| `writeControlSample(k, t, dist, control, theta_d, block_size, thread_index, output)` | writes the (constraint-clipped) control back to global memory so the final sample set reflects what was executed |
| `computeLikelihoodRatioCost(u, theta_d, sample_index, t, dist_idx, lambda, alpha)` | `__host__ __device__`; see below |
| `computeFeedbackCost(u_fb, theta_d, t, dist_idx, lambda, alpha)` | `__host__ __device__` |

`computeLikelihoodRatioCost` and `computeFeedbackCost`, `copyImportanceSamplerToDevice`, `setHostOptimalControlSequence`, `generateSamples` and `allocateCUDAMemoryHelper` are only *declared* in the base; `SamplingDistribution` itself is never instantiated, so a derived class must supply them (the Gaussian family does).

## Importance-sampling weight term

The rollout kernels add `sampling->computeLikelihoodRatioCost(u, theta_d, k, t, dist, lambda, alpha)` to the running cost at every timestep, so the trajectory cost is $S_k=\phi(x_T)+\sum_t\big(q(x_t,u_t)+\ell^{\text{IS}}_{k,t}\big)$. The derived class defines $\ell^{\text{IS}}$; `alpha` $\in[0,1]$ blends it out: $\alpha=1$ removes the term entirely, $\alpha=0$ keeps all of it (see [gaussian.md](gaussian.md)). Weights are then $w_k=\exp(-(S_k-\min S)/\lambda)$ and `normalizer` $=\sum_k w_k$ (computed by the controller, see [../controllers/README.md](../controllers/README.md)).

## Writing a new sampler

1. Define a params struct `template <int C_DIM> struct MyParams : SamplingParams<C_DIM>` (or derive from `GaussianParamsImpl`). Keep it trivially copyable: it is memcpy'd to the device and into shared memory (`SHARED_MEM_REQUEST_GRD_BYTES = sizeof(SAMPLING_PARAMS_T)` is set in the base constructor; increase it in your constructor if you need more per-block shared memory).
2. Derive `class MyDist : public SamplingDistribution<MyDist, MyParams, DYN_PARAMS_T>` (or from `GaussianDistributionImpl<CLASS_T, ...>` to inherit mean handling and the Gaussian likelihood cost; see [gaussian.md](gaussian.md) for the CRTP `Impl` + thin final-class pattern).
3. Implement: `getSamplingDistributionName`, `allocateCUDAMemoryHelper` (call parent first, allocate with `cudaMallocAsync`/`cudaMalloc`, publish device pointers into `sampling_d_` with `cudaMemcpyAsync(&sampling_d_->ptr_, &ptr_, sizeof(ptr_), HostToDevice, stream_)`), `freeCudaMem`, `paramsToDevice`, `generateSamples`, `updateDistributionParamsFromDevice`, `setHostOptimalControlSequence`, `copyImportanceSamplerToDevice`, `computeLikelihoodRatioCost`, `computeFeedbackCost`.
4. `generateSamples` must write all $D\cdot K\cdot T\cdot m$ entries of `control_samples_d_` (absolute controls, not noise) on `stream_`, respecting `optimization_stride`, and only synchronize if asked.
5. Include the `.cu` from the `.cuh` under `#ifdef __CUDACC__` like the existing samplers so host-only translation units can still include the header.

Tests: `tests/sampling_distributions/generic_sampling_distribution_tests.cu`.
