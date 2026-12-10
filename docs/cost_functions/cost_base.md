# Cost base class (`cost.cuh`, `cost.cu`)

`Cost` is the CRTP base for every cost function. It owns the parameter struct, mirrors itself to the GPU (`cost_d_`), and provides the default `computeRunningCost = computeStateCost + computeControlCost`. Derived classes only implement the state and terminal costs.

**Source:** `include/mppi/cost_functions/cost.cuh`, `include/mppi/cost_functions/cost.cu`

## `CostParams<C_DIM>`

| Member | Type | Default | Meaning |
|---|---|---|---|
| `CONTROL_DIM` | `static const int` | `C_DIM` | control dimension |
| `control_cost_coeff[C_DIM]` | `float[]` | all `1.0f` | diagonal control-cost weights $R_{ii}$; **only used by `computeFeedbackCost`** |
| `discount` | `float` | `1.0f` | time discount $\gamma_d$; used only by costs that apply it explicitly (AutoRally crash cost, double-integrator circle cost) |

Concrete params structs derive from it (`struct MyParams : public CostParams<2>`) and typically overwrite `control_cost_coeff` in their constructor.

## `Cost<CLASS_T, PARAMS_T, DYN_PARAMS_T = DynamicsParams>`

Template parameters:

- `CLASS_T` – the derived class (CRTP). Must provide `computeStateCost`, `terminalCost` (host and device) and, if it overrides it, `paramsToDevice()`.
- `PARAMS_T` – params struct (derive from `CostParams<CONTROL_DIM>`); must be trivially copyable (it is `cudaMemcpy`'d).
- `DYN_PARAMS_T` – the dynamics params type (provides `ControlIndex`, `OutputIndex` enums). Gives `CONTROL_DIM = E_INDEX(ControlIndex, NUM_CONTROLS)` and `OUTPUT_DIM = E_INDEX(OutputIndex, NUM_OUTPUTS)`.

Typedefs: `COST_T`, `COST_PARAMS_T`, `TEMPLATED_DYN_PARAMS`, `control_array` (`Eigen::Matrix<float,CONTROL_DIM,1>`), `control_matrix`, `output_array` (`Eigen::Matrix<float,OUTPUT_DIM,1>`).

Members: `CLASS_T* cost_d_` (device copy, `nullptr` until `GPUSetup()`), protected `PARAMS_T params_`. Base `Managed` supplies `stream_`, `GPUMemStatus_`, `bindToStream`, the logger and `SHARED_MEM_REQUEST_GRD_BYTES` / `SHARED_MEM_REQUEST_BLK_BYTES`.

### API

| Method | Host/Device | Semantics |
|---|---|---|
| `virtual std::string getCostFunctionName() const` | host | name for logging; default `"cost function name not set"` |
| `void GPUSetup()` | host | allocates `cost_d_` (`cudaMalloc`+copy of `*this` via `Managed::GPUSetup<CLASS_T>`), then `derived->paramsToDevice()`. If already set, only logs a debug message |
| `void setParams(const PARAMS_T&)` | host | copies params; if GPU memory exists calls `derived.paramsToDevice()` |
| `PARAMS_T getParams() [const]` | host+device | returns by value |
| `void paramsToDevice()` | host | `cudaMemcpyAsync(&cost_d_->params_, &params_, ...)` on `stream_` then `cudaStreamSynchronize`; no-op without GPU memory. Derived classes holding more device state (textures) shadow it |
| `void freeCudaMem()` | host | `cudaFree(cost_d_)`, resets flags. Called by the (virtual) destructor |
| `float computeStateCost(y, timestep, crash*)` | host | base **throws** `std::logic_error`; must be hidden by derived class |
| `__device__ float computeStateCost(float* y, int t, float* theta_c, int* crash)` | device | declared only; derived must define |
| `float terminalCost(y)` / `__device__ float terminalCost(float* y, float* theta_c)` | both | same: derived must define (host base throws) |
| `float computeControlCost(u, t, crash)` / `__device__ ...(u, t, theta_c, crash)` | both | returns `0.0f` ("should not be overwritten"): the control likelihood term is provided by the sampling distribution (`computeLikelihoodRatioCost`) |
| `float computeFeedbackCost(fb_u, std_dev, lambda=1, alpha=0)` / `__device__ float computeFeedbackCost(float* fb_u, float* std_dev, lambda, alpha)` | both | RMPPI feedback cost, see below |
| `float computeRunningCost(y, u, t, crash)` | host | `derived->computeStateCost + derived->computeControlCost` |
| `__device__ float computeRunningCost(y, u, t, theta_c, crash)` | device | **only `threadIdx.y == 0` evaluates** the sum; other y-threads return `0.0f` |
| `void initializeCosts(output, control, t_0, dt)` / `__device__ ...(float*, float*, float* theta_c, t_0, dt)` | both | optional hook, default no-op (e.g. initialise an LSTM hidden state) |
| `void updateCostmap(std::vector<int>, std::vector<float>)` | host | empty stub |
| `bool getDebugDisplayEnabled()` | host | `false` |

### Feedback cost (R-MPPI)

$$
J_{fb} = \tfrac{1}{2}\,\lambda\,(1-\alpha)\sum_{i=1}^{m} R_{ii}\left(\frac{u^{fb}_i}{\sigma_i}\right)^2
$$

> **In words:** a penalty on the feedback correction $u^{fb}$ that Robust MPPI adds on top of the nominal controls: the bigger the correction relative to the noise scale $\sigma_i$, the higher the cost. $\lambda$ is the temperature; $(1-\alpha)$ scales the penalty down as $\alpha\to1$.


with $R_{ii}$ = `params_.control_cost_coeff[i]`, $u^{fb}$ = `fb_u`, $\sigma_i$ = `std_dev[i]` (diagonal covariance assumed), $\lambda$ = `lambda`, $\alpha$ = `alpha`. The host and device versions are numerically the same.

### Contract with the rollout kernels

(See `include/mppi/core/mppi_common.cu`, [../core/README.md](../core/README.md).)

1. Per rollout thread group the kernel calls `costs->initializeCosts(y, u, theta_c_shared, 0, dt)` once, then each step `costs->computeRunningCost(y, u, t, theta_c, crash_status)` **after** the dynamics step (so `y` is the output of step `t`). The kernel adds the sampler's `computeLikelihoodRatioCost`.
2. `crash_status` is an `int` in shared memory, initialised to `0` at the start of each rollout and **never reset** within it. A cost may set it to `1`; it is then visible to every later step (and is written to `crash_status_d` in the visualization kernels).
3. Per-step costs are summed over the `y` threads, divided by `num_timesteps`, and `terminalCost(y_T, theta_c) / num_timesteps` is added: 
$$
S_k = \frac{1}{T}\Big(\sum_{t=0}^{T-1} \big[c(y_t,t) + \text{ctrl}_t\big] + \phi(y_T)\Big).
$$

> **In words:** the cost $S_k$ of rollout $k$ is the sum over the $T$ steps of the state cost $c$ plus the sampler's control-noise cost (ctrl), plus the terminal cost $\phi$, all divided by $T$, so costs are comparable across horizon lengths.

4. `theta_c` is a per-block `float*` scratch region in dynamic shared memory whose size is requested through `SHARED_MEM_REQUEST_GRD_BYTES` (per block) and `SHARED_MEM_REQUEST_BLK_BYTES` (per rollout/thread) of the `Managed` base; set these in the derived constructor if the cost needs scratch. No bundled cost uses `theta_c` (they all ignore it).
5. All device functions must be callable from every thread; only `threadIdx.y == 0` actually accumulates cost in the generic `computeRunningCost`, so a cost that wants to use `y`-parallelism has to override `computeRunningCost` itself.
6. Cost objects are copied by value to the GPU: no host pointers, no `std::vector` members that the device reads. Device-resident resources (textures, helper objects) must be uploaded in `GPUSetup()/paramsToDevice()` and stored as raw handles in members of the device copy (see [autorally_costs.md](autorally_costs.md)).

Typical NaN/overflow guard used by several costs: `MAX_COST_VALUE = 1e16` clamps the state cost when it is `NaN` or larger.

## How to write a new cost

1. **Params struct** deriving from `CostParams<CONTROL_DIM>`. Give every coefficient a default. Set `control_cost_coeff` in the constructor if used by RMPPI.
2. **Class** deriving from `Cost<MyCost, MyParams, MyDynamicsParams>`. The last argument must be the dynamics' params struct (e.g. `CartpoleDynamicsParams`, or `typename DYN_T::DYN_PARAMS_T`) so `OUTPUT_DIM` matches.
3. Implement, with identical math, **both** host and device versions:
   - `float computeStateCost(const Eigen::Ref<const output_array> y, int timestep = 0, int* crash = nullptr)`
   - `__device__ float computeStateCost(float* y, int timestep = 0, float* theta_c = nullptr, int* crash = nullptr)`
   - `float terminalCost(const Eigen::Ref<const output_array> y)` and `__device__ float terminalCost(float* y, float* theta_c)`
4. Constructor: `bindToStream(stream)` (the `Managed` method).
5. End the header with `#if __CUDACC__ #include "my_cost.cu" #endif` (pattern used by every bundled cost) so the host-only compilation units don't need the device code.
6. Optional: override `getCostFunctionName()`, `paramsToDevice()` (call `Cost::paramsToDevice()` too), `freeCudaMem()`, `GPUSetup()` when you hold extra GPU memory; call `bindToStream` on member helpers.
7. Use via a controller: `auto cost = std::make_shared<MyCost>(); cost->setParams(p);` then pass to the controller, which calls `GPUSetup()`.

Minimal skeleton (modelled on `CartpoleQuadraticCost`):

```cpp
struct MyCostParams : public CostParams<2>
{
  float pos_coeff = 10.0f;
  float goal[2] = { 1.0f, 0.0f };
};

class MyCost : public Cost<MyCost, MyCostParams, MyDynamicsParams>
{
public:
  MyCost(cudaStream_t stream = nullptr) { bindToStream(stream); }

  float computeStateCost(const Eigen::Ref<const output_array> y, int t = 0, int* crash = nullptr)
  {
    return params_.pos_coeff * (SQ(y[0] - params_.goal[0]) + SQ(y[1] - params_.goal[1]));
  }
  __device__ float computeStateCost(float* y, int t = 0, float* theta_c = nullptr, int* crash = nullptr)
  {
    return params_.pos_coeff * (SQ(y[0] - params_.goal[0]) + SQ(y[1] - params_.goal[1]));
  }
  float terminalCost(const Eigen::Ref<const output_array> y) { return 0.0f; }
  __device__ float terminalCost(float* y, float* theta_c) { return 0.0f; }
};
```

Gotchas:

- Forgetting the host `computeStateCost` leaves the base one that throws `std::logic_error` as soon as CPU code (e.g. controller `slideControlSequence`, tests, RMPPI nominal-state cost) evaluates it.
- Device overloads are looked up through `CLASS_T`; `computeRunningCost` casts to `CLASS_T*`, so the derived overloads must be accessible (public).
- Do not rely on `discount` unless your cost reads it.
- Changing params after `GPUSetup()`: always use `setParams`, or call `paramsToDevice()` after editing a mutable reference.
- The controller also divides the *terminal* cost by `T`; scale `terminal_cost_coeff` accordingly.
