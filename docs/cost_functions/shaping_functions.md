# Shaping functions (`shaping_function.cuh/.cu`, `CEM/cem_shaping_function.cuh/.cu`)

A *shaping function* maps the rollout costs $S_k$ to unnormalised importance weights $w_k$ that the controller uses in the MPPI update $u \leftarrow u + \sum_k \tilde w_k\,\delta u_k$, $\tilde w_k=w_k/\sum_j w_j$. `ShapingFunction` is the classic exponential (information-theoretic) transform; `CEMShapingFunction` is a cross-entropy-method elite-selection variant.

**Source:** `include/mppi/shaping_functions/shaping_function.cuh`, `include/mppi/shaping_functions/shaping_function.cu`, `include/mppi/shaping_functions/CEM/cem_shaping_function.cuh`, `include/mppi/shaping_functions/CEM/cem_shaping_function.cu`

> **Relation to the controllers.** The current controllers do **not** instantiate these classes. They compute weights with the kernels/helpers in `include/mppi/core/mppi_common.cu` — `normExpKernel` / `normExpTransform` (exponential) and `TsallisKernel` / `TsallisTransform` (Tsallis/q-exponential), plus `computeBaselineCost`/`computeNormalizer` — and store `(baseline, normalizer)` as a `float2` per system (`cost_baseline_and_norm_`). The classes here are the stand-alone (host-driven) equivalents exercised in `tests/shaping_functions/`. Both formulations are given below.

## Weight maths

Let $S_k$ be the trajectory cost of rollout $k$ ($k=1..K$, `NUM_ROLLOUTS`), baseline $\beta=\min_k S_k$ (subtracted for numerical stability) and $\gamma=1/\lambda$ = `lambda_inv`.

**Exponential (`ShapingFunction::computeWeight`, `normExpTransform`):**
$$
w_k = \exp\!\big(-\gamma\,(S_k-\beta)\big),\qquad \eta=\sum_k w_k
$$

> **In words:** subtract the best (lowest) cost $\beta$, then give each rollout weight $e^{-(S_k-\beta)/\lambda}$: the best gets 1, worse ones decay toward 0. A rollout $\lambda$ worse than the best gets weight $e^{-1}\approx0.37$; small $\lambda$ = greedy, large $\lambda$ = near-uniform averaging. $\eta$ is the sum of weights, used to normalise.


**Tsallis (`TsallisTransform`, in mppi_common):** with `gamma` $=g$ and `r` $=r$,
$$
w_k=\begin{cases}\exp\!\Big(\dfrac{\ln\!\big(1-(S_k-\beta)/g\big)}{r-1}\Big)=\big(1-\tfrac{S_k-\beta}{g}\big)^{\frac1{r-1}} & S_k-\beta<g\\ 0&\text{else}\end{cases}
$$

> **In words:** a heavier-tailed alternative to the exponential. Weight falls from 1 for the best rollout to exactly 0 once a rollout is $g$ worse than the best, with the exponent $1/(r-1)$ setting the curve's shape; rollouts beyond the cutoff are ignored entirely.


**CEM (`CEMShapingFunction::computeWeight`):** with elite fraction $\gamma_{cem}$ = `params_.gamma`
$$
w_k = \begin{cases}\dfrac{1}{K\gamma_{cem}+1} & S_k\ge\beta_{cem}\\[2pt] 0 & S_k<\beta_{cem}\end{cases}
$$

> **In words:** cross-entropy-style selection: every sample at or beyond the threshold cost $\beta_{cem}$ gets the same weight and the rest get zero, so the update is a plain average over the chosen group of about a fraction $\gamma_{cem}$ of the samples (see the oddities below for which end of the cost range is chosen).

where $\beta_{cem}$ is the cost at sorted position $\lfloor K\gamma_{cem}\rfloor$ in *descending* order (see the oddities below).

## `ShapingFunctionParams`

| Field | Default | Meaning |
|---|---|---|
| `lambda_inv` | `1.0` | $\gamma=1/\lambda$ ("also known as gamma" in a source comment) |

## `ShapingFunctionImpl<CLASS_T, PARAMS_T, NUM_ROLLOUTS, BDIM_X> : Managed`

CRTP base. `BDIM_X` is meant to be the block width of the weight kernel. `cost_traj = Eigen::Matrix<float, NUM_ROLLOUTS, 1>`. Members: `CLASS_T* shaping_function_d_` (device copy), protected `params_`, `baseline_`, `normalizer_`.

| Method | Description |
|---|---|
| `__host__ __device__ float computeWeight(float* traj_cost, float baseline, int global_idx)` | `expf(-lambda_inv * (traj_cost[global_idx] - baseline))` |
| `void computeWeights(cost_traj& costs, float* costs_d, cudaStream_t stream = nullptr)` | (1) copy `costs_d` to host (using `this->stream_`, then syncs `stream`), (2) `baseline_ = costs.minCoeff()`, (3) `derived->launchWeightKernel(costs_d, baseline_, stream)` overwrites device costs with weights, (4) copy weights back into `costs` and sync, (5) `normalizer_ = costs.sum()` |
| `void launchWeightKernel(float* costs_d, float baseline, cudaStream_t stream)` | launches `mppi_common::weightKernel<CLASS_T, NUM_ROLLOUTS><<<1, NUM_ROLLOUTS>>>` on `shaping_function_d_` (**ignores `stream`, `BDIM_X`; one block, so `NUM_ROLLOUTS <= 1024`**) |
| `void computeFreeEnergy(float& fe, float& fe_var, float& fe_mod, float* cost_rollouts_host, float baseline)` | free-energy statistics, below |
| `getParams()`, `setParams(p)`, `getBaseline()`, `getNormalizer()` | accessors; `setParams` calls `paramsToDevice()` |
| `GPUSetup()`, `paramsToDevice()`, `freeCudaMem()` | same pattern as `Cost` (`cudaMalloc` the object, copy params; no-op `paramsToDevice` without GPU memory) |

`weightKernel` (`mppi_common::weightKernel<CLASS_T, NUM_ROLLOUTS>`): global index $=(\text{blockDim.x}\,\text{blockIdx.x}+\text{threadIdx.x})\,\text{blockDim.z}+\text{threadIdx.z}$; thread $i<K\cdot\text{blockDim.z}$ writes `costs_d[i] = computeWeight(costs_d, baseline, i)` in place.

Free energy (`computeFreeEnergy`), with $\bar w=\frac1K\sum_k w_k$ (`norm`, **the input array must already hold the weights**), $\overline{w^2}=\frac1K\sum w_k^2$ (`var`):

$$
F=-\frac{1}{\gamma}\ln\bar w+\beta,\qquad
\sigma_F^2=\frac1\gamma\big(\overline{w^2}-\bar w^2\big),\qquad
a=\frac{\sigma_F^2}{\bar w\sqrt K},\qquad
F_{mod}=\frac1\gamma\Big(a+\tfrac12a^2\Big)
$$

> **In words:** $F$ is the "free energy", a soft-minimum estimate of the achievable cost (the log of the average weight, shifted back by the baseline $\beta$). $\sigma_F^2$ is the spread of the weights, $a$ measures that spread relative to the mean weight and sample count, and $F_{mod}$ is a correction built from $a$ (its purpose is unclear in the source).


Source comment: "TODO Figure out the point of the following lines" for $a$ ("weird_term"). The controllers' equivalent is `mppi::kernels::computeFreeEnergy`.

`ShapingFunction<NUM_ROLLOUTS, BDIM_X>` is the concrete class using `ShapingFunctionParams`.

```cpp
ShapingFunction<NUM_ROLLOUTS, 64> shape;
shape.GPUSetup();
ShapingFunctionParams p; p.lambda_inv = 1.0f / 10.0f;   // lambda = 10
shape.setParams(p);
Eigen::Matrix<float, NUM_ROLLOUTS, 1> costs_h;
shape.computeWeights(costs_h, costs_d, stream);          // costs_d now holds weights
float eta = shape.getNormalizer();                        // sum of weights
```

## `CEMShapingFunctionParams` and `CEMShapingFunctionImpl`

| Field | Default | Meaning |
|---|---|---|
| `gamma` | **uninitialised** (must be set) | "elite sample percentage" in $[0,1]$ |

`CEMShapingFunctionImpl<CLASS_T, PARAMS_T, NUM_ROLLOUTS, BDIM_X> : ShapingFunctionImpl<...>`. Constructor sets `normalizer_ = 1.0`. Overrides:

- `computeWeight`: the CEM weight above, $1/(K\gamma_{cem}+1)$ (`(int)NUM_ROLLOUTS * gamma + 1`).
- `computeWeights(costs, costs_d, stream)`: copies costs to host, `std::nth_element` over index array with comparator `cost(i1) > cost(i2)` at position `(int)(K*gamma)`, `baseline_ = costs(indexes[(int)K * gamma])`. If `gamma == 0`, host-side `costs` is set to a one-hot vector on `indexes[0]` (device array is **not** updated and `normalizer_` stays `1`); otherwise `launchWeightKernel` writes weights in place on the device and copies back. `normalizer_` is not recomputed.
- `computeFreeEnergy` is commented out (inherits the base version, which is not meaningful for CEM weights).

Concrete: `CEMShapingFunction<NUM_ROLLOUTS, BDIM_X>`, params `CEMShapingFunctionParams`.

### Source oddities (do not invent semantics)

- The CEM comparator sorts *descending* and uses `>=`; therefore weights go to the **highest**-cost samples with this code, the opposite of elite (lowest-cost) selection. `tests/shaping_functions/cem_shaping_function_test.cu` only checks the weight value $1/(K\gamma+1)$ and the `gamma==0`/`gamma==1` edge cases, not the elite direction.
- `(int)NUM_ROLLOUTS * this->params_.gamma` is a float index (cast precedence); with `gamma==1` the index equals `K` (out of range).
- `launchWeightKernel` ignores its `stream` and the `BDIM_X` template argument; `computeWeights` stages the first copy on `this->stream_` but synchronises the `stream` argument.
- `ShapingFunctionImpl::GPUSetup` prints to `std::cout` rather than the logger when called twice.

## Where weights go next

```mermaid
flowchart LR
  S["trajectory_costs_d: S_k"] --> B["baseline = min S_k"]
  B --> T["transform: normExp / Tsallis / CEM"]
  T --> N["normalizer = sum w_k"]
  N --> U["weighted-average of control perturbations: u += sum (w_k/eta) du_k"]
```
