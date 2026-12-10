# mppi_common: rollout kernels, weight transforms and launchers

This page documents the CUDA kernels that simulate the sampled trajectories of MPPI, the device/host helpers that reduce and transform the resulting costs, the launch wrappers, and the shared-memory size calculators. All symbols live in `namespace mppi::kernels`. `mppi_common.cuh` declares the interface; it `#include`s `mppi_common.cu` (the templates' definitions) when compiled by `nvcc` (`#if __CUDACC__`), so the library is header-only.

**Source:** `include/mppi/core/mppi_common.cuh`, `include/mppi/core/mppi_common.cu`

Contents: [Math](#math) · [Thread-block layout](#thread-block-layout) · [Shared memory](#shared-memory-layout) · [Kernels](#kernels) · [Helpers](#device-helpers) · [Host helpers](#host-side-weight-helpers) · [Launchers](#launch-functions) · [Shared-mem calculators](#shared-memory-calculators) · [Build switches](#build-time-switches) · [Gotchas](#gotchas-and-oddities)

## Math

Let $K$ = `num_rollouts`, $T$ = `num_timesteps`, sample $k$ with state/output trajectory $y^k_{0..T-1}$ and perturbed (and constraint-clamped) controls $u^k_t$.

**Trajectory cost** (`rolloutKernel`, `rolloutCostKernel`, stored in `trajectory_costs_d[k]`):

$$
S_k = \frac{1}{T}\left[\sum_{t=0}^{T-1}\Big(\texttt{computeRunningCost}(y^k_t,u^k_t,t) + \texttt{computeLikelihoodRatioCost}(u^k_t,\lambda,\alpha)\Big) + \texttt{terminalCost}(y^k_{T-1})\right]
$$

> **In words:** the cost of rollout $k$ is its average per-step cost: running state/control cost plus a penalty for how unlikely the sampled noise was, plus a final cost at the end, all divided by the horizon length $T$.

The division by $T$ is `running_cost[0] / num_timesteps` and `terminalCost(...) / num_timesteps` in `computeAndSaveCost`. `lambda` is $\lambda$ (temperature), `alpha` is the control-cost mixing factor handed to the sampler's likelihood ratio term.

**Baseline** (`computeBaselineCost`): $\rho = \min_k S_k$.

**Exponential weights** (`normExpTransform`, `normExpKernel`, `launchNormExpKernel`), with `lambda_inv` $=1/\lambda$:

$$
\tilde w_k = \exp\!\Big(-\tfrac{1}{\lambda}(S_k-\rho)\Big)
$$

> **In words:** each rollout gets an unnormalised weight that is 1 for the best rollout ($\rho$ is the lowest cost) and shrinks exponentially with how much worse it is. $\lambda$ is the temperature: small is greedy, large averages; a rollout $2\lambda$ worse gets weight $e^{-2}\approx0.14$.

**Normalizer** (`computeNormalizer`): $\eta=\sum_{k=0}^{K-1}\tilde w_k$, so the normalised weights are

$$
w_k = \frac{\tilde w_k}{\eta} = \frac{1}{\eta}\exp\!\Big(-\tfrac1\lambda (S_k-\rho)\Big).
$$

> **In words:** dividing by the sum $\eta$ makes the weights add up to 1, so $w_k$ is the share of "vote" rollout $k$ gets.

**Control update** (`weightedReductionKernel`; for vanilla MPPI the sampler distribution classes perform the equivalent update, see [`../sampling_distributions/README.md`](../sampling_distributions/README.md)). With `du_d` holding the sampled perturbations $\delta u^k_t$:

$$
u^{\text{new}}_t = \sum_{k=0}^{K-1} w_k\,\delta u^k_t
$$

> **In words:** the new control change is the weighted average of all sampled noise perturbations $\delta u^k_t$; cheap rollouts pull the nominal controls toward their noise, expensive ones barely count.

(the result is the *delta* to add to the nominal control; the kernel writes only the weighted sum of `du_d`).

**Tsallis transform** (`TsallisTransform`, `TsallisKernel`), with `gamma` $=\gamma$ and `r` $=r$, $\Delta_k=S_k-\rho$:

$$
\tilde w_k=\begin{cases}\exp\!\Big(\dfrac{\ln(1-\Delta_k/\gamma)}{r-1}\Big)=\Big(1-\dfrac{\Delta_k}{\gamma}\Big)^{\frac{1}{r-1}}, & \Delta_k<\gamma\\[2ex] 0,&\text{otherwise.}\end{cases}
$$

> **In words:** an alternative weighting that falls off as a power law and is exactly zero for rollouts costing at least $\gamma$ more than the best. $\gamma$ sets the cutoff and $r$ sets the sharpness of the falloff.

This is the $q$-exponential ("Tsallis") weighting used by the Tsallis/CEM shaping functions; weights are normalised exactly like the exponential ones.

**Free energy** (`computeFreeEnergy`, applied to the already exponentiated costs $\tilde w_k$, `baseline` $=\rho$):

$$
\bar w=\frac1K\sum_k \tilde w_k,\qquad
\hat F=-\lambda\ln\bar w+\rho,\qquad
\operatorname{Var}(\hat F)=\lambda\Big(\frac1K\sum_k\tilde w_k^2-\bar w^2\Big)
$$

> **In words:** these are statistics of the weights. $\bar w$ is their mean, $\hat F$ is a log-mean-exp estimate of the "free energy" (a soft minimum of the sampled costs), and $\operatorname{Var}(\hat F)$ is how spread out the weights are.

$$
\beta=\frac{\operatorname{Var}(\hat F)}{\bar w\sqrt K},\qquad \hat F_{\text{mod}}=\lambda\Big(\beta+\tfrac12\beta^2\Big).
$$

> **In words:** $\beta$ is the spread relative to the mean, scaled by $\sqrt K$, so it shrinks as more samples are used. $\hat F_{\text{mod}}$ turns it into a correction term that is large when the weights are dominated by a few samples.

Mapping: `free_energy` $=\hat F$, `free_energy_var` $=\operatorname{Var}(\hat F)$, `free_energy_modified` $=\hat F_{\text{mod}}$. (Source comment: "TODO Figure out the point of the following lines" for $\hat F_{\text{mod}}$; note the variance as coded multiplies by $\lambda$, not $\lambda^2$.)

## Thread-block layout

All rollout kernels use a 3D thread block `dim3(blockDim.x, blockDim.y, blockDim.z)` and a 1D grid.

| Axis | Name in code | Meaning |
|------|--------------|---------|
| `threadIdx.x` | `thread_idx` | Sample index inside the block (in the dynamics/combined kernels) or **time index** inside the cost kernels |
| `threadIdx.y` | `thread_idy` | Cooperating helper threads for the *same* sample: they split loops over state/control dimensions (`for (i = thread_idy; i < DIM; i += blockDim.y)`) and the final cost reduction |
| `threadIdx.z` | `thread_idz`, `distribution_idx` | Independent system / sampling distribution. Selects which sampled control distribution is read, which initial state is loaded (`init_x_d[STATE_DIM * z]`) and where results are written (`+ num_rollouts * z`) |

Global sample index in dynamics/combined kernels: $k=\texttt{blockDim.x}\cdot\texttt{blockIdx.x}+\texttt{threadIdx.x}$. Grid is `ceil(num_rollouts / blockDim.x)`; the launchers **require** `num_rollouts % blockDim.x == 0`.

```mermaid
flowchart TD
    subgraph Grid["grid.x = ceil(K / bx)  (rolloutKernel / rolloutDynamicsKernel / visualizeKernel)"]
        subgraph B["block b: dim3(bx, by, bz)"]
            T["thread (tx, ty, tz)<br/>sample k = b*bx + tx<br/>shared slot = bx*tz + tx<br/>distribution = tz<br/>ty helps with element loops + reduction"]
        end
    end
```

For the **cost** kernels (`rolloutCostKernel`, `visualizeCostKernel`) the mapping is different: one *block per rollout*.

```mermaid
flowchart TD
    subgraph CG["grid.x = K (one block per sample k = blockIdx.x)"]
        subgraph CB["block dim3(bx, by, bz)"]
            C["tx: consecutive timesteps t = tx + iter*bx<br/>ty: splits control/cost-element loops and reduction<br/>tz: distribution (system) index"]
        end
    end
    CB --> LOOP["for iter in 0..ceil(T/bx)-1: load bx outputs y_t, bx controls u_t, accumulate cost"]
    LOOP --> RED["costArrayReduction over bx*by entries -> S_k"]
```

Requirements enforced by launchers: `launchSplitRolloutKernel` needs `num_rollouts % dimDynBlock.x == 0` and `num_timesteps >= dimCostBlock.x` (otherwise prints to `std::cerr` and calls `exit(EXIT_FAILURE)`).

## Shared-memory layout

Kernels use a single `extern __shared__ float entire_buffer[]`, partitioned by pointer arithmetic with every segment rounded up to a multiple of 4 floats (`math::nearest_multiple_4`, keeping `float4` alignment). Let `N = blockDim.x`, `Z = blockDim.z`, `n_s = N*Z` ("shared slots"), `S=STATE_DIM`, `O=OUTPUT_DIM`, `C=CONTROL_DIM`, `m4(a) = nearest_multiple_4(a)`.

`theta_*` sizes come from `calcClassSharedMemSize(obj, blockDim) =` `int_multiple_const(obj->getGrdSharedSizeBytes(), sizeof(float4)) + N*Z * int_multiple_const(obj->getBlkSharedSizeBytes(), sizeof(float4))` (bytes; divided by `sizeof(float)` for pointer offsets). The "grd" part is shared by the whole block, the "blk" part is replicated per sample slot.

### `rolloutKernel` and `visualizeKernel` (combined)

```mermaid
flowchart LR
    A["x_shared<br/>m4(n_s*S)"] --> B["x_next_shared<br/>m4(n_s*S)"] --> Y["y_shared<br/>m4(n_s*O)"] --> XD["x_dot_shared<br/>m4(n_s*S)"] --> U["u_shared<br/>m4(n_s*C)"] --> TS["theta_s_shared<br/>dynamics"] --> TD["theta_d_shared<br/>sampler"] --> TC["theta_c_shared<br/>cost"] --> RC["running_cost_shared"] --> CS["crash_status_shared (int)<br/>m4(n_s)"] --> BAR["barrier_shared<br/>(optional)"]
```

`running_cost_shared` has `m4(blockDim.x*blockDim.y*blockDim.z)` floats in `rolloutKernel` (one entry per thread, index `tx + bx*(ty + by*tz)`), and `m4(num_timesteps*by*bz)` floats in `visualizeKernel` (a per-timestep cost row per `(ty, tz)`). Note the `x`/`x_next` pointers are swapped each timestep (double buffering); `y` is the dynamics output the cost consumes.

### `rolloutDynamicsKernel`

`x_shared | x_next_shared | y_shared | x_dot_shared | u_shared | theta_s | theta_d | [barriers]` (same as above without cost parts).

### `rolloutCostKernel`

`y_shared m4(bx*bz*O) | u_shared m4(bx*bz*C) | running_cost_shared m4(bx*by*bz) | crash_status_shared (int) m4(bx*bz) | theta_c | theta_d | [barriers]`. `y_shared` holds `bx` consecutive-timestep outputs per distribution; `running_cost` index is `tx + bx*(ty + by*tz)`.

### `visualizeCostKernel`

Same as `rolloutCostKernel` but `running_cost_shared` has `m4(by*bz*T)` floats and `crash_status_shared` has `m4(bz*T)` ints (see `calcVisCostKernelSharedMemSize`: `m4(bz*T*by)` floats and `sizeof(int)*m4(bz*T)`).

Barrier segments (`cuda::barrier<cuda::thread_scope_block>`, one per sample slot `bx*tz+tx`, initialised by `thread_idy==0` with `init(bar, blockDim.y)`) are appended and sized `int_multiple_const(n_s*sizeof(barrier), 16)` when enabled.

## Kernels

### `rolloutKernel<DYN_T, COST_T, SAMPLING_T>`

Single-kernel rollout: simulates dynamics **and** accumulates cost in registers/shared memory, never writing outputs to global memory. Template requirements: `DYN_T::{STATE_DIM, CONTROL_DIM, OUTPUT_DIM}`; `DYN_T` provides `initializeDynamics`, `enforceConstraints`, `step`; `COST_T` provides `initializeCosts`, `computeRunningCost(y,u,t,theta_c,crash_status)`, `terminalCost(y,theta_c)`; `SAMPLING_T` provides `initializeDistributions`, `readControlSample`, `writeControlSample`, `computeLikelihoodRatioCost`; all three provide `getGrdSharedSizeBytes/getBlkSharedSizeBytes`.

Arguments: `dynamics`, `sampling`, `costs` — **device** pointers (`model_d_`, `sampling_d_`, `cost_d_`); `dt`; `num_timesteps`; `num_rollouts`; `init_x_d` (device, `STATE_DIM * blockDim.z` floats, one initial state per `z`); `lambda`, `alpha`; `trajectory_costs_d` (device, `num_rollouts * blockDim.z` floats; entry `k + num_rollouts*z`).

Per-thread algorithm:

```mermaid
flowchart TD
    L["loadGlobalToShared: x = x0[z], xdot = 0, u = 0"] --> I["initializeDynamics / initializeDistributions / initializeCosts<br/>(time 0)"]
    I --> LP{"t < T ?"}
    LP -->|yes| R["sampling.readControlSample(global_idx, t, z, u, theta_d, by, ty, y)"]
    R --> S1["sync"] --> E["dynamics.enforceConstraints(x, u)"] --> S2["sync"] --> W["sampling.writeControlSample (store the clamped u)"]
    W --> ST["dynamics.step(x, x_next, xdot, u, y, theta_s, t, dt)"] --> S3["sync"]
    S3 --> CO["running_cost += computeRunningCost + computeLikelihoodRatioCost"] --> S4["sync, swap x and x_next"] --> LP
    LP -->|no| RED["costArrayReduction over ty"] --> FIN["computeAndSaveCost: + terminalCost / T"]
```

Notes: the sampled controls are clamped by `enforceConstraints` and written back (so the sampler's stored control matches what was simulated) *before* `step`; the likelihood-ratio cost sees the constrained `u`. "sync" is `__syncthreads()` or `bar->arrive_and_wait()` when `USE_CUDA_BARRIERS_ROLLOUT` is defined. The cost sum is reduced over the `y` threads with `costArrayReduction(running_cost, blockDim.y, thread_idy, blockDim.y, thread_idy==0, blockDim.x)` (stride `blockDim.x` since the `y` entries of one sample are `blockDim.x` apart).

### `rolloutDynamicsKernel<DYN_T, SAMPLING_T>` (split step 1)

Same as above without costs. After every `step`, the output `y` is copied to global memory with `mp1::loadArrayParallel<OUTPUT_DIM>`:

$$
\texttt{y\_d}\big[\,((K\cdot z+k)\,T+t)\cdot O\ +\ j\,\big]=y^{k,z}_{t,j}.
$$

> **In words:** the output $j$ of rollout $k$ at time $t$ for system $z$ is stored in a flat array, ordered by system, then rollout, then time step, then output component ($O$ = output dimension).

Layout of `y_d`: `[z][k][t][OUTPUT_DIM]`, i.e. `num_rollouts*blockDim.z*num_timesteps*OUTPUT_DIM` floats (this is the controller's `output_d_`).

### `rolloutCostKernel<COST_T, SAMPLING_T, COALESCE = true>` (split step 2)

Block `k = blockIdx.x`; reads `y_d` and the sampled controls; computes $S_k$. `COALESCE`:

* `true`: the whole block cooperatively copies `bx` consecutive timesteps of `y` into `y_shared` in one contiguous transfer (`loadArrayParallel<THREAD_XY>`, `OUTPUT_DIM * amount_to_fill` floats, `amount_to_fill` handles the last partial chunk) – coalesced global reads.
* `false`: each thread loads the `y` for its own timestep.

Each thread then reads its control `readControlSample(global_idx, t, distribution_idx, u, theta_d, by, ty, y)`, adds `computeRunningCost + computeLikelihoodRatioCost`, and the block reduces `bx*by` partial sums with `costArrayReduction(..., thread_idx + bx*thread_idy, bx*by, last_thread)`. The terminal cost uses the output of the last timestep (`last_y_index = (T-1) % bx`; `y_shared` still contains the final chunk). Since this kernel's controls were already clamped and stored by `rolloutDynamicsKernel`, no constraint is applied here.

### `visualizeKernel<DYN_T, COST_T, SAMPLING_T>`

Like `rolloutKernel` but (a) reads controls with `readVisControlSample`; (b) does **not** write controls back; (c) writes every output to `y_d` (same layout as above); (d) records a per-timestep cost $c_{k,t}$ and crash status instead of one scalar:

$$
c_{k,t}=\frac{1}{T}\big(\texttt{computeRunningCost}(y_t,u_t,t)+\texttt{computeLikelihoodRatioCost}\big)\ \ (t\ge1),\qquad c_{k,T}=\frac{\texttt{terminalCost}}{T}
$$

> **In words:** each time step gets its own cost, the running cost plus noise-likelihood penalty divided by $T$, with the terminal cost as one extra final entry. This lets the cost be visualised over time instead of summed.

Costs are stored in `cost_traj_d` with layout `[z][k][T]` for $t<T$ plus the terminal at `(z*K + k)*(T+1)+T` (**note the `T+1` stride for the terminal entry but `T` for the running entries** – see [Gotchas](#gotchas-and-oddities)). `crash_status_d[k*T + t]` receives the `crash_status` int. Cost row `running_cost[t-1]` (cost evaluation is skipped at `t=0`, so entry `T-1` is never written by this loop; costs are shifted by one). The copy-back to global memory is vectorised to `float4` if `T%4==0`, `float2` if `T%2==0`, else scalar.

### `visualizeCostKernel<COST_T, SAMPLING_T, COALESCE = true>`

Split-kernel counterpart of `visualizeKernel` (block per sample, uses `readVisControlSample`, per-timestep cost row of length `T`, same output layout and stride oddity).

### `weightedReductionKernel<CONTROL_DIM>` and the compile-time variant

Computes $u^{\text{new}}_t=\sum_k \frac{\tilde w_k}{\eta}\,\delta u^k_t$.

* Grid: `num_timesteps` blocks (`block_idx` = timestep). Block: `ceil(K / sum_stride)` threads (`thread_idx` = chunk). Dynamic shared memory: `m4(CONTROL_DIM * blockDim.x)` floats (`u_intermediate`).
* Each thread sums `sum_stride` consecutive rollouts `k = thread_idx*sum_stride + i` (`strideControlWeightReduction`); thread 0 then adds the `ceil(K/sum_stride)` partial vectors and writes `new_u_d[block_idx*CONTROL_DIM + j]` (`rolloutWeightReductionAndSaveControl`).
* `du_d` layout: `[k][t][CONTROL_DIM]` (index `(k*T + t)*CONTROL_DIM + j`).
* A second overload `weightedReductionKernel<CONTROL_DIM, NUM_ROLLOUTS, SUM_STRIDE>(exp_costs_d, du_d, du_new_d, float2* baseline_and_normalizer_d, T)` uses a static shared array and takes the normalizer from `baseline_and_normalizer_d->y` (the `float2` written by `fullGPUcomputeWeights`); it is launched by `launchweightedReductionKernel` (see [Gotchas](#gotchas-and-oddities)).

### `normExpKernel` / `TsallisKernel`

```cuda
__global__ void normExpKernel(int num_rollouts, float* trajectory_costs_d, float lambda_inv, float baseline);
__global__ void TsallisKernel(int num_rollouts, float* trajectory_costs_d, float gamma, float r, float baseline);
```

Grid-stride loops over `num_rollouts * blockDim.z` entries (`global_idx = (blockDim.x*blockIdx.x + threadIdx.x)*blockDim.z + threadIdx.z`, `step = blockDim.x*gridDim.x*blockDim.z*gridDim.z`), in place on `trajectory_costs_d` (costs → weights). The launchers use 1D blocks (`blockDim.z == 1`).

### `fullGPUcomputeWeights<NUM_ROLLOUTS, BLOCKSIZE_X>` (single-block GPU weight computation)

One block (≤1024 threads, static shared array `float reduction_buffer[NUM_ROLLOUTS]`): min-reduction for the baseline (`computeBaselineCost` device overload), `normExpTransform`, sum-reduction for the normaliser (`computeNormalizer` device overload); thread 0 writes `float2(baseline, normalizer)` to `output` (`.x` baseline, `.y` normalizer). Launched per system by `launchWeightTransformKernel<NUM_ROLLOUTS>(costs_d, baseline_and_norm_d, lambda_inv, num_systems, stream, synchronize)` with `costs_d + i*NUM_ROLLOUTS` and block size fixed to 1024. They are defined in the `.cu` only (not declared in the `.cuh`) and no controller under `include/mppi/controllers/` currently calls them (the controllers do baseline/normaliser on the host).

## Device helpers

| Function | Description |
|----------|-------------|
| `loadGlobalToShared<STATE_DIM, CONTROL_DIM>(num_rollouts, blocksize_y, global_idx, thread_idy, thread_idz, x_device, x_thread, xdot_thread, u_thread)` | If `global_idx < num_rollouts`: copy `x_device[STATE_DIM*thread_idz ...]` into `x_thread` (`loadArrayParallel`), zero `xdot_thread` and `u_thread` using `float4`/`float2`/scalar stores depending on divisibility of the dimension by 4/2, strided over `thread_idy`. |
| `computeAndSaveCost(num_rollouts, num_timesteps, global_idx, costs, x_thread, running_cost, theta_c, cost_rollouts_device)` | If `threadIdx.y==0 && global_idx<num_rollouts`: `cost_rollouts_device[global_idx + num_rollouts*threadIdx.z] = running_cost + costs->terminalCost(x_thread, theta_c)/num_timesteps`. The caller passes `running_cost/T`. (`x_thread` is actually the output vector `y`.) |
| `warpReduceAdd<BLOCKSIZE>(volatile float* sdata, tid, stride=1)` | Unrolled in-warp tree sum: `sdata[tid*stride] += sdata[(tid+off)*stride]` for `off = 32,16,…,1` while `BLOCKSIZE>=2*off`. Relies on warp-synchronous execution (`volatile`, no `__syncwarp`). |
| `costArrayReduction(running_cost, start_size, index, step, catch_condition, stride=1)` | Block-wide sum of `start_size` floats spaced by `stride`. Halving loop with `__syncthreads()` between rounds; when `start_size` is a power of 2 it stops at 32 and finishes with `warpReduceAdd`, otherwise runs the halving loop down to 1 handling the odd leftover element (`prev_size - 2*size == 1`) with the thread(s) satisfying `catch_condition`. Result in `running_cost[0]`. **All threads of the block must call it** (contains `__syncthreads`). |
| `setInitialControlToZero`, `strideControlWeightReduction`, `rolloutWeightReductionAndSaveControl` | Building blocks of `weightedReductionKernel` (above). |
| `computeBaselineCost(num_rollouts, costs_d, reduction_buffer, idx, step)` (device overload, `.cu` only) | Parallel min tree reduction using shared `reduction_buffer`; returns the minimum to every thread (reads `reduction_buffer[0]`). |
| `computeNormalizer(num_rollouts, costs_d, reduction_buffer, idx, step)` (device overload, `.cu` only) | Same for the sum. |
| `normExpTransform`, `TsallisTransform` (`__device__ __host__ inline`) | In-place grid-stride transform loops implementing the formulas above; callable on host arrays too. |

The per-thread `u[CONTROL_DIM]` local arrays of `weightedReductionKernel` live in registers/local memory.

## Host-side weight helpers

These operate on host copies of the cost array (`trajectory_costs_`):

| Function | Behaviour |
|----------|-----------|
| `float computeBaselineCost(float* cost_rollouts_host, int num_rollouts)` | $\rho=\min_k S_k$ (via `computeBestIndex`). |
| `int computeBestIndex(float*, int)` | Index of the minimum cost (first occurrence). |
| `float constructBestWeights(float*, int)` | Overwrites the array with a one-hot vector (1 at the best rollout, 0 elsewhere) and returns the best cost – a "winner-takes-all" weighting. |
| `float computeNormalizer(float*, int)` | $\eta=\sum_k \tilde w_k$ accumulated in `double`, returned as `float`. Call after `launchNormExpKernel` and a device→host copy. |
| `void computeFreeEnergy(float& free_energy, float& free_energy_var, float& free_energy_modified, float* cost_rollouts_host, int num_rollouts, float baseline, float lambda = 1.0)` | Free-energy estimate, variance and modified term (see [Math](#math)). Expects exponentiated costs. Maps to `MPPIFreeEnergyStatistics::{freeEnergyMean, freeEnergyVariance, freeEnergyModifiedVariance}`. |

## Launch functions

All launchers take `cudaStream_t stream` and `bool synchronize = true`; when `synchronize` is true they `cudaStreamSynchronize(stream)`. Errors are checked with `HANDLE_ERROR(cudaGetLastError())` (`mppi/utils/gpu_err_chk.cuh`). `dynamics`, `costs`, `sampling` here are **host objects**; the launcher passes their device copies (`dynamics->model_d_`, `costs->cost_d_`, `sampling->sampling_d_`).

| Launcher | What it does |
|----------|--------------|
| `launchRolloutKernel<DYN_T,COST_T,SAMPLING_T>(dynamics, costs, sampling, dt, T, K, lambda, alpha, init_x_d, trajectory_costs, dimBlock, stream, sync)` | Grid `ceil(K/dimBlock.x)`; dynamic shared memory `calcRolloutCombinedKernelSharedMemSize`; sets `cudaFuncAttributeMaxDynamicSharedMemorySize` so > 48 KiB works; launches `rolloutKernel`. Requires `K % dimBlock.x == 0` (else `exit`). |
| `launchSplitRolloutKernel<DYN_T,COST_T,SAMPLING_T,COALESCE=true>(…, init_x_d, y_d, trajectory_costs, dimDynBlock, dimCostBlock, stream, sync)` | Launches `rolloutDynamicsKernel` (grid `ceil(K/dimDynBlock.x)`) then `rolloutCostKernel` (grid `K`) on the same stream. `y_d` must hold `K * dimDynBlock.z * T * OUTPUT_DIM` floats. The cost-kernel launch does *not* call `cudaFuncSetAttribute` for large shared memory. |
| `launchVisualizeKernel<…>(…, init_x_d, y_d, trajectory_costs, crash_status_d, dimVisBlock, stream, sync)` | Launches `visualizeKernel`. Prints "Not enough samples to visualize" and returns if `K <= 1`. |
| `launchVisualizeCostKernel<COST_T,SAMPLING_T,COALESCE=true>(…, y_d, sampled_crash_status_d, cost_traj_result, dimBlock, stream, sync)` | Launches `visualizeCostKernel` (grid `K`). |
| `launchWeightedReductionKernel<CONTROL_DIM>(exp_costs_d, du_d, new_u_d, normalizer, T, K, sum_stride, stream, sync)` | Grid `T`, block `ceil(K/sum_stride)`, shared `m4(CONTROL_DIM*block.x)*sizeof(float)`. |
| `launchNormExpKernel(K, blocksize_x, costs_d, lambda_inv, baseline, stream, sync)` | Grid `(K-1)/blocksize_x + 1`, 1D block. In-place costs → $\tilde w$. |
| `launchTsallisKernel(K, blocksize_x, costs_d, gamma, r, baseline, stream, sync)` | Same for Tsallis weights. |
| `launchWeightTransformKernel<NUM_ROLLOUTS>(costs_d, baseline_and_norm_d, lambda_inv, num_systems, stream, sync)` | One `fullGPUcomputeWeights` launch per system. |
| `launchweightedReductionKernel<DYN_T,NUM_ROLLOUTS,SUM_STRIDE>(exp_costs_d, du_d, du_new_d, baseline_and_normalizer_d, T, stream, sync)` | Launch for the `float2`-normalizer overload (note lower-case `w`). |

Typical call (from `VanillaMPPIController::computeControl`):

```cpp
mppi::kernels::launchSplitRolloutKernel<DYN_T, COST_T, SAMPLING_T>(
    this->model_, this->cost_, this->sampler_, this->getDt(), this->getNumTimesteps(), NUM_ROLLOUTS,
    this->getLambda(), this->getAlpha(), this->initial_state_d_, this->output_d_, this->trajectory_costs_d_,
    this->params_.dynamics_rollout_dim_, this->params_.cost_rollout_dim_, this->stream_, false);
HANDLE_ERROR(cudaMemcpyAsync(trajectory_costs_.data(), trajectory_costs_d_, NUM_ROLLOUTS * sizeof(float),
                             cudaMemcpyDeviceToHost, stream_));
HANDLE_ERROR(cudaStreamSynchronize(stream_));
baseline = mppi::kernels::computeBaselineCost(trajectory_costs_.data(), NUM_ROLLOUTS);
mppi::kernels::launchNormExpKernel(NUM_ROLLOUTS, normexp_threads, trajectory_costs_d_, 1.0 / lambda, baseline, stream_, false);
// ... copy back, normalizer = computeNormalizer(...), computeFreeEnergy(...)
```

The controller times both the single and split kernel at construction and picks the faster (`kernelType::USE_SINGLE_KERNEL` / `USE_SPLIT_KERNELS`), see the controllers docs.

## Shared-memory calculators

All return bytes (`unsigned`) and take `dim3& dimBlock` by non-const reference (unmodified). The formulas mirror the layouts above (`n = dimBlock.x*dimBlock.z`, `m4` = `nearest_multiple_4`):

| Function | Size |
|----------|------|
| `calcRolloutDynamicsKernelSharedMemSize(dyn, sampler, dimBlock)` | $4\,[3\,m4(nS)+m4(nO)+m4(nC)]$ + `calcClassSharedMemSize(dyn)` + `calcClassSharedMemSize(sampler)` (+barriers if `USE_CUDA_BARRIERS_DYN`) |
| `calcRolloutCostKernelSharedMemSize(cost, sampler, dimBlock)` | $4\,[m4(nO_c)+m4(nC)+m4(n\,b_y)]+4\,m4(n)$ + cost + sampler class sizes (+barriers if `…_COST`) |
| `calcRolloutCombinedKernelSharedMemSize(dyn, cost, sampler, dimBlock)` | $4\,[3m4(nS)+m4(nO)+m4(nC)+m4(n\,b_y)]+4\,m4(n)$ + dyn + cost + sampler (+barriers if `…_ROLLOUT`) |
| `calcVisualizeKernelSharedMemSize(dyn, cost, sampler, T, dimBlock)` | Same as combined but `m4(T*by*bz)` instead of `m4(n*by)` for costs |
| `calcVisCostKernelSharedMemSize(cost, sampler, T, dimBlock)` | $4\,[m4(nO_c)+m4(nC)+m4(b_zTb_y)]+4\,m4(b_zT)$ + cost + sampler (+barriers if `…_COST`) |
| `calcClassSharedMemSize<T>(const T* p, const dim3& dimBlock)` (`__host__ __device__`) | `int_multiple_const(p->getGrdSharedSizeBytes(), 16) + dimBlock.x*dimBlock.z*int_multiple_const(p->getBlkSharedSizeBytes(), 16)` |

Use these (not hand-computed numbers) when checking whether a configuration fits the device's shared-memory limit; controllers do so when choosing between single and split kernels (`too_much_mem_*`).

## Build-time switches

* `CMAKE_USE_CUDA_BARRIERS` (CMake option `MPPI_USE_CUDA_BARRIERS`, plus `MPPI_USE_CUDA_BARRIERS_DYN|ROLLOUT|COST`) and `CUDART_VERSION > 11000` replace `__syncthreads()` in the per-timestep loops with a per-sample-slot `cuda::barrier<cuda::thread_scope_block>` that only synchronises the `blockDim.y` threads working on one sample (`USE_CUDA_BARRIERS_DYN` → `rolloutDynamicsKernel`, `initEvalDynKernel`, `rolloutRMPPIDynamicsKernel`; `USE_CUDA_BARRIERS_COST` → cost kernels; `USE_CUDA_BARRIERS_ROLLOUT` → combined kernels). Needs a GPU with compute capability ≥ 7.0 (the CMake comment says "older than the 20 series" cannot use it). Each enabled kernel appends the barrier array to its shared-memory size, so launcher size and kernel layout agree.
* `USE_COST_WITH_OFF_NUM_TIMESTEPS` (not defined by default; no CMake option in the repo): the cost kernels loop over `T-2` timesteps and reload the last output separately, for costs that consume `num_timesteps-2` entries.

## Gotchas and oddities

* `launchVisualizeKernel` calls `cudaFuncSetAttribute` on `rolloutKernel<…>` rather than `visualizeKernel<…>`, so large shared-memory visualize launches may not get the raised limit.
* `visualizeKernel`/`visualizeCostKernel`: running costs are stored at `cost_traj_d[(z*K+k)*T + t]` but the terminal cost at `(z*K+k)*(T+1)+T`; the two strides differ. Buffer size is the caller's responsibility.
* The declaration of `launchWeightedReductionKernel<DYN_T, NUM_ROLLOUTS, SUM_STRIDE>` in `mppi_common.cuh` has no matching definition: the `.cu` defines `launchweightedReductionKernel` (lowercase `w`) with a `float2*` baseline/normalizer argument. Use the `<CONTROL_DIM>` overload.
* `normExpKernel` is declared with parameter names `(…, gamma, baseline)` in the header but defined with `lambda_inv`; pass $1/\lambda$.
* `computeFreeEnergy` assumes `cost_rollouts_host` already holds *exponentiated* costs; it computes $\log$ of their mean.
* `rolloutKernel` etc. use `calcClassSharedMemSize(obj, blockDim)` *inside* the kernel (device side) with `blockDim`, so kernel and host calculators must be kept in sync if the layout changes.
* The Tsallis kernel yields exactly 0 for samples with $S_k-\rho\ge\gamma$; if $r\le1$ the exponent $1/(r-1)$ is undefined/negative.
