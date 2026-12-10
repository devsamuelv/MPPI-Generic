# rmppi_kernels: Robust-MPPI / tube-style kernels

Kernels and launchers used by the Robust MPPI controller (`RobustMPPIController`, see [`../controllers/README.md`](../controllers/README.md)). They live in `namespace mppi::kernels::rmppi` and reuse the helpers in [mppi_common.md](mppi_common.md) (`costArrayReduction`, `warpReduceAdd`, `loadGlobalToShared`, `computeAndSaveCost`, `calcClassSharedMemSize`, barrier macros). Two groups exist: (1) **init-eval** kernels that score candidate *nominal starting states* by rolling a fixed nominal control sequence from each candidate; (2) **RMPPI rollout** kernels that simulate a *nominal* system and a *real* (feedback-tracked) system together and combine their costs.

**Source:** `include/mppi/core/rmppi_kernels.cuh`, `include/mppi/core/rmppi_kernels.cu`

Every kernel exists as a **single** (combined dynamics+cost) version and a **split** pair (dynamics kernel writing `y_d`, cost kernel reading it); launchers mirror this.

## Math

### Init-eval (candidate nominal states)

Controller supplies $M$ = `num_rollouts/samples_per_condition` candidate states $x^{(c)}_0$ (`states_d`) and for each a stride $s_c$ (`strides_d[c]`). With `samples_per_condition` $=P$, rollout $k$ belongs to candidate $c=\lfloor k/P\rfloor$ and is perturbation sample $p=k \bmod P$ (`candidate_idx`, `candidate_sample_idx`). The control read at time $t$ is the sample's control at the shifted time

$$
t' = \min(t+s_c,\;T-1)
$$

> **In words:** the time index used to read the stored control is the current step shifted forward by the candidate's stride, but never past the last step.

(`candidate_t = min(t + stride, num_timesteps - 1)`), i.e. the already-computed nominal sequence is advanced by the stride when the candidate is a later point on the nominal trajectory. The cost is the usual

$$
S_k=\frac1T\Big[\sum_t \texttt{runningCost}(y_t,u_t,t)+\texttt{likelihoodRatio}(u_t)+\texttt{terminalCost}(y_{T-1})\Big].
$$

> **In words:** the same average per-step cost as in the standard rollout: running cost plus noise-likelihood penalty plus terminal cost, divided by $T$.

Output: `trajectory_costs_d[k]` for $k<$ `num_rollouts`. The controller then averages the $P$ costs per candidate.

### RMPPI rollout (nominal system $z=z_{nom}$ + real systems)

Let $z_{nom}=$ `NOMINAL_STATE_IDX` (default 0) and $z\neq z_{nom}$ be the real system(s). All systems of sample $k$ share the **same sampled control perturbation** `u` (`readControlSample(global_idx, t, distribution_idx=z …)`), but real systems add the ancillary feedback

$$
u^{real}_t = u_t + K(x^{real}_t,\,x^{nom}_t),\qquad \texttt{fb\_controller->k(x, x\_nom, t, theta\_fb, fb\_control)}
$$

> **In words:** a real system applies the sampled control plus a feedback correction $K(\cdot)$ that pushes its state $x^{real}$ back toward the nominal state $x^{nom}$, like a tracking controller.

and the nominal system has $K=0$ (`if (thread_idz != NOMINAL_STATE_IDX)`). The feedback-filled control is clamped by `enforceConstraints` and written back with `writeControlSample`.

Each system accumulates two partial costs (`running_cost`, `running_cost_extra`), with $c_t$ = `computeRunningCost(y,u,t,…)` (state+control cost of that system's own state), $\ell_t$ = `computeLikelihoodRatioCost`, $f_t$ = `computeFeedbackCost(fb_control,…)`:

| system | `running_cost` $J_a$ | `running_cost_extra` $J_b$ |
|--------|-----------------------|-----------------------------|
| nominal ($z=z_{nom}$) | $\sum_t c_t$ | $\sum_t \ell_t$ |
| real ($z\ne z_{nom}$) | $\sum_t (c_t+\ell_t)$ | $\sum_t (c_t+f_t)$ |

After the time loop, terminal cost $\phi$ is added to $J_a$ (all systems) and to $J_b$ (real only); both are divided by $T$:

$$
J_a\leftarrow\frac{J_a+\phi}{T},\qquad J_b\leftarrow\frac{J_b+\phi\,[z\ne z_{nom}]}{T}.
$$

> **In words:** add the terminal cost $\phi$ and divide by $T$. The $[z\ne z_{nom}]$ factor is 1 for real systems and 0 for the nominal one, so only real systems add $\phi$ to $J_b$.

Finally, for every real system the *nominal* system's cost slot is **overwritten** (the results of the last real system processed win if $b_z>2$):

$$
J^{nom}_a \leftarrow \tfrac12 J^{nom}_a+\tfrac12\max\!\big(\min(J^{real}_b,\,V_{th}),\;J^{nom}_a\big),\qquad
J^{nom}_a \leftarrow J^{nom}_a + J^{nom}_b,
$$

> **In words:** the nominal cost is first blended with a capped version of the real system's tracking cost ($V_{th}$ is the cap), then the nominal system's own second cost $J_b$ is added. The nominal plan is therefore penalised if tracking it is costly.

with $V_{th}$ = `value_func_threshold`. Stored result: `trajectory_costs_d[k + z*num_rollouts] = J_a` for every system $z$ (so index $z_{nom}$ holds the combined nominal cost, and the real systems keep $J_a=\frac1T\sum(c+\ell)+\phi/T$).

Interpretation: the nominal trajectory is penalised by its own cost, plus the (clipped) cost the *real* system would incur when tracking it with feedback; this couples nominal and real so that the nominal plan is robust to feedback tracking error (R-MPPI).

## Shared-memory layouts

`m4` = `math::nearest_multiple_4`, `n = bx*bz`, `S/O/C` = state/output/control dims.

| Kernel | Layout (in order) |
|--------|--------------------|
| `initEvalDynKernel` | `x[m4(n S)] | x_next[m4(n S)] | y[m4(n O)] | x_dot[m4(n S)] | u[m4(n C)] | theta_s | theta_d | [barriers]` |
| `initEvalCostKernel` | `y[m4(n O_c)] | u[m4(n C)] | running_cost[m4(n by)] | crash(int)[m4(n)] | theta_c | theta_d | [barriers]` |
| `initEvalKernel` | `x | x_next | y | x_dot | u | theta_s | theta_d | theta_c | running_cost[m4(bx by bz)] | crash(int) | [barriers]` |
| `rolloutRMPPIDynamicsKernel` | `x | x_next | y | x_dot | u | theta_s | theta_d | theta_fb | [barriers]` |
| `rolloutRMPPICostKernel` | `y[m4(n O)] | u[m4(n C)] | running_cost[m4(2 n by)] | crash(int)[m4(n)] | theta_c | theta_d | theta_fb | [barriers]` |
| `rolloutRMPPIKernel` | `x | x_next | y | x_dot | u | theta_s | theta_d | theta_c | theta_fb | running_cost[m4(2 n by)] | crash(int)[m4(n)] | [barriers]` |

Here `running_cost` of the RMPPI kernels is two arrays of `n*by` floats: the first (`running_cost`, $J_a$) and, at offset `n*by`, `running_cost_extra` ($J_b$). Entry of thread `(tx,ty,tz)` is `bx*(tz*by+ty)+tx` (+ `n*by` for $J_b$).

## Thread/block mapping

`initEvalKernel`, `initEvalDynKernel`, `rolloutRMPPIKernel`, `rolloutRMPPIDynamicsKernel`: grid `ceil(num_rollouts/bx)`, block `(bx, by, bz)`; `x` indexes samples, `y` cooperating threads, `z` systems (`bz >= 2` for RMPPI, `z_nom` is nominal). Cost kernels: grid `num_rollouts`, block `(bx, by, bz)`, `x` runs over timesteps in chunks, as in `rolloutCostKernel`.

```mermaid
flowchart LR
    subgraph BLK["rolloutRMPPIKernel block (bx, by, bz)"]
      Z0["tz = NOMINAL_STATE_IDX<br/>nominal system, no feedback"]
      Z1["tz != NOMINAL_STATE_IDX<br/>real system(s), apply K(x, x_nom)"]
    end
    Z0 -- "x_nom pointer = shared slot (bx*NOM + tx)" --> Z1
    Z1 --> R["multiCostArrayReduction over ty"]
    Z0 --> R
    R --> M["real J_b overwrites / blends into nominal J_a (see Math)"]
```

Data sharing between systems: the real system reads the **nominal state** of the same sample from shared memory (`x_nom = x_shared[shared_nom_idx*STATE_DIM]`, `shared_nom_idx = bx*NOMINAL_STATE_IDX + tx`). `x_nom`/`x_nom_next` are swapped alongside `x`/`x_next`. In the split cost kernel the nominal *output* `y_nom = y_shared[(bx*NOM + tx)*O]` is read from shared memory and both outputs are converted back with `dynamics->outputToState(y, x)` before calling the feedback controller.

## Kernels

### `initEvalDynKernel<DYN_T, SAMPLING_T>`
```cuda
(DYN_T* dynamics, SAMPLING_T* sampling, float dt, int num_timesteps, int num_rollouts, int samples_per_condition,
 const int* strides_d, const float* states_d, float* y_d)
```
Loads `x = states_d[candidate_idx*STATE_DIM ...]`, zeros `u` and `y`, runs the usual read control → constrain → step loop (no `writeControlSample`) with the shifted time index `candidate_t`, and stores outputs at `y_d[((num_rollouts*z + k)*T + t)*O]`. `k` is `blockDim.x*blockIdx.x+threadIdx.x`; sample `k` uses `candidate_sample_idx = k % P` for reading controls.

### `initEvalCostKernel<COST_T, SAMPLING_T, COALESCE=false>`
```cuda
(COST_T* costs, SAMPLING_T* sampling, float dt, int num_timesteps, int num_rollouts, float lambda, float alpha,
 int samples_per_condition, const int* strides_d, const float* y_d, float* trajectory_costs_d)
```
Block per rollout; same structure as `rolloutCostKernel` (chunks of `bx` timesteps, optional coalesced load of `y`) but controls are read with `candidate_t` and `candidate_sample_idx`, and the likelihood-ratio cost uses `global_idx`. Terminal cost via `computeAndSaveCost`. Note default `COALESCE=false` differs from `rolloutCostKernel` (`true`).

### `initEvalKernel<DYN_T, COST_T, SAMPLING_T>`
Combined dynamics + cost version of the two above (like `rolloutKernel` but with candidate states/strides and without write-back of controls). Reduction with `costArrayReduction(running_cost, by, tdy, by, tdy==0, bx)`.

### `rolloutRMPPIDynamicsKernel<DYN_T, FB_T, SAMPLING_T, NOMINAL_STATE_IDX=0>`
```cuda
(DYN_T*, FB_T* fb_controller, SAMPLING_T*, float dt, int T, int K, const float* init_x_d, float* y_d)
```
Per timestep: `readControlSample` (all systems, same `global_idx`, `distribution_idx = z`), zero `fb_control`, `k(x, x_nom, t, theta_fb, fb_control)` for real systems only, `u += fb_control` (strided over `ty`), `enforceConstraints`, `writeControlSample` (stores the *feedback-augmented*, clamped control), `step`, swap buffers, write `y` to `y_d[((K*z+k)*T+t)*O]`. `init_x_d` holds `bz` initial states (`[nominal, real]`, each `STATE_DIM`). The feedback controller is initialised by `fb_controller->initializeFeedback(x, u, theta_fb, 0.0, dt)` (FB_T must expose `k`, `initializeFeedback`, `getGrdSharedSizeBytes/getBlkSharedSizeBytes` – see [`../feedback_controllers/README.md`](../feedback_controllers/README.md)).

### `rolloutRMPPICostKernel<COST_T, DYN_T, SAMPLING_T, FB_T, NOMINAL_STATE_IDX=0, COALESCE=false>`
```cuda
(COST_T*, DYN_T*, FB_T*, SAMPLING_T*, float dt, int T, int K, float lambda, float alpha,
 float value_func_threshold, const float* init_x_d, const float* y_d, float* trajectory_costs_d)
```
Block per rollout; thread `x` = timestep chunk, `z` = system. Per chunk: load `y` (coalesced or per-thread), `readControlSample`, convert outputs to states, recompute `fb_control = K(x,x_nom)` (to price the feedback in $f_t$), then accumulate $J_a,J_b$ as in the table. Reduction `multiCostArrayReduction` over `bx*by` entries, then thread `(0,0)` adds the terminal cost `costs->terminalCost(y_last, theta_c)`, normalises by $T$ and applies the nominal/real blend. `init_x_d` is unused in the body (kept in the signature). Result `trajectory_costs_d[global_idx + z*K]`.

### `rolloutRMPPIKernel<DYN_T, COST_T, FB_T, SAMPLING_T, NOMINAL_STATE_IDX=0>`
Combined version of the pair above (state simulation + $J_a,J_b$ accumulation in one pass). Reduction `multiCostArrayReduction(…, by, ty, by, ty==0, bx)`; threads with `ty==0` add terminal costs, normalise, apply the blend, and write `trajectory_costs_d[global_idx + z*K]`.

### `multiCostArrayReduction(running_cost, running_cost_extra, start_size, index, step, catch_condition, stride=1)`
`__device__`; identical to `costArrayReduction` but reduces two arrays in lock-step (`warpReduceAdd` on both). All threads must call it.

## Launchers

All take host-side model objects (`dynamics->model_d_`, `costs->cost_d_`, `sampling->sampling_d_`, `fb_controller->feedback_d_` are passed to the kernel) and call `HANDLE_ERROR(cudaGetLastError())`.

| Launcher | Notes |
|----------|-------|
| `launchInitEvalKernel<DYN_T,COST_T,SAMPLING_T>(dynamics, costs, sampling, dt, T, K, lambda, alpha, samples_per_condition, strides_d, init_x_d, trajectory_costs, dimBlock, stream, sync=true)` | `K % dimBlock.x == 0` required (else `exit`). Shared memory: `calcEvalCombinedKernelSharedMemSize`. |
| `launchSplitInitEvalKernel<DYN_T,COST_T,SAMPLING_T,COALESCE=false>(…, strides_d, init_x_d, y_d, trajectory_costs, dimDynBlock, dimCostBlock, stream, sync=true)` | Needs `K % dimDynBlock.x == 0` and `T >= dimCostBlock.x`. Dynamics kernel then cost kernel (grid `K`). |
| `launchRMPPIRolloutKernel<DYN_T,COST_T,SAMPLING_T,FB_T,NOMINAL_STATE_IDX=0>(…, value_func_threshold, init_x_d, trajectory_costs, dimBlock, stream, sync=true)` | Needs `K % dimBlock.x == 0` and `dimBlock.z >= 2`. **Always synchronises the stream** (`if (synchronize \|\| true)`). |
| `launchSplitRMPPIRolloutKernel<DYN_T,COST_T,SAMPLING_T,FB_T,NOMINAL_STATE_IDX=0,COALESCE=false>(…, init_x_d, y_d, trajectory_costs, dimDynBlock, dimCostBlock, stream, sync=true)` | Needs `K % dimDynBlock.x == 0`, `T >= dimCostBlock.x`, `dimDynBlock.z >= 2 && dimDynBlock.z == dimCostBlock.z`. Always synchronises. |

Template parameter order differs between kernels/launchers (`rolloutRMPPIKernel<DYN,COST,FB,SAMPLING>` vs. launcher `<DYN,COST,SAMPLING,FB>`); follow the signatures above. Example from the robust controller:

```cpp
mppi::kernels::rmppi::launchSplitRMPPIRolloutKernel<DYN_T, COST_T, SAMPLING_T, FEEDBACK_GPU>(
    model_, cost_, sampler_, fb_controller_->getHostPointer().get(), dt, num_timesteps, NUM_ROLLOUTS, lambda, alpha,
    value_function_threshold, initial_state_d_ /* [x_nom, x_real] */, output_d_, trajectory_costs_d_,
    params_.dynamics_rollout_dim_, params_.cost_rollout_dim_, stream_, true);
```

## Shared-memory calculators

| Function | Size (bytes) |
|----------|--------------|
| `calcEvalDynKernelSharedMemSize(dyn, sampler, dimBlock)` | $4[3m4(nS)+m4(nO)+m4(nC)]$ + dyn + sampler class sizes (+barriers `…_DYN`) |
| `calcEvalCostKernelSharedMemSize(cost, sampler, K, P, dimBlock)` | $4[m4(nO_c)+m4(nC)+m4(n\,b_y)]+4m4(n)$ + cost + sampler + `m4(K/P)*sizeof(float)` (+barriers `…_COST`) |
| `calcEvalCombinedKernelSharedMemSize(dyn, cost, sampler, K, P, dimBlock)` | $4[3m4(nS)+m4(nO)+m4(nC)+m4(n\,b_y)]+4m4(n)$ + dyn + cost + sampler (+barriers `…_ROLLOUT`). (`K`, `P` unused.) |
| `calcRMPPIDynKernelSharedMemSize(dyn, sampler, fb, dimBlock)` | rollout-dynamics layout + `calcClassSharedMemSize(fb)` (+barriers `…_DYN`) |
| `calcRMPPICostKernelSharedMemSize(cost, sampler, fb, dimBlock)` | $4[m4(nO_c)+m4(nC)+m4(2nb_y)]+4m4(n)$ + cost + sampler + fb (+barriers `…_COST`) |
| `calcRMPPICombinedKernelSharedMemSize(dyn, cost, sampler, fb, dimBlock)` | $4[3m4(nS)+m4(nO)+m4(nC)+m4(2nb_y)]+4m4(n)$ + dyn + sampler + fb + cost (+barriers, see gotcha) |

## Gotchas and oddities

* `calcRMPPICombinedKernelSharedMemSize` appends barrier storage under `USE_CUDA_BARRIERS_DYN`, while `rolloutRMPPIKernel` places its barrier array under `USE_CUDA_BARRIERS_ROLLOUT`; if only one of those macros is enabled the allocation and use disagree.
* `calcEvalCostKernelSharedMemSize` reserves an extra `m4(K/P)` floats that `initEvalCostKernel` never uses.
* `launchSplitInitEvalKernel` does not call `cudaFuncSetAttribute` for large dynamic shared memory; sizes above the default 48 KiB limit would fail to launch. Likewise for the RMPPI launchers.
* The init-eval kernels read controls with `candidate_sample_idx` but evaluate `computeLikelihoodRatioCost` with `global_idx`.
* With `bz > 2` systems, the blend step (`*running_nom_cost = …`) is executed by each non-nominal system on the same nominal slot with no ordering between them (a data race), so results are only well defined for exactly one real system (`bz == 2`).
* Both rollout kernels read `fb_control` as a per-thread local array; in the cost kernel it stays uninitialised for timesteps beyond `T` and for the nominal system (only used for $J_b$ of real systems).
