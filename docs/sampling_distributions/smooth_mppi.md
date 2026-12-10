# SmoothMPPIDistribution

Smooth-MPPI (Kim et al., "Smooth model predictive path integral control without smoothing") samples noise on the *action derivative* (rate) rather than on the action, then integrates it, so every sampled control sequence is smooth by construction. The mean sequence and the likelihood cost are inherited from [`GaussianDistributionImpl`](gaussian.md).

**Source:** `include/mppi/sampling_distributions/smooth-MPPI/smooth-MPPI.cuh`, `include/mppi/sampling_distributions/smooth-MPPI/smooth-MPPI.cu`

## Params

`SmoothMPPIParamsImpl<C_DIM, MAX_DISTRIBUTIONS_T = 2>` extends `GaussianParamsImpl` (alias `SmoothMPPIParams<C_DIM>`):

| Field | Type | Default | Meaning |
|---|---|---|---|
| `dt` | `float` | `0.015f` | integration step $\Delta t$ applied to the derivative. **Set it to the controller's `dt`.** |
| `shift_trajectory_block` | `dim3` | uninitialised | declared but unused by the code (the shift kernel is launched with `dim3(CONTROL_DIM,1,1)`) |

Note that `std_dev` now describes the standard deviation of the **action derivative** noise (units: control units / s, since it is multiplied by $\Delta t$).

## Sampling process

Let $v_{k,t}$ be the derivative ("action-derivative") sample and $\bar v_t$ the derivative mean (`deriv_action_mean_d_`). For distribution $d$:

1. Draw $\varepsilon_{k,t}\sim\mathcal N(0,I)$ into `deriv_action_noise_d_` (copied to other distributions if `use_same_noise_for_all_distributions`).
2. Time-shift the derivative mean: `shiftControlTrajectory` (one block per distribution, `CONTROL_DIM` threads, shared memory $T m$ floats) does
$$
\bar v_t\leftarrow\bar v_{\min(t+s,\,T-1)},\qquad s=\text{optimization\_stride}.
$$

> **In words:** slide the mean action-derivative forward by $s$ steps so the old plan lines up with the new, later start time; the final value is repeated to fill the end.

3. Run the Gaussian kernel on the derivatives (`setGaussianControls` with `deriv_action_mean_d_`, `std_dev_d_`, `deriv_action_noise_d_`):
$$
v_{k,t}=\bar v_t+\bar\sigma_t\odot\varepsilon_{k,t}
$$

> **In words:** each sampled action derivative (rate of change of the control) is the mean rate plus Gaussian noise scaled by $\bar\sigma_t$.

(sample 0, steps $t<s$, and the pure-noise tail follow the same rules as the Gaussian sampler).
4. `integrateNoise` converts derivatives to controls using the *control* mean `control_means_d_` ($\mu$):
$$
u_{k,t}=\mu_t+v_{k,t}\,\Delta t .
$$

> **In words:** the sampled control is the control mean plus the sampled rate times the time step $\Delta t$. Because the noise acts on rates and is scaled by small $\Delta t$, perturbations are gentler than direct control noise.

Note this is a per-step offset from the mean $\mu_t$, not a cumulative sum over $t$; smoothness comes from how $\bar v$ and $\mu$ are updated, together with the derivative noise being scaled by $\Delta t$ (it is the formulation implemented in the repo; the cumulative integration is *not* performed in the kernel).

```mermaid
flowchart TD
    A["generateSamples"] --> B["curandGenerateNormal -> deriv_action_noise_d_"]
    B --> C["shiftControlTrajectory: shift deriv_action_mean_d_ by stride"]
    C --> D["setGaussianControls on derivative mean/noise"]
    D --> E["integrateNoise: u = control_means_d_ + v * dt"]
    E --> F["control_samples_d_"]
```

## Update

`updateDistributionParamsFromDevice(weights_d, normalizer, i)`:

1. weighted reduction of the derivative samples: $\bar v_{i,t}\leftarrow\frac1\eta\sum_k w_k\,v_{i,k,t}$ (`launchWeightedReductionKernel`, output `deriv_action_mean_d_`);
2. `integrateNoise` with a single sample: $\mu_{i,t}\leftarrow\mu_{i,t}+\bar v_{i,t}\Delta t$ (written through `control_samples_d_` of distribution $i$ sample 0 as scratch, then copied to `control_means_d_` and to host `means_`).

Therefore `setHostOptimalControlSequence` / `copyImportanceSamplerToDevice` are inherited from the Gaussian class and operate on the **control** mean $\mu$. The derivative-mean is internal (shifted each call to `generateSamples`). The inherited `computeLikelihoodRatioCost` uses $\mu$ and $u$ (not $v$).

## Memory

`allocateCUDAMemoryHelper()` adds `deriv_action_noise_d_` ($m\,K\,D\,T$) and `deriv_action_mean_d_` ($m\,T\,D$, **not zero-initialised**), allocated with `cudaMallocAsync` (requires CUDA $\ge$ 11.2 unconditionally, unlike the other samplers). `freeCudaMem()` frees both and calls the Gaussian version.

## Usage

```cpp
using SAMPLER = mppi::sampling_distributions::SmoothMPPIDistribution<DYN::DYN_PARAMS_T>;
SAMPLER::SAMPLING_PARAMS_T sp;
sp.num_rollouts = 2048; sp.num_timesteps = 100; sp.dt = 0.02f;
for (int i = 0; i < DYN::CONTROL_DIM; i++) sp.std_dev[i] = 5.0f;   // derivative std-dev
```

## Gotchas

* `deriv_action_mean_d_` is not initialised on allocation; the first iterations may use garbage unless zeroed externally.
* The error path in `updateDistributionParamsFromDevice` prints with `std::cerr` instead of the logger.
