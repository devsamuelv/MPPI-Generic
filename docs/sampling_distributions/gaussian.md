# GaussianDistribution

`GaussianDistributionImpl` is the standard MPPI sampler: $u_{k,t}=\mu_t+\sigma_t\odot\varepsilon_{k,t}$ with $\varepsilon\sim\mathcal N(0,I)$. It stores the mean sequence on the GPU, updates it with the weighted-average of the samples, and supplies the Gaussian importance-sampling and feedback costs. All other samplers in this folder (colored noise, smooth-MPPI, NLN) derive from it.

**Source:** `include/mppi/sampling_distributions/gaussian/gaussian.cuh`, `include/mppi/sampling_distributions/gaussian/gaussian.cu`

## Params

`GaussianParamsImpl<C_DIM, MAX_DISTRIBUTIONS_T = 2>` derives from [`SamplingParams<C_DIM>`](sampling_distribution_base.md); `template <int C_DIM> using GaussianParams = GaussianParamsImpl<C_DIM, 2>`.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `MAX_DISTRIBUTIONS` | `static const int` | `MAX_DISTRIBUTIONS_T` | compile-time storage capacity; `setNumDistributions` throws `std::out_of_range` above it |
| `std_dev[C_DIM*MAX_DISTRIBUTIONS]` | `float[]`, `float4`-aligned | all `1.0f` (set in ctor) | $\sigma_{d,i}$, indexed `[d*C_DIM + i]` |
| `control_cost_coeff[C_DIM]` | `float[]` | `0` | $c_i$ in the likelihood/feedback cost. **Zero by default, which disables the importance-sampling term** — set it (e.g. to $1$, or to $\lambda$-scaled inverse control weights) to enable it |
| `pure_noise_trajectories_percentage` | `float` | `0.01` | fraction of the *last* rollouts that use zero mean (pure exploration around 0) |
| `std_dev_decay` | `float` | `1.0` | per-iteration multiplicative decay of $\sigma$: $\sigma\leftarrow\sigma\cdot\text{decay}^{\text{iteration\_num}}$ |
| `rewrite_controls_block_dim` | `dim3` | `(32,16,1)` | block dims of the `setGaussianControls` kernel (x: rollouts, y: time, z: distributions) |
| `sum_strides` | `int` | `32` | strides parameter of the weighted-reduction kernel |
| `time_specific_std_dev` | `bool` | `false` | std-dev is per timestep (see below) |

`GaussianParamsImpl::copyStdDevToDistribution(src, dst)` is meant to copy a distribution's std-dev row (it prints and returns if an index is out of range). *Source oddity:* it assigns `float* std_dev_src = std_dev[...]` (a `float`, not an address), so it would fail to compile if instantiated; copy the rows manually.

### Time-varying std-dev

`GaussianTimeVaryingStdDevParams<C_DIM, MAX_TIMESTEPS = 1, MAX_DISTRIBUTIONS_T = 2>` hides `std_dev` with a larger array `std_dev[C_DIM*MAX_TIMESTEPS*MAX_DISTRIBUTIONS_T]` (default `1.0`) and sets `time_specific_std_dev = true`. Index: `std_dev[(d*num_timesteps + t)*C_DIM + i]`. Because the member is *shadowed* (not overriding), host code that uses `params.std_dev` on this type writes the new array; the device/host paths in `GaussianDistributionImpl` read `this->params_.std_dev`, which for this `PARAMS_TEMPLATE` resolves to the derived array. The `MAX_TIMESTEPS` template parameter is not part of `PARAMS_TEMPLATE<int>`; use an alias such as `template <int C> using MyParams = GaussianTimeVaryingStdDevParams<C, 100, 2>;`. (Same compile caveat for its `copyStdDevToDistribution`.)

## Class

```cpp
template <class CLASS_T, template <int> class PARAMS_TEMPLATE = GaussianParams, class DYN_PARAMS_T = DynamicsParams>
class GaussianDistributionImpl : public SamplingDistribution<CLASS_T, PARAMS_TEMPLATE, DYN_PARAMS_T>;

template <class DYN_PARAMS_T>
class GaussianDistribution : public GaussianDistributionImpl<GaussianDistribution<DYN_PARAMS_T>, GaussianParams, DYN_PARAMS_T>;
```

`GaussianDistribution(cudaStream_t = 0)` / `GaussianDistribution(const SAMPLING_PARAMS_T&, cudaStream_t = 0)`. Name: `"Gaussian"`.

Protected state: `std_dev_d_` (device, `C*D` floats, or `C*D*T` if time-specific), `control_means_d_` (device, `D*T*C`, the mean/nominal sequence $\mu$), `means_` (host mirror `std::vector<float>`, updated after each `updateDistributionParamsFromDevice`; used by the host likelihood cost).

Methods (overrides of the base interface):

* `allocateCUDAMemoryHelper()` – (re)allocates `std_dev_d_` and `control_means_d_`, resizes `means_`, publishes pointers to `sampling_d_`.
* `paramsToDevice(sync)` – parent copy plus upload of `params_.std_dev` to `std_dev_d_`. Call after editing std-dev (`setParams` does it for you).
* `setNumDistributions(n, sync)` – bounds-checks against `MAX_DISTRIBUTIONS`.
* `generateSamples`, `updateDistributionParamsFromDevice`, `setHostOptimalControlSequence`, `copyImportanceSamplerToDevice`, `computeLikelihoodRatioCost`, `computeFeedbackCost` – described below. Out-of-range `distribution_i` in update/optimal-sequence logs an error and returns.

## Sample generation

```mermaid
flowchart TD
    A["generateSamples(stride, iter, gen)"] --> B{"use_same_noise_for_all_distributions"}
    B -- yes --> C["curandGenerateNormal: K*T*m values into distribution 0"]
    C --> D["cudaMemcpyAsync copy to distributions 1..D-1"]
    B -- no --> E["curandGenerateNormal: D*K*T*m values"]
    D --> F["setGaussianControls kernel"]
    E --> F
    F --> G["control_samples_d_ now holds absolute controls"]
```

`setGaussianControls(mean_d, std_dev_d, control_samples_d, control_dim, num_timesteps, num_rollouts, num_distributions, optimization_stride, std_dev_decay, pure_noise_percentage, time_specific_std_dev)` is a 3-D kernel: `x` = rollout, `y` = timestep, `z` = distribution. It stages the mean, the (decayed) std-dev and the noise tile in dynamic shared memory, using `float4`/`float2`/scalar vectorised paths depending on `control_dim % 4 / % 2`. Shared memory (floats, each term rounded up with `nearest_multiple_4`):

$$
\text{smem}=\big[\,D\,T\,m\,\big]_4+\big[\,D\,m\,(\cdot T\text{ if time-specific})\big]_4+\big[\,B_xB_yB_z\,m\,\big]_4 ,\qquad\text{bytes}=4\cdot\text{smem}.
$$

> **In words:** GPU shared-memory size in floats: space for the means of all distributions, the std-devs, and one tile of noise per thread block. $D$ distributions, $T$ steps, $m$ controls; the total must fit the device limit.

Per sample $(d,k,t)$, with $\bar\sigma=\text{std\_dev\_decay}^{\text{iteration\_num}}\,\sigma$:

$$
u_{d,k,t}=\begin{cases}
\mu_{d,t} & k=0\ \text{or}\ t<\text{optimization\_stride}\\[2pt]
\bar\sigma_{d,t}\odot\varepsilon & k\ge(1-p_{\text{pure}})\,K\quad(\text{zero-mean})\\[2pt]
\mu_{d,t}+\bar\sigma_{d,t}\odot\varepsilon & \text{otherwise}
\end{cases}
$$

> **In words:** sample 0 and the already-executed first steps are the plain mean (no noise); the last ~1% of samples use zero mean plus noise (pure exploration); all others are the mean plus scaled random noise.

where $p_{\text{pure}}=$ `pure_noise_trajectories_percentage`. So sample 0 is always the noise-free nominal trajectory, the first `optimization_stride` steps are noise-free, and the last $\approx 1\%$ are pure noise. Note that the kernel multiplies `std_dev_decay` as a scalar — pass `powf(decay, iteration_num)` (done in `generateSamples`). The kernel is also reused by colored noise, smooth-MPPI (on action derivatives) and NLN.

## Mean update

`updateDistributionParamsFromDevice(weights_d, normalizer, i)` calls `mppi::kernels::launchWeightedReductionKernel<CONTROL_DIM>` (in `include/mppi/core/mppi_common.cu`) on the samples of distribution $i$:

$$
\mu_{i,t}\leftarrow\frac{1}{\eta}\sum_{k=0}^{K-1} w_k\,u_{i,k,t},\qquad \eta=\text{normalizer}=\sum_k w_k .
$$

> **In words:** the new mean control is the cost-weighted average of all sampled control sequences. Samples with large weight $w_k$ (low cost) pull the mean toward themselves; dividing by $\eta$ makes the weights sum to one.

(Equivalent to $\mu_t+\sum_k\frac{w_k}{\eta}\delta u_{k,t}$ in the usual MPPI form because the samples already contain $\mu$.) The result is written to `control_means_d_` and mirrored asynchronously to the host `means_`. `setHostOptimalControlSequence` copies `control_means_d_[i]` to the user's host buffer; `copyImportanceSamplerToDevice` overwrites the mean with a (typically time-shifted) host sequence.

## Importance-sampling cost

Samples are drawn from $q=\mathcal N(\mu,\Sigma)$ while the control cost is defined w.r.t. the uncontrolled distribution $p=\mathcal N(0,\Sigma)$, $\Sigma=\mathrm{diag}(\sigma^2)$. With $C=\mathrm{diag}(c)$ (`control_cost_coeff`) the code computes (device and host variants are identical)

$$
\ell^{\text{IS}}_{t}(u)=\frac{\lambda\,(1-\alpha)}{2}\sum_{i=1}^{m}\frac{c_i\,\mu_i\,(\mu_i-2u_i)}{\sigma_i^2}
=\frac{\lambda(1-\alpha)}{2}\sum_i\frac{c_i\big[(u_i-\mu_i)^2-u_i^2\big]}{\sigma_i^2}
$$

> **In words:** a control-cost penalty from importance sampling: it is the log-likelihood ratio of the sample $u$ under "noise around the mean $\mu$" versus "noise around zero". Controls far from zero cost more, scaled by $\lambda$ (temperature), $c_i$ (per-control weight) and noise variance $\sigma_i^2$; $\alpha=1$ switches it off.

i.e. $\tfrac{\lambda(1-\alpha)}{2}\,\big(\|u-\mu\|^2_{C\Sigma^{-1}}-\|u\|^2_{C\Sigma^{-1}}\big)$, the (scaled) log-likelihood ratio $\log q(u)/p(u)$ — equivalent to the textbook $\lambda\,\mu^\top\Sigma^{-1}\delta u$-style terms up to terms independent of the noise. Mapping: $\lambda\to$`lambda`, $\alpha\to$`alpha`, $\mu\to$`control_means_d_[(d*T+t)*m]` (device) or `means_` (host), $\sigma\to$ `std_dev` (the **un-decayed** `params_.std_dev` row for `dist_idx`, time-specific if enabled), $u\to$`u` (the sample actually executed, i.e. after constraint clipping). For samples with `sample_index >= (1 - pure_noise_trajectories_percentage) * num_rollouts` $\mu$ is replaced by $0$ (making the term 0 there). `alpha = 1` disables the term (a convention used by controllers whose `alpha` hyper-parameter is "coeff to turn off likelihood cost"); `alpha = 0` keeps it. With the default `control_cost_coeff = 0` it contributes nothing.

Device implementation: parallelized over `threadIdx.y` via `mppi::p1::getParallel1DIndex<THREAD_Y>` — each y-thread accumulates a strided partial over the control dimensions and returns it; the calling kernel (`mppi_common.cu`) is responsible for combining the partials. It reads params from the shared-memory copy `theta_d` but reads $\mu$ from global `control_means_d_`.

### Feedback cost (RMPPI)

For a feedback-control correction $u_{fb}$ the sampler provides

$$
\ell^{\text{fb}}_t(u_{fb})=\frac{\lambda(1-\alpha)}{2}\sum_i\frac{c_i\,u_{fb,i}^2}{\sigma_{d,t,i}^2}
$$

> **In words:** a penalty on the size of the feedback correction $u_{fb}$: larger corrections cost more, relative to the noise variance, with the same $\lambda$, $\alpha$ and $c_i$ scaling as the likelihood-ratio cost.

via `computeFeedbackCost(u_fb, [theta_d,] t, distribution_idx, lambda, alpha)` (host Eigen and device overloads).

## Usage

```cpp
using DYN = Cartpole;                          // any dynamics
using SAMPLER = mppi::sampling_distributions::GaussianDistribution<DYN::DYN_PARAMS_T>;
SAMPLER::SAMPLING_PARAMS_T sp;
sp.num_rollouts = 2048; sp.num_timesteps = 100;
for (int i = 0; i < DYN::CONTROL_DIM; i++) { sp.std_dev[i] = 0.5f; sp.control_cost_coeff[i] = 1.0f; }
SAMPLER sampler(sp, stream);
// normally the controller calls sampler.GPUSetup(), generateSamples(...) etc.
```

Tests: `tests/sampling_distributions/gaussian_noise_tests.cu` (z-score checks of generated noise, mean update).

## Gotchas

* The `std_dev` default is 1 and the number of populated rows must cover `num_distributions`.
* `generateSamples` uses the raw shared-memory kernel; `rewrite_controls_block_dim` must keep $B_xB_yB_z\,m$ + mean/std tiles within the device shared-memory limit (the mean tile is $D\,T\,m$ floats, so large $T$ with large $D$ can exceed 48 KB).
* `std_dev_decay` affects sampling only; the likelihood cost uses the undecayed value.
