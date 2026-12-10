# Sampling Distributions

Sampling distributions generate the $N$ noisy control sequences ("rollouts") that MPPI evaluates, store them in GPU memory, hand them to the rollout kernels, compute the importance-sampling (likelihood-ratio) cost term, and update the nominal control sequence from the trajectory weights. Every controller is templated on a `SAMPLING_T` from this folder.

**Source:** `include/mppi/sampling_distributions/` (all sub-folders: `sampling_distribution.cuh/.cu`, `gaussian/`, `colored_noise/`, `smooth-MPPI/`, `nln/`, `piecewise_linear/`)

## Pages

| Page | Source | Summary |
|---|---|---|
| [sampling_distribution_base.md](sampling_distribution_base.md) | `sampling_distribution.cuh/.cu` | CRTP base class `SamplingDistribution`, `SamplingParams`, memory layout, device accessors, how to write a new sampler |
| [gaussian.md](gaussian.md) | `gaussian/gaussian.cuh/.cu` | `GaussianDistribution`, `GaussianParams`, time-varying std-dev, likelihood/feedback cost, `setGaussianControls` kernel |
| [colored_noise.md](colored_noise.md) | `colored_noise/colored_noise.cuh/.cu` | Power-law ($1/f^\beta$) noise through cuFFT |
| [smooth_mppi.md](smooth_mppi.md) | `smooth-MPPI/smooth-MPPI.cuh/.cu` | Smooth-MPPI: sample action *derivatives* and integrate |
| [nln.md](nln.md) | `nln/nln.cuh/.cu` | Normal-log-normal noise |
| [piecewise_linear_noise.md](piecewise_linear_noise.md) | `piecewise_linear/piecewise_linear_noise.cuh` | Free function `piecewise_linear_noise` used by the Primitives controller (not a `SamplingDistribution`) |

## Class hierarchy

```mermaid
classDiagram
    class Managed
    class SamplingDistribution~CLASS_T, PARAMS_TEMPLATE, DYN_PARAMS_T~ {
        <<CRTP base>>
        +generateSamples()
        +updateDistributionParamsFromDevice()*
        +readControlSample()
        +computeLikelihoodRatioCost()
        +computeFeedbackCost()
    }
    class GaussianDistributionImpl
    class GaussianDistribution
    class ColoredNoiseDistributionImpl
    class ColoredNoiseDistribution
    class SmoothMPPIDistributionImpl
    class SmoothMPPIDistribution
    class NLNDistributionImpl
    class NLNDistribution
    Managed <|-- SamplingDistribution
    SamplingDistribution <|-- GaussianDistributionImpl
    GaussianDistributionImpl <|-- GaussianDistribution
    GaussianDistributionImpl <|-- ColoredNoiseDistributionImpl
    ColoredNoiseDistributionImpl <|-- ColoredNoiseDistribution
    GaussianDistributionImpl <|-- SmoothMPPIDistributionImpl
    SmoothMPPIDistributionImpl <|-- SmoothMPPIDistribution
    GaussianDistributionImpl <|-- NLNDistributionImpl
    NLNDistributionImpl <|-- NLNDistribution
```

Params hierarchy: `SamplingParams<C>` $\to$ `GaussianParamsImpl<C, MAX_DIST>` $\to$ `ColoredNoiseParamsImpl`, `SmoothMPPIParamsImpl` (and `GaussianTimeVaryingStdDevParams`). `NLNDistribution` reuses `GaussianParams`.

## Where a sampler is used in one MPPI iteration

```mermaid
flowchart TD
    A["controller.computeControl"] --> B["sampler.generateSamples(stride, iter, gen)"]
    B --> C["rollout kernel: initializeDistributions -> theta_d in shared mem"]
    C --> D["per timestep: readControlSample -> u"]
    D --> E["enforce control constraints, writeControlSample"]
    E --> F["dynamics step + running cost + computeLikelihoodRatioCost"]
    F --> G["trajectory costs -> weights w_k and normalizer"]
    G --> H["sampler.updateDistributionParamsFromDevice(w, normalizer, dist_idx)"]
    H --> I["sampler.setHostOptimalControlSequence(u*)"]
    I --> J["controller: time shift, copyImportanceSamplerToDevice"]
    J --> B
```

The device-side kernels live in `include/mppi/core/mppi_common.cu` (see [../core/README.md](../core/README.md)).

## Notation used in this folder

| Symbol | Code |
|---|---|
| $K$ | `num_rollouts` (`NUM_ROLLOUTS`) |
| $T$ | `num_timesteps` |
| $m$ | `CONTROL_DIM` |
| $D$ | `num_distributions` |
| $\mu_{d,t}\in\mathbb{R}^m$ | `control_means_d_[(d*T + t)*m ..]` (nominal / mean sequence) |
| $\sigma_{d,t,i}$ | `std_dev[...]` times `std_dev_decay^iteration_num` |
| $c_i$ | `control_cost_coeff[i]` |
| $\lambda$, $\alpha$ | `lambda`, `alpha` args of `computeLikelihoodRatioCost` |
