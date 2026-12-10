# Tutorial: Tuning $\lambda$, the Noise Std-Dev and the Number of Rollouts

Three numbers decide how well MPPI works on a given problem. This page explains what each does, how to *measure*
whether it is set well, and a short procedure for choosing them. It assumes you have a working controller (for example
the one from the [custom system tutorial](tutorial_custom_system.md)) and have read the plain-language overview in
[theory.md](theory.md#0-the-idea-in-plain-words).

**Source:** `include/mppi/core/mppi_common.cu`, `include/mppi/controllers/controller.cuh`,
`include/mppi/controllers/MPPI/mppi_controller.cu`, `include/mppi/sampling_distributions/gaussian/gaussian.cu`.
Numeric ranges below are **rules of thumb**, not guarantees from the library; always confirm on your system.

## 1. What each knob does

| Knob | Where it is set | Too small | Too large |
|---|---|---|---|
| **Temperature $\lambda$** | `lambda` constructor argument, `ControllerParams::lambda_`, `controller.setLambda()` | only the single best sample matters: the plan becomes noisy and follows lucky samples | all samples get nearly equal weight: the plan barely changes and ignores the cost |
| **Noise std-dev $\sigma$** | `sampler_params.std_dev[i]` (one per control), `controller.setSamplingParams()` | samples stay close to the current plan: slow adaptation, cannot escape a bad plan or reach a distant solution | most samples are bad or saturate the actuator limits: few useful samples, jittery controls |
| **Rollouts $K$** | template argument `NUM_ROLLOUTS` (compile time) | the weighted average is noisy because few samples carry weight | wasted GPU time and latency (and more device memory) without better plans |

They interact: $\lambda$ decides *how selective* the weighting is, $\sigma$ decides *how diverse* the candidates are,
and $K$ decides *how many* candidates you get to be selective about.

## 2. What to measure

The weight of sample $k$ is $w_k=\exp\!\big(-(S_k-\rho)/\lambda\big)$, where $S_k$ is its (horizon-averaged) cost and
$\rho$ the best cost in the batch. How many samples *effectively* contribute is the **effective sample size**

$$
\mathrm{ESS}=\frac{\left(\sum_k w_k\right)^2}{\sum_k w_k^2}\;\in[1,K]
$$

> **In words:** if one sample has all the weight, ESS $=1$; if all $K$ samples have equal weight, ESS $=K$. It is "how
> many equally-good samples your average is really made of". Everything in tuning is about keeping it healthy without
> making it so large that the weighting stops discriminating.

The controller does not print ESS, but it can be computed from numbers it already reports. After `computeControl()`:

```cpp
auto fe = controller.getFreeEnergyStatistics().real_sys;
float m   = fe.normalizerPercent;                        // mean weight = eta / K
float ew2 = fe.freeEnergyVariance / lambda + m * m;      // mean of w^2
float ess = NUM_ROLLOUTS * m * m / fmaxf(ew2, 1e-12f);   // effective sample size
std::cout << "ESS=" << ess << "  mean_w=" << m << "  baseline=" << controller.getBaselineCost() << std::endl;
```

This uses `normalizerPercent` $=\eta/K=\bar w$ and `freeEnergyVariance` $=\lambda(\overline{w^2}-\bar w^2)$ (both set by
`computeFreeEnergy`, see [theory.md](theory.md#5-diagnostics-free-energy-estimate)), so that

$$
\mathrm{ESS}=\frac{K\,\bar w^{2}}{\overline{w^2}},\qquad \overline{w^2}=\frac{\texttt{freeEnergyVariance}}{\lambda}+\bar w^{2}
$$

> **In words:** the same ESS formula rewritten with the average weight $\bar w$ and the average squared weight
> $\overline{w^2}$ that the library already computes. The statistics come from the last optimisation iteration.

Also watch:

- **`getBaselineCost()`** — the best sample's cost. In a good tuning it falls as the system approaches the goal.
- **Closed-loop total cost** over a fixed test scenario, averaged over several runs (sampling is random). This is the
  real objective; ESS is only a diagnostic.
- **Wall-clock time of `computeControl()`** — it blocks until the GPU finishes, so a `std::chrono` timer around it is
  accurate. It must be well below your control period.

| Observation | Meaning |
|---|---|
| ESS $\approx1$–$3$, `normalizerPercent` $\approx1/K$ | weights collapsed onto one or two samples: $\lambda$ too small, $\sigma$ too large, or $K$ too small |
| ESS $\approx K$, `normalizerPercent` $\approx1$ | weights are all $\approx1$: $\lambda$ is large compared with the cost differences between samples, or $\sigma$ is so small that the samples are nearly identical |

## 3. Procedure

```mermaid
flowchart TD
    A["1. Fix the cost scale<br/>and a test scenario"] --> B["2. Choose sigma from the<br/>control range"]
    B --> C["3. Choose lambda from the<br/>spread of sample costs"]
    C --> D{"ESS healthy and<br/>closed-loop cost good?"}
    D -- "ESS too low" --> E["raise lambda, lower sigma,<br/>or raise K"]
    D -- "ESS near K / no progress" --> F["lower lambda, or raise sigma"]
    E --> D
    F --> D
    D -- "yes" --> G["4. Reduce K until<br/>latency fits, re-check ESS"]
```

### Step 1 — fix the cost scale first

MPPI only compares costs through $(S_k-\rho)/\lambda$, so multiplying every cost coefficient by $c$ is *exactly*
equivalent to multiplying $\lambda$ by $c$. Decide your cost terms' relative sizes first and treat $\lambda$ as the
single knob that sets the overall scale. Remember the stored cost is **averaged over the horizon**
([theory.md](theory.md#3-what-one-rollout-computes)), so $\lambda$ is on the scale of a typical *per-step* cost, and
changing the horizon length does not by itself require retuning $\lambda$.

One caveat: if the Gaussian sampler's `control_cost_coeff` is non-zero (it defaults to 0) the importance-sampling term
is $\tfrac12\lambda(1-\alpha)\sum_i c_i\mu_i(\mu_i-2u_i)/\sigma_i^2$, which is proportional to $\lambda$. In the
exponent $-S/\lambda$ the state cost therefore shrinks as $\lambda$ grows while this term stays fixed, so raising
$\lambda$ alone makes the control-effort term relatively *more* important. Setting $\alpha=1$ removes it.

### Step 2 — choose $\sigma$ from the control range

$\sigma$ is in the units of the control, per control channel (`std_dev[i]`). Start at roughly **10–30 % of the usable
control range** of that channel (a range such as `model.control_rngs_[i]` $=[-3,3]$ suggests $\sigma\approx0.6$–$1.8$).
Things that follow from how the sampler works (`GaussianDistribution`):

- Sample $v=\mu+\sigma\,\epsilon$ is clamped by `enforceConstraints` inside the rollout, and the *clamped* control is
  what is averaged. A $\sigma$ much larger than the range gives mostly saturated, bang-bang samples.
- Sample 0 is always the noise-free plan $\mu$, and the first `optimization_stride` steps of every sample are noise-free.
- The last `pure_noise_trajectories_percentage` of the samples (default $1\,\%$) are zero-mean ($v=\sigma\epsilon$),
  which lets the optimiser jump away from the current plan.
- With several optimisation passes per call (`max_iter`/`num_iters_`), the noise shrinks each pass by
  `std_dev_decay` (default 1, i.e. no decay): iteration $i$ uses $\sigma\cdot\texttt{std\_dev\_decay}^{\,i}$.
- Different channels can have very different ranges; set each `std_dev[i]` separately.

White noise makes the residual jitter of the averaged control roughly

$$
\sigma_{\text{jitter}}\;\approx\;\frac{\sigma}{\sqrt{\mathrm{ESS}}}
$$

> **In words:** averaging ESS independent random perturbations reduces their size by $\sqrt{\mathrm{ESS}}$. A larger
> $\sigma$ or a smaller ESS gives a noisier control; this is an approximation, because the weights depend on the noise.

If the controls stay jittery even with a healthy ESS, use a temporally correlated sampler
([colored noise, smooth-MPPI](sampling_distributions/README.md)) instead of reducing $\sigma$ further.

### Step 3 — choose $\lambda$ from the sample costs

Look at how far the sample costs spread above the best one, $S_k-\rho$. A weight falls to $e^{-1}\approx0.37$ at
$S_k-\rho=\lambda$ and to $e^{-3}\approx0.05$ at $3\lambda$. Choose $\lambda$ so that a useful fraction of the samples
(not one, not all) lies within a few $\lambda$ of the best. A practical loop:

1. Start with $\lambda$ equal to a typical *difference* between a good and an average sample cost (print
   `getBaselineCost()` and the cost of a few samples, or begin near the per-step cost scale of your cost function).
2. Read the ESS (Section 2). Raise $\lambda$ if it is $\lesssim$ a few samples, lower it if it is $\approx K$.
3. Confirm with the closed-loop cost; the best $\lambda$ for ESS is not always the best for performance.

A usable ESS target is **tens of samples or more** (the exact number depends on $K$ and the problem); single digits
usually means noisy control, and values near $K$ mean the plan barely adapts.

### Step 4 — choose the number of rollouts $K$

More rollouts raise the ESS roughly in proportion (for fixed $\lambda$ and $\sigma$) and reduce the Monte-Carlo noise
of the average, at the price of GPU time and memory:

- **Latency:** time `computeControl()` for a few values of $K$. Runtime grows with $K$ once the GPU is saturated; below
  that point extra rollouts are nearly free. Pick the largest $K$ that fits your control period with margin.
- **Memory:** device buffers scale like $K\cdot T_{\max}\cdot(\texttt{OUTPUT\_DIM}+\texttt{CONTROL\_DIM})$ floats (rollout
  outputs plus control samples, more for Tube/RMPPI with two systems).
- **Block shape:** the launch grid is rounded up (`int_ceil(K, block.x)`), so $K$ need not be a multiple of
  `dynamics_rollout_dim_.x`, but multiples avoid idle threads. The controller benchmarks the fused versus split
  rollout kernels at construction (`getNumKernelEvaluations()` runs each), so retime after changing $K$ or block sizes.
- **Alternative to more rollouts:** a second optimisation pass (`max_iter` $=2$) reuses the improved mean, but it
  doubles the latency; raise $K$ first if the budget allows.

$K$ is a compile-time template argument, so a sweep needs a function templated on it.

## 4. A small sweep harness

Run the same scenario for several settings and compare the **cumulative cost**, averaged over a few repetitions. For
$\lambda$ and $\sigma$ no recompilation is needed:

```cpp
template <class CONTROLLER, class DYN, class COST>
float runEpisode(CONTROLLER& controller, DYN& model, COST& cost, float dt, int steps)
{
  controller.updateImportanceSampler(CONTROLLER::control_trajectory::Zero());  // forget the old plan
  typename DYN::state_array x = model.getZeroState(), x_next, xdot;
  typename DYN::output_array y;
  float total = 0.0f;
  int crash = 0;
  for (int t = 0; t < steps; ++t)
  {
    controller.computeControl(x, 1);
    typename DYN::control_array u = controller.getControlSeq().col(0);
    model.enforceConstraints(x, u);
    model.step(x, x_next, xdot, u, y, t, dt);
    total += cost.computeRunningCost(y, u, t, &crash);
    x = x_next;
    controller.slideControlSequence(1);
  }
  return total;
}

// Usage, e.g. with the objects from the custom-system tutorial:
for (float lambda : { 0.1f, 0.3f, 1.0f, 3.0f, 10.0f })
{
  for (float sigma : { 0.3f, 0.6f, 1.2f })
  {
    controller.setLambda(lambda);
    auto sp = controller.getSamplingParams();
    for (int i = 0; i < DYN::CONTROL_DIM; i++) { sp.std_dev[i] = sigma; }
    controller.setSamplingParams(sp);

    float mean_cost = 0.0f;
    const int repeats = 5;
    for (int r = 0; r < repeats; ++r) { mean_cost += runEpisode(controller, model, cost, dt, 200) / repeats; }
    std::cout << "lambda=" << lambda << " sigma=" << sigma << " cost=" << mean_cost << std::endl;
  }
}
```

(The code follows the API used by the bundled examples and was not compiled by the doc authors.) Use a log-spaced grid
for $\lambda$ and $\sigma$ because their effects are multiplicative. For $K$, instantiate the controller type with
several `NUM_ROLLOUTS` constants (e.g. a function `template <int K> void sweep()` called for $256, 512, 1024, 2048,
4096$) and add a timer around `computeControl()`.

## 5. Quick troubleshooting

| Symptom | Most likely fix |
|---|---|
| Control is noisy / jittery, ESS low | raise $\lambda$, lower $\sigma$, raise $K$, or use a smooth/colored sampler |
| System ignores the goal or moves sluggishly, ESS $\approx K$ | lower $\lambda$; raise $\sigma$ so the samples actually differ |
| Gets stuck behind an obstacle / local minimum | raise $\sigma$ (and keep the 1 % pure-noise samples), raise $K$, lengthen the horizon |
| Works in simulation, too slow on the robot | lower $K$ (re-check ESS), shorten the horizon, check kernel choice and block sizes |
| Behaviour changes when you change the horizon | costs are horizon-averaged; if you also changed the cost scale, retune $\lambda$ |
| Same settings give different results each run | sampling is random; average several runs and compare means, not single runs |

See also: [debugging and visualisation](tutorial_debugging_visualization.md), [choosing a controller](tutorial_choosing_controller.md), [controllers](controllers/README.md) (variants with extra parameters),
[sampling distributions](sampling_distributions/README.md) (all noise parameters), and [core](core/README.md) (kernel
timing and block shapes).
