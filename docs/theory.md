# MPPI Theory and How the Library Implements It

This page summarises the mathematics of Model Predictive Path Integral (MPPI) control and ties every
formula to the code that evaluates it. Variant-specific details (Tube-MPPI, Robust MPPI, colored noise, …)
are in the per-component pages linked from the end of each section.

**Source (implementation references):** `include/mppi/core/mppi_common.cu`,
`include/mppi/controllers/controller.cuh`, `include/mppi/controllers/MPPI/mppi_controller.cu`,
`include/mppi/sampling_distributions/gaussian/gaussian.cu`.

## 0. The idea in plain words

MPPI plans by **trial and error at massive scale**: guess many slightly different control sequences (e.g. thousands of
steering/throttle plans), simulate each one with a model of the system, score each with a cost function, then build the
next plan as a *weighted average* of the guesses in which cheap plans count much more than expensive ones. Apply the
first control, move one step forward in time, and repeat. No gradients are needed, so any model or cost (even
non-smooth ones) works, and the thousands of simulations run in parallel on a GPU.

| Symbol | Meaning | In the code |
|---|---|---|
| $x$ | state of the system (position, velocity, ...) | `DYN_T::STATE_DIM` entries |
| $u$ | control / action (steering, thrust, ...) | `DYN_T::CONTROL_DIM` entries |
| $y$ | output: the part of the state the cost looks at | `DYN_T::OUTPUT_DIM` entries |
| $T$ | number of time steps planned ahead (horizon) | `num_timesteps_` |
| $K$ | number of random guesses (rollouts) per update | `NUM_ROLLOUTS` |
| $\bar u$ | current best guess ("nominal") control sequence | `Controller::control_` |
| $\epsilon$ | random perturbation added to the nominal controls | sampler output |
| $S_k$ | total cost of guess number $k$ (lower is better) | `trajectory_costs_d_` |
| $\lambda$ | temperature: how strongly cheap guesses are favoured | `lambda_` |
| $w_k,\ \eta$ | weight of guess $k$, and the sum of all weights | `normExpKernel` output, `getNormalizerCost()` |

See also the [glossary](glossary.md).

## 1. Problem statement

The system is a discrete-time model

$$
x_{t+1} = F(x_t, u_t), \qquad y_{t+1} = h(x_{t+1}), \qquad t = 0,\dots,T-1
$$

> **In words:** the next state $x_{t+1}$ follows from the current state and control through the dynamics $F$, and the
> output $y_{t+1}$ (what the cost can "see") is read off the new state; this repeats for each of the $T$ steps.

where $x\in\mathbb{R}^{n}$ is the **state** (`DYN_T::STATE_DIM`), $u\in\mathbb{R}^{m}$ the **control**
(`DYN_T::CONTROL_DIM`) and $y$ the **output** (`DYN_T::OUTPUT_DIM`) that the cost function sees. In the library
$F$ is `Dynamics::step()` (state derivative + `updateState`, Euler by default) and $y$ is produced by
`Dynamics::stateToOutput()`/`step()`; see [dynamics](dynamics/README.md).

Given the current state $x_0$ and a control sequence $U=(u_0,\dots,u_{T-1})$ the trajectory cost is

$$
S(x_0, U) = \phi(y_T) + \sum_{t=0}^{T-1} q(y_t, u_t, t)
$$

> **In words:** the cost of a plan is the sum of a *running cost* $q$ paid at every step (e.g. distance from the goal,
> effort) plus a *terminal cost* $\phi$ for where the plan ends up. Lower total is better.

with running cost $q$ (`Cost::computeRunningCost`) and terminal cost $\phi$ (`Cost::terminalCost`),
see [cost functions](cost_functions/README.md). The control problem is $\min_U \mathbb{E}[S]$.

## 2. Sampling-based stochastic optimal control

MPPI perturbs a nominal sequence $\bar U$ with noise,

$$
v_t = \bar u_t + \epsilon_t, \qquad \epsilon_t\sim\mathcal{N}(0,\Sigma)
$$

> **In words:** to try something new, add random noise $\epsilon_t$ (a Gaussian "wobble" with covariance $\Sigma$) to
> the nominal control at every step. Each of the $K$ guesses gets its own independent noise sequence.

(in the code `epsilon` is drawn by a [sampling distribution](sampling_distributions/README.md); Gaussian white
noise is only the default — colored, smoothed, piecewise-linear and normal-log-normal noise are also provided).
$K$ rollouts are simulated in parallel (`NUM_ROLLOUTS` $=K$).

### Free energy and the optimal distribution

With temperature $\lambda>0$, the free energy of the system under the sampling distribution $\mathbb{P}$ is

$$
\mathcal{F}(S) = -\lambda \log \mathbb{E}_{\mathbb{P}}\!\left[\exp\!\left(-\tfrac{1}{\lambda}S\right)\right].
$$

> **In words:** a "soft minimum" of the cost. As $\lambda\to0$ it becomes the smallest cost among the random plans; for
> large $\lambda$ it becomes their average cost. The $\exp$ makes cheap plans dominate the expectation.

The optimal (cost-tilted) distribution $\mathbb{Q}^*$ satisfies

$$
\frac{d\mathbb{Q}^*}{d\mathbb{P}}(V) = \frac{1}{\eta}\exp\!\left(-\tfrac{1}{\lambda}S(V)\right),
\qquad \eta=\mathbb{E}_{\mathbb{P}}\!\left[\exp\!\left(-\tfrac{1}{\lambda}S\right)\right].
$$

> **In words:** the ideal distribution over plans re-weights the original one by $\exp(-S/\lambda)$: a plan with a
> higher cost becomes exponentially less likely. $\eta$ just rescales so the probabilities add up to 1.

Because we cannot sample from $\mathbb{Q}^*$, we sample from a proposal $\mathbb{Q}$ (Gaussian around the current
nominal $\bar U$) and reweight with the likelihood ratio $d\mathbb{P}/d\mathbb{Q}$. For Gaussian noise this ratio
contributes an additional per-step cost that depends on the sampled control and the mean. In the code this term is
`SamplingDistribution::computeLikelihoodRatioCost()` and it is added to the running cost in every rollout kernel
(see [Section 3](#3-what-one-rollout-computes)).

### Importance-sampled update

With weights $w_k \propto \exp(-\frac1\lambda (S_k-\rho))$ the new nominal sequence is the weighted average of the
sampled controls:

$$
\bar u_t^{\text{new}} = \sum_{k=1}^{K} \frac{w_k}{\eta}\, v^{(k)}_t,\qquad
\eta = \sum_{k=1}^{K} w_k .
$$

> **In words:** the new control at time $t$ is the weighted average of what all $K$ guesses did at time $t$. Guesses
> with larger $w_k$ (cheaper plans) pull the average towards them; $\eta$ divides so the weights sum to 1.

(Equivalent to the textbook form $\bar u_t + \sum_k \frac{w_k}{\eta}\epsilon^{(k)}_t$ when $v=\bar u+\epsilon$.)
The library's `weightedReductionKernel` literally computes $\sum_k (w_k/\eta) v^{(k)}_t$ over the sampled control
buffer, see [`core/mppi_common.md`](core/mppi_common.md).

### Numerical stabilisation: baseline

Subtracting the minimum sample cost $\rho=\min_k S_k$ leaves the weights unchanged after normalisation but prevents
`expf` underflow:

$$
w_k = \exp\!\left(-\frac{S_k-\rho}{\lambda}\right)\in(0,1],\qquad \rho=\min_k S_k
$$

> **In words:** subtract the best (lowest) cost $\rho$ before exponentiating, so the best guess always gets weight 1
> and a guess that is $\lambda$ worse gets $e^{-1}\approx0.37$, $2\lambda$ worse $\approx0.14$. This avoids numerical
> underflow and does not change the final normalised weights.

- $\rho$ is the *baseline* (`Controller::getBaselineCost()`, `computeBaselineCost`, `computeBestIndex`).
- $\eta$ is the *normalizer* (`Controller::getNormalizerCost()`, `computeNormalizer`).
- The exponential is `normExpTransform` run by `normExpKernel` (`launchNormExpKernel`, argument `lambda_inv`
  $=1/\lambda$).

## 3. What one rollout computes

For each sample $k$ the rollout kernels (`rolloutKernel`, or `rolloutDynamicsKernel` + `rolloutCostKernel` for the
split variant) evaluate

$$
\tilde S_k=\frac{1}{T}\left[\;\sum_{t=0}^{T-1}\Big(q(y^{(k)}_t,u^{(k)}_t,t)
+ \ell_{\text{LR}}(u^{(k)}_t,\bar u_t;\lambda,\alpha)\Big) + \phi(y^{(k)}_T)\right]
$$

> **In words:** the cost the GPU actually stores for sample $k$: running cost $q$ plus the importance-sampling penalty
> $\ell_\text{LR}$ at each step, plus the terminal cost $\phi$, all divided by $T$ (an average per step, not a sum).
> Because of the $1/T$, $\lambda$ should be chosen relative to an *average* step cost.

> **Implementation note.** The running cost sum *and* the terminal cost are divided by `num_timesteps` before being
> written to `trajectory_costs_d` (`computeAndSaveCost` writes
> `running_cost/num_timesteps + terminalCost/num_timesteps`, where the kernels pass `running_cost[0]/num_timesteps`).
> The costs the controller sees — and therefore the scale at which $\lambda$ acts — are horizon-averaged
> costs, not raw sums. Keep this in mind when tuning $\lambda$ or comparing `getBaselineCost()` values across
> horizon lengths.

The likelihood-ratio term for the Gaussian sampler (host version in `GaussianDistribution::computeLikelihoodRatioCost`)
is

$$
\ell_{\text{LR}} = \frac{\lambda(1-\alpha)}{2}\sum_{i=1}^{m} c_i\,\frac{\mu_i(\mu_i-2u_i)}{\sigma_i^{2}}
$$

> **In words:** a correction for the fact that we sample around the current mean $\mu$ instead of the "natural"
> distribution: samples far from $\mu$ (large $|u-\mu|/\sigma$) are charged a bit differently so the weighted average
> stays unbiased. $c_i$ switches/scales it per control channel; $\alpha=1$ turns it off.

where $\mu$ is the current mean (nominal control, `control_means_d_`), $u$ the sampled control, $\sigma_i$ the
per-dimension standard deviation (`std_dev`) and $c_i$ the `control_cost_coeff`. The parameter $\alpha\in[0,1]$
(`ControllerParams::alpha_`) interpolates between pure importance weighting ($\alpha=0$) and ignoring the control
cost ($\alpha=1$). Note that `control_cost_coeff` defaults to $0$ in the Gaussian sampler's params, so this term
contributes nothing until you set it. See [`sampling_distributions/gaussian.md`](sampling_distributions/gaussian.md).

```mermaid
flowchart TD
    A["x0, nominal controls U_bar"] --> B["sampler: generate K noise sequences<br/>v_k = U_bar + eps_k"]
    B --> C["rollout kernel(s): simulate x, y with F, h<br/>accumulate q + likelihood-ratio cost"]
    C --> D["S_k (horizon averaged) -> trajectory_costs_d"]
    D --> E["baseline rho = min S_k"]
    E --> F["weights w_k = exp(-(S_k - rho)/lambda)"]
    F --> G["normalizer eta = sum w_k"]
    G --> H["weighted reduction: U_new = sum (w_k/eta) v_k"]
    H --> I["smooth, enforce constraints, output u_0"]
    I --> J["slide sequence by one step, repeat"]
```

## 4. Tsallis ("generalised") weighting

`ColoredMPPIController` (and the legacy, currently non-compiling `PrimitivesController`) can replace the exponential by a Tsallis (q-exponential-like)
kernel (`TsallisKernel`, `TsallisTransform`). With $\Delta_k=S_k-\rho$, threshold $\gamma$ and exponent $r$:

$$
w_k=\begin{cases}
\left(1-\dfrac{\Delta_k}{\gamma}\right)^{\frac{1}{r-1}} & \Delta_k<\gamma\\[6pt]
0 & \text{otherwise.}
\end{cases}
$$

> **In words:** subtract the best cost, then give each plan weight $(1-\Delta/\gamma)^{1/(r-1)}$: the weight falls to 0
> as $\Delta$ approaches the cutoff $\gamma$, and plans worse than $\gamma$ get exactly 0 weight (they are ignored).

This gives compact support: samples with $\Delta_k\ge\gamma$ are discarded exactly, while the exponential weight never
vanishes. As $r\to1$ the kernel approaches the exponential. See
[controllers](controllers/README.md) and [shaping functions](cost_functions/shaping_functions.md).

## 5. Diagnostics: free-energy estimate

After each optimisation iteration the controller records (struct `freeEnergyEstimate` in
`include/mppi/controllers/controller.cuh`, filled by `mppi::kernels::computeFreeEnergy`):

$$
\hat{\mathcal F} = \rho - \lambda\log\!\Big(\tfrac1K\sum_k w_k\Big),\qquad
\widehat{\operatorname{Var}} = \lambda\Big(\tfrac1K\sum_k w_k^{2}-\big(\tfrac1K\sum_k w_k\big)^2\Big)
$$

> **In words:** health indicators of one update. $\hat{\mathcal F}$ is the soft-minimum cost of the batch (the same
> "free energy" as above, computed from the samples); the variance says how much the weights fluctuate. If few samples
> carry most of the weight, the estimate is noisy and you should add rollouts or raise $\lambda$.

plus `normalizerPercent` $=\eta/K$ (an effective-sample-size proxy: values near 0 mean few samples carry weight) and
`increase` (current baseline minus previous baseline). The "modified variance" term is computed in code as
$\lambda(\omega+\tfrac12\omega^2)$ with $\omega=\widehat{\operatorname{Var}}/(\bar w\sqrt{K})$; the source marks the
motivation of this term as unresolved (`TODO`).

## 6. Receding horizon operation

After `computeControl()` the caller applies $u_0$ (possibly plus feedback), advances time by $\Delta t$, and calls
`slideControlSequence(steps)`, which shifts the nominal sequence left and fills the tail:

$$
\bar u_i \leftarrow \bar u_{\min(i+s,\,T-1)},\qquad
\bar u_i \leftarrow u_{\text{zero}} + \mathrm{diag}(\kappa)\,(\bar u_{T-1}-u_{\text{zero}})\ \text{ for } i+s>T-1,
$$

> **In words:** after applying one control, shift the plan one step to the left so the old step 2 becomes the new
> step 1 (so the next optimisation starts from a good guess). The newly exposed tail steps repeat the last control,
> pulled towards a safe "zero" control by the factor $\kappa$ (0 = fully zero, 1 = keep the last control).

with $\kappa=$ `slide_control_scale_` (`ControllerParams`) and $u_{\text{zero}}$ the dynamics' `zero_control_`.

### Savitzky–Golay smoothing

The vanilla controller smooths the optimised sequence once per `computeControl()` call, after all optimisation iterations (`smoothControlTrajectoryHelper`), with the
5-point quadratic Savitzky–Golay filter

$$
\bar u_t \leftarrow \tfrac{1}{35}\left(-3\,\bar u_{t-2}+12\,\bar u_{t-1}+17\,\bar u_{t}+12\,\bar u_{t+1}-3\,\bar u_{t+2}\right)
$$

> **In words:** low-pass filter: each control becomes a weighted average of itself and its two neighbours on each side
> (centre weight $17/35$, outer weights negative to keep the curve's shape). This removes jitter caused by random
> sampling while preserving smooth trends.

where the two samples before $t=0$ come from the stored `control_history_` (the last two applied controls) and the
two samples after $t=T-1$ repeat the final control.

## 7. Ancillary feedback and robust variants

| Variant | Idea | Where |
|---|---|---|
| Vanilla MPPI | Single nominal system, open-loop control $\bar u_0$ | [`mppi_controller.md`](controllers/mppi_controller.md) |
| Colored MPPI | Temporally correlated noise by default, optional Tsallis weights (`gamma`, `r`), optional state leash | [`colored_mppi_controller.md`](controllers/colored_mppi_controller.md) |
| Tube-MPPI | Two systems rolled out together (actual and nominal), each with its own sampler distribution; the nominal plan is re-anchored to the actual system only when the actual system is clearly better (`nominal_threshold_`); DDP feedback $u=\bar u+K(x-\bar x)$ keeps the real system in a tube around the nominal | [`tube_mppi_controller.md`](controllers/tube_mppi_controller.md) |
| Robust MPPI (RMPPI) | Nominal and real (with feedback inside the rollout kernel) systems optimised jointly; the nominal start state is chosen by a line search over candidate states using a free-energy cost-to-go test against `value_function_threshold_` | [`robust_mppi_controller.md`](controllers/robust_mppi_controller.md) |
| Primitives | Legacy variant with piecewise-linear "primitive" noise; not ported to the current `Controller` base | [`primitives_controller.md`](controllers/primitives_controller.md) |

The ancillary feedback law common to Tube-MPPI and RMPPI is

$$
u_t = \bar u_t + K_t\,(x_t-\bar x_t),
$$

> **In words:** the actual command is the planned (nominal) control plus a correction proportional to how far the real
> state $x_t$ has drifted from the planned state $\bar x_t$; the gain matrix $K_t$ sets how strongly it corrects.

with gains $K_t$ from an iLQR/DDP backward pass on the linearised nominal system (see
[feedback controllers](feedback_controllers/README.md)).

## 8. References

- G. Williams et al., *Information theoretic MPC for model-based reinforcement learning* (ICRA 2017) and
  *Information-theoretic model predictive control: theory and applications to autonomous driving* (T-RO 2018).
- B. Vlahov, J. Gibson, M. Gandhi, E. A. Theodorou, *MPPI-Generic: A CUDA Library for Stochastic Trajectory
  Optimization*, [arXiv:2409.07563](https://arxiv.org/abs/2409.07563).
- Colored-noise exploration: Pinneri et al., *Sample-efficient cross-entropy method for real-time planning* (CoRL 2020).
