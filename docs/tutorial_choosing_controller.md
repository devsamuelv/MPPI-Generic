# Tutorial: Choosing a Controller (Vanilla, Colored, Tube, RMPPI)

The library ships several controller classes that share one base class and the same four components (dynamics, cost,
sampler, feedback). They differ in *what extra problem they solve* and *what they ask of you*. This page is a decision
guide; the full algorithm of each is in [controllers/](controllers/README.md).

**Source:** `include/mppi/controllers/{MPPI,ColoredMPPI,Tube-MPPI,R-MPPI}/`, `examples/`, `tests/controllers/`.
The repository has functional tests for Vanilla, Tube and RMPPI (`tests/controllers/`) and only kernel-level coverage
for Colored, and **no benchmark comparing them**, so the guidance below follows from what each controller does, not
from measured results on your system.

## 1. The short answer

**Start with `VanillaMPPIController`.** Move to another controller only when you can name the specific problem it
fixes:

| Your problem | Use |
|---|---|
| Nothing special; the model is decent and you re-plan fast | **Vanilla** |
| The controls look jittery | still **Vanilla**, but give it a smoother sampler (colored noise, smooth-MPPI) |
| You want cross-entropy-style elite weighting (hard cutoff) or to damp a noisy state estimate | **Colored** (Tsallis weights, state leash) |
| Disturbances or model error push the real system off the plan, and a tracking feedback law should pull it back | **Tube** |
| Same, and you can give a cost-to-go threshold so the plan accounts for how well the real system can follow it | **RMPPI** |

```mermaid
flowchart TD
    A["New problem"] --> B{"Does the real system drift away<br/>from the plan (model error,<br/>disturbances) badly enough to hurt?"}
    B -- no --> C{"Need Tsallis weights or<br/>a state leash?"}
    C -- no --> V["Vanilla<br/>(+ colored or smooth sampler<br/>if controls are jittery)"]
    C -- yes --> CO["Colored"]
    B -- yes --> D{"Can you pick a cost-to-go<br/>threshold in cost units and<br/>afford extra evaluation rollouts?"}
    D -- no --> T["Tube"]
    D -- yes --> R["RMPPI"]
```

A useful rule: **Vanilla accepts any sampling distribution** (`SAMPLING_T`, default Gaussian). Temporally smooth noise
therefore does *not* require the Colored controller. `examples/double_integrator_example.cu` runs
`VanillaMPPIController` with `ColoredNoiseDistribution` by switching one type alias.

## 2. Side-by-side

| | Vanilla | Colored | Tube | RMPPI |
|---|---|---|---|---|
| **Idea** | plain sampled optimisation | vanilla + Tsallis weights + leash | nominal plan + actual system + tracking feedback | nominal plan optimised *knowing* the real system tracks it with feedback |
| **Systems rolled out** | 1 | 1 | 2 (nominal and actual) | 2 (nominal and real), plus candidate evaluation |
| **Cost** | $1\times$ | $\approx1\times$ | $\approx2\times$ rollouts | $\approx2\times$ rollouts plus extra evaluation rollouts |
| **Feedback controller** | required by the template, unused unless you call it | same | **required and used** (DDP) | **required and used inside the kernels** (DDP) |
| **Sampler** | any | default `ColoredNoiseDistribution`; colored-noise setters need it | needs two distributions (default Gaussian supports it) | needs two distributions |
| **Extra tuning** | none | `gamma`, `r` (Tsallis), leash lengths | `nominal_threshold_` | `value_function_threshold_`, number of candidates, evaluation block sizes |
| **Your loop** | `computeControl` → apply → `slide` | same | `computeControl` → `computeFeedback` → apply nominal + feedback → `slide` | `updateImportanceSamplingControl` → `computeControl` → apply nominal + feedback (no `slide`) |
| **Maturity** | used by examples and tests | no dedicated controller test or example (only referenced in `controller_kernel_testing.cu`) | has tests (`tube_mppi_test.cu`) | has tests (`rmppi_test.cu`) |

A fifth class, `PrimitivesController`, is legacy and does not compile against the current base class; do not use it
(see [known_issues.md](known_issues.md)).

## 3. What each one asks of you

### Vanilla

Nothing beyond the [custom system tutorial](tutorial_custom_system.md). Tune $\lambda$, the noise std-dev and the number
of rollouts with the [tuning tutorial](tutorial_tuning.md).

```cpp
controller.computeControl(x, 1);
u = controller.getControlSeq().col(0);
// apply u
controller.slideControlSequence(1);
```

### Colored

Same loop and constructor shape as Vanilla. Use it when you want the extra weighting or the leash:

```cpp
using SAMPLER = mppi::sampling_distributions::ColoredNoiseDistribution<DYN::DYN_PARAMS_T>;
ColoredMPPIController<DYN, COST, FB, T, K, SAMPLER> ctrl(&model, &cost, &fb, &sampler, dt, 1, lambda, alpha);
ctrl.setParams(p);        // set block sizes etc. first
ctrl.setGamma(10.0f);     // Tsallis cutoff in COST units; 0 (default) keeps ordinary exponential weights
ctrl.setRExp(2.0f);       // Tsallis exponent
```

Tsallis weights give weight exactly 0 to samples worse than the best by $\gamma$ or more, instead of only shrinking
them (see [theory.md](theory.md#4-tsallis-generalised-weighting)); in that mode $\lambda$ does not enter the weights, so
tune $\gamma$ in cost units. Pitfalls found in the source:

- Call `setGamma`/`setRExp` **after** the last `setParams`; copying the params object resets them.
- It hard-codes clamping of control channel index 1, so it is only safe for controllers with at least two controls.

### Tube

Use it when disturbances or model error make the executed trajectory differ from the plan. The controller keeps a
*nominal* plan and also plans from the *actual* measured state; the DDP feedback law
$u=\bar u+K(x-\bar x)$ pulls the real system back towards the nominal trajectory. After each optimisation pass it
decides whether to re-centre the nominal plan on the actual one:

$$
\rho_{\text{actual}} \;<\; \rho_{\text{nominal}} + \tau_{\text{nom}}
\quad\Longrightarrow\quad \text{replace the nominal plan with the actual plan}
$$

> **In words:** $\rho$ is each system's best sample cost. If the actual system is not worse than the nominal one by more
> than the threshold $\tau_{\text{nom}}$ (`nominal_threshold_`, set with `setNominalThreshold`), the tube follows the
> actual system. If a disturbance pushed it much further into a costly region, the old nominal plan is kept and the
> feedback is trusted to bring the system back. A large $\tau_{\text{nom}}$ behaves almost like Vanilla.

```cpp
ctrl.setNominalThreshold(100);
ctrl.computeControl(x, 1);
ctrl.computeFeedback(x);                                         // you must call this yourself
u = ctrl.getControlSeq().col(0);                                 // nominal control
u += ctrl.getFeedbackControl(x, ctrl.getTargetStateSeq().col(0), 0);
// apply u
ctrl.slideControlSequence(1);
```

Requirements and costs:

- A DDP feedback controller (`DDPFeedback<DYN, T>`) with sensible `Q`, `R`; its gains come from linearising **your
  dynamics** (an analytic `computeGrad` if you wrote one, otherwise finite differences). A poor model gives poor gains.
- Roughly **twice** the GPU work of Vanilla; the controller forces the rollout block dimension `z` to at least 2.
- The threshold is in **cost units**, so it must be retuned if you rescale the cost (see the
  [tuning tutorial](tutorial_tuning.md#step-1--fix-the-cost-scale-first)).

### RMPPI

Same motivation as Tube, with two differences. The rollouts simulate the real system *with the feedback law active*, and
the nominal plan's cost is blended with the real system's tracking cost, so the plan avoids trajectories that the real
system could not follow well. And the nominal start state is chosen by a line search over `num_candidate_nominal_states_`
candidates between the previous nominal state and the measured state, accepting the one closest to the measurement
whose cost-to-go is still below `value_function_threshold_`.

```cpp
RobustMPPIController<DYN, COST, FB, T, K, SAMPLER> ctrl(&model, &cost, &fb, &sampler, dt, max_iter, lambda, alpha,
                                                        /*value_function_threshold=*/10.0f);
auto p = ctrl.getParams();
p.dynamics_rollout_dim_ = dim3(64, 4, 2);   // z = 2: nominal + real
p.cost_rollout_dim_     = dim3(T, 1, 2);
p.eval_dyn_kernel_dim_  = dim3(64, 4, 1);   // 64 evaluation samples per candidate
p.eval_cost_kernel_dim_ = dim3(T, 1, 1);
ctrl.setParams(p);

ctrl.updateImportanceSamplingControl(x, 1);   // pick candidate, slide the plan, compute DDP gains
ctrl.computeControl(x);
u = ctrl.getControlSeq().col(0);
u += ctrl.getFeedbackControl(x, ctrl.getTargetStateSeq().col(0), 0);
// apply u            (no slideControlSequence here: updateImportanceSamplingControl already slid the plan)
```

Constraints you will hit (the process terminates with a message otherwise): the number of candidates $M$ must be odd
and $\ge3$; $M\times$ (evaluation samples per candidate) $\le K$; and $K$ must be divisible by
`dynamics_rollout_dim_.x`. $V_{th}$ (`value_function_threshold_`) is in cost units: it is the maximum extra cost-to-go
you are willing to accept when moving the nominal state towards the real one, so pick it from the typical magnitude of
`getBaselineCost()` differences and check `getCandidateFreeEnergy()`. RMPPI has more moving parts than Tube; prefer Tube
unless you specifically need the plan to account for tracking performance.

## 4. Practical checklist

1. Get **Vanilla** working and tuned first ([tuning tutorial](tutorial_tuning.md)). Every other controller inherits those
   three knobs.
2. Check whether the problem is the controller at all: jittery output is usually the sampler, a sluggish response
   usually $\lambda$ or the cost, and a plan that is optimal but not followed is a *model* problem. Tube and RMPPI
   help with the last case only to the extent the DDP feedback is good.
3. If you move to Tube/RMPPI, first make the DDP feedback work in isolation: tune `Q`, `R` for your units and inspect
   the gains with `getFeedbackControl`.
4. Compare controllers on the **same scenario with the same disturbances**, measuring tracking error and cumulative
   cost over several runs (sampling is random), plus `computeControl()` latency, since Tube/RMPPI cost about twice as
   much.
5. Retune $\lambda$, $\sigma$ and $K$ after switching; with two systems the effective sample budget per system is $K$,
   and the thresholds ($\tau_{\text{nom}}$, $V_{th}$, $\gamma$) are all in cost units.

## 5. Quick reference

| If you see ... | Consider |
|---|---|
| jittery controls, ESS healthy | smoother sampler on Vanilla, not a different controller |
| real trajectory drifts from the predicted one | Tube, or fix the model |
| Tube keeps resetting the nominal plan every step | $\tau_{\text{nom}}$ too large for your cost scale |
| Tube's nominal plan never follows the real system | $\tau_{\text{nom}}$ too small, or feedback gains too weak |
| RMPPI aborts at construction or on `setParams` | $M$, evaluation samples per candidate, $K$ or block-size constraint violated |
| need hard elite selection of samples | Colored with `gamma` > 0 |

See also: [controllers/README.md](controllers/README.md) (full comparison table and class diagram),
[feedback_controllers](feedback_controllers/README.md) (the DDP feedback both robust variants rely on), and
[sampling_distributions](sampling_distributions/README.md).
