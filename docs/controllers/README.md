# Controllers

A *controller* is the host-side driver of the MPPI algorithm: it owns the nominal control sequence, launches the sampling / rollout / weighting kernels on the GPU, updates the nominal sequence, and exposes the result (control sequence, predicted trajectory, feedback gains, statistics). All variants share the abstract base [`Controller`](controller.md) and differ in how many systems they simulate, how they weight rollouts and how they re-anchor the nominal plan.

**Source:** `include/mppi/controllers/**` — `controller.cuh/.cu`, `MPPI/`, `ColoredMPPI/`, `Tube-MPPI/`, `R-MPPI/`, `Primitives/`

## Pages

| Page | Covers |
|---|---|
| [controller.md](controller.md) | Base class `Controller`, `ControllerParams`, typedefs, memory/streams, sliding, smoothing, feedback, statistics, visualisation, kernel choice |
| [mppi_controller.md](mppi_controller.md) | `VanillaMPPIController` |
| [colored_mppi_controller.md](colored_mppi_controller.md) | `ColoredMPPIController` (colored noise, Tsallis weighting, state leash) |
| [tube_mppi_controller.md](tube_mppi_controller.md) | `TubeMPPIController` (nominal + actual system, DDP tracking) |
| [robust_mppi_controller.md](robust_mppi_controller.md) | `RobustMPPIController` (R-MPPI, candidate nominal states, cost-to-go threshold) |
| [primitives_controller.md](primitives_controller.md) | `PrimitivesController` (legacy, not ported to the current base class) |

Related: [../architecture.md](../architecture.md), [../theory.md](../theory.md), [../core/README.md](../core/README.md) (kernels), [../sampling_distributions/README.md](../sampling_distributions/README.md), [../feedback_controllers/README.md](../feedback_controllers/README.md), [../dynamics/README.md](../dynamics/README.md), [../cost_functions/README.md](../cost_functions/README.md).

## Class hierarchy

```mermaid
classDiagram
    class Controller {
        <<abstract>>
        +computeControl(state, stride)*
        +calculateSampledStateTrajectories()*
        +slideControlSequence(steps)
        +getControlSeq()
        +getTargetStateSeq()
        +getFeedbackControl(x, x_goal, t)
        +chooseAppropriateKernel()
        #control_
        #state_
        #params_
    }
    class VanillaMPPIController
    class ColoredMPPIController
    class TubeMPPIController
    class RobustMPPIController
    class PrimitivesController {
        +legacy_API
    }
    Controller <|-- VanillaMPPIController
    Controller <|-- ColoredMPPIController
    Controller <|-- TubeMPPIController
    Controller <|-- RobustMPPIController
    Controller <|-- PrimitivesController
    class ControllerParams
    class ColoredMPPIParams
    class TubeMPPIParams
    class RobustMPPIParams
    class PrimitivesParams
    ControllerParams <|-- ColoredMPPIParams
    ControllerParams <|-- TubeMPPIParams
    ControllerParams <|-- RobustMPPIParams
    ColoredMPPIParams <|-- PrimitivesParams
    Controller o-- DYN_T : model_
    Controller o-- COST_T : cost_
    Controller o-- FB_T : fb_controller_
    Controller o-- SAMPLING_T : sampler_
```

## The shared MPPI iteration

```mermaid
flowchart LR
    X["state x0"] --> S["sampler: v = u + eps"]
    S --> R["rollout kernel(s):<br/>dynamics + cost"]
    R --> W["baseline, exp / Tsallis weights,<br/>normaliser"]
    W --> U["weighted average -> new u"]
    U --> P["smooth, simulate nominal trajectory"]
    U -. "next iteration" .-> S
```

With $S_k$ the cost of rollout $k$, $\rho=\min_kS_k$:

$$
w_k=\exp\!\big(-(S_k-\rho)/\lambda\big),\qquad u^{\text{new}}_t=\frac{\sum_k w_k\,v^k_t}{\sum_k w_k}.
$$

> **In words:** each rollout gets a weight that shrinks exponentially with how much worse it is than the best one ($\lambda$ is the temperature: small = nearly only the best counts, large = plain average); the new control is the weight-averaged sample control.

## Comparison of variants

| | Vanilla | Colored | Tube | Robust (R-MPPI) | Primitives |
|---|---|---|---|---|---|
| Class | `VanillaMPPIController` | `ColoredMPPIController` | `TubeMPPIController` | `RobustMPPIController` | `PrimitivesController` |
| Systems simulated per rollout | 1 | 1 | 2 (actual + nominal) | 2 (nominal + real with feedback) | 1 |
| Sampler distributions | 1 | 1 | 2 (independent means) | 2 (same mean = nominal) | 1 (legacy noise buffers) |
| Default sampler | Gaussian | `ColoredNoiseDistribution` | Gaussian | Gaussian | n/a (legacy) |
| Weighting | exp | exp or Tsallis (`gamma`, `r`) | exp (per system) | exp (per system) | arg-min, then exp or Tsallis |
| Uses feedback controller | optional | optional | **always** (DDP about nominal plan) | **always** (inside the rollouts and for tracking) | optional |
| Nominal-state logic | none | optional state leash | reset to actual if `rho_real < rho_nom + nominal_threshold_` | candidate line search + free-energy `< value_function_threshold_` | primitive vs MPPI selection |
| Extra params | — | `r`, `gamma`, `state_leash_dist_` | `nominal_threshold_` | `value_function_threshold_`, `num_candidate_nominal_states_`, `eval_*_kernel_dim_` | `num_primitive_iters_`, piecewise/primitives params |
| Call sequence | `computeControl`; `slideControlSequence` | same | `computeControl`; `computeFeedback`; `slideControlSequence` | `updateImportanceSamplingControl`; `computeControl` (no slide) | as Colored |
| GPU memory | $1\times$ | $1\times$ | $2\times$ | $2\times$ + candidate buffers | $1\times$ + MPPI control |
| Cost | lowest | ≈ vanilla | ≈ 2× rollouts | ≈ 2× rollouts + eval rollouts | ≈ vanilla + planner iterations |
| Status | maintained, used in examples/tests | no dedicated controller test or example | maintained, tests | maintained, tests | legacy, does not compile with the current base |

## Choosing a controller

For a longer walkthrough with code, see [../tutorial_choosing_controller.md](../tutorial_choosing_controller.md).

```mermaid
flowchart TD
    A["Need a controller"] --> B{"Large unmodelled disturbances /<br/>need bounded tracking error?"}
    B -- no --> C{"Control signals should be smooth /<br/>temporally correlated?"}
    C -- no --> V["VanillaMPPIController<br/>+ GaussianDistribution"]
    C -- yes --> D["ColoredMPPIController<br/>or Vanilla + smooth / colored sampler"]
    B -- yes --> E{"Have a cost-to-go / value-function bound<br/>and want to re-anchor the nominal state safely?"}
    E -- yes --> R["RobustMPPIController"]
    E -- no --> T["TubeMPPIController"]
```

* **Vanilla** — default choice; any sampling distribution; simplest and cheapest. Start here.
* **Colored** — when the cost is multimodal / sparse or actuators dislike jitter, or you want Tsallis (CEM-like) elite weighting via `gamma`/`r`; also gives the state-leash option for noisy state estimates.
* **Tube** — when the real system is perturbed and you can supply a DDP (or other) tracking controller: the nominal plan is kept unless the real system is clearly *better* (within a threshold), so disturbances do not corrupt the plan; the caller applies $u^{\mathrm{nom}}+K(x-x^{\mathrm{nom}})$.
* **Robust (R-MPPI)** — same architecture as Tube but the nominal plan is optimised *knowing* the real system will track it with feedback, and the nominal start state is chosen by a cost-to-go test; use when you have a meaningful value-function threshold (cost units) and can afford the extra evaluation rollouts.
* **Primitives** — historical; prefer Colored or a piecewise-linear sampler.

## Common usage pattern

```cpp
using SAMPLER = mppi::sampling_distributions::GaussianDistribution<DYN::DYN_PARAMS_T>;
using FB      = DDPFeedback<DYN, NUM_TIMESTEPS>;

auto model   = new DYN();
auto cost    = new COST();
auto sampler = new SAMPLER(sampler_params);   // set std_dev, control_cost_coeff
auto fb      = new FB(model, dt);

auto ctrl = new VanillaMPPIController<DYN, COST, FB, NUM_TIMESTEPS, 2048>(
                model, cost, fb, sampler, dt, /*max_iter*/ 1, /*lambda*/ 1.0f, /*alpha*/ 0.0f);
auto p = ctrl->getParams();
p.dynamics_rollout_dim_ = dim3(64, 4, 1);
p.cost_rollout_dim_     = dim3(NUM_TIMESTEPS, 1, 1);
ctrl->setParams(p);

for (;;) {
  ctrl->computeControl(x, 1);
  auto u = ctrl->getControlSeq().col(0);
  // apply u; measure new x
  ctrl->slideControlSequence(1);
}
delete ctrl;  // frees GPU memory of model/cost/fb/sampler as well
```

Per-variant snippets: [Vanilla](mppi_controller.md#usage), [Colored](colored_mppi_controller.md#usage), [Tube](tube_mppi_controller.md#usage), [Robust](robust_mppi_controller.md#usage).

## Cross-cutting notes

* **Always set the rollout block dims** (`dynamics_rollout_dim_`, `cost_rollout_dim_`) after construction; Tube/Robust bump `z` to 2 automatically.
* **Ownership**: controllers do not own model/cost/sampler/feedback but *do* free their GPU memory in the destructor.
* **Streams**: pass a `cudaStream_t` to the constructor (or `setCUDAStream`) to bind every component; a second internal `vis_stream_` is used for visualisation copies.
* **Savitzky–Golay smoothing** with window 5 and the history of the last two applied controls is applied to the output sequence by all concrete controllers ([details](controller.md#smoothing-savitzkygolay)).
* **Free-energy statistics** (`getFreeEnergyStatistics()`, `getNormalizerPercent()`) are the main health indicators; see [controller.md](controller.md#free-energy-statistics).
* **Kernel selection** (fused vs split rollout kernels) is benchmarked once at construction; see [controller.md](controller.md#kernel-choice).
* Tests/examples: `tests/controllers/{vanilla_mppi_test,tube_mppi_test,rmppi_test,controller_generic_tests,controller_kernel_testing}.cu`, `examples/{cartpole_example,double_integrator_example,double_integrator_CORL2020}.cu`. See [../project/README.md](../project/README.md).
