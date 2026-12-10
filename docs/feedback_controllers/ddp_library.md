# DDP Optimiser Library

A small, self-contained discrete-time DDP/iLQR trajectory optimiser (adapted from the `trajopt` library) built on Eigen. `DDPFeedback` uses it to compute feedback gains about an MPPI nominal trajectory. Files: `ddp.h` (solver), `ddp_dynamics.h` (dynamics interface with numerical Jacobian), `ddp_model_wrapper.h` (adapter from library dynamics classes), `ddp_costs.h` (cost interfaces), `ddp_tracking_costs.h` (quadratic tracking costs), `result.h` (`OptimizerResult`), `util.h` (loggers, aligned vectors), `boxqp.h` (see [boxqp.md](boxqp.md)). All are global-namespace except `util::` and `DDP_structures::`.

**Source:** `include/mppi/ddp/ddp.h`, `include/mppi/ddp/ddp_dynamics.h`, `include/mppi/ddp/ddp_model_wrapper.h`, `include/mppi/ddp/ddp_costs.h`, `include/mppi/ddp/ddp_tracking_costs.h`, `include/mppi/ddp/result.h`, `include/mppi/ddp/util.h`

## `DDP<DynamicsT>` (`ddp.h`)
Requires `DynamicsT::{Scalar, State, StateTrajectory, Control, ControlTrajectory, StateSize, ControlSize, FeedbackGainTrajectory, FeedforwardGainTrajectory, f(), df()}` (i.e. `DDP_structures::Dynamics` / `ModelWrapperDDP`).

Constructor: `DDP(Scalar time_step, int time_steps, int iterations, util::Logger* logger, bool verbose, util::BoxQPOptions<Scalar> qp_options = {})`. `time_steps` = horizon $H$ (number of states, hence $H-1$ transitions); allocates all work arrays once.

```cpp
template <CostFunction, TerminalCostFunction>
OptimizerResult<DynamicsT> run(x0, u /*Control x H*/, dynamics, run_cost, term_cost,
                               u_min = -inf, u_max = +inf);
```

### Algorithm
Discretisation is explicit Euler with `dynamics.f` the **continuous-time derivative** $\dot x=f(x,u)$ and step $\Delta t=$`dt_`:

$$x_{k+1}=x_k+\Delta t\,f(x_k,u_k)$$

> **In words:** Euler integration: the next state is the current state plus the dynamics' rate of change $f$ times one time step $\Delta t$.

**Initialisation.** $x_0=$`x0`; $u_k$ clamped to $[u_{min},u_{max}]$ for $k<H-2$ (the last two controls, $k=H-2$ and $H-1$, are not clamped here); rolled out with Euler.

**Per iteration** (`iter_` times, no convergence test):

1. *Linearise* at every $k$: $\Phi_k=I+\Delta t\,\partial f/\partial x$, $B_k=\Delta t\,\partial f/\partial u$ (`df_`), cost gradient/Hessian `dL_`, `d2L_` from `run_cost.dc/d2c`, cost `L_`.
2. *Terminal boundary:*
$$V_{xx,H-1}=\tfrac12(Q_f+Q_f^\top),\quad V_{x,H-1}=\nabla\ell_f(x_{H-1}),\quad V_{H-1}=\ell_f(x_{H-1}).$$

> **In words:** the value function $V$ is the optimal cost-to-go from a state. At the last step only the terminal cost remains, so its value, slope $V_x$ and curvature $V_{xx}$ come directly from $\ell_f$.

3. *Backward pass*, $k=H-2,\dots,0$ (Q-function expansion; the running cost is scaled by $\Delta t$):
$$\begin{aligned}
Q_x&=\Delta t\,\ell_x+\Phi_k^\top V_{x,k+1} &&(\texttt{qx\_})\\
Q_u&=\Delta t\,\ell_u+B_k^\top V_{x,k+1} &&(\texttt{qu\_})\\
Q_{xx}&=\Delta t\,\ell_{xx}+\Phi_k^\top V_{xx,k+1}\Phi_k &&(\texttt{qxx\_})\\
Q_{ux}&=\Delta t\,\ell_{ux}+B_k^\top V_{xx,k+1}\Phi_k &&(\texttt{qux\_})\\
Q_{uu}&=\Delta t\,\ell_{uu}+B_k^\top V_{xx,k+1}B_k &&(\texttt{quu\_})
\end{aligned}$$

> **In words:** $Q$ is the cost of "apply control $u$ now, then act optimally": this step's cost (times $\Delta t$) plus next step's value pulled back through the dynamics ($\Phi_k$, $B_k$). Subscripts denote slope ($Q_x$, $Q_u$) and curvature ($Q_{xx}$, $Q_{ux}$, $Q_{uu}$) w.r.t. state and control.

Optimal affine policy $\delta u=\kappa+K\delta x$ minimising the quadratic model:
$$K_k=-Q_{uu}^{-1}Q_{ux}\ (\texttt{Lk\_}),\qquad \kappa_k=-Q_{uu}^{-1}Q_u\ (\texttt{lk\_}),$$

> **In words:** minimising the quadratic $Q$ over the control change gives $\delta u=\kappa+K\delta x$: $\kappa$ is a fixed correction and $K$ the feedback gain reacting to state error. $Q_{uu}$ is the control curvature and must be invertible; a large $Q_{uu}$ gives small gains.

solved with `Eigen::LDLT` on $Q_{uu}$. **No Levenberg–Marquardt regularisation** ($Q_{uu}\to Q_{uu}+\mu I$) is implemented, and the control bounds are **not** enforced in the backward pass (BoxQP is unused). If the LDLT `info()` is not `Success` the solver logs `"Failed -- DEAD"` and calls `std::exit(-3)`. Value function recursion:
$$V_{xx,k}=\mathrm{sym}\big(Q_{xx}+Q_{ux}^\top K_k\big),\quad V_{x,k}=Q_x+Q_{ux}^\top\kappa_k,\quad V_k=\tfrac12 Q_u^\top\kappa_k,\quad \mathrm{sym}(A)=\tfrac12(A+A^\top).$$

> **In words:** substituting the policy back into $Q$ gives the value function's slope and curvature at step $k$, passed to step $k-1$. $V_k$ is the expected cost reduction; $\mathrm{sym}$ removes numerical asymmetry.

(The standard form is $V_x=Q_x+K^\top Q_{uu}\kappa+K^\top Q_u+Q_{ux}^\top\kappa$, which reduces to the code's expression because $Q_{uu}\kappa=-Q_u$; and $V_k=\tfrac12\kappa^\top Q_u$ is the expected-reduction term. Note $V_k$ is stored, not accumulated, and `V_(H-1)` is the terminal cost.)
4. *Forward pass with backtracking line search.* For step size $\alpha$ (start 1):
$$u^{new}_k=\mathrm{clip}_{[u_{min},u_{max}]}\big(u_k+\alpha\kappa_k+K_k(x^{new}_k-x_k)\big),\quad x^{new}_{k+1}=x^{new}_k+\Delta t\,f(x^{new}_k,u^{new}_k).$$

> **In words:** forward pass: the new control is the old one plus $\alpha$ times the feedforward $\kappa$ plus the gain times how far the new trajectory has drifted from the old, clipped to limits. $\alpha$ is the line-search step: start at 1, halve if the cost does not improve.

Per-step cost $J_k=\Delta t\,\ell(x^{new}_k,u^{new}_k,k)$ for $k<H-1$ and the last entry is `V_(H-1)` (the terminal cost of the *old* trajectory). Accept if first iteration, or $\alpha<10^{-4}$, or $\sum_k J_k\le\sum_k J_k^{\text{prev iter}}$; else $\alpha\leftarrow\alpha/2$ and repeat. The accepted $(x^{new},u^{new})$ replace $(x,u)$.
5. After the last iteration returns `OptimizerResult` with `Lk_` as `feedback_gain`, `lk_` as `feedforward_gain`.

```mermaid
flowchart TD
    A["rollout x_k from x0, u_k clamped"] --> B["iteration i"]
    B --> C["linearise: Phi_k, B_k, cost derivatives"]
    C --> D["terminal: Vxx, Vx, V at H-1"]
    D --> E["backward k=H-2..0: Q_x, Q_u, Q_xx, Q_ux, Q_uu"]
    E --> F["K_k = -Quu^-1 Qux, kappa_k = -Quu^-1 Qu via LDLT"]
    F --> G["V_xx, V_x recursion"]
    G --> H["forward rollout with alpha"]
    H --> I{"cost not larger or alpha tiny?"}
    I -- "no" --> J["alpha = alpha / 2"]
    J --> H
    I -- "yes" --> K["accept x, u"]
    K --> L{"i + 1 < iter_?"}
    L -- "yes" --> B
    L -- "no" --> M["return OptimizerResult (K_k, kappa_k)"]
```

Notes / gotchas: the current line-search accept test at iteration 0 always accepts; iterations after the first compare against the *previous iteration's* cost (`cost_` is `iter_ x H`); with `iterations == 0`, `run` indexes `cost_.row(-1)` (invalid). The `verbose_` flag and `Logger` are only used on failure. Jacobian loop is serial.

## `DDP_structures::Dynamics<T,S,C>` (`ddp_dynamics.h`)
Abstract dynamics base. Typedefs: `State`, `Control`, `StateTrajectory`/`ControlTrajectory` (`Dynamic` columns), `Jacobian` ($S\times(S+C)$ $=[\partial f/\partial x\ \ \partial f/\partial u]$), `StateControl`, `FeedbackGain` ($C\times S$), `FeedforwardGain` ($C\times1$), `FeedbackGainTrajectory` = `util::EigenAlignedVector<T,C,S>`, `FeedforwardGainTrajectory` (`C x Dynamic`). Enum `StateSize`, `ControlSize`.
- `virtual State f(x,u) = 0` — continuous-time derivative.
- `virtual Jacobian df(x,u)` — default: central finite differences via `Eigen::NumericalDiff<..., Eigen::Central>` on a `std::function` wrapping `f` (`internal::Differentiable`). Overridable with an analytic Jacobian.
The default `Dynamics()` constructor captures `this` in the functor; copying with `= default` would keep the old `this` (copy hazard).

## `ModelWrapperDDP<DYNAMICS_T>` (`ddp_model_wrapper.h`)
Adapts an MPPI-Generic dynamics class (`DYNAMICS_T*`) to `DDP_structures::Dynamics<float, STATE_DIM, CONTROL_DIM>`.
- `f(x,u)`: calls `model_->step(state, next_state, dx, control, output, 0, 0.01)` and returns `dx` (the model's state derivative). The `t=0, dt=0.01` arguments are hard-coded.
- `df(x,u)`: if `HasAnalyticGrad<DYNAMICS_T>::Has` (a member named `computeGrad` exists) calls `model->computeGrad(x,u,A,B)` into the blocks $[A\ B]$; if that returns `false` (or no `computeGrad`) falls back to the central-difference `Dynamics::df`.
- `HasAnalyticGrad<T>`, `getGrad(...)` (tag-dispatched on `std::true_type/false_type`): SFINAE helpers.
Not thread-safe: `state`/`control` members are scratch.

## Cost interfaces (`ddp_costs.h`)
- `CostFunction<Dynamics>`: `xf` target state; pure virtual `Scalar c(x,u,t)`, `Gradient dc(x,u,t)` ($(S+C)$-vector $[\ell_x;\ell_u]$), `Hessian d2c(x,u,t)` ($(S+C)^2$, blocks $\begin{bmatrix}\ell_{xx}&\ell_{xu}\\\ell_{ux}&\ell_{uu}\end{bmatrix}$); `target()`, `target(i)` accessors.
- `TerminalCostFunction<Dynamics>`: `c(x)`, `dc(x)` ($S$-vector), `d2c(x)` ($S\times S$), same target accessors.

## Tracking costs (`ddp_tracking_costs.h`)
`TrackingCostDDP<Dynamics>(Q, R, num_timesteps)`: with per-step targets `traj_target_x_` ($S\times T$), `traj_target_u_` ($C\times T$):

$$c(x,u,t)=(x-x_{d,t})^\top Q(x-x_{d,t})+(u-u_{d,t})^\top R(u-u_{d,t})$$

> **In words:** the tracking cost at step $t$: squared deviation of the state from its target $x_{d,t}$ (weight $Q$) plus squared deviation of the control from its target $u_{d,t}$ (weight $R$).

$$\nabla c=\begin{bmatrix}Q(x-x_{d,t})\\R(u-u_{d,t})\end{bmatrix},\qquad \nabla^2c=\begin{bmatrix}Q&0\\0&R\end{bmatrix}=\texttt{QR\_}$$

> **In words:** the cost's slope (gradient) and curvature (Hessian) with respect to state and control, as the backward pass needs them; $Q$ and $R$ sit on the diagonal blocks, so state and control costs are uncoupled.

As coded, `c` has **no ½ factor** while `dc`/`d2c` are those of $\tfrac12(\cdot)$ (gradient $Q(x-x_d)$, Hessian $Q$) — the cost value is only used for the line-search comparison, so the factor is a constant scale; mathematically the optimised objective is $\ell=\tfrac12(x-x_d)^\top Q(x-x_d)+\tfrac12(u-u_d)^\top R(u-u_d)$ (consistent with gradients/Hessians), and the tracking-cost values reported in `result.cost` are $2\times$ that times $\Delta t$.
`setTargets(const float* traj_target, const float* control_target, int timesteps)` copies column-major (state/control-major per timestep) arrays, e.g. `Eigen::Matrix::data()` of a `STATE_DIM x T` matrix.

`TrackingTerminalCost<Dynamics>(Qf, xf = 0)`: $c=(x-x_f)^\top Q_f(x-x_f)$, $\nabla c=Q_f(x-x_f)$, $\nabla^2c=Q_f$ (set the target through `xf`/`target()`).

## `OptimizerResult<Dynamics>` (`result.h`)
| Field | Meaning |
|---|---|
| `int iterations` | Iterations performed ($I$) |
| `int timesteps` | Horizon $H$ |
| `Scalar total_cost` | Sum of the last iteration's per-step costs |
| `Matrix cost` | $I\times H$ per-step cost per iteration |
| `state_trajectory`, `control_trajectory` | Optimised $x$, $u$ |
| `feedback_gain` | `EigenAlignedVector` of $K_k$ ($C\times S$) |
| `feedforward_gain` | $C\times H$ matrix of $\kappa_k$ |
Constructors: without gains (`iter, ts, tc, c, x, u`) and with gains (`..., fb, ff`). Default-constructible.

## `util.h`
- `util::EigenAlignedVector<T,R,C>`, `NamedEigenAlignedVector<MatrixType>`: `std::vector` with `Eigen::aligned_allocator`.
- `util::combine_xu<Dynamics>(x,u)`: stack to a `StateControl` vector.
- `util::time_steps(tf, dt)`: $\lceil t_f/\Delta t\rceil$.
- `util::Logger`: abstract (`info/warning/error(fmt, ...)`); `util::DefaultLogger`: info to stdout, warning/error to stderr.

## Standalone use
```cpp
ModelWrapperDDP<DYN_T> model(&dyn);
TrackingCostDDP<ModelWrapperDDP<DYN_T>> cost(Q, R, T);
TrackingTerminalCost<ModelWrapperDDP<DYN_T>> term(Qf);
cost.setTargets(x_nom.data(), u_nom.data(), T);
term.xf = x_nom.col(T - 1);
util::DefaultLogger log;
DDP<ModelWrapperDDP<DYN_T>> ddp(dt, T, /*iterations*/ 5, &log, false);
auto res = ddp.run(x0, u_nom, model, cost, term, u_min, u_max);
// res.feedback_gain[t] is K_t
```
