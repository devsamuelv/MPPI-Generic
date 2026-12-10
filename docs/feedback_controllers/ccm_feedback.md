# CCM Feedback (experimental)

`ccm::LinearCCM` sketches a Control Contraction Metric (CCM) feedback controller together with Chebyshev-collocation helpers. Its GPU half is an empty placeholder, `computeFeedback` is a no-op, and the nominal trajectories must be set manually, so it is **not a complete drop-in controller** like [DDPFeedback](ddp_feedback.md).

**Source:** `include/mppi/feedback_controllers/CCM/ccm.h`

## Chebyshev helpers (`namespace ccm`)
`Vectorf<N>` = `Eigen::Matrix<float, N, 1>`.

| Function | Description |
|---|---|
| `std::tuple<Vectorf<N>,Vectorf<N>> chebyshevPts<N>()` | Chebyshev–Gauss–Lobatto points mapped to $[0,1]$: $p_i=\frac{1+\cos(\pi i/K)}{2}$, $K=N-1$ (stored in ascending order), plus Clenshaw–Curtis-type quadrature weights (symmetric; `weights[0]=weights[K]=0.5/(K^2-[K\text{ even}])`, interior from a cosine sum). |
| `Eigen::Matrix<float,D,N> chebyshevPolynomial<N,D>(pts)` | $T_0=1,\ T_1=p,\ T_k=2pT_{k-1}-T_{k-2}$; row $k$ evaluated at each point. |
| `chebyshevPolynomialDerivative<N,D>(T, pts)` | $T_0'=0,\ T_1'=1,\ T_k'=2T_{k-1}+2pT_{k-1}'-T_{k-2}'$. |

(No derivative-scaling for the $[0,1]$ mapping is applied; the quadrature-weight formula is used as written in source — treat as unverified.)

## `LinearCCMGPU<DYN_T>`
`GPUFeedbackController<LinearCCMGPU<DYN_T>, DYN_T, GPUState>` with only a stream constructor; it defines **no** `k()` (base is empty), so on the GPU it outputs nothing useful.

## `CCMParams`
`int a = 0;` placeholder.

## `LinearCCM<DYN_T, NUM_TIMESTEPS = 100>`
Requires `DYN_T::dfdx`, `dfdu`, `state_array`, `control_array`, `B(x)` and `computeStateDeriv(x,u,xdot)`. The metric type `RiemannianMetric` is `DYN_T::dfdx` (square); the hard-coded `M(x)` fills a $4\times4$ matrix so it only compiles for `STATE_DIM == 4`.

| Member | Meaning |
|---|---|
| `LinearCCM(DYN_T* dyn)` | Stores `model_`, sets `M_ = I`, and prints `CALLED CONSTRUCTOR` to stdout. Default constructor leaves `model_` uninitialised. |
| `initTrackingController()`, `computeFeedback(...)` | Empty. |
| `k_(x_act, x_goal, t, fb_state)` | `u_feedback(x_act, x_goal, u_nominal_traj_.col(t))`. |
| `M(x)` | Returns $W^{-1}$ with $W$ built from hard-coded quadratic-in-$x$ polynomials ($\lambda=3.5$ fit; $x_0^2,x_1^2$ terms are currently forced to 0, so effectively constant). `setM`/`M_` are unused by `M()`. |
| `Energy(dx, x)` | $E=\delta x^\top M(x)\,\delta x$. |
| `B(x)`, `f(x,u)` | Forward to `model_->B(x)` / `model_->computeStateDeriv`. |
| `u_feedback(x_act, t)` | Looks up nominal `x_nominal_traj_.col(t)`, `u_nominal_traj_.col(t)`. |
| `u_feedback(x_act, x_nom, u_nom, debug=false)` | See below. |
| `setNominalControlTrajectory(const Ref<...>&&)`, `setNominalStateTrajectory(...)` | Set nominal trajectories (the former takes an rvalue reference). |

Feedback law (min-norm contraction condition with rate $\lambda=$`lambda_`$=1$):

$$\delta x=x-x_{nom},\quad E=\delta x^\top M\,\delta x,\quad \text{lhs}=2B(x)^\top M\,\delta x$$

> **In words:** $\delta x$ is the tracking error; $E$ is its "energy", a squared distance measured with the contraction metric $M$; lhs is how strongly the control $u$ can push $E$ up or down.

$$\text{rhs}=-2\lambda E-2\,\delta x^\top M\big(f(x)-f(x_{nom})+(B(x)-B(x_{nom}))u_{nom}\big)$$

> **In words:** rhs is the control effort needed so that $E$ shrinks at least at rate $2\lambda$ (contraction): it is the required shrink rate, corrected for how the actual and nominal dynamics already differ.

$$u_{fb}=\begin{cases}0 & \text{rhs}>0\ \text{or}\ \|\text{lhs}\|=0\\[2pt] \dfrac{\text{rhs}}{\|\text{lhs}\|^2}\,\text{lhs} & \text{otherwise.}\end{cases}$$

> **In words:** the smallest correction $u_{fb}$ satisfying lhs$\cdot u_{fb}\le$ rhs. If the error already contracts fast enough (rhs $>0$) or the control cannot affect it (lhs $=0$), apply nothing; otherwise apply the minimum-norm push along lhs.

Code variable `normalize_lhs` $=\|\text{lhs}\|^2$. Note `f(x)` is evaluated with zero control by default, and the `B(x)-B(x_nom)` term accounts for control-dependent dynamics.
