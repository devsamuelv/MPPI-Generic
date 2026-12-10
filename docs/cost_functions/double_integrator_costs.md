# Double-integrator costs (circle and robust)

Two costs for the 2D double integrator (`DoubleIntegratorParams`, output $y=(p_x,p_y,v_x,v_y)$) that reward driving counter-clockwise around a circular track of fixed width. `DoubleIntegratorCircleCost` has a hard crash penalty outside the annulus; `DoubleIntegratorRobustCost` replaces it with a continuous, piecewise-linear barrier (used with Robust/Tube MPPI examples).

**Source:** `include/mppi/cost_functions/double_integrator/double_integrator_circle_cost.cuh`, `.../double_integrator_circle_cost.cu`, `.../double_integrator_robust_cost.cuh`, `.../double_integrator_robust_cost.cu`

## `DoubleIntegratorCircleCostParams : CostParams<2>`

| Field | Default | Symbol |
|---|---|---|
| `velocity_cost` | `1` | $w_v$ |
| `crash_cost` | `1000` | $C$ |
| `velocity_desired` | `2` | $v^*$ |
| `inner_path_radius2` | `1.875*1.875` | $r_{in}^2$ |
| `outer_path_radius2` | `2.125*2.125` | $r_{out}^2$ |
| `angular_momentum_desired` | `2*velocity_desired` = `4` (computed at struct construction; does not follow later changes of `velocity_desired`) | $L^*$ |
| `control_cost_coeff[0..1]` | `0.01` each | feedback cost only |
| `discount` | `1.0` | $\gamma_d$ |

Note the radii are stored **squared**. $L^* = v^* r_c$ with $r_c=2$ the centre radius, so $L^*>0$ means counter-clockwise.

Definitions used by both classes: $\rho^2=p_x^2+p_y^2$, speed $v=\sqrt{v_x^2+v_y^2}$, angular momentum $L=p_x v_y - p_y v_x$.

## `DoubleIntegratorCircleCost`

$$
c = \gamma_d^{\,t}\,C\cdot\mathbb 1\!\left[\rho^2<r_{in}^2 \ \lor\ \rho^2>r_{out}^2\right] + w_v\,|v-v^*| + w_v\,|L-L^*|
$$

(`powf(discount, timestep)`); $\phi=0$. `crash_status` is *not* touched (the code that set it is commented out). Params: `DoubleIntegratorCircleCostParams`. Class `DoubleIntegratorCircleCost(cudaStream_t = nullptr)` : `Cost<..., DoubleIntegratorParams>`; host and device `computeStateCost` / `terminalCost`.

## `DoubleIntegratorRobustCost`

Reuses `DoubleIntegratorCircleCostParams`. Let $r=\rho$, $r_{in},r_{out}$ the (un-squared) radii, and the normalised distance from the track centreline (`mppi::math::normDistFromCenter`):

$$
d = \frac{|r - (r_{in}+r_{out})/2|}{(r_{out}-r_{in})/2}
$$

Barrier $b(d)$ (linear interpolation `mppi::math::linInterp`), with knee $d_k$ and knee cost $c_k$:

$$
b(d)=\begin{cases}
\dfrac{d}{d_k}\,c_k & d\le d_k\\[4pt]
c_k + \dfrac{d-d_k}{1-d_k}\,(C-c_k) & d_k<d\le 1\\[4pt]
C & d>1
\end{cases}
$$

$$
c = b(d) + w_v\,(v-v^*)^2 + w_v\,(L-L^*)^2 ,\quad \phi=0
$$

Note the **squared** velocity/momentum errors (vs. absolute in the circle cost). The host and device implementations differ in the knee:

| Version | $d_k$ (`steep_percent_boundary`) | $c_k$ (`steep_cost`) |
|---|---|---|
| device `computeStateCost(float*, ...)` | `0.5` | `0.5 * crash_cost` (comment says "10 percent") |
| host `computeStateCost(Eigen, ...)` | `0.75` | `0.1 * crash_cost` |

This host/device mismatch is in the source (controllers use the device version for rollouts; the host version is used for CPU evaluation such as RMPPI nominal cost). `getLipshitzConstantCost()` returns `params_.crash_cost`. `discount` is not used. Class has `EIGEN_MAKE_ALIGNED_OPERATOR_NEW`.

## Usage

```cpp
DoubleIntegratorRobustCost cost;
auto p = cost.getParams();
p.crash_cost = 2000;
cost.setParams(p);
```
