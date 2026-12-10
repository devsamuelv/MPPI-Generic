# AutoRally costs (`ARStandardCost`, `ARRobustCost`)

Costs for the AutoRally 1/5-scale rally car driving on a 2D track map stored as a 4-channel CUDA texture. `ARStandardCost` is the classic MPPI cost (track penalty + speed + slip + crash). `ARRobustCost` derives from it and uses a smoother, graded constraint penalty with speed/heading targets read from the map (used with Robust MPPI / tube-style experiments). Neither contains an explicit risk-measure term; risk-aware aggregation lives in [risk_utils.md](risk_utils.md).

**Source:** `include/mppi/cost_functions/autorally/ar_standard_cost.cuh`, `include/mppi/cost_functions/autorally/ar_standard_cost.cu`, `include/mppi/cost_functions/autorally/ar_robust_cost.cuh`, `include/mppi/cost_functions/autorally/ar_robust_cost.cu`

## State indexing and frames

The cost reads the dynamics output `s` (default `DYN_PARAMS_T = NNDynamicsParams`) by raw index:

| Index | Meaning (as used in the code) |
|---|---|
| `s[0]`, `s[1]` | world $x$, $y$ position (m) |
| `s[2]` | yaw $\psi$ (rad) |
| `s[3]` | roll $\phi$ (rad) |
| `s[4]` | longitudinal speed $u_x$ (m/s) |
| `s[5]` | lateral speed $u_y$ (m/s) |

The GPS reference point is the car's position; `FRONT_D = 0.5` m and `BACK_D = -0.5` m (class constants) locate the front/back probe points along the heading:

$$
p_{f} = \begin{bmatrix}x + 0.5\cos\psi\\ y+0.5\sin\psi\end{bmatrix},\qquad
p_{b} = \begin{bmatrix}x - 0.5\cos\psi\\ y-0.5\sin\psi\end{bmatrix}
$$

> **In words:** the front and back probe points sit 0.5 m ahead of and behind the car's reference point along its heading $\psi$, so the cost checks the track under both ends of the car, not just its centre.

(device uses `__cosf/__sinf`).

## Costmap texture

`float4` per cell, four channels loaded from an `.npz` (`cnpy`) file by `loadTrackData(path)`: arrays `xBounds`, `yBounds` ($[x_{min},x_{max}]$, $[y_{min},y_{max}]$ in world metres), `pixelsPerMeter`, and `channel0..channel3` (each `width*height` floats, row-major). Width $=\lfloor (x_{max}-x_{min})\,\mathrm{ppm}\rfloor$, height likewise. Channel meaning:

| Channel | `ARStandardCost` use | `ARRobustCost` use |
|---|---|---|
| `.x` (channel0) | track cost value $m_x$ (0 = on track, rising to $\ge$ `boundary_threshold` at boundary) | constraint value (hard boundary indicator, clipped to 1) |
| `.y` | unused | track positioning cost $m_y$ |
| `.z` | unused | desired speed $m_z$ at this location |
| `.w` | unused | heading term $m_w$ |

World-to-texture mapping: `coorTransform(x,y,&u,&v,&w)` computes the projective transform

$$
\begin{bmatrix}u\\v\\w\end{bmatrix} = \begin{bmatrix}r_{c1}&r_{c2}&\mathrm{trs}\end{bmatrix}\begin{bmatrix}x\\y\\1\end{bmatrix},
\qquad (u',v')=(u/w,\; v/w)
$$

> **In words:** converts a world position $(x,y)$ into normalised map coordinates $(u',v')$ between 0 and 1 (a scale-and-shift, then a divide by $w$), so the cost can look up the right texture cell.

with `params_.r_c1`, `r_c2`, `trs` (`float3`). `loadTrackData` sets $R=\mathrm{diag}(1/(x_{max}-x_{min}),\,1/(y_{max}-y_{min}),\,1)$ and $\mathrm{trs}=(-x_{min}/(x_{max}-x_{min}),\,-y_{min}/(y_{max}-y_{min}),\,1)$, so $(u',v')\in[0,1]^2$ are normalised texture coordinates. The texture uses clamp addressing, **point** filtering, `normalizedCoords=1` (so outside the map the border texel repeats). Host-side `queryTextureTransformed` mimics this using `track_costs_` (nearest cell: `round(u'*width - 0.5)` clamped).

Texture management (all host): `changeCostmapSize(w,h)` (allocates `cudaArray` float4, zero-filled; returns false if both < 0), `clearCostmapCPU(w=-1,h=-1)`, `costmapToTexture()` (copies `track_costs_` into the array, rebuilds the texture object, writes the handles into `cost_d_`), `updateTransform(Eigen::MatrixXf m, Eigen::ArrayXf trs)` (writes `r_c1`,`r_c2`,`trs`, uploads if GPU set), `getRotation()`, `getTranslation()`, `getTrackCostCPU()`, `getWidth()/getHeight()`. `paramsToDevice()` copies `params_`, and `width_`/`height_` (copied with `sizeof(float)`, harmless since the ints are 4 bytes). `freeCudaMem()` frees the `cudaArray` then the base. See also [../nn_and_textures/README.md](../nn_and_textures/README.md) for the generic texture helpers.

Order of use: construct, `GPUSetup()`, `loadTrackData(path)` (needs `cost_d_` to exist because `costmapToTexture` writes into it), `setParams`.

## `ARStandardCostParams : CostParams<2>`

| Field | Type | Default | Symbol |
|---|---|---|---|
| `desired_speed` | float | `6.0` | $v^*$ (m/s) |
| `speed_coeff` | float | `4.25` | $w_s$ |
| `track_coeff` | float | `200.0` | $w_t$ |
| `max_slip_ang` | float | `1.25` | $\beta_{max}$ (rad) |
| `slip_coeff` | float | `10.0` | $w_\beta$ |
| `track_slop` | float | `0` | $\epsilon_t$ |
| `crash_coeff` | float | `10000` | $C$ |
| `boundary_threshold` | float | `0.65` | $m_{th}$ |
| `grid_res` | int | `10` | unused by the cost (marked TODO remove) |
| `r_c1`, `r_c2`, `trs` | `float3` | uninitialised until `updateTransform`/`loadTrackData` | transform |
| `control_cost_coeff[0..1]` | float | `0, 0` (steering, throttle) | feedback cost only |
| `discount` | float | `1.0` | $\gamma_d$ |

Meaning of the symbols: $v^*$ target speed, $w_s$ speed-error weight, $w_t$ and $\epsilon_t$ weight on, and tolerated amount of, distance from the track centre, $\beta_{max}$ and $w_\beta$ allowed sideways slip angle and its weight, $C$ the crash penalty, $m_{th}$ the map value at which the car counts as off the track, $\gamma_d$ the per-step discount on the crash penalty.

## `ARStandardCost` math (device `computeStateCost`)

Evaluation order matters because the terms read/write `crash_status` $z\in\{0,1\}$:

1. **Track** (`getTrackCost`): $m_f=m_x(p_f)$, $m_b=m_x(p_b)$,
$$
c_{track} = \begin{cases}0 & \bar m<\epsilon_t\\ w_t\,\bar m & \text{otherwise}\end{cases},\quad \bar m=\tfrac12(|m_f|+|m_b|)
$$

> **In words:** $\bar m$ is the average map value under the front and back points (0 = on the track, larger = nearer the edge). Within the slop $\epsilon_t$ the car pays nothing; beyond it the penalty grows linearly with $\bar m$.

and if $m_f\ge m_{th}$ or $m_b\ge m_{th}$ then $z\leftarrow 1$ (the car is at or over the track boundary, so it is flagged as crashed).
2. **Speed** (`getSpeedCost`): $c_{speed} = w_s\,(s_4-v^*)^2$ penalises driving faster or slower than the target speed $v^*$ (L1 $|\cdot|$ if protected member `l1_cost_` is true; it has no setter and defaults to `false`).
3. **Stabilising** (`getStabilizingCost`): if $|s_4|>0.001$: slip $\beta=-\arctan(s_5/|s_4|)$,
$$
c_{stab}=w_\beta\beta^2 + C\cdot\mathbb 1[|\beta|>\beta_{max}]
$$

> **In words:** the slip angle $\beta$ is how far the car's velocity points away from its heading (sideways sliding). The cost penalises slip quadratically, plus a big extra penalty $C$ if the slip exceeds the limit $\beta_{max}$.

and if $|s_3|>\pi/2$ (rolled over) then $z\leftarrow1$.
4. **Crash** (`getCrashCost`), using the updated $z$: $c_{crash} = \gamma_d^{\,t}\,C\,z$ is a large fixed penalty once the car has crashed, shrunk by the discount $\gamma_d^t$ for later steps. Because $z$ persists, once set every later step in that rollout pays $C\gamma_d^t$.

$$
c = \min\!\big(c_{speed}+c_{crash}+c_{track}+c_{stab},\; 10^{16}\big),\qquad c=10^{16}\text{ if NaN}
$$

> **In words:** the total cost of one step is the sum of the speed, crash, track and slip penalties, capped at $10^{16}$; a NaN is replaced by the cap so a broken rollout is simply treated as very bad.

(`MAX_COST_VALUE = 1e16`). $\phi\equiv0$ (`terminalCost` host and device). Only the **device** `computeStateCost` is defined; the host `computeStateCost` falls back to the base class (throws). The helper terms are `__host__ __device__` and can be called on the CPU (`getTrackCost` then reads `track_costs_`).

## `ARRobustCostParams : ARStandardCostParams`

Adds `heading_coeff = 0.0` ($w_h$) and changes the defaults:

| Field | Default |
|---|---|
| `desired_speed` | `-1` (meaning: take speed from map channel `.z`) |
| `max_slip_ang` | `1.5` |
| `track_coeff` | `33.0` |
| `slip_coeff` | `0.0` |
| `speed_coeff` | `20.0` |
| `crash_coeff` | `125000` |
| `boundary_threshold` | `0.75` |
| `track_slop` | `0` |
| `control_cost_coeff[0..1]` | `0, 0` |

## `ARRobustCost` math

Class `ARRobustCostImpl<CLASS_T, PARAMS_T = ARRobustCostParams> : ARStandardCostImpl<CLASS_T, PARAMS_T>`; `ARRobustCost` is the concrete type. Methods (`__host__ __device__`): `getStabilizingCost(const float* s)`, `getCostmapCost(const float* s)`, `computeStateCost(const float* s, int t, float* theta_c, int* crash)`, plus host `computeStateCost(Eigen::Ref<const output_array>, t, crash)` that forwards. `crash_status` is **not** written; instead penalties are graded and added directly. `terminalCost` is inherited (0).

**Stabilising:** slip $\beta=|{-\arctan(s_5/|s_4|)}|$ ($\beta=0$ if $|s_4|<0.001$).
$$
c_{stab}= w_\beta\,\beta + \begin{cases}
\dfrac{\min(1,\beta/\beta_{max})-0.75}{0.25}\,C & \beta\ge 0.75\,\beta_{max}\\[4pt]
0&\text{else}\end{cases}
$$

> **In words:** penalises sideways sliding linearly with the slip angle $\beta$ (absolute value). Above 75 % of the limit $\beta_{max}$ an extra penalty ramps from 0 up to $C$ at the limit, so the cost rises gradually rather than jumping.

and the penalty is replaced by $C$ if $|s_3|\ge\pi/2$. (Linear, not squared, slip term; the ramp starts at 75 % of the max angle.)

**Costmap cost:** with $m(p_f)$ and $m(p_b)$ the sampled `float4`s,
$$
g=\min\big(1,\max(m_x(p_f),m_x(p_b))\big);\quad
c_{con}=\begin{cases}\dfrac{g-m_{th}}{1-m_{th}}\,C & g\ge m_{th}\\0&\text{else}\end{cases}
$$

> **In words:** $g$ is the worst (largest) boundary value under the two probe points, capped at 1. Below the threshold $m_{th}$ there is no penalty; above it the penalty ramps from 0 to the crash value $C$ as $g$ goes from $m_{th}$ to 1.

$$
c_{track}= \begin{cases}w_t\,m_y(p_f)& m_y(p_f)>\epsilon_t\\0&\text{else}\end{cases}
\qquad
c_{speed}= w_s\,\big|s_4 - v_{ref}\big|,\; v_{ref}=\begin{cases}m_z(p_f)& v^*=-1\\ v^*&\text{else}\end{cases}
$$

> **In words:** $c_{track}$ charges $w_t$ times the map's positioning cost $m_y$ at the front point (ignored below the slop $\epsilon_t$). $c_{speed}$ penalises the absolute speed error against a reference speed, taken from the map when $v^*=-1$, else from $v^*$.

$$
c_{head}= w_h\,\big|\sin\psi + m_w(p_f)\big|
$$

> **In words:** the heading term $c_{head}$ penalises, with weight $w_h$, the mismatch between the car's heading (through $\sin\psi$) and a desired heading value $m_w$ stored in the map at the front point.

Total $c=\min(c_{stab}+c_{con}+c_{track}+c_{speed}+c_{head},10^{16})$ (NaN $\to10^{16}$). Only the front point is used for track/speed/heading channels; both points for the constraint. Note `desired_speed == -1` is tested by exact equality.

Quirks: `ARRobustCostImpl::getCostFunctionName()` lacks `const`/`override`, so it does not override the base virtual (the standard name is returned). The robust class sets `crash_status` never, so controllers that read crash status see no crashes.

## Usage

```cpp
ARStandardCost cost;
cost.GPUSetup();                       // allocate device copy
cost.loadTrackData("/path/to/map.npz"); // fills texture + transform
auto p = cost.getParams();
p.desired_speed = 8.0f;
cost.setParams(p);
```
