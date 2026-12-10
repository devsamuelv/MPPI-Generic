# Quadrotor costs

`QuadrotorQuadraticCost` regulates a quadrotor to a 13-D goal state with squared position/velocity/attitude/angular-rate errors. `QuadrotorMapCost` is a racing cost for a gate-following mission: costmap track cost (via `TwoDTextureHelper`), gate sides, height interpolation between waypoints, heading-to-gate, speed, attitude regularisation and a negative gate-pass reward.

**Source:** `include/mppi/cost_functions/quadrotor/quadrotor_quadratic_cost.cuh`, `.../quadrotor_quadratic_cost.cu`, `.../quadrotor_map_cost.cuh`, `.../quadrotor_map_cost.cu`

Frame: **NWU** (x north, y west, z up). Output vector $y$ (13): $x=(y_0..y_2)$ position (m), $v=(y_3..y_5)$ velocity (m/s), $q=(y_6..y_9)=(q_w,q_x,q_y,q_z)$, $\omega=(y_{10}..y_{12})$ angular rate (rad/s). Controls: roll rate, pitch rate, yaw rate (rad/s), thrust (N). Dynamics: [../dynamics/README.md](../dynamics/README.md).

## `QuadrotorQuadraticCost`

`Cost<QuadrotorQuadraticCost, QuadrotorQuadraticCostParams, QuadrotorDynamicsParams>`.

### `QuadrotorQuadraticCostParams : CostParams<4>`

| Field | Default | Symbol |
|---|---|---|
| `s_goal[13]` | `{0,0,0, 0,0,0, 1,0,0,0, 0,0,0}` | goal $y^*$ (hover at origin, identity quaternion); accessors `x_goal()`, `v_goal()`, `q_goal()`, `w_goal()` |
| `x_coeff` | `1.0` | $w_x$ |
| `v_coeff` | `1.0` | $w_v$ |
| `use_euler` | `true` | choose Euler-angle vs quaternion attitude error |
| `q_coeff` | `1.0` | $w_q$ (quaternion mode) |
| `roll_coeff`, `pitch_coeff`, `yaw_coeff` | `1.0` each | $w_\phi,w_\theta,w_\psi$ (Euler mode) |
| `w_coeff` | `1.0` | $w_\omega$ |
| `terminal_cost_coeff` | `0` | $w_T$ |
| `control_cost_coeff[0..3]` | `2.0` | feedback cost only |

`getDesiredState()` returns `s_goal` as `Eigen::Matrix<float,13,1>`.

### Math

$q_e = q \ominus q^*$ (`mppi::math::QuatSubtract`, relative rotation); in Euler mode $(\phi_e,\theta_e,\psi_e)=$ `Quat2EulerNWU(q_e)`.

$$
c = w_x\|x-x^*\|^2 + w_v\|v-v^*\|^2 + w_\omega\|\omega-\omega^*\|^2 + c_{att},
$$

> **In words:** $c$ adds up squared errors in position $x$, velocity $v$ and angular rate $\omega$ from their goals (weights $w_x,w_v,w_\omega$), plus an attitude (tilt) error $c_{att}$ measured by the relative rotation $q_e$ between current and goal orientation.

$$
c_{att}=\begin{cases}
w_\phi\phi_e^2+w_\theta\theta_e^2+w_\psi\psi_e^2 & \texttt{use\_euler}\\
w_q\sum_{j=0}^{3} q_{e,j}^2 & \text{otherwise (intended)}
\end{cases}
$$

> **In words:** attitude error is the sum of squared roll, pitch and yaw errors (Euler mode, weights $w_\phi,w_\theta,w_\psi$) or a weighted sum of the quaternion error components (quaternion mode); either way it is zero when the drone is oriented like the goal.

$$
\phi(y) = w_T\,c(y)
$$

> **In words:** the terminal cost is the same quadratic error evaluated at the final state, scaled by $w_T$ (zero by default, i.e. off).


Device version NaN-guards: result $=10^{16}$ if NaN (`MAX_COST_VALUE`). Quirks (verify before relying on quaternion mode): the **device** quaternion branch uses $w_q\,q_{e,j}$ (unsquared components, indices 6..9) rather than squares; the **host** quaternion branch builds a 4-vector/4-coefficient array and assigns the product to a `Vector3f`, a size mismatch, so `use_euler = false` is only reliably exercised on the device and should be treated as unsupported on the host. Euler mode (default) is consistent on host and device. `terminalCost` calls `computeStateCost` with default args and scales by $w_T$.

## `QuadrotorMapCost`

`QuadrotorMapCostImpl<CLASS_T, PARAMS_T = QuadrotorMapCostParams> : Cost<CLASS_T, PARAMS_T, QuadrotorDynamicsParams>`; `QuadrotorMapCost` is concrete. Name `"Quadrotor Map Cost"`.

### `QuadrotorMapCostParams : CostParams<4>`

| Field | Type | Default | Symbol / meaning |
|---|---|---|---|
| `r_c1`, `r_c2`, `trs` | `float3` | uninitialised | legacy transform (see `coorTransform`) |
| `attitude_coeff` | float | `10` | $w_a$ |
| `crash_coeff` | float | `1000` | $C$ |
| `dist_to_waypoint_coeff` | float | `0.0` | $w_d$ |
| `heading_coeff` | float | `5` | $w_h$ |
| `heading_power` | float | `1.0` | $p_h$ |
| `height_coeff` | float | `5` | $w_z$ |
| `track_coeff` | float | `10` | $w_t$ |
| `speed_coeff` | float | `5` | $w_s$ |
| `track_slop` | float | `0.0` | $\epsilon_t$ |
| `gate_pass_cost` | float | `-150` | $R_g$ (reward, negative cost) |
| `curr_waypoint`, `prev_waypoint` | `float4` | `(0,0,0,0)` | $(x,y,z,\text{heading})$ |
| `curr_gate_left/right`, `prev_gate_left/right` | `float3` | zeros | gate edge points |
| `end_waypoint` | `float4` | NaN | last waypoint (unused in the cost bodies) |
| `desired_speed` | float | `5` | $v^*$ (m/s) |
| `gate_margin` | float | `0.5` | $m_g$ (m) |
| `min_dist_to_gate_side` | float | `0.5` | $d_{side}$ (m) |
| `track_boundary_cost` | float | `2.5` | $m_{b}$: map value above which we are off track |
| `gate_width` | float | `2.15` | $W$ (m); half-width used to place gate edges |
| `control_cost_coeff[0..3]` | float | `1` | roll, pitch, yaw, throttle (feedback cost only) |

Meaning of the symbols: $w_a$ penalty on roll/pitch tilt, $C$ crash/off-map penalty, $w_d$ distance to the current gate, $w_h$ and $p_h$ weight and power of the heading-to-gate error, $w_z$ height-error weight, $w_t$ and $\epsilon_t$ weight on, and tolerated amount of, track-map cost, $w_s$ and $v^*$ speed weight and target, $R_g$ reward for passing a gate, $m_g$ gate-pass distance, $d_{side}$ gate-post clearance, $W$ gate width.

Mutators: `updateWaypoint(x,y,z,heading=0)` (if changed: `prev ← curr`, set `curr_waypoint`, and gate edges $=(x\pm\cos h\,W,\ y\pm\sin h\,W,\ z)$ via `updateGateBoundaries`, returns whether it changed) and `updateGateBoundaries(lx,ly,lz,rx,ry,rz)` (shifts curr → prev, returns changed).

### Cost terms (device `computeStateCost`)

Notation: $p=(y_0,y_1,y_2)$, $p^c$/$p^p$ current/previous waypoints, $d_g=\|p-p^c\|_3$.

1. **Costmap** (`computeCostmapCost`, device only). Uses `tex_helper_` texture index `0`; returns 0 if `!checkTextureUse(0)`. Texture coords $\tau=$ `worldPoseToTexCoord(0, p)`, then
$$
c_{map}= C\,\mathbb 1[\tau\notin[0,1]^2] + w_t\,m\,\mathbb 1[m>\epsilon_t] + C\,\mathbb 1[m>m_b],\quad m=\text{queryTexture}(0,\tau)
$$

> **In words:** $c_{map}$ charges a large penalty $C$ for leaving the map or being beyond the boundary value $m_b$, and otherwise $w_t$ times the map value $m$ (distance from the track centreline) once it exceeds the slop $\epsilon_t$, so the quad is pulled onto the track.

(the query value is the map's distance-from-centreline cost). See [../nn_and_textures/README.md](../nn_and_textures/README.md).
2. **Gate side** (`computeGateSideCost`): gate vector $g=p^c_{left}-p^c_{right}$ (xy), $r=p_{xy}-p^c_{right}$, perpendicular $\pi=r\times g$ (2D cross, **not** normalised by $\|g\|$), projection $s_r=\dfrac{r\cdot g}{g\cdot g}$ (0 at right edge, 1 at left edge).
$$
c_{gate}=\begin{cases}C\,|s_r| & |\pi|<d_{side}\ \land\ \big(s_r\in[-0.5,0)\ \lor\ s_r\in(1,1.5]\big)\\0&\text{else}\end{cases}
$$

> **In words:** $s_r$ says where the quad is along the line between the right and left gate posts (0 = right post, 1 = left post). If it is within $d_{side}$ of that line while $s_r$ lies just outside the gate (beyond a post), it pays $C|s_r|$, i.e. it is hitting a post.

i.e. penalises flying through the gate posts. In the device cost, `gate_cost != 0` sets `*crash_status = 1`.
3. **Height** (`computeHeightCost`): $d_1=\|p_{xy}-p^p_{xy}\|$, $d_2=\|p_{xy}-p^c_{xy}\|$, $w_1=d_1/(d_1+d_2+10^{-3})$, $w_2=d_2/(d_1+d_2+10^{-3})$, reference height $z_r=(1-w_1)p^p_z+(1-w_2)p^c_z$, $e=(y_2-z_r)^2$:
$$
c_{height}=w_z\,e + 400\cdot\mathbb 1[e>W]
$$

> **In words:** the desired height $z_r$ is a blend of the previous and current waypoint heights, weighted by how close the quad is to each in the horizontal plane. The cost is $w_z$ times the squared height error $e$, plus 400 if $e$ exceeds the gate width $W$.

(a dead branch `e<0` never fires).
4. **Heading** (`computeHeadingCost`): the velocity is rotated by `Quat2DCM(q)` ($R\,v$) and the heading is $\psi_v=\operatorname{atan2}((Rv)_y,(Rv)_x)$; the bearing to the gate is $\psi_g=\operatorname{atan2}(p^c_y-y_1,\,p^c_x-y_0)$:
$$
c_{head}= w_h\,\big|\mathrm{shortestAngularDistance}(\psi_g,\psi_v)\big|^{p_h}\ \text{ if } d_g>m_g,\ \text{else }0
$$

> **In words:** penalises (with weight $w_h$, sharpened by the power $p_h$) the angle between the direction the quad is moving and the direction toward the current gate, but only while farther than the margin $m_g$ from the gate. It makes the quad fly towards the gate.

5. **Speed**: $c_{speed}= w_s\,(\sqrt{v_x^2+v_y^2}-v^*)^2$ (horizontal speed; penalises flying faster or slower than the target speed $v^*$).
6. **Stabilising**: $(\phi,\theta,\cdot)=$ `Quat2EulerNWU(q)`; $c_{att}=w_a(\phi^2+\theta^2)$ (penalises roll and pitch, i.e. tilting away from level).
7. **Waypoint distance**: $c_{wp}=w_d\,d_g^2$ (penalises distance to the current gate; disabled by default; **in the device cost it is computed but not added to the sum**; it is added in the host version).
8. **Gate pass**: $+R_g$ if $d_g<m_g$ (a negative cost, i.e. a bonus, for getting within the margin $m_g$ of the gate).
9. **Crash**: $+C\cdot z$, $z$ = `*crash_status` (a large penalty once a gate post has been hit, including the value set in step 2 this step and persisted from earlier steps).

$$
c_{dev}=c_{map}+c_{gate}+c_{height}+c_{head}+c_{speed}+c_{att}+R_g\mathbb 1[d_g<m_g]+C z
$$

> **In words:** total device step cost is the sum of the map, gate-post, height, heading, speed and tilt penalties, plus the gate-pass bonus $R_g$ (negative) when close to the gate, plus $C$ once crashed ($z=1$).


The **host** `computeStateCost` has no costmap term (`// TODO query texture on CPU`), no crash term, includes $c_{wp}$, and does not touch `crash_status`. `terminalCost` is 0 on both.

Debug `printf`s in the device terms ("hitting the gate?", "left the map", "Hitting a gate") fire for thread $(0,0,0)$ of block $(0,0,0)$.

### Texture/GPU management

- `tex_helper_` (`TwoDTextureHelper<float>*`, constructed `new TwoDTextureHelper<float>(1, stream)` with 1 texture) is owned and deleted by the cost. Add a map through it (`tex_helper_->setExtent`, `updateTexture`, `updateResolution`, `enableTexture`, ... see the texture-helper docs) before use.
- `GPUSetup()` calls `tex_helper_->GPUSetup()`, the base `GPUSetup()`, then copies `tex_helper_->ptr_d_` into `cost_d_->tex_helper_`. `paramsToDevice()` calls `tex_helper_->copyToDevice()` then `Cost::paramsToDevice()`. `freeCudaMem()` frees the helper then the base. `bindToStream` forwards to the helper.
- Legacy AutoRally-style members/functions are present (`loadTrackData(npz)`, `changeCostmapSize`, `costmapToTexture`, `updateTransform`, `coorTransform`, `queryTexture(Transformed)`, `track_costs_`, `costmap_tex_d_`) but the active cost uses only `tex_helper_`. `loadTrackData` has the same `.npz` layout as in [autorally_costs.md](autorally_costs.md).

### Usage

```cpp
QuadrotorMapCost cost;
cost.GPUSetup();
// configure cost.tex_helper_ with the track costmap (texture 0) ...
cost.updateWaypoint(5.0f, 1.0f, 2.0f, 0.3f);   // x, y, z, gate heading
auto p = cost.getParams();
p.desired_speed = 6.0f;
cost.setParams(p);
```
