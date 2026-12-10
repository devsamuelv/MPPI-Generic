# Cartpole Dynamics

Classic cart-pole swing-up system: a cart on a rail driven by a horizontal force with a free-swinging pole. Implemented analytically on host and device with an analytic Jacobian. Integration is the base-class explicit Euler.

**Source:** `include/mppi/dynamics/cartpole/cartpole_dynamics.cuh`, `include/mppi/dynamics/cartpole/cartpole_dynamics.cu`

## Vectors

| Index (`StateIndex`) | Name | Unit | Meaning |
|---|---|---|---|
| 0 | `POS_X` | m | cart position $x$ |
| 1 | `VEL_X` | m/s | cart velocity $\dot x$ |
| 2 | `THETA` | rad | pole angle $\theta$ (0 = pointing up in the equations below) |
| 3 | `THETA_DOT` | rad/s | pole angular rate $\dot\theta$ |

Control (`ControlIndex`): `FORCE` (N) — $F$. Output (`OutputIndex`): `POS_X, VEL_X, THETA, THETA_DOT` (identical to the state; default `stateToOutput`).

## Parameters: `CartpoleDynamicsParams`

| Field | Type | Default | Symbol |
|---|---|---|---|
| `cart_mass` | `float` | `1.0` | $m_c$ |
| `pole_mass` | `float` | `1.0` | $m_p$ |
| `pole_length` | `float` | `1.0` | $l_p$ |

Gravity is `const float gravity_ = 9.81` (protected member, $g$), not in params.

## Equations of motion

With $s=\sin\theta$, $c=\cos\theta$:

$$
\dot x = v,\qquad
\dot v = \frac{F + m_p s\,(l_p\dot\theta^2 + g c)}{m_c + m_p s^2}
$$

> **In words:** State is cart position $x$, cart velocity $v$, pole angle $\theta$ and angular rate $\dot\theta$; $F$ is the horizontal push on the cart. Position changes at the velocity, and the cart accelerates from the push plus the pole's swinging (centrifugal $l_p\dot\theta^2$ and gravity $g$ terms), divided by the effective inertia.

$$
\dot\theta = \dot\theta,\qquad
\ddot\theta = \frac{-F c - m_p l_p \dot\theta^2 c s - (m_c+m_p) g s}{l_p\,(m_c + m_p s^2)}
$$

> **In words:** The angle changes at the angular rate; the pole's angular acceleration comes from the cart push $-Fc$ (shoving the cart tips the pole back), a centrifugal coupling, and gravity $-(m_c+m_p)g s$ pulling the pole away from upright, scaled by pole length.

Code mapping: `state_der[POS_X]` $=\dot x$, `[VEL_X]` $=\dot v$, `[THETA]` $=\dot\theta$, `[THETA_DOT]` $=\ddot\theta$; `m_c, m_p, l_p` = `params_.cart_mass/pole_mass/pole_length`.

Device version differences: it first wraps $\theta$ with `angle_utils::normalizeAngle` and uses the fast intrinsics `__sinf/__cosf` (slightly different numerics than the host `sinf/cosf`; the host version does not normalise, which is irrelevant for sin/cos).

No constraints beyond the base-class control clamping/deadband (`control_rngs_` default unbounded). The state is not wrapped by `updateState`, so $\theta$ grows unbounded in rollouts (use a cost that wraps angles).

## Jacobians

`computeGrad(state, control, A, B)` writes the analytic nonzero entries and returns `true`: `A(0,1)=1`, `A(1,2)`, `A(1,3)`, `A(2,3)=1`, `A(3,2)`, `A(3,3)`, `B(1,0)`, `B(3,0)`. Entries not written are left untouched (pass zeroed matrices). It uses the same $\dot v,\ddot\theta$ expressions as above differentiated wrt $\theta,\dot\theta,F$; note `B(3,0) = -cos θ / (l_p (m_c + m_p sin²θ))` and `B(1,0) = 1/(m_c + m_p sin²θ)`.

## API

| Member | Notes |
|---|---|
| `CartpoleDynamics(float cart_mass=1, float pole_mass=1, float pole_length=1, cudaStream_t stream=0)` | builds params from the args |
| `getCartMass/getPoleMass/getPoleLength/getGravity()` | `__host__ __device__` getters |
| `computeDynamics` (host Eigen / device `float*`) | above equations |
| `computeGrad` | above |
| `printState(Eigen)`, `printState(float*)`, `printParams()` | prints with `printf` |
| `stateFromMap(map)` | keys `"POS_X"`, `"VEL_X"`, `"THETA"`, `"THETA_DOT"` (throws `std::out_of_range` if missing) |

## Usage

```cpp
#include <mppi/dynamics/cartpole/cartpole_dynamics.cuh>
CartpoleDynamics model(1.0f, 1.0f, 1.0f);           // m_c, m_p, l_p
CartpoleDynamics::state_array x = model.getZeroState(), x_next, xdot;
CartpoleDynamics::control_array u; u << 5.0f;
CartpoleDynamics::output_array y;
model.step(x, x_next, xdot, u, y, 0.0f, 0.02f);     // one Euler step on the host
std::array<float2, 1> rng{{ make_float2(-10.f, 10.f) }};
model.setControlRanges(rng);                        // force limits
```

Typical controller instantiation: `VanillaMPPIController<CartpoleDynamics, CartpoleQuadraticCost, DDPFeedback<CartpoleDynamics, N>, N, 2048>` (see [../project/README.md](../project/README.md)).
