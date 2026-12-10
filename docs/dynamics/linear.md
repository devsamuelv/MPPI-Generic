# Linear Dynamics

Generic linear time-invariant system $\dot x = A x + B u$ of arbitrary dimension, templated on the dimensions. `A` and `B` are stored as plain float arrays in the params struct, so they are copied to the device with the params and (when requested) staged into shared memory.

**Source:** `include/mppi/dynamics/linear/linear.cuh`, `include/mppi/dynamics/linear/linear.cu`

## Parameters: `LinearDynamicsParams<STATE_DIM = 1, CONTROL_DIM = 1>`

| Field / method | Meaning |
|---|---|
| `float A[STATE_DIM*STATE_DIM]` (default 0) | state matrix $A$, Eigen column-major memory order |
| `float B[STATE_DIM*CONTROL_DIM]` (default 0) | input matrix $B$ |
| `setA(Eigen::Ref<state_matrix>)`, `setB(Eigen::Ref<control_matrix>)` | `memcpy` from Eigen |
| `getA()`, `getB()` | return `Eigen::Map` views over the arrays (const overloads return `float*`) |
| `state_matrix`, `control_matrix` | `Eigen::Matrix<float,S,S>`, `<float,S,C>` typedefs |

Index enums: only `NUM_STATES = STATE_DIM`, `NUM_CONTROLS = CONTROL_DIM`, `NUM_OUTPUTS = STATE_DIM` (no named elements).

## Classes

- `LinearDynamicsImpl<CLASS_T, PARAMS_T = LinearDynamicsParams<1,1>>` — CRTP implementation so that subclasses can extend it (the `CLASS_T` is the most-derived class).
- `LinearDynamics<S, C>` — concrete `LinearDynamicsImpl<LinearDynamics<S,C>, LinearDynamicsParams<S,C>>` with constructors `(cudaStream_t = nullptr)` and `(DYN_PARAMS_T& params, cudaStream_t = nullptr)`.

## Equations

$$
\dot x = A x + B u,\qquad x_{t+1} = x_t + \dot x\,\Delta t,\qquad y = x_{t+1}
$$

> **In words:** The state's rate of change is a fixed linear mix of the current state ($A$, how the system drifts by itself) and the controls ($B$, how inputs push it). Euler integration advances the state by that rate times $\Delta t$, and the cost sees the full state.

`step` is overridden (host and device) to fuse everything: host computes `state_der = A*state + B*control; next_state = state + state_der*dt; stateToOutput`. Device uses `mppi::matrix_multiplication::gemm1<S,S,1,THREAD_Y>(A, state, state_der)` then `gemm1<S,C,1,THREAD_Y>(B, control, state_der, 1.0f, 1.0f)` (accumulate), then writes `next_state[i]` and `output[i]` with a `threadIdx.y` stride. `computeDynamics` is therefore never used by `step`. Linear `computeGrad` returns `true` with `A = params.getA()`, `B = params.getB()` (exact Jacobian).

## Shared memory

The constructors set `SHARED_MEM_REQUEST_GRD_BYTES = sizeof(PARAMS_T)`. The device `initializeDynamics` copies `params_` into `theta_s` (`*(PARAMS_T*)theta_s = params_`) and device `step` reads `A`,`B` from shared memory whenever `getGrdSharedSizeBytes() != 0` (always, with these constructors).

## API

| Member | Notes |
|---|---|
| `setA(A, synchronize=false)`, `setB(B, synchronize=false)` | update params and call `paramsToDevice(synchronize)`; arguments typed `dfdx` / `dfdu` |
| `computeGrad`, `step` (host, device), `initializeDynamics` (device) | above |
| `stateFromMap` | keys `"x_0" … "x_{S-1}"` |
| `getDynamicsModelName()` | `"Linear Dynamics"` |

## Usage

```cpp
using DYN = LinearDynamics<2, 1>;
DYN model;
DYN::dfdx A; A << 0, 1, 0, 0;
DYN::dfdu B; B << 0, 1;
model.setA(A);
model.setB(B);
std::array<float2, 1> rng{{ make_float2(-1.f, 1.f) }};
model.setControlRanges(rng);
model.GPUSetup();   // controllers do this automatically
```

## Gotchas

- `linear.cu` includes `<mppi/dynamics/racer_dubins/racer_dubins.cuh>` (unneeded for the code; odd include).
- The device `gemm1` argument order/layout assumes the column-major storage that `Eigen::Map` uses for `A`/`B`.
- No state or output beyond the identity output; custom outputs require subclassing via `LinearDynamicsImpl`.
