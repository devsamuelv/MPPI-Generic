# AutoRally Neural-Network Vehicle Model

`NeuralNetModel<S_DIM, C_DIM, K_DIM>` models the AutoRally vehicle: planar kinematics are analytic, while the body-frame dynamic states (roll, longitudinal/lateral velocity, yaw rate) are predicted by a fully-connected feed-forward network (`FNNHelper<>`, see [../nn_and_textures/README.md](../nn_and_textures/README.md)) whose output is the state derivative.

**Source:** `include/mppi/dynamics/autorally/ar_nn_model.cuh`, `include/mppi/dynamics/autorally/ar_nn_model.cu`

## Template parameters

| Parameter | Meaning |
|---|---|
| `S_DIM` | state dimension (must equal `NNDynamicsParams::NUM_STATES` = 7; `STATE_DIM` actually comes from the params struct) |
| `C_DIM` | control dimension (2) |
| `K_DIM` | number of leading state entries **not** fed to the network. `DYNAMICS_DIM = S_DIM - K_DIM` (static const) is the number of NN-predicted state derivatives. AutoRally: `K_DIM = 3`, `DYNAMICS_DIM = 4`. |

Typical type: `NeuralNetModel<7, 2, 3>`.

The network layout is hard-wired in both constructors: `FNNHelper<>` with layer sizes `{6, 32, 32, 4}` (input = 4 states + 2 controls, output = 4). Weights are loaded afterwards with `loadParams(path)` (an `.npz` file) or `updateModel(description, data)`.

## Vectors: `NNDynamicsParams`

| Index | State | Control | Output |
|---|---|---|---|
| 0 | `POS_X` (world x) | `STEERING` | `POS_X` |
| 1 | `POS_Y` | `THROTTLE` | `POS_Y` |
| 2 | `YAW` | – | `YAW` |
| 3 | `ROLL` | – | `ROLL` |
| 4 | `BODY_VEL_X` ($u_x$) | – | `BODY_VEL_X` |
| 5 | `BODY_VEL_Y` ($u_y$) | – | `BODY_VEL_Y` |
| 6 | `YAW_RATE` ($\dot\psi$ state) | – | `YAW_RATE` |
| – | – | – | `FILLER_1` (index 7) |

`OUTPUT_DIM = 8` while `STATE_DIM = 7`; the default `stateToOutput` copies the first $\min(8,7)=7$ entries and leaves `FILLER_1` unset. The params struct has no numeric fields.

## Equations

Kinematics (host `computeKinematics`, device `computeKinematics`, run by `threadIdx.y==0`):

$$
\dot x = u_x\cos\psi - u_y\sin\psi,\qquad
\dot y = u_x\sin\psi + u_y\cos\psi,\qquad
\dot\psi = -\dot\psi_{\text{state}}
$$

> **In words:** Position changes follow the car's body-frame speeds $(u_x,u_y)$ rotated into the world by heading $\psi$; the heading rate is the negated yaw-rate state (a sign convention of the pose estimate). These parts are exact geometry, not learned.

(the comment in source: the pose estimate gives the negative yaw derivative; `state_der(2) = -state(6)`.)

Learned part, with $z = [x_{K}, \dots, x_{S-1}, u]$ (the last `DYNAMICS_DIM` states followed by the controls) and network $\mathrm{FNN}$:

$$
\dot x_{K:S} = \mathrm{FNN}(z)
$$

> **In words:** A neural network takes the car's current dynamic states (roll, body velocities, yaw rate) and the controls, and predicts how those same states change, learned from driving data rather than derived from physics.

i.e. `input(i) = state(i + S_DIM - DYNAMICS_DIM)`, `input(DYNAMICS_DIM + j) = control(j)`, and `state_der(i + S_DIM - DYNAMICS_DIM) = output[i]`. Roll, $\dot u_x$, $\dot u_y$, $\dot\psi$ are thus network outputs. Integration: base-class Euler.

## Jacobians

`computeGrad` returns `true`. It builds a $S\times(S+C)$ matrix `jac` with analytic rows 0–2 of the kinematics

$$
\frac{\partial \dot x}{\partial\psi} = -\sin\psi\,u_x-\cos\psi\,u_y,\ \frac{\partial \dot x}{\partial u_x}=\cos\psi,\ \frac{\partial \dot x}{\partial u_y}=-\sin\psi,\ \dots,\ \frac{\partial\dot\psi}{\partial\psi_{\text{state}}}=-1
$$

> **In words:** The Jacobian says how each rate of change responds to a small change in heading or speed (e.g. $\partial\dot x/\partial u_x=\cos\psi$: more forward speed moves the car along its heading). These are used by feedback controllers to linearise the model.

then runs a forward pass (`computeDynamics`) and adds the network Jacobian from `helper_->computeGrad(ip_delta)` into the bottom-right block `jac.bottomRightCorner(DYNAMICS_DIM, DYNAMICS_DIM + C_DIM)`. `A = jac.leftCols(S_DIM)`, `B = jac.rightCols(C_DIM)`.

## GPU and shared memory

- `helper_` is a heap `FNNHelper<>*` created in the constructor. `GPUSetup()` calls `helper_->GPUSetup()`, then the parent `GPUSetup()`, then copies the device network pointer (`helper_->network_d_`) into `model_d_->helper_`.
- `paramsToDevice()` pushes network weights (`helper_->paramsToDevice()`) and then the parent params. `freeCudaMem()` frees the helper's memory then the parent's.
- `getGrdSharedSizeBytes()` / `getBlkSharedSizeBytes()` forward to the helper (`__host__ __device__`): network weights are staged **per block**, activation scratch **per sample**.
- Device `initializeDynamics(state, control, output, theta_s, t_0, dt)` copies state to output (if `output != nullptr`) and calls `helper_->initialize(theta_s)` to load weights into shared memory. Device `computeDynamics` gets its input buffer via `helper_->getInputLocation(theta_s)`, fills it (y-strided), `__syncthreads()`, runs `helper_->forward(nullptr, theta_s)` and copies the result to `state_der`.
- Accessors `getNetStructurePtr()`, `getStrideIdcsPtr()`, `getThetaPtr()` (device) and `getHelperPtr()` (host) expose the helper's internals.

## API

| Member | Notes |
|---|---|
| `NeuralNetModel(cudaStream_t = 0)`, `NeuralNetModel(std::array<float2,C_DIM> control_rngs, cudaStream_t = 0)` | |
| `loadParams(model_path)`, `updateModel(desc, data)` | weight loading |
| `GPUSetup()`, `paramsToDevice()`, `freeCudaMem()` | see above |
| `computeKinematics`, `computeDynamics` (host & device), `computeGrad` | above |
| `initializeDynamics` host (forwards to base) / device | |
| `stateFromMap(map)` | keys `POS_X, POS_Y, YAW, ROLL, VEL_X, VEL_Y, OMEGA_Z` |
| `getDynamicsModelName()` | `"FCN Autorally Model"` |

## Usage

```cpp
NeuralNetModel<7, 2, 3> model;
model.loadParams(mppi::model_path + "autorally_nnet.npz");  // path to .npz of weights
std::array<float2, 2> rng{{ make_float2(-0.99f, 0.99f), make_float2(-0.99f, 0.99f) }}; // steering, throttle
model.setControlRanges(rng);
model.GPUSetup();
```

## Source oddities

- Destructor calls `free(helper_)` on a pointer obtained with `new` (should be `delete`); also calls `freeCudaMem()` and the base destructor calls it again (guarded by `GPUMemStatus_`).
- `printState()` and `printParams()` are declared but not defined in this file.
- `S_DIM`/`C_DIM` template arguments are not cross-checked with `NNDynamicsParams`.
