# Glossary

Short definitions of terms used throughout the documentation, for readers new to MPPI, optimal control or CUDA.
Math notation is introduced in [theory.md](theory.md#0-the-idea-in-plain-words).

## Control and MPPI terms

| Term | Plain-language meaning |
|---|---|
| **State** $x$ | Everything the model needs to predict the future (e.g. position, velocity, angles). |
| **Control** $u$ | What the controller commands (steering, throttle, thrust, torque). |
| **Output** $y$ | The part of the state (plus derived values) that the cost function reads. |
| **Dynamics / model** | A function that predicts the next state from the current state and control. |
| **Cost function** | A score (lower = better) for how bad a state/control is: distance to goal, collisions, effort, ... |
| **Running / terminal cost** | Cost paid at every step / extra cost paid for where the plan ends. |
| **Horizon** $T$ | How many time steps ahead each plan looks. |
| **Trajectory** | A sequence of states (or controls) over the horizon. |
| **Rollout** | One simulation of the model from the current state under one candidate control sequence. |
| **Nominal control sequence** $\bar u$ | The controller's current best plan; random samples are drawn around it. |
| **Sample / perturbation** $\epsilon$ | Random noise added to the nominal plan to create a new candidate plan. |
| **Model Predictive Control (MPC)** | Re-plan over a finite horizon at every step, apply only the first control, repeat. |
| **Receding horizon / sliding** | After each step the plan is shifted forward in time (`slideControlSequence`). |
| **Sampling-based optimisation** | Optimise by evaluating many random candidates instead of following gradients. |
| **Temperature** $\lambda$ | Controls how greedy the weighted average is: small = nearly picks the single best sample, large = averages everything. |
| **Baseline** $\rho$ | The lowest sample cost in the batch; subtracted before exponentiation for numerical stability. |
| **Weight** $w_k$ / **normaliser** $\eta$ | Importance of sample $k$ in the average, and the sum of all weights. |
| **Importance sampling** | Estimating averages under one distribution using samples from another, by re-weighting. |
| **Likelihood ratio cost** | The correction term (`computeLikelihoodRatioCost`) that accounts for sampling around the current plan. |
| **Exploration noise std-dev** $\sigma$ | How large the random perturbations are; bigger = wider search, noisier controls. |
| **Free energy** | A "soft minimum" of the sample costs; used as a health/optimality measure. |
| **Effective sample size** | How many samples effectively contribute to the weighted average; `normalizerPercent` approximates it. |
| **Colored noise** | Noise correlated in time (smoother than white noise); exponent $\beta$ sets how smooth. |
| **Tsallis weights** | Alternative weighting with a hard cutoff: samples worse than $\gamma$ get zero weight. |
| **Shaping function** | A function that turns sample costs into weights (exponential, CEM, ...). |
| **Ancillary / tracking feedback** | A fast feedback law that corrects the real system toward the planned (nominal) trajectory. |
| **Gain matrix** $K$ | Matrix mapping state error to a control correction. |
| **LQR / iLQR / DDP** | Methods that compute optimal feedback gains for a (locally linearised) system; DDP/iLQR handle non-linear models iteratively. |
| **Tube-MPPI** | MPPI on a nominal system plus feedback that keeps the real system inside a "tube" around it. |
| **Robust MPPI (RMPPI)** | Tube-style MPPI that also optimises the nominal plan knowing the real system will track it with feedback. |
| **Control-affine / constraint clamp** | `enforceConstraints` limits controls to their valid ranges before use. |
| **Cost-to-go / value function** | Expected remaining cost from a given state onward. |
| **Contraction metric (CCM)** | A mathematical certificate that nearby trajectories converge; used to design feedback. |
| **Box QP** | A quadratic optimisation with simple lower/upper bounds on each variable. |

## Software and GPU terms

| Term | Plain-language meaning |
|---|---|
| **Header-only library** | Everything is in headers; you compile it as part of your own program. |
| **Template parameter** | Compile-time argument (e.g. `DYN_T`, `NUM_ROLLOUTS`) that fixes component types and sizes. |
| **CRTP** | A C++ pattern where a base class is templated on its derived class so calls are resolved at compile time, with no virtual-call overhead on the GPU. |
| **Kernel** | A function that runs on the GPU in parallel across many threads. |
| **Thread / block / grid** | CUDA's hierarchy: threads are grouped into blocks, blocks form a grid; threads in a block can share fast memory. |
| **Shared memory** | Small, very fast memory shared by the threads of one block. |
| **Global memory** | The GPU's large main memory; slower than shared memory. |
| **Stream** | A queue of GPU operations that execute in order; different streams can overlap. |
| **Host / device** | The CPU side / the GPU side. |
| **Fused vs. split kernels** | One kernel doing dynamics and cost together, versus two separate kernels. |
| **Coalesced access** | Neighbouring threads reading neighbouring memory addresses, which the GPU services efficiently. |
| **Texture (CUDA)** | Hardware-accelerated 2-D/3-D lookup table with built-in interpolation; used for maps. |
| **Plant** | The real-time wrapper (`BasePlant`) connecting a controller to a robot's sensors/actuators. |
| **LSTM / FNN** | Neural-network types (long short-term memory / feed-forward) used as learned dynamics. |
