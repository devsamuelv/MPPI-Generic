# LSTMHelper

`LSTMHelper<USE_SHARED = true>` implements a single-layer LSTM cell followed by a fully connected output head (`FNNHelper`). It keeps CPU hidden/cell state for host rollouts and, on the device, evaluates one time step per call with the hidden/cell state stored in per-rollout shared memory.

**Source:** `include/mppi/utils/nn_helpers/lstm_helper.cuh`, `include/mppi/utils/nn_helpers/lstm_helper.cu`

## Math (matches the code)

Input $x_t\in\mathbb{R}^{\text{INPUT\_DIM}}$, hidden $h_{t-1}$, cell $c_{t-1}\in\mathbb{R}^{\text{HIDDEN\_DIM}}$:

$$
\begin{aligned}
i_t &= \operatorname{sigmoid}(W_{ii}x_t + W_{im}h_{t-1} + b_i)\\
f_t &= \operatorname{sigmoid}(W_{fi}x_t + W_{fm}h_{t-1} + b_f)\\
g_t &= \tanh(W_{ci}x_t + W_{cm}h_{t-1} + b_c)\\
o_t &= \operatorname{sigmoid}(W_{oi}x_t + W_{om}h_{t-1} + b_o)\\
c_t &= i_t\odot g_t + f_t\odot c_{t-1}\\
h_t &= o_t\odot\tanh(c_t)
\end{aligned}
$$

> **In words:** Gates are 0-to-1 dials from the new input $x_t$ and previous hidden $h_{t-1}$: input $i$ (how much new content $g$ to write), forget $f$ (how much old cell memory $c$ to keep), output $o$ (how much memory to reveal as hidden $h$). $\odot$ is element-wise product.

Members: `W_i*_` = input weights ($H\times I$, row-major: `W_ii_, W_fi_, W_oi_, W_ci_`), `W_*m_` = recurrent "memory" weights ($H\times H$: `W_im_, W_fm_, W_om_, W_cm_`), `b_i_, b_f_, b_o_, b_c_` ($H$; PyTorch's `bias_ih+bias_hh` are summed at load). The cell candidate $g_t$ is named "c" in members (`W_ci_`, `b_c_`, `temp_cell_update`).

Output head (`output_nn_`, an `FNNHelper<USE_SHARED>`), input is the concatenation $[h_t;\,x_t]$ (hidden first):

$$y_t=\mathrm{FNN}\bigl([h_t;\,x_t]\bigr),\qquad n_0^{\text{FNN}}=H+I\ (\text{asserted in } \texttt{setupMemory}).$$

> **In words:** The prediction is made by a small feed-forward network fed with the LSTM's memory summary $h_t$ stacked with the current input $x_t$.

## Config

```cpp
struct LSTMConfig {
  int input_dim = -1;
  int hidden_dim = -1;
  std::vector<int> output_layers = {-1};   // full FNN layer list, first = hidden+input, last = output dim
};
```

## Constructors

| Signature | Notes |
|---|---|
| `LSTMHelper(LSTMConfig&, stream=0)` | delegates to next |
| `LSTMHelper(int input_dim, int hidden_dim, std::vector<int>& output_layers, stream=0)` | zero-initialised weights; e.g. `LSTMHelper<> model(5, 25, {30, 10, 3})` style with `vec[0] == 30` |
| `LSTMHelper(std::string npz_path, stream=0)` | `loadParams(path)` |
| `LSTMHelper(const cnpy::npz_t&, std::string prefix, bool add_slash=true, stream=0)` | |

## Parameter buffer

One host allocation `weights_` (and device `weights_d_`) of `LSTM_PARAM_SIZE_BYTES + 2*H*sizeof(float)` bytes, where `LSTM_PARAM_SIZE_BYTES = (4H + 4H² + 4HI)*4`. Layout (in floats, $H$=hidden, $I$=input):

| Offset | Block | Size |
|---|---|---|
| 0 | `W_im, W_fm, W_om, W_cm` | $4H^2$ |
| $4H^2$ | `W_ii, W_fi, W_oi, W_ci` | $4HI$ |
| $4H^2+4HI$ | `b_i, b_f, b_o, b_c` | $4H$ |
| $+4H$ | `initial_hidden_` | $H$ |
| $+5H$ | `initial_cell_` | $H$ |

The initial states are *not* copied into shared parameter memory; they are read from global memory in `initialize` and copied into the per-rollout block region.

## `.npz` format (`loadParams`)

Keys (PyTorch `nn.LSTM` single layer, float64): `<prefix>lstm/weight_hh_l0, bias_hh_l0, weight_ih_l0, bias_ih_l0` plus the FNN keys `<prefix>output/dynamics_W{n}, dynamics_b{n}`. If `model/<prefix>lstm/weight_hh_l0` exists, `"model/"` is prepended to the prefix. `add_slash` appends `/` to a non-empty prefix. `input_dim = weight_ih.shape[1]`, `hidden_dim = len(bias_hh)/4`. PyTorch gate order is `[i, f, g(c), o]`; the code maps blocks as `i→W_im/W_ii`, `f→W_fm/W_fi`, `c→W_cm/W_ci` (third block), `o→W_om/W_oi` (fourth block). Initial hidden/cell are **not** read from the file (zero after load). The output head is created on first load or `loadParams`'d on later ones. A missing file calls `exit(-1)`.

## Host API

| Method | Semantics |
|---|---|
| `GPUSetup()` | `output_nn_->GPUSetup()`, allocates `network_d_`, `weights_d_`, patches all device pointers, `paramsToDevice()` |
| `freeCudaMem()`, destructor | frees head and own device memory |
| `paramsToDevice()` | copies the entire `weights_` buffer (including initial h/c) |
| `copyHiddenCellToDevice()` | copies only the initial hidden/cell slice (cheap; used after changing the initial state) |
| `updateOutputModel(description, data)` / `(data)` | forwards to `output_nn_->updateModel` |
| `setHiddenState(h)`, `setCellState(c)`, `updateLSTMInitialStates(h, c)` | set both the *initial* state (in `weights_`) and the running CPU state. Host only; call `copyHiddenCellToDevice()` or `paramsToDevice()` to push |
| `resetHiddenCellCPU()` | running CPU state := initial state |
| `forward(input)` | CPU step: updates `hidden_state_`, `cell_state_` |
| `forward(input, output)` | CPU step then head on `[h;x]` |
| `setAllValues(lstm, output)` / `setAllValues(float)` | fill all params (resets CPU state); the float version does not push to device for the LSTM part |
| `getHiddenState/getCellState`, `getOutputModel`, `getHiddenDim/InputDim/OutputDim`, `getNumParams`, `getWeights`, `getZeroInputVector/OutputVector` | accessors |

## Shared memory

- Grid region: `SHARED_MEM_REQUEST_GRD_BYTES = head.GRD + LSTM_SHARED_MEM_GRD_BYTES`, where `LSTM_SHARED_MEM_GRD_BYTES = roundup16(LSTM_PARAM_SIZE_BYTES * USE_SHARED)`. LSTM weights first, then the head's.
- Per-rollout region: `SHARED_MEM_REQUEST_BLK_BYTES = head.BLK + roundup16(2H*sizeof(float))`.

Per-rollout block (offsets in floats from `block_ptr`):

```
[ h (H) | c (H) | g_o / FNN act buf ... | x (I) ... ]
  0        H       2H                      3H
```

`forward` computes the new `o` gate into `g_o = block_ptr[2H..3H)`, and `x` lives at `block_ptr[3H..)` directly after it, so `[g_o region = h_t, x]` is exactly the head's contiguous input `[h;x]` with `output_act = g_o`; head activations then continue from `g_o` (double-buffered with `LARGEST_LAYER` offset). `getBlkLSTMSharedSizeBytes() = (3H + I)*4`.

## Device API

| Method | Semantics |
|---|---|
| `initialize(theta_s)` | `initialize(theta_s, BLK_BYTES, GRD_BYTES, 0)` |
| `initialize(theta_s, blk_size, grd_size, blk_offset[, grd_offset])` | if `USE_SHARED`: copies LSTM weights into `theta_s + grd_offset/4`, calls head's `initialize` after them, `__syncthreads()`. Then (always) copies initial h and c from `weights_` into this rollout's block region at `grd_size/4 + blk_size*(threadIdx.x + blockDim.x*threadIdx.z)/4 + blk_offset` (**note**: `blk_offset` added in floats, others in bytes/4), `__syncthreads()`. Called by all threads. The explicit sizes let a dynamics class combine several networks in one shared region |
| `getInputLocation(theta_s)` | `theta_s + block_idx + 3H` (where to write $x$) |
| `getInputLocation(theta_s, grd_shift, blk_shift, shift)`, `getHiddenCellLocation(...)` | same with explicit offsets |
| `forward(input, theta_s)` | computes this rollout's `block_ptr` from `blockDim.x*threadIdx.z + threadIdx.x` and calls the 3-arg version |
| `forward(input, theta_s, block_ptr)` | `hidden_cell = block_ptr`, `block = block_ptr + 2H` |
| `forward(input, theta_s, hidden_cell, block_ptr)` | Full step: optional input copy (`input != nullptr`), per-thread loop over hidden units `i = threadIdx.y; i += blockDim.y` computing the four gates, updates `c[i]` in place, `__syncthreads()`, sets `h[i] = tanh(c[i]) * g_o[i]`, copies into `output_act`, `__syncthreads()`, returns `output_nn_->forward(nullptr, theta_s + LSTM_SHARED_MEM_GRD_BYTES/4, output_act)` (pointer to the output vector) |

State persists in shared memory between successive `forward` calls within a kernel (that is the time recurrence over a rollout).

```cpp
// host (tests/nn_helpers/lstm_helper_test.cu)
std::vector<int> head = {30, 10, 3};          // H + I = 30
LSTMHelper<> model(5, 25, head);
model.GPUSetup();
Eigen::VectorXf in = model.getZeroInputVector(), out = model.getZeroOutputVector();
model.updateLSTMInitialStates(h0, c0);
model.forward(in, out);
```

## Gotchas
- `setAllValues(lstm, output)` memcpys the whole flat vector (weights + initial h,c); `getNumParams()` counts LSTM params only, not the head.
- Hidden/cell initial state loaded in `initialize` comes from device `weights_`, so host updates need a copy.
- `HIDDEN_HIDDEN_SIZE`/`INPUT_HIDDEN_SIZE` default member initializers are evaluated before constructor body (0); `setupMemory` sets real values.
