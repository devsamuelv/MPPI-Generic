# FNNHelper

`FNNHelper<USE_SHARED = true>` is a runtime-sized fully connected network (MLP) with `tanh` hidden activations and a linear output layer. It owns host weights, mirrors them into a single device buffer, evaluates on the CPU with Eigen, and provides cooperative `__device__` evaluation that is called from inside kernels (used by dynamics and as the output head of `LSTMHelper`).

**Source:** `include/mppi/utils/nn_helpers/fnn_helper.cuh`, `include/mppi/utils/nn_helpers/fnn_helper.cu`

## Math

For layer widths $n_0,\dots,n_{L-1}$ ($L$ = `NUM_LAYERS`, includes input and output):

$$h_{l+1}=\sigma(W_l h_l+b_l),\quad l=0,\dots,L-3,\qquad h_{L-1}=W_{L-2}h_{L-2}+b_{L-2}$$

> **In words:** A layer multiplies its inputs by a weight matrix, adds a bias, and squashes each result with $\tanh$ (output between $-1$ and 1); the last layer skips the squashing so outputs can take any value. Stacking layers lets the network learn curved input-output relationships.

with $\sigma=\tanh$ (`mppi::nn::tanh`), $W_l\in\mathbb{R}^{n_{l+1}\times n_l}$ stored **row-major**, $b_l\in\mathbb{R}^{n_{l+1}}$. The last layer is linear.

`computeGrad` returns the Jacobian $A=\partial h_{L-1}/\partial h_0\in\mathbb{R}^{n_{L-1}\times n_0}$ by backprop using the cached pre-activations $z_l=W_lh_l+b_l$ (`weighted_in_`):

$$A=\Bigl(\prod\nolimits\; \operatorname{diag}(1-\tanh^2 z_l)\,W_l\Bigr)\ \text{(in reverse layer order)}$$

> **In words:** The Jacobian says how much each output changes per unit change of each input. It is found by chain rule: multiply the layer weights, each scaled by $1-\tanh^2$ (the slope of the squashing at that point), working from output back to input.

## Parameter layout

`theta_` is one flat `float` array of `NUM_PARAMS` $=\sum_{l\ge1}(n_{l-1}+1)n_l$ entries. `stride_idcs_` (size `STRIDE_SIZE = 2(L-1)`) gives start offsets:

- `stride_idcs_[2l]` – start of $W_l$ (row-major $n_{l+1}\times n_l$, entry $(j,k)$ at `j*n_l + k`)
- `stride_idcs_[2l+1]` – start of $b_l$

`net_structure_` holds `{n_0,...,n_{L-1}}`. Example `{5,10,3}`: `NUM_PARAMS=93`, strides `{0,50,60,90}` (verified in `tests/nn_helpers/fnn_helper_test.cu`).

Device buffer `weights_d_` is one allocation of `PARAM_SIZE = (NUM_LAYERS + NUM_PARAMS + STRIDE_SIZE)*sizeof(float)` bytes laid out as:

```
[ theta (NUM_PARAMS floats) | stride_idcs (STRIDE_SIZE ints) | net_structure (NUM_LAYERS ints) ]
```

`network_d_->theta_`, `stride_idcs_`, `net_structure_` are patched in `GPUSetup()` to point into it.

## Construction and loading

```cpp
std::vector<int> layers = {5, 10, 3};
FNNHelper<> a(layers);                       // zero weights
FNNHelper<> b("/path/model.npz");            // loadParams(path)
FNNHelper<> c(npz_dict);                     // cnpy::npz_t
FNNHelper<> d(npz_dict, "prefix");           // keys prefixed "prefix/"
```
All constructors accept a trailing `cudaStream_t stream = 0` (bound to the `Managed` base).

### `.npz` format (`loadParams`)
Keys (with optional `prefix` + `/`; slash added only when `add_slash` and the prefix lacks one): `dynamics_W1, dynamics_b1, dynamics_W2, dynamics_b2, ...` (1-indexed). Layer sizes are inferred: $n_0$ = `len(W1)/len(b1)`, then $n_l$ = `len(b_l)` while `dynamics_b{l}` exists. Arrays **must be float64** (`data<double>()`), W stored row-major $(n_{l+1}, n_l)$ (PyTorch layout). A missing file in `loadParams(path)` prints an error and calls `exit(-1)`. After loading, `paramsToDevice()` is called (no-op until `GPUSetup()`).

## Host API

| Method | Semantics |
|---|---|
| `loadParams(path)` / `loadParams(npz)` / `loadParams(prefix, npz, add_slash=true)` | see above; re-runs `setupMemory` (frees and recreates device memory if previously set up) |
| `updateModel(description, data)` | copies flat `data` (same layout as `theta_`) after checking `description` equals current structure (`std::invalid_argument` otherwise); pushes to device if set up |
| `updateModel(data)` | same with current structure |
| `setAllWeights(float)` | fills all params |
| `GPUSetup()` | allocates `network_d_` (via `Managed::GPUSetup`) and `weights_d_`, fixes device pointers, uploads |
| `paramsToDevice()` | async-copies theta, strides, structure when `changed_weights_` and GPU is set up |
| `freeCudaMem()` | frees `weights_d_`, `network_d_` |
| `forward(input, output)` | CPU forward with Eigen; caches `weighted_in_` |
| `computeGrad(A)` / `computeGrad(input, A)` | Jacobian after a forward (second form runs forward first) |
| getters | `getNumLayers, getNumParams, getLargestLayer, getStrideSize, getInputDim, getOutputDim, getNetStructurePtr, getStrideIdcsPtr, getThetaPtr`, `getZeroInputVector/OutputVector/JacobianMatrix` |

## Device API and shared memory

`SHARED_MEM_REQUEST_GRD_BYTES = roundup16(PARAM_SIZE * USE_SHARED)` — whole weight buffer if `USE_SHARED`, else 0.
`SHARED_MEM_REQUEST_BLK_BYTES = roundup16(2*LARGEST_LAYER*sizeof(float))` — a double-buffered activation pair per rollout thread (`{5,10,3}` → 400 / 80 bytes).

```mermaid
flowchart LR
    subgraph block shared memory
      G["grid-level region<br/>theta, strides, structure<br/>GRD_BYTES"] --> B0["slot (x=0,z=0)<br/>2*LARGEST floats"] --> B1["slot (x=1,z=0)"] --> Bn["..."]
    end
```

| Method | Semantics |
|---|---|
| `float* initialize(float* theta_s)` | If `USE_SHARED`, cooperatively copies theta/strides/structure from global into `theta_s` (loop strided by `blockDim.x*blockDim.y` over theta; strides/structure strided by `threadIdx.y`) and `__syncthreads()`. Returns `theta_s`. Must be called by **all** threads of the block. |
| `float* getInputLocation(float* theta_s)` | Pointer to this thread's activation slot: `theta_s + GRD_BYTES/4 + 2*LARGEST_LAYER*(blockDim.x*threadIdx.z + threadIdx.x)`. Write the input here to avoid a copy. |
| `float* forward(float* input, float* theta_s)` | Uses the slot above as `curr_act`. |
| `float* forward(float* input, float* theta_s, float* curr_act)` | Core routine. If `input != nullptr`, copies `INPUT_DIM` values into `curr_act` (strided by `blockDim.y`) then `__syncthreads()`. Each layer: output neuron `j` assigned to thread `threadIdx.y + k*blockDim.y`, dot product over previous layer, `+b`, `tanh` (not on last layer), written to `next_act = curr_act + LARGEST_LAYER`; pointers swap, `__syncthreads()`. Returns pointer to the output activations (either half of the slot). |

Weights come from `theta_s` when `USE_SHARED`, otherwise from the global `theta_`/`stride_idcs_`/`net_structure_`. `blockDim.y` threads cooperate on one rollout; `(x,z)` identify the rollout; `__syncthreads()` inside means all threads in the block must call `forward` together.

## Usage in a kernel (pattern from `tests/nn_helpers`)

```cpp
// host
FNNHelper<> net({5,10,3}); net.GPUSetup();
size_t shmem = net.getGrdSharedSizeBytes() + blockDim.x*blockDim.z*net.getBlkSharedSizeBytes();
// device
extern __shared__ float smem[];
float* theta_s = net.network_d_->initialize(smem);   // net is the device pointer here
float* out = net.network_d_->forward(input, theta_s);
```

## Gotchas
- Hidden activation is hard-wired to `tanh`; `computeGrad` assumes it.
- Destructor uses `delete` on memory obtained from `::operator new` (source oddity).
- `PARAM_SIZE` includes ints stored in a float buffer; the `int*` casts rely on 4-byte alignment.
- `NUM_PARAMS` is accumulated with `+=` in `setupMemory` and not reset, so re-calling `setupMemory` (e.g. reloading a model of different shape through the same helper) accumulates the old count (source oddity; same-shape reloads are also affected).
