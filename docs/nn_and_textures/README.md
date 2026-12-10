# Neural-network and texture helpers

Two groups of header-only (`.cuh` + `.cu` included at the bottom of the header when compiled by `nvcc`) utilities used by dynamics and cost functions: (1) feed-forward / LSTM network evaluators that run both on the CPU (Eigen) and inside CUDA kernels, and (2) CUDA texture wrappers that upload 2D/3D maps (costmaps, elevation maps) and sample them with hardware interpolation on the GPU and a software mimic on the CPU.

**Source:** `include/mppi/utils/nn_helpers/` (`meta_math.h`, `fnn_helper.cuh/.cu`, `lstm_helper.cuh/.cu`, `lstm_lstm_helper.cuh/.cu`), `include/mppi/utils/activation_functions.cuh`, `include/mppi/utils/texture_helpers/` (`texture_helper.cuh/.cu`, `two_d_texture_helper.cuh/.cu`, `three_d_texture_helper.cuh/.cu`)

## Pages

| Page | Content |
|---|---|
| [meta_math.md](meta_math.md) | `constexpr` variadic layer-size arithmetic |
| [activation_functions.md](activation_functions.md) | `mppi::nn::` activations (`tanh`, `sigmoid`, `relu`, ...) |
| [fnn_helper.md](fnn_helper.md) | `FNNHelper<USE_SHARED>`: MLP, weights file loading, device forward |
| [lstm_helper.md](lstm_helper.md) | `LSTMHelper<USE_SHARED>` + `LSTMConfig`: LSTM cell + FNN output head |
| [lstm_lstm_helper.md](lstm_lstm_helper.md) | `LSTMLSTMHelper<USE_SHARED>`: init-LSTM that seeds the predictor LSTM |
| [texture_helper.md](texture_helper.md) | `TextureParams`, `TextureHelper` CRTP base, coordinate transforms |
| [two_d_texture_helper.md](two_d_texture_helper.md) | `TwoDTextureHelper<DATA_T>` |
| [three_d_texture_helper.md](three_d_texture_helper.md) | `ThreeDTextureHelper<DATA_T>` |

## Class hierarchy

```mermaid
classDiagram
    class Managed {
      +GPUSetup()
      +getGrdSharedSizeBytes() int
      +getBlkSharedSizeBytes() int
      #stream_
      #GPUMemStatus_
    }
    Managed <|-- FNNHelper
    Managed <|-- LSTMHelper
    Managed <|-- TextureHelper
    LSTMHelper o-- FNNHelper : output_nn_
    LSTMLSTMHelper o-- LSTMHelper : init_model_ (USE_SHARED=false)
    LSTMLSTMHelper o-- LSTMHelper : lstm_
    TextureHelper <|-- TwoDTextureHelper : CRTP TEX_T
    TextureHelper <|-- ThreeDTextureHelper : CRTP TEX_T
    TextureHelper o-- TextureParams
```

`LSTMLSTMHelper` is *not* a `Managed`; it just owns two `LSTMHelper`s.

## Data flow: weights file to kernel

```mermaid
flowchart LR
    A[".npz file<br/>(cnpy, float64 arrays)"] --> B["host helper<br/>loadParams()<br/>theta_, stride_idcs_, net_structure_"]
    B -->|"paramsToDevice()<br/>cudaMemcpyAsync"| C["device buffer<br/>weights_d_"]
    C --> D["network_d_<br/>(device copy of helper object)"]
    D -->|"initialize(theta_s)<br/>kernel start"| E["shared memory<br/>(if USE_SHARED)"]
    D -->|"forward(input, theta_s)"| F["per-thread activations<br/>in shared memory"]
    E --> F
```

Common conventions: every helper derives from (or follows) `Managed`; `GPUSetup()` allocates the device copy and device buffers; `freeCudaMem()` releases them; host-side parameter edits become visible to kernels after `paramsToDevice()` / `copyToDevice()`. A `__device__` method is called with a pointer into dynamic shared memory sized from `getGrdSharedSizeBytes()` (once per block) and `getBlkSharedSizeBytes()` (per `(threadIdx.x, threadIdx.z)` rollout slot); threads along `threadIdx.y` split the work of each layer.

See the dynamics docs for how these are used: [../dynamics/README.md](../dynamics/README.md). Tests: `tests/nn_helpers/`, `tests/texture_helpers/`.
