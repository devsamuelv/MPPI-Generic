# Activation functions

Scalar activation helpers in namespace `mppi::nn`, callable from host and device, used by `FNNHelper`, `LSTMHelper` and by some dynamics models for output scaling.

**Source:** `include/mppi/utils/activation_functions.cuh`

All are `float -> float`, `inline __host__ __device__` (or `static inline`). Includes `math_utils.h` for `SQ`.

| Function | Definition | Notes |
|---|---|---|
| `tanh(x)` | $\tanh x$ via `tanhf` | The hand-written `exp` approximation is commented out (hardware tanh on Turing+ was faster). Used by FNN hidden layers and LSTM cell. |
| `tanh_accurate(x)` | `tanhf(x)` | Identical to `tanh` currently. |
| `tanh_deriv(x)` | $1-\tanh^2 x$ | Argument is the **pre-activation**; used by `FNNHelper::computeGrad`. |
| `relu(x)` | $\max(0,x)$ | `fmaxf`. Not used by FNN (which is tanh-only). |
| `sigmoid(x)` | device: $\tfrac12\bigl(1+\tanh\tfrac{x}{2}\bigr)$; host: $\frac{1}{1+e^{-x}}$ | Mathematically equal; device version uses hardware tanh (`__CUDA_ARCH__` branch). LSTM gates use this. |
| `sigmoid_accurate(x)` | $\frac{1}{1+e^{-x}}$ | `expf` on both. |
| `tanh_vel_scale(state, vel, c)` | $s\,c_1\tanh(c_0 v)$ | `c` is `const float[2]`. |
| `tanh_scale(state, c)` | $c_1\tanh(c_0 s)$ | `c` is `const float[2]`. |
| `tanhshrink(x)` | $x-\tanh x$ | |
| `tanhshrink_scale(x, scale)` | $a\,(x/a-\tanh(x/a))$ with $a=$`scale` | |

In plain terms: `tanh` squashes any number into $(-1,1)$; `sigmoid` squashes into $(0,1)$ (used as a 0-to-1 gate); `relu` zeroes negatives; `tanh_scale` outputs a smoothly saturating value limited to $\pm c_1$ (gain $c_0$ controls how quickly it saturates); `tanhshrink` is nearly zero for small inputs and grows linearly for large ones.

Tests: `tests/nn_helpers/activation_functions_tests.cu`.
