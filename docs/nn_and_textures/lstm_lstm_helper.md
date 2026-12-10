# LSTMLSTMHelper

`LSTMLSTMHelper<USE_SHARED = true>` pairs an *initialisation* LSTM with a *prediction* LSTM. The init network consumes a window of past observations on the CPU and its output initialises the hidden and cell state of the predictor, which is the model evaluated on the GPU during rollouts.

**Source:** `include/mppi/utils/nn_helpers/lstm_lstm_helper.cuh`, `include/mppi/utils/nn_helpers/lstm_lstm_helper.cu`

## Structure

```mermaid
flowchart LR
    BUF["history buffer<br/>(init_input_dim x N)"] -->|"last init_len columns"| INIT["init_model_<br/>LSTMHelper&lt;false&gt; (CPU)"]
    INIT -->|"output = [h0 ; c0] (2H)"| LSTM["lstm_<br/>LSTMHelper&lt;USE_SHARED&gt;"]
    LSTM -->|"copyHiddenCellToDevice()"| DEV["device initial h,c"]
    DEV --> K["kernel: lstm_ device forward"]
```

Members: `std::shared_ptr<LSTMHelper<false>> init_model_`, `std::shared_ptr<LSTMHelper<USE_SHARED>> lstm_`, `int init_len_`. The init model never uses shared memory (`false`) and never calls `GPUSetup`; only `lstm_` has a device copy.

Constraint (asserted): `init_model_->getOutputDim() == 2 * lstm_->getHiddenDim()`.

## Config

```cpp
struct LSTMLSTMConfig {
  LSTMConfig init_config;
  LSTMConfig pred_config;
  int init_len = 0;
};
```

## Constructors

| Signature | Notes |
|---|---|
| `LSTMLSTMHelper(LSTMLSTMConfig, stream=0)` | |
| `LSTMLSTMHelper(LSTMConfig init, LSTMConfig pred, int init_len, stream=0)` | |
| `LSTMLSTMHelper(int init_input_dim, int init_hidden_dim, std::vector<int>& init_output_layers, int input_dim, int hidden_dim, std::vector<int>& output_layers, int init_len, stream=0)` | zero weights |
| `LSTMLSTMHelper(std::string path, stream=0)` | = `(path, "", stream)` |
| `LSTMLSTMHelper(std::string path, std::string prefix, stream=0)` | loads npz; init model from `prefix + "init_"` (no extra slash), predictor from `prefix` (slash added). `init_len_` from key `init_length` (`double`, value `+1`) or, in the old format, `init_input.shape[0] / (num_points * init_input_dim)` with `num_points` (`int`) |

Note the argument order differs: constructor is `(path, prefix)`, but `loadParams(prefix, path)`.

## API

| Method | Semantics |
|---|---|
| `initializeLSTM(buffer)` | `buffer` is `init_input_dim × (≥ init_len)`. Resets the init model, feeds columns `[cols-init_len, cols-1)` through `forward(input)` (state only), the last column through `forward(input, output)`; sets `lstm_` hidden := `output.head(H)`, cell := `output.tail(H)` via `setHiddenState/setCellState`, then `lstm_->copyHiddenCellToDevice()` |
| `forward(input, output)` | CPU step of the predictor `lstm_` |
| `loadParams(prefix, path)`, `loadParamsInit(path|npz)`, `loadParamsLSTM(path|npz)` | |
| `updateOutputModel[Init](description, data)` / `(data)` | head weights of predictor / init |
| `GPUSetup()`, `freeCudaMem()` | **only** `lstm_` |
| `getInitModel()`, `getLSTMModel()`, `getLSTMDevicePtr()` (= `lstm_->network_d_`) | |
| `getEmptyBufferMatrix([length])`, `getInitLen()`, `resetInitHiddenCPU()`, `resetLSTMHiddenCellCPU()`, `getZeroInputVector()`, `getZeroOutputVector()` | |

```cpp
// tests/nn_helpers/lstm_lstm_helper_test.cu
LSTMLSTMHelper<> helper(init_input_dim, init_hidden_dim, init_output_layers,
                        input_dim, hidden_dim, output_layers, init_len);
Eigen::Matrix<float, 8, 10> buffer; buffer.setOnes();
helper.GPUSetup();
helper.initializeLSTM(buffer);                 // seeds lstm_ h0,c0 (CPU + device)
auto lstm = helper.getLSTMModel();             // hidden/cell via lstm->getHiddenState()
```

On the device use `helper.getLSTMDevicePtr()` (an `LSTMHelper<USE_SHARED>*`) exactly like an `LSTMHelper`; see [lstm_helper.md](lstm_helper.md).
