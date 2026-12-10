# TextureHelper and TextureParams

`TextureHelper<TEX_T, DATA_T>` is the CRTP base class that manages a set of CUDA texture objects (maps) — CPU copies, double-buffered updates, `cudaArray` lifetimes, texture-object creation, a device-side parameter array, and the world → map → normalized-texture coordinate transforms. `TwoDTextureHelper` and `ThreeDTextureHelper` derive from it. `TextureParams<DATA_T>` is the plain struct describing one texture.

**Source:** `include/mppi/utils/texture_helpers/texture_helper.cuh`, `include/mppi/utils/texture_helpers/texture_helper.cu`

## Template parameters
- `TEX_T` – the derived class (CRTP). Must provide `queryTexture(int, const float3&)`, `allocateCudaTexture(int)`, `copyDataToGPU(int, bool)`.
- `DATA_T` – element type of the map: `float`, `float2`, `float4` (channel descriptor from `cudaCreateChannelDesc<DATA_T>()`; per-channel border values via `createPartialCudaTuple<DATA_T>(r,g,b,a)` in `cuda_math_utils.cuh`). Each channel interpolates independently.

## `TextureParams<DATA_T>`

| Field | Type / default | Meaning |
|---|---|---|
| `extent` | `cudaExtent` (1,1,1) | width, height, depth in texels (depth 0 for 2D) |
| `array_d` | `cudaArray*` nullptr | device array backing the texture |
| `tex_d` | `cudaTextureObject_t` 0 | texture object used by `tex2D/tex3D` |
| `channelDesc`, `resDesc`, `texDesc` | CUDA descriptors | `resDesc.resType = cudaResourceTypeArray` |
| `origin` | `float3` (0,0,0) | world position of the map origin |
| `rotations[3]` | `float3[3]` identity | rows of the world→map rotation matrix $R$ |
| `resolution` | `float3` (1,1,1) | meters per texel per axis |
| `use` | `bool` false | texture enabled (separate from allocation); read by `checkTextureUse` |
| `allocated` | false | `array_d`/`tex_d` valid |
| `update_data`, `update_mem`, `update_params` | false | pending-work flags (data upload; reallocation; params upload) |

Default `texDesc`: all `addressMode[0..2] = cudaAddressModeClamp`, border color 0, `filterMode = cudaFilterModeLinear`, `readMode = cudaReadModeElementType`, **`normalizedCoords = 1`**.

The whole struct is `cudaMemcpyAsync`'d to the device array `params_d_`; kernels read it through `textures_d_` (on the host `textures_d_ = textures_.data()`, on the device it is patched to `params_d_`).

## Coordinate transforms

World point $p_w$, texture origin $o$, rotation rows $R_i=$ `rotations[i]`, resolution $r$, extent $(w,h,d)$:

$$p_m = R\,(p_w - o),\qquad (p_m)_i = R_i\cdot(p_w-o)\quad\text{(`worldPoseToMapPose`)}$$

> **In words:** World to map: subtract the map origin $o$ (so the map corner is at zero), then rotate with $R$ so the map's axes line up with the grid. The result $p_m$ is in metres on the map.

$$u = \frac{(p_m)_x}{r_x\,w},\quad v=\frac{(p_m)_y}{r_y\,h},\quad s=\frac{(p_m)_z}{r_z\,d}\ \ (d\neq0;\ \text{else } s=(p_m)_z/r_z)\quad\text{(`mapPoseToTexCoord`)}$$

> **In words:** Map to texture: divide metres by metres-per-texel to get texels, then by the map size, so the whole map spans 0 to 1 in $(u,v,s)$. Example: 5 m along a 10 m wide map gives $u=0.5$.

so $(u,v,s)\in[0,1]^3$ spans the map and are the normalized coordinates passed to `tex2D/tex3D`. Texel *centers* are at $(k+\tfrac12)/w$.

Body offsets (e.g. sensor point on a vehicle) use `mppi::math::bodyOffsetToWorldPoseEuler` (`math_utils.h`):

$$p_w = R_{\text{NWU}}(\text{roll},\text{pitch},\text{yaw})\,\text{offset} + \text{body\_pose}$$

> **In words:** A point fixed on the vehicle (offset) is rotated by the vehicle's roll, pitch and yaw and shifted by its position to get its world position, e.g. a wheel contact point.

where `rotation = (roll, pitch, yaw)` as a `float3` and $R_\text{NWU}$ = `Euler2DCM_NWU`.

```mermaid
flowchart LR
    A["body offset +<br/>body pose + RPY"] -->|"bodyOffsetToWorldPose"| B["world p_w"]
    B -->|"worldPoseToMapPose<br/>R (p_w - origin)"| C["map p_m [m]"]
    C -->|"mapPoseToTexCoord<br/>/ resolution / extent"| D["normalized uvw"]
    D -->|"queryTexture<br/>tex2D / tex3D or CPU mimic"| E["DATA_T value"]
```

## Public API

All transform/query methods are `__host__ __device__` (host versions read `textures_`, device versions read `params_d_`). Outputs are by reference.

| Method | Semantics |
|---|---|
| `bodyOffsetToWorldPose(offset, body_pose, rotation, out)` | see above |
| `worldPoseToMapPose(index, in, out)` | $p_m=R(p_w-o)$ |
| `mapPoseToTexCoord(index, in, out)` | normalizes (above) |
| `worldPoseToTexCoord(index, in, out)` | the two combined |
| `bodyOffsetWorldToTexCoord(index, offset, body_pose, rotation, out)` | all three |
| `queryTextureAtWorldPose(index, p_w)` | transform + `TEX_T::queryTexture` |
| `queryTextureAtMapPose(index, p_m)` | |
| `queryTextureAtWorldOffsetPose(index, body_pose, offset, rotation)` | note argument order: `input` = body pose |
| `checkTextureUse(index)`, `getOrigin(i)`, `getResolution(i)`, `getExtent(i)`, `size()` | read the active (`textures_d_`) params |

Host-side configuration (all write the **buffer** `textures_buffer_`, never touching the GPU until `copyToDevice`):

| Method | Effect |
|---|---|
| `updateOrigin(i, float3)` | origin; sets `update_params` |
| `updateRotation(i, std::array<float3,3>&)` | rotation rows; `update_params` |
| `updateResolution(i, float)` / `(i, float3)` | `update_params` |
| `setExtent(i, cudaExtent&)` | returns true and sets `update_mem` if extent changed |
| `updateAddressMode(i, mode)` / `(i, dim, mode)` | `texDesc.addressMode`; sets `update_mem` (forces re-creating the texture object) |
| `updateBorder(i, v)` / `(i, channel, v)` | `texDesc.borderColor`; `update_mem` |
| `enableTexture(i)`, `disableTexture(i)` | set `use` and `update_params` |
| `updateDataAtIndex(i)` | marks buffer data dirty |
| `addNewTexture(extent)` | appends a texture; creates it immediately if on GPU. Device param array is **not** resized (TODO in source) |
| `getTextures()`, `getBufferTextures()`, `getCpuValues()`, `getCpuBufferValues()` | return copies |
| `GPUSetup()` | allocates `params_d_`, `ptr_d_` (device copy of derived object), patches `textures_d_`, then `copyToDevice(true)` |
| `freeCudaMem()` / static `freeCudaMem(TextureParams&)` | `cudaFreeArray` + `cudaDestroyTextureObject`, frees `params_d_` and `ptr_d_`; also called by destructor |
| `allocateCudaTexture(i)` | frees existing array if on GPU (derived classes then `cudaMalloc*Array`) |
| `createCudaTexture(i, sync=true)` | `cudaCreateTextureObject` from `array_d`/`texDesc`, `allocated=true`, `copyParamsToGPU` |
| `copyParamsToGPU(i, sync)` | uploads the `TextureParams` struct |
| `copyDataToGPU(i, sync)` | pure virtual; per-dimension array upload |
| `copyToDevice(sync=false)` | the synchronisation point (below) |

`ptr_d_` (public) is the device pointer to the derived helper; pass it to kernels as `TEX_T*`.

## Update lifecycle (double buffer)

```mermaid
sequenceDiagram
    participant U as user thread
    participant B as textures_buffer_ / cpu_buffer_values_
    participant C as textures_ / cpu_values_
    participant G as GPU (array, tex object, params_d_)
    U->>B: updateOrigin / updateTexture / setExtent ...
    U->>C: copyToDevice()
    Note over C: params, data (std::move) and extent/texDesc copied from buffer when flagged
    alt update_mem
        C->>G: allocateCudaTexture + createCudaTexture
    end
    alt update_params
        C->>G: copyParamsToGPU
    end
    alt update_data
        C->>G: copyDataToGPU (async on stream_)
    end
```

Details: buffer data is **moved** into `cpu_values_` only when the buffer's `update_data` is set (and `use` is then copied too). `update_mem` buffers copy the extent and `texDesc`. If the GPU is not set up, `copyToDevice` only performs the buffer→CPU copy, and `GPUSetup()` later uploads everything. Mutex/locking is a TODO in source, so buffer writes and `copyToDevice` must be serialised by the caller. With `synchronize=false` the copies are on `stream_` and the caller must sync/stream-order before kernels.

```cpp
// tests/texture_helpers/two_d_texture_helper_test.cu
TwoDTextureHelper<float4> helper(1);
helper.GPUSetup();
cudaExtent extent = make_cudaExtent(10, 20, 0);
helper.setExtent(0, extent);
helper.updateTexture(0, data_vec);   // data_vec.size() == 10*20
helper.copyToDevice(true);
```

Pages for the derived classes: [two_d_texture_helper.md](two_d_texture_helper.md), [three_d_texture_helper.md](three_d_texture_helper.md).
