# Kernel contracts

Eight pair operations and two diffusion operations share a C ABI. The caller supplies contiguous tensors and a stream on the same NPU. See the [header](../include/ff_ops.h) for the argument order and the [binding](../python/native_ops.py) for checked allocation examples.

## Pair operations

Pair inputs and outputs are BF16. The normalization kernels reduce in FP32.

| Device entry | C++ class | Python call on `Kernels` | Operation |
|---|---|---|---|
| `ff_gate` | `Gate` | `gate` | Compute `x * sigmoid(g)` with FP32 intermediates. |
| `ff_gate_trim` | `Gate` | `gate_trim` | Apply the gate and write only valid query positions from padded attention. |
| `ff_gate_transpose` | `GateTranspose` | `transpose` | Gate two packed projections and write two zero-padded `[C,P,P]` operands. The adapter rounds `P` up to a multiple of 64. |
| `ff_crop` | `ProductTranspose` | `crop` | Crop the batched product to the input length and restore `[N,N,C]` order. |
| `ff_pair_norm` | `PairLayerNorm` | `norm` | Apply LayerNorm with FP32 reductions and affine parameters. |
| `ff_norm_pad` | `PairLayerNorm` | `norm(..., padded=P)` | Normalize valid rows and zero-fill the padded rows for attention. |
| `ff_gate_residual` | `PairResidual` | `gate_residual` | Round the gated update to BF16 before adding the residual. |
| `ff_add_transpose` | `PairResidual` | `add_transpose` | Sum the residual and attention update, then write with the two pair axes swapped. |

[native.cpp](../src/native.cpp) and [residual.cpp](../src/residual.cpp) contain the pair kernels. In triangle multiplication a caller can run a batched matrix product between `ff_gate_transpose` and `ff_crop`.

## Diffusion

| Device entry | C++ class | Python call on `Kernels` | Operation |
|---|---|---|---|
| `ff_adaptive` | `AdaptiveNorm` | `adaptive` | Apply LayerNorm, multiply by a sigmoid scale and add the shift. Use FP32 intermediates and BF16 output for 128 or 768 channels. [Source](../src/native.cpp) |
| `ff_relu_segment` | `Segment` | `relu_segment` | Apply ReLU and sum contiguous atom rows per token. Use 768 channels, FP32 accumulation and the input type for output (BF16 or FP32). [Source](../src/segment.cpp) |

The segmented reduction returns sums. The caller validates the offset values before launch, performs any reordering and divides by the count if it needs a mean.

## Reuse and constraints

The C interface is independent of models and checkpoints. It launches asynchronously on a caller-owned stream. The caller owns the device buffers and keeps them alive until completion. ABI version 1 uses unsigned 32-bit sizes, FP32 epsilon and a grid of 1–48 vector cores. Pass only validated, contiguous tensors on one device. All element counts must fit in uint32. Validate numerical offset bounds in the caller before graph capture.

| Entry or group | Current binding requirements |
|---|---|
| Gate and gated residual | Matching BF16 shapes. The number of elements is a positive multiple of 16. |
| Trimmed gate | Two `[B,P,H,D]` tensors with `D` divisible by 16 and `1 ≤ valid ≤ P`. |
| Gate transpose and crop | `1 ≤ N ≤ 1024`, `C` a multiple of 64 up to 768, `P = 64 × ceil(N / 64)`. The input projection order is `[A,B,Ga,Gb]`. |
| Pair norm and padded norm | Channel count 64–512 in steps of 64. Padding uses rank three and a width divisible by 16 up to 2048. |
| Residual transpose | Square pair axes up to 2048 and 64–512 channels in steps of 64. |
| Adaptive norm | Contiguous `[B,N,C]` FP32 or BF16 activations and a shared BF16 `[1,N,2C]` scale and shift tensor. |
| Segmented sum | Contiguous `[B,A,768]` FP32 or BF16 values. The caller supplies contiguous INT32 offsets from 0 through `A` in nondecreasing order. Repeated offsets denote empty segments. |

An adapter must check mask semantics, packing order, precision and rounding points before selecting a kernel. Keep framework fallbacks and graph cache lifetimes in the caller. Test both aligned and unaligned lengths before enabling a specialization.
