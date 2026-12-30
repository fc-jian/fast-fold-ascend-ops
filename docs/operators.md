# Kernel contracts

Pair, projection and diffusion operations share a C ABI. The caller supplies tensors with the layouts given below and a stream on the same NPU. See the [header](../include/ff_ops.h) for the argument order and the [binding](../python/native_ops.py) for checked allocation examples.

## Input transforms

| Device entry | C++ class | Python call on `Kernels` | Operation |
|---|---|---|---|
| `ff_scale_add_norm` | `AdaptiveNorm` | `scale_add_norm` | Return both a scaled residual update and its adaptively normalized activation. |
| `ff_scale_add` | `ffgates::Gate` | `scale_add` | Multiply by a shared scale in the input type and add the residual. |
| `ff_strided_gate` | `ffgates::Gate` | `strided_gate` | Apply a sigmoid gate from a packed projection to padded batches. |
| `ff_scale_rows` | `ScaleRows` | `scale_rows` | Broadcast a bank of channel scales across a shared matrix. |
| `ff_window_pack` | `WindowPack` | `window_pack` | Pack aligned queries and centered key and value windows. |

* Both gates use 32-byte aligned FP16 or BF16 matrices `[B,N,C]` with `C` in 16–6144 in steps of 16. Keep element counts including gaps below 2³².
* `scale_add_norm` returns the updated residual and its adaptively normalized activation in one launch on 128 or 768 channels. With narrow scales it exactly follows `scale_add` and `adaptive`. A shared FP32 scale requires an FP32 residual. In this case the product stays in FP32 up to the addition. The normalized result always has the value dtype. Mode bit 0 indicates a narrow residual, bit 1 selects FP16 and bit 2 selects FP32 scales. Use separate output buffers.
* `scale_add` takes dense values and `[1,N,C]` scales. It rounds the product to the input type before adding a contiguous residual of the same shape as the values. The result has the residual dtype. Bit 0 of `mode` selects FP16 in place of BF16. Bit 1 selects a matching narrow residual in place of FP32.
* `strided_gate` accepts values with packed rows and an optional gap between batches. Logits have a constant row stride of `C` to `C + 65535 × 16`, with no extra batch gap. All strides except the unit channel stride are multiples of 16. It rounds sigmoid to the input type before multiplying.

* `scale_rows` takes contiguous FP32 inputs `[N,C]` and `[G,C]`. It computes the products in FP32 and converts `[G,N,C]` to BF16 or FP16 (`fp16=1`). Use `C` in 64–512 in steps of 64.
* `window_pack` accepts matching FP16 or BF16 inputs `[B,N,C]` and `[B,N,2C]`. It allows interleaved rows. The last stride is one, the batch stride is `N` times the row stride and pointers are 32-byte aligned. Row strides count elements and must be multiples of 16 from the respective row width through 65536. `C` is divisible by 16. With query size `Q` and key size `K`, use `1 ≤ Q ≤ K`, even `K-Q`, `Q C ≤ 8192` and `(Q+2K) C ≤ 40960`. Each batch has `ceil(N/Q)` windows in sequence order. Output queries have zero-filled tails. Key and value indices start `(K-Q)/2` positions before the query and clamp independently to the first and last rows. The caller must mask invalid keys.
* Use a nonempty tensor for each operand and fewer than `2^32` elements per tensor including row gaps.

The `gate`, `gate_heads` and `gate_trim` calls accept `round_sigmoid=True` (`rounded=1` in C). This rounds the sigmoid to the input type before multiplying. The default evaluates the gate in FP32 and rounds the product once.

## Projections

| Device entry | C++ class | Python call on `Kernels` | Operation |
|---|---|---|---|
| `ff_project_add` | `ffsum::StreamedProjection` and `Consumer` | `project_add` | Stream tiles of both operands, round a dense projection and add a residual. |
| `ff_project_add_transpose` | `ffproj::Producer` and `ffsum::Consumer` | `project_add_transpose` | Project the last axis, add a residual and swap the first two axes. |
| `ff_batch_dot` | `ffbmm::Bmm` | `batch_dot` | Compute a batch of square matrix products with either operand transposed. |
| `ff_project_gate` | `Producer` and `Consumer` | `project_gate` | Project a square tensor, apply sigmoid gates and transpose to two padded channel-major matrices. |
| `ff_project_swiglu` | `Producer` and `Consumer` | `project_swiglu` | Project a matrix, apply SiLU to the first half and multiply by the second half. |
| `ff_project_residual_norm` | `ffdual::Producer` and `ffdual::Consumer` | `project_residual_norm` | Dual projection, gated residual and LayerNorm, with optional narrow output. |
| `ff_project_residual` | `ffdual::Producer` and `ffdual::Consumer` | `project_residual` | Project two inputs, gate the first with the second and add a residual. |
| `ff_project_split` | `ffproj::Split` | `project_split` | Apply independent projections with a bias and store one contiguous output per group. |
| `ff_self_attention` | `Projected`, `Dot` and `Soft` | `self_attention` | Project Q, K, V and a gate while computing head-major shared-bias attention. |
| `ff_gated_attention` | `Dot`, `Soft` and `GateTail` | `gated_attention` | Consume four head-major inputs and emit sequence-major gated attention. |
| `ff_gate_project_norm` | `ffgateproj::Gate` and `Gemm` | `gate_project_norm` | Gate, project, add a residual, normalize it and optionally apply a narrow projection. |
| `ff_bias_attention` | `Dot` and `Soft` | `bias_attention` | Compute complete scaled attention rows with one additive bias shared across the batch. Interleave score products and value updates across heads. |
| `ff_project_heads` | `Producer` | `project_heads` | Emit four head-major projections directly from the matrix unit. |
| `ff_gate_project_add` | `ffgateproj::Gate` and `Gemm` | `gate_project_add` | Gate and crop head-major input, project it and add a residual with optional transpose. |
| `ff_gate_heads` | `ffproj::Gate` | `gate_heads` | Gate, unpad and restore the head dimension after the sequence dimension. |
| `ff_crop_norm` | `PairLayerNorm` | `crop_norm` | Crop and transpose a channel-major square product while normalizing each row. |

Unless stated otherwise, inputs and outputs are contiguous BF16 on the current device. Projection weights follow the output-by-input convention. Use `Kernels.pack_dual(weight)` once to interleave two equal halves into `[groups,2,128,K]`. The inner dimension `K` is a multiple of 64 from 64 to 512. The `project_gate`, `project_swiglu`, `project_residual` and `project_add` kernels each need `grid × 3 × 128 × 256` workspace elements of the projection type. Other workspace requirements are listed by operation. The binding allocates these on the calling stream. The launch grid counts Cube cores (24 on the tested device). Two vector subcores consume each tile. FP32 accumulation rounds to BF16 before gating. Rounding can differ from split reductions in framework GEMMs.

* `project_gate` accepts `[N,N,K]` and packed weights derived from `[4H,K]` in the order value A, value B, gate A, gate B. It emits two `[H,P,P]` matrices with zero padding to a multiple of 64 or 128 (default 64). The optional `gap` separates adjacent matrix planes by a multiple of 16 elements from 0 through 65536. It is outside the returned views. Use `1 ≤ N ≤ 1024` and `H` from 64 to 768 in steps of 64.
* `project_add` takes `X[...,K]`, `W[H,K]` and `R[...,H]`. It computes `BF16(BF16(X W.T) + R)`. The optional output has separate storage. Use `K = 64..4096` in steps of 64, `H = 256..4096` in steps of 256, up to `2^20` rows, and fewer than `2^32` elements per tensor. Its scratch shape is `[24,3,128,256]`.
* `project_swiglu` accepts BF16 or FP16 with `K` up to 768 in steps of 64, with `round_silu=True` for an explicit conversion to the input type between SiLU and the product. Mode bit 0 enables that conversion and bit 1 selects FP16. It takes `[M,K]` and packed weights from `[2H,K]`, producing `[M,H]`. Use `M ≤ 2^21`, `M H < 2^32` and `H` from 128 to 4096 in steps of 128.
* `project_residual` takes matching `[...,K]` inputs, packed `[2H,K]` weights and a `[...,H]` residual. Use up to `2^20` rows with `H` from 64 to 4096 in steps of 64. Use `pack_dual(weight,pad=True)` to zero-pad the two projections separately when `H` is not a multiple of 128. The residual sets the actual output width. The gated update rounds to BF16 before addition. The default `row_tiles=True` selects full rows for square 256- and 320-channel maps with enough rows. Square 448-channel maps use two 224-column panels. Set `row_tiles=False` to compare the segmented schedule. Reordered products keep the segmented schedule.
* `project_residual_norm` takes three tensors of shape `[...,C]`, packed dual weights from `pack_dual(weight,pad=True)` and affine vectors of length `C`. Use `C = 256` or `320` with up to `2^20` rows and `0 < eps < 1`. The first result equals `project_residual` with increasing K order. The second applies `norm` to this BF16 sum. A BF16 `projection` of shape `[16,C]` adds a third output of shape `[...,16]`. The C launch uses `n` flattened rows and `k` channels, scratch `[grid,3,2,48,k]` and `project=0` with null `pw` and `pv`, or `project=1` with both buffers present. All device addresses must be 32-byte aligned.
* `project_split` takes a dense `[...,K]` matrix, `[G,H,K]` weights of the same narrow type and FP32 `[G,H]` biases. It returns `[G,...,H]` in BF16 or FP16. Use 1 to 64 groups, `K` up to 768 in steps of 64, and `H` up to 4,096 in steps of 128 for plain output. Limit the flattened input to 2²¹ rows and the grouped output to fewer than 2³² elements. Use zero biases for a bias-free linear map.
* `project_split(..., head_dim=D, padded=P)` takes `[B,S,K]` and emits `[G,B,H/D,P,D]` directly. Pick `D` of 32, 48 or 64 and `S ≤ P ≤ 4096`. For `D=48` use multiples of 192 for `H`. The Python wrapper zeroes extra rows before launch, while C callers must initialize those rows. Mask every extra key in attention. The C ABI takes the valid, padded and head lengths in elements. Pass three zeros for plain output.
* `project_residual` and `gate_project_add` accept optional `band_rows` (C parameter `pitch`). Zero is ordinary increasing K order. To preserve an alternate dense reduction order, partition the flattened rows into bands and K into groups of 128 channels. For band `i`, rotate the groups left by `floor(i/2)` and reverse their order when `i` is odd. Bands beyond the number of K groups use increasing order. Preserve the order within each group. For example, the four groups of a 512-wide reduction visit `0123`, `3210`, `1230` and `0321` in consecutive bands. Both K and the band size must be multiples of 128. For `gate_project_add` with `C=320` and `K≤320` also use a band size divisible by 48.
* `gate_project_add(a, g, weight, residual)` maps two `[B,H,P,32]` inputs, `[C,H*32]` weights and a `[B,S,C]` residual to `[B,S,C]`, or `[S,B,C]` with `transpose=True`. All four tensors use BF16. Set `round_sigmoid=True` for BF16 sigmoid rounding. The product and the linear output always round to BF16 before the next operation. Use even `H` up to 16, `C` a multiple of 64 up to 512, `1 ≤ S ≤ P ≤ 4096` and `B*C ≤ 65535*16`. C mode bits 0 and 1 select sigmoid rounding and transpose. Use a separate `[grid,3,64,H*32+C]` BF16 workspace.
* `project_heads` takes `[B,S,K]` and unpacked `[4H×32,K]` and returns four `[B,H,S,32]` views. Use even `H` from 2 to 16 and `S` from 1 to 1024. Bit 0 of `mode` requests an FP16 third result (`value_fp16=True`). Bit 1 enables grouped scheduling (`grouped=True` by default). At `K=320`, `H=10` and at least 262,144 input rows the scheduler visits nearby rows in multiple output groups to improve L2 reuse. `gate_heads` supports matching BF16 or FP16 `[B,H,S,D]` tensors, a valid length in `[1,S]` and returns `[B,valid,H,D]` for up to 64 heads, sequences up to 4,096 and widths 32, 48 or 64. Keep each allocation below `2^32` elements.
* `project_heads(..., value_fp16=True)` writes the third projection directly to FP16 for mixed attention. The other views are still BF16.
* `project_split(..., fp16_group=i)` returns a tuple of views instead of one tensor. It rounds group `i` to FP16 in the store. The C ABI encodes this as `i+1`, with zero for uniform outputs.
* `self_attention(x, weight, bias)` takes BF16 `[B,S,K]` and BF16 `[H,4,32,K]` weights. Pack the weights once in Q, K, V, gate order. The results are BF16 attention and the raw gate, both `[B,H,S,32]`. Use `P` equal to 512, 768 or 1024. The input width is a multiple of 64 from 64 to 512, capped at 320 for 1024 keys. Each core computes one head at a time and overlaps the next projection with the current attention. Fixpipe writes Q and K to BF16 and V to FP16 in L1. Only the gate and the attention result leave the core as full output tensors.
* `gated_attention(q,k,v,bias,gate)` takes matching `[B,H,S,48]` heads. Q, K and the gate share a BF16 or FP16 dtype. V is FP16. Choose `P` divisible by 128. The output is `[B,S,H,48]` with the dtype of Q. The sigmoid rounds to that dtype before the final product. The C call uses bit 1 for FP16, bits 2–3 for the depth and bit 4 set. Both fused attention calls use the same bias and valid-length rules as `bias_attention`.
* `gate_project_norm` takes the same inputs and options as `gate_project_add` plus BF16 `gamma` and `beta` vectors and a positive epsilon below 1. Use a square projection of width 256, 320 or 512. It returns the BF16 residual sum and its BF16 LayerNorm. Supply `projection` with shape `[16,K]` for a third output with 16 channels. All outputs follow the same `transpose` flag. The C caller passes the reciprocal channel count and sets bit 2 for the narrow projection. Scratch has the same size as `gate_project_add`.
* `bias_attention` computes `softmax(scale QKᵀ + bias) V`. Q and K are BF16 or FP16. V and the shared bias are FP16. The two products accumulate in FP32. The first rounds to FP16 for softmax. The second rounds to the Q dtype. Supply finite values within FP16 range at the rounding boundaries. A fully masked row of infinities is invalid.
* Use contiguous `[B,H,S,D]` (`BNSD`) or `[B,S,H,D]` (`BSND`), `D` equal to 32 or 48, and a `[1,H,P,P]` bias with `256 ≤ P ≤ 1024` in multiples of 64, `P-128 ≤ S ≤ P` and `H×D ≤ 65535`. The kernel pads the Q/K/V loads and stores only `S` rows. Mask every extra key column in the supplied bias with a sufficiently negative finite value. The default scale is `1/√D`. In the C ABI `n=P`, `valid=S`, bit 0 of `mode` selects BSND and bit 1 selects FP16 Q and K. Bits 2 and 3 encode `stages - 3`. Each of two FP16 scratch arrays has `grid × (stages × rows × P + 256)` elements. Use 3 to 5 stages, with `(stages + 1) × rows ≤ P`. The Python binding chooses the depth by head width and padded length unless `stages` is set. The grid counts Cube cores.
* Bit 4 of `mode` enables shape-dependent tiling (`tiled=True` in Python). For `P ≤ 512` use 64 query rows. For `512 < P ≤ 640` use 48 rows when bit 4 is set and `S ≤ 48 × floor(P/48)`. Use 32 rows otherwise. Both subcores must agree on this row count. Independent FP32 accumulator buffers allow the score store to overlap the value product when the tiles fit together in 128 KiB. On selected widths, the kernel instead writes the score columns in two stripes and alternates between the two buffers. These choices preserve the reduction order. Clear bit 4 to compare to the single accumulator path. For `B ≥ 128` and `D = 32` the tiled path also specializes the full 896- and 1024-column softmax reductions.
* `crop_norm` accepts the same product as `crop` with at most 512 channels, two affine vectors and a positive epsilon below 1. It uses the same FP32 reduction order as `pair_norm`. By default `grouped=True` gives consecutive positions to each vector core at 256, 320 and 512 channels. The two narrower widths transpose 32 rows together. The C launch takes `grouped` as the last argument (0 or 1).

## Pair operations

Pair inputs and outputs are BF16. The normalization kernels reduce in FP32.

| Device entry | C++ class | Python call on `Kernels` | Operation |
|---|---|---|---|
| `ff_gate` | `Gate` | `gate` | Compute `x * sigmoid(g)` with FP32 intermediates. |
| `ff_gate_trim` | `Gate` | `gate_trim` | Apply the gate and write only valid query positions from padded attention. |
| `ff_gate_transpose` | `GateTranspose` | `transpose` | Gate two packed projections and write two zero-padded `[C,P,P]` operands. The adapter rounds `P` up to a multiple of 64. |
| `ff_crop` | `ProductTranspose` | `crop` | Crop the batched product to the input length and restore `[N,N,C]` order. |
| `ff_norm_project` | `PairLayerNorm` and `ReadProjection` | `norm_project` | Return LayerNorm and a narrow, bias-free projection of the same BF16 rows. Two vector lanes produce activations while the Cube consumes the preceding tile. |
| `ff_pair_norm` | `PairLayerNorm` | `norm` | Apply LayerNorm with FP32 reductions and BF16 affine inputs. For unpadded outputs, `ordered=True` multiplies by the reciprocal width before summing 64-column strips from left to right, then reduces the 64 lanes. This matches the tested native BF16 reduction on 910C. |
| `ff_norm_pad` | `PairLayerNorm` | `norm(..., padded=P)` | Normalize valid rows and zero-fill the padded rows for attention. |
| `ff_gate_residual` | `PairResidual` | `gate_residual` | Round the gated update to BF16 before adding the residual. |
| `ff_add_transpose` | `PairResidual` | `add_transpose` | Sum the residual and attention update, then write with the two pair axes swapped. |

The [build entry point](../src/native.cpp) includes the [residual](../src/residual.cpp), [normalization](../src/norm.cpp) and [mixed projection](../src/norm_project.cpp) kernels. In triangle multiplication a caller can run a batched matrix product between `ff_gate_transpose` and `ff_crop`.

## Diffusion

| Device entry | C++ class | Python call on `Kernels` | Operation |
|---|---|---|---|
| `ff_adaptive` | `AdaptiveNorm` | `adaptive` | Apply LayerNorm, multiply by a sigmoid scale and add the shift. Use FP32 intermediates and BF16 or FP16 output for 128 or 768 channels. [Source](../src/adaptive.cpp) |
| `ff_relu_segment` | `Segment` | `relu_segment` | Apply ReLU and sum contiguous atom rows per token. Use 768 channels, FP32 accumulation and the input type for output (BF16 or FP32). [Source](../src/segment.cpp) |

The segmented reduction returns sums. The caller validates the offset values before launch, performs any reordering and divides by the count if it needs a mean.

## Scratch and projection controls

The default `Kernels` binding shares the score and probability ring in `bias_attention`. Set `shared_scratch=False` for separate buffers. The two fused attention calls always share this ring. `gated_attention` also reserves `grid × 8 × rows × 48` half elements for delayed value products. The score store follows the previous value product on the same Cube core. Each vector lane reads its scores before replacing them with probabilities.

`column_loads=True` permits wide projections to load one contiguous L1 column of blocks per instruction and scatter it to L0A. This changes the transfer order, preserving the matrix product order. Set it to `False` for the row-based path. The C entry points use `columns` for `ff_project_gate` and mode bit 2 for `ff_project_heads` and `ff_project_swiglu`.

## Reuse and constraints

The C interface is independent of models and checkpoints. It launches asynchronously on a caller-owned stream. The caller owns the device buffers and keeps them alive until completion. ABI version 23 uses unsigned 32-bit sizes and FP32 epsilon. The binding selects 1–48 cores for vector launches and 24 Cube cores for matrix and mixed launches. Use one device and contiguous tensors unless the operation explicitly accepts strides. All element counts must fit in uint32. Validate numerical offset bounds in the caller before graph capture.

| Entry or group | Current binding requirements |
|---|---|
| Gate and gated residual | Matching BF16 shapes. The number of elements is a positive multiple of 16. |
| Trimmed gate | Two `[B,P,H,D]` tensors with `D` divisible by 16 and `1 ≤ valid ≤ P`. |
| Gate transpose and crop | `1 ≤ N ≤ 1024`, `C` a multiple of 64 up to 768, `P = 64 × ceil(N / 64)`. Crop also accepts padding to the next multiple of 128. The input projection order is `[A,B,Ga,Gb]`. |
| Pair norm and padded norm | Channel count 64–512 in steps of 64. Padding uses rank three and a width divisible by 16 up to 2048. |
| Residual transpose | Square pair axes up to 2048 and 64–512 channels in steps of 64. |
| Adaptive norm | Shared BF16 or FP16 `[1,N,2C]` scale and shift. Contiguous `[B,N,C]` activations are FP32 or match those parameters. Output follows the parameter type. In the ABI `bf` field, bit 0 selects a matching narrow input and bit 1 selects FP16 parameters. |
| Segmented sum | Contiguous `[B,A,768]` FP32 or BF16 values. The caller supplies contiguous INT32 offsets from 0 through `A` in nondecreasing order. Repeated offsets denote empty segments. |

An adapter must check mask semantics, packing order, precision and rounding points before selecting a kernel. Keep framework fallbacks and graph cache lifetimes in the caller. Test both aligned and unaligned lengths before enabling a specialization.

### Normalization and a narrow projection

Pass contiguous, 32-byte-aligned BF16 features `[..., K]`, scale and shift `[K]`, and a matrix `[H,K]`. `K` is a multiple of 64 from 64 to 512. `H` is 16, 32, 48 or 64. For fewer channels, zero-pad the rows of the matrix and slice the last axis of the projection. `ordered` selects the same reduction as `norm`. The normalized BF16 output is the input to a single FP32-accumulating matrix product. Both outputs preserve the leading dimensions. In C, flatten those dimensions into `n` and supply nonoverlapping buffers for both outputs. The launch grid counts Cube cores. No separate workspace is required.

### Projection with a transposed residual update

`project_add_transpose` multiplies contiguous BF16 `[A,B,K]` by `W.T`, rounds to BF16, adds `[A,B,H]` and returns contiguous `[B,A,H]`. Pad the rows of `W[H,K]` to a multiple of 256 before reuse. The reduction dimension `K` is 64–512 in steps of 64. Use `H` in 16–4096 in steps of 16, `A × H ≤ 1048560` and `A × B ≤ 2²⁰`. The FP32 accumulation order can differ from a vendor GEMM. The C caller supplies a BF16 scratch buffer of `[grid,3,64,256]`.

### Strides for batched dot products

`batch_dot` computes `X @ Y.T` per matrix, or `X.T @ Y` with `transpose_first=True`. Both inputs have the same BF16 shape `[B,P,P]`, `64 ≤ P ≤ 2048` in steps of 64, stride `[S,P,1]` and 32-byte alignment. `S` is a multiple of 16 at least `P × P`, with `B × S < 2³²`. The default result is contiguous. For a nonnegative `out_gap` divisible by 16 the output stride is `[P × P + out_gap,P,1]`. Require `B × (P × P + out_gap) < 2³²`. `crop_norm` can consume this result directly. Pass zero for `out_gap` before `crop`. `project_gate` accepts `alignment=64` or `128` and a `gap` of 0–65536 BF16 elements in steps of 16. Each padded matrix is followed by this gap, which holds no data and is never read. Feed the views directly to `batch_dot`. `crop` and `crop_norm` accept either padding size for its output.
