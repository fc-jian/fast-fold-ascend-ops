# fast-fold-ascend-ops

**v0.6.0** · Native ABI 23 · [Release notes](https://github.com/fc-jian/fast-fold-ascend-ops/releases/tag/v0.6.0)

This library provides 32 Ascend C kernels for inference on Ascend 910_93. It exposes an asynchronous [C ABI](include/ff_ops.h) and [PyTorch bindings](python/native_ops.py). The kernels take tensors and dimensions. The library has no dependency on a particular model, checkpoint or container.

| Operation | Entry points |
|---|---|
| Dense projections | `ff_project_gate`, `ff_project_swiglu`, `ff_project_residual`, `ff_project_residual_norm`, `ff_project_add`, `ff_project_add_transpose`, `ff_project_split` |
| Attention | `ff_project_heads`, `ff_bias_attention`, `ff_self_attention`, `ff_gated_attention`, `ff_gate_project_norm`, `ff_gate_heads`, `ff_gate_project_add`, `ff_window_pack` |
| Matrix products and layout | `ff_batch_dot`, `ff_gate_transpose`, `ff_crop`, `ff_add_transpose` |
| Normalization | `ff_pair_norm`, `ff_norm_project`, `ff_norm_pad`, `ff_crop_norm`, `ff_adaptive` |
| Gates and residuals | `ff_gate`, `ff_gate_trim`, `ff_gate_residual`, `ff_scale_add`, `ff_scale_add_norm`, `ff_strided_gate` |
| Scaling and reduction | `ff_scale_rows`, `ff_relu_segment` |

## Choosing a fusion

- Use `self_attention` when a linear projection supplies Q, K, V and a gate. It keeps Q, K and V in L1 and returns the attention result and the gate.
- Use `gated_attention` with 48-channel precomputed heads to include the rounded sigmoid and return sequence-major output.
- Use `gate_project_norm` when a gate and a residual projection feed a LayerNorm. An optional 16-channel projection can consume the normalized rows within the same launch.
- Use `project_residual_norm` when the next layer normalizes a gated residual. Each core finishes complete rows, preserves the BF16 sum and returns normalized activations. An optional 16-channel projection reads that result on the same core while later rows are in flight.
- Use `norm_project` when the normalized activations feed both a narrow linear map and a second consumer. Vector cores write BF16 rows that a matrix core projects while the next rows are being normalized.
- Use `project_heads` for four projections with 32-channel heads. It computes consecutive rows across sequence boundaries and stores each projection directly in head-major order. `bias_attention` computes full softmax rows with one additive bias shared across the batch. The scratch allocation depends on tile width and core count. It is independent of the number of heads and batch items.
- Use `gate_project_add` to consume head-major values and gates, trim padding, project, add a residual and optionally transpose in one launch. `project_residual` supports different inputs for the value and gate projections.
- Use `scale_add_norm` when one block's gated residual feeds the adaptive normalization of the next block. It returns both outputs so the caller can keep the original residual precision. A float32 scale with a float32 residual keeps the product in float32, for either FP16 or BF16 values.

The [operator contracts](docs/operators.md) cover layouts, data types, workspace sizes, rounding boundaries and launch arguments. Model-specific choices, such as which path to use for sensitive layers, belong in the caller.

## Build

ABI version **23**. Tested on Linux ARM64 with CANN 9.0.1 and Ascend910_9382. The build targets `dav-2201`. Run from the repository root.

```bash
source /usr/local/Ascend/cann-9.0.1/set_env.sh
bash compile.sh build
export FF_NATIVE_LIB="$PWD/build/libffpair.so"
```

For C or C++, include `ff_ops.h` and link with `-Iinclude -Lbuild -lffpair`. Verify `ff_abi_version() == FF_ABI_VERSION` before the first call. Keep all device buffers alive until the stream completes. Read the [tensor contracts](docs/operators.md) before passing device pointers. The caller owns offset validation, layout selection, synchronization and fallback.

## Optional Python binding

Use one visible NPU. The test environment used PyTorch 2.7.1 and torch_npu 2.7.1.post4.

```bash
PYTHONPATH="$PWD/python" python3 - <<'PY'
import os
import torch
import torch_npu
from native_ops import Kernels

torch.npu.set_device(0)
ops = Kernels(os.environ["FF_NATIVE_LIB"])
x = torch.ones((64, 64, 128), device="npu", dtype=torch.bfloat16)
y = ops.gate(x, torch.zeros_like(x))
torch.npu.synchronize()
assert y[0, 0, 0].item() == 0.5
PY
```

## Verify and measure

```bash
python3 -B -m unittest discover -s tests -v  # CPU, standard library
python3 -B tests/check_native.py             # NPU, numerical comparisons
python3 -B benchmark/latency.py --length 257
python3 -B benchmark/fusion.py --repeats 5
python3 -B benchmark/attention.py --repeats 5
python3 -B benchmark/tiling.py --repeats 5
python3 -B benchmark/residual.py --repeats 5
python3 -B benchmark/pipeline.py --repeats 5
```

The [latency benchmark](benchmark/latency.py) uses synthetic BF16 tensors on device. It reports median microseconds per call across nine groups of 25 launches after ten warm-ups. Each group ends with a stream synchronization. Results include Python dispatch and output allocation.

[Projection comparisons](benchmark/fusion.py) use dense tensors at four lengths and three widths. Each pair uses the same inputs and weights. The script checks the relative output error before timing the separate and fused calls. [Attention comparisons](benchmark/attention.py) use the CANN fused attention API as the reference. The 32-channel test times independent launches. The 48-channel test times graph replays. It excludes bias preparation, graph capture and host transfers. The [tiling benchmark](benchmark/tiling.py) compares each schedule against the same kernel with grouped scheduling or shape-dependent tiling disabled. It checks every output for exact equality and includes shapes that retain the default schedule. The [residual benchmark](benchmark/residual.py) tests row scheduling, projection plus normalization and an additional 16-channel projection. Each comparison checks all returned tensors against the separate operations before timing. The [pipeline benchmark](benchmark/pipeline.py) checks each fused attention path against an equivalent sequence of library calls. It excludes weight packing and bias preparation. For 48-channel heads it replays four calls per graph and divides the measured duration by four. These are synthetic kernel measurements. End-to-end results belong to the inference project.

## License

[MIT](LICENSE). The implementation draws inspiration from [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda). CANN and the optional Python dependencies retain their own licenses.
