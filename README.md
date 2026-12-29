# fast-fold-ascend-ops

Ten Ascend C kernels for pair and diffusion layers. The shared library exports a [C ABI](include/ff_ops.h) for asynchronous calls on the caller’s stream. The build needs CANN and an ARM64 toolchain. Model code, weights and a container runtime are unnecessary.

| Operation | Kernels |
|---|---|
| Pair gating and layout | `ff_gate`, `ff_gate_trim`, `ff_gate_transpose`, `ff_crop` |
| Normalization and residuals | `ff_pair_norm`, `ff_norm_pad`, `ff_gate_residual`, `ff_add_transpose` |
| Diffusion | `ff_adaptive`, `ff_relu_segment` |

## Build

Tested on Linux ARM64 with CANN 9.0.1 and Ascend910_9382. The build targets `dav-2201`. Run from the repository root.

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
```

The microbenchmark uses synthetic BF16 tensors on device. It reports median microseconds per call across nine groups of 25 launches after ten warm-ups. Each group ends with a stream synchronization. Results include Python dispatch and output allocation. Use the [benchmark source](benchmark/latency.py) for the exact shapes.

## License

[MIT](LICENSE). The implementation draws inspiration from [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda). CANN and the optional Python dependencies retain their own licenses.
