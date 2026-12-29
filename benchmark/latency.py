"""Time calls on synthetic resident tensors, including Python dispatch and output allocation."""

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from native_ops import Kernels  # noqa: E402


def measure(op, repeats, batch):
    for _ in range(10):
        op()
    torch.npu.synchronize()
    values = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        for _ in range(batch):
            op()
        torch.npu.synchronize()
        values.append((time.perf_counter_ns() - start) / (1000 * batch))
    return round(statistics.median(values), 3)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=257)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument(
        "--batch", type=int, default=25, help="launches between synchronizations"
    )
    args = parser.parse_args()
    n = args.length
    if not 1 <= n <= 1024 or min(args.repeats, args.batch) < 1:
        parser.error("Use a length of 1 to 1024 and positive timing counts")
    if torch.npu.device_count() != 1:
        raise RuntimeError("Expose one NPU")
    torch.npu.set_device(0)
    torch.manual_seed(101)
    kernels = Kernels(os.environ["FF_NATIVE_LIB"])
    c = 128
    p = (n + 63) // 64 * 64

    def tensor(*shape):
        return torch.randn(shape, dtype=torch.bfloat16).npu()

    x, g, r = (tensor(n, n, c) for _ in range(3))
    q, k = tensor(2, p, 4, 32), tensor(2, p, 4, 32)
    a, b = tensor(c), tensor(c)
    packed = tensor(n, n, 4 * c)
    product = tensor(c, p, p)
    h, params = tensor(5, n, 768), tensor(1, n, 1536)
    atoms = tensor(5, n * 8, 768)
    offsets = torch.arange(n + 1, dtype=torch.int32).mul(8).npu()
    wt = tensor(4 * c, c)
    wt_packed = kernels.pack_dual(wt)
    seq = (n + 127) // 128 * 128
    src = tensor(2, seq, c)
    heads = tensor(2, c // 32, seq, 32)
    output = kernels.pack_dual(wt[: 2 * c])
    unit = tensor(n, c).float()
    bank = tensor(8, c).float()
    kv = tensor(1, n, 2 * c)
    ops = {
        "ff_scale_rows": lambda: kernels.scale_rows(unit, bank, torch.bfloat16),
        "ff_window_pack": lambda: kernels.window_pack(x[:1], kv, 32, 128),
        "ff_project_residual": lambda: kernels.project_residual(x, g, output, r),
        "ff_project_gate": lambda: kernels.project_gate(x, wt_packed),
        "ff_project_swiglu": lambda: kernels.project_swiglu(x.flatten(0, 1), wt_packed),
        "ff_project_heads": lambda: kernels.project_heads(src, wt),
        "ff_gate_heads": lambda: kernels.gate_heads(heads, heads, n),
        "ff_gate": lambda: kernels.gate(x, g),
        "ff_gate_trim": lambda: kernels.gate_trim(q, k, n),
        "ff_gate_transpose": lambda: kernels.transpose(packed),
        "ff_crop_norm": lambda: kernels.crop_norm(product, n, a, b),
        "ff_crop": lambda: kernels.crop(product, n),
        "ff_pair_norm": lambda: kernels.norm(x, a, b),
        "ff_norm_pad": lambda: kernels.norm(x, a, b, padded=p),
        "ff_gate_residual": lambda: kernels.gate_residual(x, g, r),
        "ff_add_transpose": lambda: kernels.add_transpose(x, g),
        "ff_adaptive": lambda: kernels.adaptive(h, params),
        "ff_relu_segment": lambda: kernels.relu_segment(atoms, offsets),
    }
    times = {name: measure(fn, args.repeats, args.batch) for name, fn in ops.items()}
    print(
        json.dumps(
            dict(device=torch.npu.get_device_name(0), **vars(args), median_us=times)
        )
    )


if __name__ == "__main__":
    main()
