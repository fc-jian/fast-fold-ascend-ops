"""Compare fused projections with the same operations launched separately."""

import argparse
import json
import os

import torch
from torch.nn import functional as F

from latency import Kernels, measure


def tensor(*shape):
    return torch.randn(shape, device="npu", dtype=torch.bfloat16)


def compare(name, baseline, candidate, *, n, c, repeats):
    before = baseline()
    after = candidate()
    if isinstance(before, tuple):
        torch.testing.assert_close(before[0], after[0], rtol=0, atol=0)
        before, after = before[1], after[1]
    if before.shape != after.shape or before.dtype != after.dtype:
        raise AssertionError("Output metadata changed")
    ref = before.float()
    relative = float((ref - after.float()).norm() / ref.norm())
    if not relative < 0.0002:
        raise ArithmeticError(f"Projection error {relative}")
    del before, after, ref
    a = measure(baseline, repeats, 5)
    b = measure(candidate, repeats, 5)
    print(
        json.dumps(
            dict(
                kernel="ff_" + name,
                length=n,
                width=c,
                relative_l2=relative,
                separate_us=a,
                fused_us=b,
                speedup=a / b,
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def projections(ops, n, c, repeats):
    x = tensor(n, n, c)
    g, b = tensor(c), tensor(c)
    w = tensor(16, c) * c**-0.5
    settings = dict(n=n, c=c, repeats=repeats)

    def norm_and_linear():
        y = ops.norm(x, g, b)
        return y, F.linear(y, w)

    compare(
        "norm_project",
        norm_and_linear,
        lambda: ops.norm_project(x, g, b, w),
        **settings,
    )
    v = tensor(n, n, c)
    residual = tensor(n, n, c)
    dual = tensor(2 * c, c) * c**-0.5
    packed = ops.pack_dual(dual, pad=True)
    dw, gw = dual.chunk(2, 0)

    def two_projections():
        return ops.gate_residual(F.linear(x, dw), F.linear(v, gw), residual)

    compare(
        "project_residual",
        two_projections,
        lambda: ops.project_residual(x, v, packed, residual),
        **settings,
    )
    heads = [
        t.contiguous()
        for t in (
            x.view(n, n, c // 32, 32).transpose(1, 2),
            v.view(n, n, c // 32, 32).transpose(1, 2),
        )
    ]

    def gate_and_project():
        gated = ops.gate_heads(*heads, n, round_sigmoid=True).flatten(2)
        return (F.linear(gated, dw) + residual).transpose(0, 1).contiguous()

    compare(
        "gate_project_add",
        gate_and_project,
        lambda: ops.gate_project_add(
            *heads, dw, residual, round_sigmoid=True, transpose=True
        ),
        **settings,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1 or torch.npu.device_count() != 1:
        parser.error("Use a positive repeat count and one assigned NPU")
    torch.npu.set_device(0)
    torch.manual_seed(101)
    ops = Kernels(os.environ["FF_NATIVE_LIB"])
    print(
        json.dumps(dict(device=torch.npu.get_device_name(0), repeats=args.repeats)),
        flush=True,
    )
    for n in (327, 483, 748, 911):
        for c in (256, 320, 512):
            projections(ops, n, c, args.repeats)


if __name__ == "__main__":
    main()
