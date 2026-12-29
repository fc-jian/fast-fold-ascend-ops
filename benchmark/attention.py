"""Measure complete softmax rows against CANN with a shared additive bias."""

import argparse
import json
import os

import torch
import torch_npu

from latency import Kernels, measure


def capture(fn):
    for _ in range(4):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(4):
            result = fn()
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(result, fn(), atol=0, rtol=0)
    return graph.replay


def sample(ops, n, padded, heads, dim, dtype, repeats):
    # Time only attention. Projection and the one-time creation of the bias
    # are out of scope. Use the same values after the type conversion.
    layout = "BNSD" if dim == 32 else "BSND"
    b = n if dim == 32 else 5
    size = padded if dim == 32 else n
    shape = (b, heads, size, dim) if dim == 32 else (b, size, heads, dim)
    q, k, v = [torch.randn(shape, device="npu", dtype=dtype) for _ in range(3)]
    mask = torch.randn((1, heads, size, size), device="npu", dtype=dtype)
    mask[..., n:] = -10000.0
    mask[..., n:, :] = -10000.0
    bias = torch.nn.functional.pad(
        mask.half(), (0, padded - size, 0, padded - size), value=-10000.0
    )
    if dim == 32:
        q1, k1, v1 = (z[:, :, :n].contiguous() for z in (q, k, v))
    else:
        q1, k1, v1 = q, k, v
    value = v1.half()
    del v1

    def native():
        return torch_npu.npu_fusion_attention_v2(
            q,
            k,
            v,
            heads,
            layout,
            pse=mask,
            scale=dim**-0.5,
            pse_type=0,
            gen_mask_parallel=False,
            sync=True,
        )[0]

    def fused():
        return ops.bias_attention(q1, k1, value, bias, layout=layout)

    # Limit the reference norm to valid queries. Both complete tensors
    # must remain finite, including masked query rows on a padded axis.
    expected = native()
    actual = fused()
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ArithmeticError("Nonfinite attention output")
    if dim == 32:
        expected = expected[:, :, :n]
        actual = actual[:, :, :n]
    relative = float(
        (actual.float() - expected.float()).norm() / expected.float().norm()
    )
    if not relative < 0.01:
        raise ArithmeticError(f"Attention differs by {relative}")
    del expected, actual
    if dim == 48:
        # Diffusion reuses a captured graph. Time four invocations per replay.
        baseline, candidate = capture(native), capture(fused)
        batch, divisor = 10, 4
    else:
        baseline, candidate = native, fused
        batch, divisor = 4, 1
    base = measure(baseline, repeats, batch) / divisor
    new = measure(candidate, repeats, batch) / divisor
    return dict(
        batch=b,
        layout=layout,
        heads=heads,
        dim=dim,
        length=n,
        padded=padded,
        query_dtype=str(dtype),
        replay=dim == 48,
        relative_l2=relative,
        cann_us=base,
        ff_us=new,
        speedup=base / new,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if args.repeats < 1 or torch.npu.device_count() != 1:
        p.error("Use a positive repeat count and exactly one NPU")
    torch.npu.set_device(0)
    torch.manual_seed(101)
    ops = Kernels(os.environ["FF_NATIVE_LIB"])
    print(
        json.dumps({"device": torch.npu.get_device_name(0), "repeats": args.repeats}),
        flush=True,
    )
    for n, padded in (
        (236, 256),
        (327, 384),
        (404, 512),
        (483, 512),
        (600, 640),
        (748, 768),
        (825, 896),
        (911, 1024),
    ):
        for dim, heads, dt in (
            (32, 8, torch.bfloat16),
            (32, 10, torch.bfloat16),
            (32, 16, torch.bfloat16),
            (48, 16, torch.bfloat16),
            (48, 16, torch.float16),
        ):
            result = sample(ops, n, padded, heads, dim, dt, args.repeats)
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
