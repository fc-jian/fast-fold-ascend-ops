"""Compare attention pipelines on identical, synthetic NPU tensors."""

import argparse
import json
import os

import torch
from torch.nn.functional import pad

from attention import capture
from latency import Kernels, measure


def random(*shape, dtype=torch.bfloat16):
    return torch.randn(shape, device="npu", dtype=dtype)


def additive_bias(length, heads):
    extra = (-length) % 128
    bias = random(1, heads, length, length, dtype=torch.float16)
    return pad(bias, (0, extra, 0, extra), value=-10000.0)


def compare(
    name, separate, fused, *, length, width, repeats, dtype=torch.bfloat16, replay=False
):
    expected = separate()
    actual = fused()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_dtype=True)
    del actual, expected
    calls = 4 if replay else 1
    a = measure(capture(separate) if replay else separate, repeats, 5) / calls
    b = measure(capture(fused) if replay else fused, repeats, 5) / calls
    print(
        json.dumps(
            dict(
                kernel=name,
                length=length,
                width=width,
                dtype=str(dtype),
                replay=replay,
                exact=True,
                separate_us=a,
                fused_us=b,
                speedup=a / b,
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def projected(ops, n, c, repeats):
    heads = c // 32
    x = random(n, n, c)
    w = random(4 * c, c) * c**-0.5
    packed = w.view(4, heads, 32, c).transpose(0, 1).contiguous()
    bias = additive_bias(n, heads)

    def separate():
        q, k, v, g = ops.project_heads(x, w, value_fp16=True, grouped=True)
        return ops.bias_attention(q, k, v, bias), g

    compare(
        "ff_self_attention",
        separate,
        lambda: ops.self_attention(x, packed, bias),
        length=n,
        width=c,
        repeats=repeats,
    )


def gated(ops, n, dtype, repeats):
    b, h, d = 5, 16, 48
    q, k, g = (random(b, h, n, d, dtype=dtype) for _ in range(3))
    v = random(b, h, n, d, dtype=torch.float16)
    bias = additive_bias(n, h)

    def separate():
        attention = ops.bias_attention(q, k, v, bias)
        return ops.gate_heads(attention, g, n, round_sigmoid=True)

    compare(
        "ff_gated_attention",
        separate,
        lambda: ops.gated_attention(q, k, v, bias, g),
        length=n,
        width=h * d,
        repeats=repeats,
        dtype=dtype,
        replay=True,
    )


def projected_gate(ops, n, c, repeats):
    a, g = (random(n, c // 32, n, 32) for _ in range(2))
    residual = random(n, n, c)
    w = random(c, c) * c**-0.5
    gamma, beta = random(c), random(c)
    options = dict(transpose=True, round_sigmoid=True)
    for projection in (None, random(16, c) * c**-0.5):

        def separate(p=projection):
            y = ops.gate_project_add(a, g, w, residual, **options)
            if p is None:
                return y, ops.norm(y, gamma, beta)
            return y, *ops.norm_project(y, gamma, beta, p)

        def fused(p=projection):
            return ops.gate_project_norm(
                a, g, w, residual, gamma, beta, projection=p, **options
            )

        label = "ff_gate_project_norm" + ("+linear16" if projection is not None else "")
        compare(label, separate, fused, length=n, width=c, repeats=repeats)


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
    for n in (483, 748, 911):
        for c in (256, 320, 512):
            if n <= 768 or c <= 320:
                projected(ops, n, c, args.repeats)
            projected_gate(ops, n, c, args.repeats)
    for n in (236, 327, 404, 483, 600, 748, 825, 911):
        for dtype in (torch.bfloat16, torch.float16):
            gated(ops, n, dtype, args.repeats)


if __name__ == "__main__":
    main()
