"""Isolate scheduling choices on identical, device-resident tensors."""

import argparse
import json
import os

import torch

from attention import capture
from latency import Kernels, measure

LENGTHS = (236, 327, 404, 483, 600, 748, 825, 911)


def random_tensor(*shape, dtype=torch.bfloat16):
    return torch.randn(shape, dtype=dtype, device="npu")


def compare(name, call, n, width, repeats, replay=False):
    def baseline():
        return call(False)

    def scheduled():
        return call(True)

    expected = baseline()
    observed = scheduled()
    for group in (expected, observed):
        for x in group if isinstance(group, tuple) else (group,):
            if not torch.isfinite(x).all():
                raise ValueError("Nonfinite output")
    torch.testing.assert_close(observed, expected, atol=0, rtol=0)
    del expected, observed
    if replay:
        left, right = capture(baseline), capture(scheduled)
        batch, divisor = 10, 4
    else:
        left, right = baseline, scheduled
        batch, divisor = 4, 1
    old = measure(left, repeats, batch) / divisor
    new = measure(right, repeats, batch) / divisor
    print(
        json.dumps(
            dict(
                kernel="ff_" + name,
                length=n,
                width=width,
                replay=replay,
                exact=True,
                reference_us=old,
                scheduled_us=new,
                speedup=old / new,
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def attention(ops, n, p, dim, repeats):
    # The 48-channel route times a captured batch of five.
    replay = dim == 48
    layout, heads = ("BSND", 16) if replay else ("BNSD", 8)
    size = (5, n, heads, dim) if replay else (n, heads, n, dim)
    q, k = random_tensor(*size), random_tensor(*size)
    v = random_tensor(*size, dtype=torch.float16)
    bias = random_tensor(1, heads, p, p, dtype=torch.float16)
    bias[..., n:] = -10000.0
    bias[..., n:, :] = -10000.0

    def run(enable):
        return ops.bias_attention(q, k, v, bias, layout=layout, tiled=enable)

    compare("bias_attention", run, n, dim, repeats, replay)


def crop(ops, n, p, c, repeats):
    gap = 0 if p < 512 else (128 if p <= 768 else 256)
    x = random_tensor(c, p * p + gap)[:, : p * p].view(c, p, p)
    g, b = random_tensor(c), random_tensor(c)

    def run(enable):
        return ops.crop_norm(x, n, g, b, grouped=enable)

    compare("crop_norm", run, n, c, repeats)


def heads(ops, n, repeats):
    x = random_tensor(n, n, 320)
    w = random_tensor(1280, 320) * 320**-0.5

    def run(enable):
        return ops.project_heads(x, w, value_fp16=True, grouped=enable)

    compare("project_heads", run, n, 320, repeats)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1 or torch.npu.device_count() != 1:
        parser.error("Use one visible NPU and a positive repeat count")
    torch.npu.set_device(0)
    torch.manual_seed(101)
    ops = Kernels(os.environ["FF_NATIVE_LIB"])
    print(
        json.dumps(dict(device=torch.npu.get_device_name(0), repeats=args.repeats)),
        flush=True,
    )
    for n in LENGTHS:
        p = (n + 127) // 128 * 128
        for d in (32, 48):
            attention(ops, n, p, d, args.repeats)
        for c in (256, 320, 512):
            crop(ops, n, p, c, args.repeats)
        heads(ops, n, args.repeats)


if __name__ == "__main__":
    main()
