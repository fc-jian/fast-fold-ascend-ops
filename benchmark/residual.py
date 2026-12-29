"""Test full-row dual projections and optional consumers on synthetic data."""

import argparse
import json
import os

import torch

from latency import Kernels, measure

LENGTHS = (236, 327, 404, 483, 600, 748, 825, 911)


def compare(n, c, outputs, reference, scheduled, repeats):
    expected = reference()
    result = scheduled()
    for tensor in result:
        if not torch.isfinite(tensor).all():
            raise ArithmeticError("Nonfinite output")
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    del result, expected
    old = measure(reference, repeats, 5)
    new = measure(scheduled, repeats, 5)
    print(
        json.dumps(
            dict(
                length=n,
                width=c,
                outputs=outputs,
                exact=True,
                reference_us=old,
                scheduled_us=new,
                speedup=old / new,
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def run(ops, n, c, repeats):
    def tensor(*shape):
        return torch.randn(shape, device="npu", dtype=torch.bfloat16)

    x, g, r = (tensor(n, n, c) for _ in range(3))
    matrix = ops.pack_dual(tensor(2 * c, c) * c**-0.5, pad=True)
    gamma, beta = tensor(c), tensor(c)
    w = tensor(16, c) * c**-0.5

    def segmented():
        return (ops.project_residual(x, g, matrix, r, row_tiles=False),)

    def rows():
        return (ops.project_residual(x, g, matrix, r),)

    compare(n, c, 1, segmented, rows, repeats)
    if c not in (256, 320):
        return

    def norm():
        (y,) = rows()
        return y, ops.norm(y, gamma, beta)

    def projected():
        (y,) = rows()
        return y, *ops.norm_project(y, gamma, beta, w)

    # In both comparisons the reference already uses the selected projection
    # schedule. The two-output path returns the same BF16 residual and norm.
    compare(
        n,
        c,
        2,
        norm,
        lambda: ops.project_residual_norm(x, g, matrix, r, gamma, beta),
        repeats,
    )
    compare(
        n,
        c,
        3,
        projected,
        lambda: ops.project_residual_norm(x, g, matrix, r, gamma, beta, projection=w),
        repeats,
    )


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
        for c in (256, 320, 448):
            run(ops, n, c, args.repeats)


if __name__ == "__main__":
    main()
