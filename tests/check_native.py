"""Exercise all ff kernel entry points on synthetic tensors, without model weights."""
import os
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ff_abi import SIGNATURES  # noqa: E402
from native_ops import Kernels  # noqa: E402


def main():
    if torch.npu.device_count() != 1:
        raise RuntimeError("Expose exactly one assigned NPU")
    torch.npu.set_device(0)
    print(torch.npu.get_device_name(0), torch.npu.mem_get_info(), flush=True)
    kernels = Kernels(os.environ["FF_NATIVE_LIB"])
    torch.manual_seed(101)
    seen = set()

    def sample(*shape):
        return torch.randn(shape).bfloat16()

    def check(name, actual, expected, *, exact=False):
        result = actual.cpu()
        if result.dtype != expected.dtype or not torch.isfinite(result).all():
            raise AssertionError(f"Unexpected dtype or nonfinite values in {name}")
        error = (result.float() - expected.float()).abs().max().item()
        print(f"ff_{name} {list(result.shape)} max_abs={error:.8g}", flush=True)
        # Allow for a BF16 rounding boundary between CPU and vector instructions.
        rtol, atol = (0, 0) if exact else (0.008, 0.0002)
        torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)
        seen.add(name)

    def gate(x, g):
        return (x.float() * g.float().sigmoid()).bfloat16()

    # Both aligned and ragged lengths, including multiple transpose tiles.
    for n, c in ((64, 64), (73, 128)):
        x, g, r = [sample(n, n, c) for _ in range(3)]
        a, b, z = x.npu(), g.npu(), r.npu()
        gated = kernels.gate(a, b)
        ref = gate(x, g)
        check("gate", gated, ref)
        # A one-ULP change before addition can be large relative to a near-zero
        # residual sum. Bound that intermediate and require exact fusion parity.
        lower = torch.nextafter(ref, torch.full_like(ref, -torch.inf))
        upper = torch.nextafter(ref, torch.full_like(ref, torch.inf))
        rounded = gated.cpu()
        if not ((lower <= rounded) & (rounded <= upper)).all():
            raise AssertionError("Gate differs by more than one BF16 ULP")
        fused = kernels.gate_residual(a, b, z)
        check("gate_residual", fused, (gated + z).cpu(), exact=True)
        if not (((lower + r) <= fused.cpu()) & (fused.cpu() <= (upper + r))).all():
            raise AssertionError("Fused update falls outside the CPU rounding interval")
        print("Residual vs CPU max_abs", (fused.cpu() - (ref + r)).abs().max().item())
        check("add_transpose", kernels.add_transpose(a, b), (x + g).transpose(0, 1), exact=True)
        value = sample(n, n, 4 * c)
        p = (n + 63) // 64 * 64
        first, second, ga, gb = value.chunk(4, -1)
        packed = kernels.transpose(value.npu())
        for actual, expected in zip(packed, (gate(first, ga), gate(second, gb))):
            target = F.pad(expected.permute(2, 0, 1), (0, p - n, 0, p - n))
            check("gate_transpose", actual, target)
            check("crop", kernels.crop(actual, n),
                  actual.cpu()[:, :n, :n].permute(1, 2, 0), exact=True)
        gamma, beta = sample(c), sample(c)
        norm = F.layer_norm(x.float(), (c,), gamma.float(), beta.float(), 1e-5).bfloat16()
        check("pair_norm", kernels.norm(a, gamma.npu(), beta.npu()), norm)
        check("norm_pad", kernels.norm(a, gamma.npu(), beta.npu(), padded=p),
              F.pad(norm, (0, 0, 0, p - n)))
        q, k = sample(2, p, 4, 32), sample(2, p, 4, 32)
        check("gate_trim", kernels.gate_trim(q.npu(), k.npu(), n), gate(q, k)[:, :n])

    for dtype in (torch.float32, torch.bfloat16):
        for c in (128, 768):
            x = torch.randn(2, 17, c).to(dtype)
            params = sample(1, 17, 2 * c)
            s, b = params.float().chunk(2, -1)
            norm = F.layer_norm(x.float(), (c,), eps=1e-5)
            check("adaptive", kernels.adaptive(x.npu(), params.npu()),
                  (norm * s.sigmoid() + b).bfloat16())

        offsets = torch.tensor([0, 0, 1, 18, 50], dtype=torch.int32)
        data = torch.randn(2, 50, 768).to(dtype)
        expected = torch.zeros(2, 4, 768)
        for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
            for j in range(int(lo), int(hi)):
                expected[:, i] += data[:, j].float().relu()
        check("relu_segment", kernels.relu_segment(data.npu(), offsets.npu()),
              expected.to(dtype), exact=True)
    if seen != set(SIGNATURES):
        raise AssertionError("Native kernel coverage changed")
    print(f"Checked all {len(seen)} kernels")


if __name__ == "__main__":
    main()
