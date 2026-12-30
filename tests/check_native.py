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

    # Check real BF16 rounding against the vendor implementation on this NPU.
    for c in range(64, 513, 64):
        for factor in (1.0, 1e-20):
            x = sample(73, 59, c).npu()
            w, b = (sample(c).mul_(factor).npu() for _ in range(2))
            ref = torch.native_layer_norm(x, (c,), w, b, 1e-5)[0]
            check(
                "pair_norm", kernels.norm(x, w, b, ordered=True), ref.cpu(), exact=True
            )

    # Full rows, ragged final tiles and partially filled broadcast groups.
    for c in range(64, 513, 64):
        tile = 12288 // c
        for nr in (1, tile - 1, tile, tile * 53 + 1):
            x = sample(nr, c).npu()
            w, b = sample(c).npu(), sample(c).npu()
            ref = F.layer_norm(x.float(), (c,), w.float(), b.float(), 1e-5).bfloat16()
            check("pair_norm", kernels.norm(x, w, b), ref.cpu())
            ordered_ref = torch.native_layer_norm(x, (c,), w, b, 1e-5)[0]
            check("pair_norm", kernels.norm(x, w, b, ordered=True), ordered_ref.cpu())

    # Narrow projections consume the rounded rows. Include an empty
    # second lane and enough work for multiple rounds of the credit loop.
    for c in range(64, 513, 64):
        for h in (16, 32, 48, 64):
            for ordered in (False, True):
                rows = 1 if h == 48 else 16381 + h
                x = sample(rows, c).npu()
                g, b = sample(c).npu(), sample(c).npu()
                w = (sample(h, c) / c**0.5).npu()
                normed, y = kernels.norm_project(x, g, b, w, ordered=ordered)
                ref = kernels.norm(x, g, b, ordered=ordered)
                torch.testing.assert_close(normed, ref, rtol=0, atol=0)
                # One FP32 dot product, independent of the vendor split-K policy.
                expected = F.linear(normed.cpu().float(), w.cpu().float()).bfloat16()
                check("norm_project", y, expected)
                normed2, y2 = kernels.norm_project(x, g, b, w, ordered=ordered)
                torch.testing.assert_close(y, y2, rtol=0, atol=0)
                torch.testing.assert_close(normed2, ref, rtol=0, atol=0)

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
        check(
            "add_transpose",
            kernels.add_transpose(a, b),
            (x + g).transpose(0, 1),
            exact=True,
        )
        value = sample(n, n, 4 * c)
        p = (n + 63) // 64 * 64
        first, second, ga, gb = value.chunk(4, -1)
        packed = kernels.transpose(value.npu())
        for actual, expected in zip(packed, (gate(first, ga), gate(second, gb))):
            target = F.pad(expected.permute(2, 0, 1), (0, p - n, 0, p - n))
            check("gate_transpose", actual, target)
            check(
                "crop",
                kernels.crop(actual, n),
                actual.cpu()[:, :n, :n].permute(1, 2, 0),
                exact=True,
            )
        gamma, beta = sample(c), sample(c)
        norm = F.layer_norm(
            x.float(), (c,), gamma.float(), beta.float(), 1e-5
        ).bfloat16()
        check("pair_norm", kernels.norm(a, gamma.npu(), beta.npu()), norm)
        check(
            "norm_pad",
            kernels.norm(a, gamma.npu(), beta.npu(), padded=p),
            F.pad(norm, (0, 0, 0, p - n)),
        )
        q, k = sample(2, p, 4, 32), sample(2, p, 4, 32)
        check("gate_trim", kernels.gate_trim(q.npu(), k.npu(), n), gate(q, k)[:, :n])

    for dtype in (torch.float32, torch.bfloat16):
        for c in (128, 768):
            x = torch.randn(2, 17, c).to(dtype)
            params = sample(1, 17, 2 * c)
            s, b = params.float().chunk(2, -1)
            norm = F.layer_norm(x.float(), (c,), eps=1e-5)
            check(
                "adaptive",
                kernels.adaptive(x.npu(), params.npu()),
                (norm * s.sigmoid() + b).bfloat16(),
            )

        offsets = torch.tensor([0, 0, 1, 18, 50], dtype=torch.int32)
        data = torch.randn(2, 50, 768).to(dtype)
        expected = torch.zeros(2, 4, 768)
        for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
            for j in range(int(lo), int(hi)):
                expected[:, i] += data[:, j].float().relu()
        check(
            "relu_segment",
            kernels.relu_segment(data.npu(), offsets.npu()),
            expected.to(dtype),
            exact=True,
        )
    for n, k, h in ((1, 64, 256), (69, 320, 512), (2192, 1024, 256), (8320, 2048, 512)):
        x = sample(n, k).npu()
        w = (sample(h, k) / k**0.5).npu()
        residual = sample(n, h).npu()
        # Compare the entire output to a separate NPU projection and BF16 add.
        expected = torch.nn.functional.linear(x, w) + residual
        out = torch.empty_like(residual)
        actual = kernels.project_add(x, w, residual, out=out)
        assert actual.data_ptr() == out.data_ptr()
        torch.testing.assert_close(
            actual, kernels.project_add(x, w, residual), rtol=0, atol=0
        )
        delta = (actual - expected).float()
        assert (
            torch.isfinite(delta).all()
            and float(delta.norm() / expected.float().norm()) < 0.00015
        )
        print(
            "ff_project_add", list(actual.shape), float(delta.abs().max()), flush=True
        )
        seen.add("project_add")
    # Exercise wide inner tiles, including partial final stages and rows.
    for n, k, h in ((1, 576, 128), (313, 640, 256), (131, 704, 384), (2415, 768, 1536)):
        x = sample(n, k).npu()
        w = (sample(2 * h, k) / k**0.5).npu()
        packed = kernels.pack_dual(w)
        expected = torch_npu.npu_swiglu(torch.nn.functional.linear(x, w), dim=-1)
        check("project_swiglu", kernels.project_swiglu(x, packed), expected.cpu())
    for n, k, h in ((129, 128, 256), (2360, 768, 1536), (201, 320, 640)):
        x = torch.randn(n, k).half().npu()
        w = (torch.randn(2 * h, k) / k**0.5).half().npu()
        packed = kernels.pack_dual(w)
        gold = torch_npu.npu_swiglu(torch.nn.functional.linear(x, w), dim=-1)
        check("project_swiglu", kernels.project_swiglu(x, packed), gold.cpu())
        left, right = torch.nn.functional.linear(x, w).chunk(2, -1)
        check(
            "project_swiglu",
            kernels.project_swiglu(x, packed, round_silu=True),
            (torch.nn.functional.silu(left) * right).cpu(),
        )
    for n, c in ((1, 256), (45, 320), (77, 512), (156, 320), (177, 256), (259, 512)):
        p = (n + 127) // 128 * 128
        z = sample(c, p * p + 128).npu()[:, : p * p].view(c, p, p)
        g, b = sample(c).npu(), sample(c).npu()
        torch.testing.assert_close(
            kernels.crop_norm(z, n, g, b),
            kernels.crop_norm(z, n, g, b, grouped=False),
            atol=0,
            rtol=0,
        )

    # Exercise both partial tiles and multi-core reuse of ring slots.
    for n, k, h in ((1, 64, 64), (75, 192, 128), (259, 256, 320)):
        x = sample(n, n, k).npu()
        weights = (sample(4 * h, k) / k**0.5).npu()
        ab = kernels.pack_dual(weights)
        width = (n + 63) // 64 * 64
        product = sample(h, width, width).npu()
        scale, bias = sample(h).npu(), sample(h).npu()
        check(
            "crop_norm",
            kernels.crop_norm(product, n, scale, bias),
            kernels.norm(kernels.crop(product, n), scale, bias).cpu(),
            exact=True,
        )
        raw = F.linear(x, weights)
        left, right = kernels.transpose(raw)
        for _ in range(2):
            a, b = kernels.project_gate(x, ab)
            check("project_gate", a, left.cpu())
            check("project_gate", b, right.cpu())
        gate_in = sample(2, n, k).npu()
        matrix = weights[: 2 * h] if h % 128 == 0 else weights
        packed = kernels.pack_dual(matrix)
        # Compare with the original shape as well as a 16-row aligned
        # reference. The library GEMM may choose a different FP32 reduction
        # order on a ragged input. Check both SwiGLU rounding policies.
        x2 = gate_in.flatten(0, 1)
        pre = F.linear(x2, matrix)
        padded = F.pad(x2, (0, 0, 0, (-len(x2)) % 16))
        aligned = F.linear(padded, matrix)[: len(x2)]
        for rounded in (False, True):
            actual = kernels.project_swiglu(x2, packed, round_silu=rounded)

            def activate(x):
                if not rounded:
                    return torch_npu.npu_swiglu(x, dim=-1)
                a, b = x.chunk(2, -1)
                return F.silu(a) * b

            expected = activate(pre)
            drift = (actual.float() - expected.float()).norm() / expected.float().norm()
            assert float(drift) < 0.00015, drift
            check("project_swiglu", actual, activate(aligned).cpu(), exact=True)
        valid = min(n, 128)
        inputs = sample(2, 128, k).npu()
        out = kernels.project_heads(inputs, weights)
        ref = (
            F.linear(inputs, weights)
            .view(2, 128, 4, h // 32, 32)
            .permute(2, 0, 3, 1, 4)
        )
        check("project_heads", torch.stack(out), ref.cpu())
        check(
            "gate_heads",
            kernels.gate_heads(out[0], out[3], valid),
            gate(out[0].cpu(), out[3].cpu()).transpose(1, 2)[:, :valid],
        )

    for n, k, h in (
        (1, 64, 64),
        (191, 192, 320),
        (8201, 448, 512),
        (8260, 512, 448),
        (100001, 320, 320),
    ):
        # Integer-valued dot products isolate the rounding of the gate and
        # the residual from differences in framework GEMM accumulation order.
        x, g = [torch.randint(-3, 4, (n, k)).bfloat16().npu() for _ in range(2)]
        w = torch.randint(-2, 3, (2 * h, k)).bfloat16().npu() / 32
        r = sample(n, h).npu()
        packed = kernels.pack_dual(w, pad=True)
        ref = kernels.gate_residual(F.linear(x, w[:h]), F.linear(g, w[h:]), r)
        for _ in range(2):
            check(
                "project_residual",
                kernels.project_residual(x, g, packed, r),
                ref.cpu(),
                exact=True,
            )
        src = sample(1, 144, k).npu()
        weights = sample(512, k).npu() / k**0.5
        ref = F.linear(src, weights).view(1, 144, 4, 4, 32).permute(2, 0, 3, 1, 4)
        check(
            "project_heads", torch.stack(kernels.project_heads(src, weights)), ref.cpu()
        )

    for dtype in (torch.float32, torch.float16):
        x = torch.randn(5, 139, 768).to(dtype)
        params = torch.randn(1, 139, 1536).half()
        s, b = params.float().chunk(2, -1)
        norm = F.layer_norm(x.float(), (768,), eps=1e-5)
        check(
            "adaptive",
            kernels.adaptive(x.npu(), params.npu()),
            (norm * s.sigmoid() + b).half(),
        )

    for dtype in (torch.bfloat16, torch.float16):
        for rows, channels, groups in [(1, 64, 1), (179, 384, 17), (531, 512, 48)]:
            x, scale = torch.randn(rows, channels), torch.randn(groups, channels)
            check(
                "scale_rows",
                kernels.scale_rows(x.npu(), scale.npu(), dtype),
                (x.unsqueeze(0) * scale.unsqueeze(1)).to(dtype),
                exact=True,
            )
        for b, n, c, q, k in [
            (1, 1, 16, 4, 8),
            (2, 57, 64, 8, 16),
            (5, 127, 128, 32, 128),
            (3, 547, 128, 32, 128),
        ]:
            data = torch.randn(b, n, 4 * c).to(dtype)
            qx, kv, _ = data.split((c, 2 * c, c), dim=-1)
            w = (n + q - 1) // q
            idx = (
                torch.arange(w)[:, None] * q + torch.arange(k)[None, :] - (k - q) // 2
            ).clamp(0, n - 1)
            expected = (
                F.pad(qx, (0, 0, 0, w * q - n)).reshape(b * w, q, c),
                *kv.index_select(1, idx.flatten())
                .reshape(b * w, k, 2 * c)
                .chunk(2, dim=2),
            )
            for parts in (
                data.npu().split((c, 2 * c, c), dim=-1)[:2],
                (qx.contiguous().npu(), kv.contiguous().npu()),
            ):
                for a, ref in zip(
                    kernels.window_pack(*parts, q, k), expected, strict=True
                ):
                    check("window_pack", a, ref, exact=True)

    for n in (32, 93, 241):
        a, g = [sample(3, n + 15, 8, 32).npu() for _ in range(2)]
        expected = (a * g.sigmoid()).cpu()
        check("gate", kernels.gate(a, g, round_sigmoid=True), expected, exact=True)
        check(
            "gate_trim",
            kernels.gate_trim(a, g, n, round_sigmoid=True),
            expected[:, :n],
            exact=True,
        )
        ah, gh = (u.transpose(1, 2).contiguous() for u in (a, g))
        check(
            "gate_heads",
            kernels.gate_heads(ah, gh, n, round_sigmoid=True),
            expected[:, :n],
            exact=True,
        )

    for dtype in (torch.bfloat16, torch.float16):
        for b, n, c in (
            (1, 1, 16),
            (3, 127, 128),
            (5, 193, 768),
            (2, 7, 512),
            (1, 3, 6144),
        ):
            value = torch.randn(b, n + 5, c, dtype=dtype).npu()[:, :n]
            logits = torch.randn(b, n, 4 * c, dtype=dtype).npu()[:, :, -c:]
            check(
                "strided_gate",
                kernels.strided_gate(value, logits),
                (value * logits.sigmoid()).cpu(),
                exact=True,
            )
            residual = torch.randn(b, n, c).npu()
            scale = logits[:1].contiguous().sigmoid()
            check(
                "scale_add",
                kernels.scale_add(value.contiguous(), scale, residual),
                (value * scale + residual).cpu(),
                exact=True,
            )

            narrow = residual.to(dtype)
            check(
                "scale_add",
                kernels.scale_add(value.contiguous(), scale, narrow),
                (value * scale + narrow).cpu(),
                exact=True,
            )

    for a, b, k, h in (
        (1, 5, 64, 16),
        (7, 3, 128, 64),
        (21, 157, 256, 256),
        (73, 97, 320, 320),
        (131, 143, 512, 512),
    ):
        # Integer factors make the FP32 reduction exact even across different tilings.
        x = torch.randint(-8, 9, (a, b, k)).bfloat16() / 8
        w = torch.randint(-8, 9, (h, k)).bfloat16() / 64
        r = sample(a, b, h)
        wp = F.pad(w, (0, 0, 0, (-h) % 256))
        expected = (F.linear(x.float(), w.float()).bfloat16() + r).transpose(0, 1)
        actual = kernels.project_add_transpose(x.npu(), wp.npu(), r.npu())
        check("project_add_transpose", actual, expected, exact=True)
        x = sample(a, b, k)
        w = (sample(h, k).float() / k**0.5).bfloat16()
        ref = (F.linear(x.float(), w.float()).bfloat16() + r).transpose(0, 1).float()
        actual = (
            kernels.project_add_transpose(
                x.npu(), F.pad(w, (0, 0, 0, (-h) % 256)).npu(), r.npu()
            )
            .cpu()
            .float()
        )
        rel = (actual - ref).norm() / ref.norm().clamp_min(1e-12)
        if not rel < 2e-4:
            raise AssertionError(f"Excessive random projection error {rel.item()}")

    for n, c, gap in ((3, 64, 0), (171, 128, 256), (259, 64, 128), (903, 64, 256)):
        a = sample(n, n, c).npu()
        packed = kernels.pack_dual((sample(4 * c, c) / 8).npu())
        base = kernels.project_gate(a, packed)
        both = kernels.project_gate(a, packed, alignment=128, gap=gap)
        p = both[0].shape[-1]
        for item, dense in zip(both, base):
            torch.testing.assert_close(
                item[:, :n, :n], dense[:, :n, :n], rtol=0, atol=0
            )
            assert (
                not item[:, n:].count_nonzero().item()
                and not item[:, :, n:].count_nonzero().item()
            )
        left, right = both
        for first in (False, True):
            ref = (
                left.contiguous().mT.bmm(right.contiguous())
                if first
                else left.contiguous().bmm(right.contiguous().mT)
            )
            check(
                "batch_dot",
                kernels.batch_dot(left, right, transpose_first=first),
                ref.cpu(),
                exact=True,
            )
            out_gap = 128 if p <= 768 else 256
            spaced = kernels.batch_dot(
                left, right, transpose_first=first, out_gap=out_gap
            )
            assert spaced.stride() == (p * p + out_gap, p, 1)
            torch.testing.assert_close(spaced, ref, rtol=0, atol=0)
            g, b = sample(c).npu(), sample(c).npu()
            torch.testing.assert_close(
                kernels.crop_norm(spaced, n, g, b),
                kernels.crop_norm(ref.contiguous(), n, g, b),
                rtol=0,
                atol=0,
            )
    for p in (64, 192, 320, 960, 1088, 1984, 2048):
        x, y = torch.randint(-3, 4, (2, 3, p, p)).bfloat16().npu().unbind(0)
        check("batch_dot", kernels.batch_dot(x, y), x.bmm(y.mT).cpu(), exact=True)
        check(
            "batch_dot",
            kernels.batch_dot(x, y, transpose_first=True),
            x.mT.bmm(y).cpu(),
            exact=True,
        )

    for n, c in ((1, 128), (35, 128), (5, 768), (137, 768)):
        for dt in (torch.bfloat16, torch.float16):
            value = sample(5, n, c).to(dt).npu()
            scale = sample(1, n, c).sigmoid().to(dt).npu()
            params = sample(1, n, 2 * c).to(dt).npu()
            for rt in (torch.float32, dt):
                base = sample(5, n, c).to(rt).npu()
                gold = kernels.scale_add(value, scale, base)
                x, y = kernels.scale_add_norm(value, scale, base, params)
                torch.testing.assert_close(x, gold, rtol=0, atol=0)
                check(
                    "scale_add_norm",
                    y,
                    kernels.adaptive(gold, params).cpu(),
                    exact=True,
                )

            base = torch.randn(value.shape, device=value.device)
            wide = torch.randn(scale.shape, device=value.device)
            result, normalized = kernels.scale_add_norm(value, wide, base, params)
            expected = base + value.float() * wide
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            check(
                "scale_add_norm",
                normalized,
                kernels.adaptive(expected, params).cpu(),
                exact=True,
            )
            try:
                kernels.scale_add_norm(value, wide, value, params)
            except ValueError:
                pass
            else:
                raise AssertionError("FP32 scales require an FP32 residual")

    for n, k, h, g in (
        (1, 64, 128, 33),
        (217, 320, 384, 7),
        (831, 448, 256, 2),
        (1180, 768, 768, 4),
    ):
        for dt in (torch.float16, torch.bfloat16):
            x = torch.randn(n, k).to(dt).npu()
            w = (torch.randn(g, h, k) / k**0.5).to(dt).npu()
            b = torch.randn(g, h).to(dt).npu()
            y = kernels.project_split(x, w, b.float())
            dense = torch.nn.functional.linear(x, w.flatten(0, 1), b.flatten())
            target = dense.view(n, g, h).transpose(0, 1)
            assert y.is_contiguous()
            check("project_split", y, target.cpu())
            torch.testing.assert_close(
                y, kernels.project_split(x, w, b.float()), rtol=0, atol=0
            )
            # Check group and bias placement with exactly representable sums.
            u = x.sign()
            v = w.sign()
            z = b.sign().float()
            expected = (torch.matmul(u.float(), v.float().mT) + z.unsqueeze(1)).to(dt)
            check(
                "project_split",
                kernels.project_split(u, v, z),
                expected.cpu(),
                exact=True,
            )

    # Exercise both tile shapes, an incomplete core wave and a long steady state.
    for batch, heads, n in (
        (1, 2, 256),
        (13, 6, 320),
        (31, 4, 384),
        (3, 2, 448),
        (2, 4, 512),
        (1, 2, 576),
        (13, 2, 640),
        (2, 8, 768),
        (3, 10, 896),
        (2, 14, 1024),
    ):
        width = 64
        x = sample(batch, n, width).npu()
        weight = (sample(4 * heads * 32, width) / width**0.5).npu()
        q, k, v, g = kernels.project_heads(x, weight, value_fp16=True)
        assert v.dtype == torch.float16 and g.dtype == torch.bfloat16
        expected = F.linear(x.float(), weight.float()).view(batch, n, 4, heads, 32)
        for index, item in enumerate((q, k, v, g)):
            ref = expected[:, :, index].transpose(1, 2)
            rel = (ref - item.float()).norm() / ref.norm()
            assert float(rel) < (0.0006 if index == 2 else 0.003)
        scale = 0.25 if n == 320 else 32**-0.5
        bias = sample(1, heads, n, n).half().npu()
        bias[..., n - 17 :] = -10000.0
        bias[..., n - 17 :, :] = -10000.0
        q[..., n - 17 :, :].zero_()
        y = kernels.bias_attention(q, k, v, bias, scale=scale)
        assert y.dtype == torch.bfloat16 and torch.isfinite(y).all()
        a = q[0].float() @ k[0].float().mT
        p = torch.softmax(a * scale + bias[0].float(), dim=-1)
        ref = p @ v[0].float()
        rel = (y[0].float() - ref).norm() / ref.norm()
        assert float(rel) < 0.006, rel
        # The same ring advances across heads deterministically.
        again = kernels.bias_attention(q, k, v, bias, scale=scale)
        check("bias_attention", y, again.cpu(), exact=True)
        for depth in range(3, min(6, n // (64 if n <= 512 else 32))):
            check(
                "bias_attention",
                kernels.bias_attention(q, k, v, bias, scale=scale, stages=depth),
                again.cpu(),
                exact=True,
            )

    # Compare against the same two BF16 rounding points as separate
    # kernels. Repetition exercises reuse of the disjoint ring slots.
    for b, s, p, k, c in (
        (1, 1, 3, 64, 64),
        (5, 49, 64, 192, 256),
        (37, 113, 128, 256, 256),
        (34, 225, 225, 320, 320),
        (48, 193, 256, 256, 320),
        (23, 91, 93, 384, 384),
        (3, 77, 80, 448, 192),
        (61, 133, 180, 512, 448),
        (26, 147, 147, 448, 512),
        (65, 236, 256, 512, 512),
        (81, 341, 341, 512, 512),
    ):
        a = sample(b, k // 32, p, 32).npu()
        logits = sample(*a.shape).npu()
        residual = sample(b, s, c).npu()
        matrix = (sample(c, k) / k**0.5).npu()
        for rounded in (True, False):
            inp = kernels.gate_heads(a, logits, s, round_sigmoid=rounded)
            result = kernels.project_add_transpose(
                inp.view(b, s, k), F.pad(matrix, (0, 0, 0, (-c) % 256)), residual
            )
            for trans in (True, False):
                ref = result if trans else result.transpose(0, 1).contiguous()
                for _ in range(3):
                    test = kernels.gate_project_add(
                        a,
                        logits,
                        matrix,
                        residual,
                        round_sigmoid=rounded,
                        transpose=trans,
                    )
                    torch.testing.assert_close(test, ref, rtol=0, atol=0)
        check("gate_project_add", test, ref.cpu(), exact=True)
    # Nontrivial K orders with band boundaries inside batch items. Use
    # aligned dense GEMMs on explicitly permuted operands as a reference.
    for k, c in ((256, 256), (384, 192), (512, 512)):
        b, s, p, band = 11, 77, 86, 128
        weights = sample(2, c, k).npu() * (k**-0.5)
        pack = kernels.pack_dual(weights.flatten(0, 1), pad=True)
        a, g = [sample(b, k // 32, p, 32).npu() for _ in range(2)]
        x = kernels.gate_heads(a, g, s).view(b, s, k)
        y = sample(b, s, k).npu()
        r = sample(b, s, c).npu()

        def reference(z, matrix):
            results = []
            for i, v in enumerate(z.view(-1, k).split(band)):
                order = torch.arange(k).view(-1, 128)
                if i < len(order):
                    order = order.roll(-(i // 2), dims=0)
                    if i % 2:
                        order = order.flip(0)
                ind = order.flatten().npu()
                values = F.pad(v, (0, 0, 0, band - len(v)))
                results.append(
                    F.linear(values[:, ind].contiguous(), matrix[:, ind].contiguous())[
                        : len(v)
                    ]
                )
            return torch.cat(results).view(b, s, c)

        v = reference(x, weights[0])
        gt = reference(y, weights[1])
        ref = kernels.gate_residual(v, gt, r)
        torch.testing.assert_close(
            kernels.project_residual(x, y, pack, r, band_rows=band), ref, rtol=0, atol=0
        )
        torch.testing.assert_close(
            kernels.gate_project_add(a, g, weights[0], r, band_rows=band),
            v + r,
            rtol=0,
            atol=0,
        )
    # The head stride crosses 65535 elements between the last two
    # 48-channel tests. Check both multi-matrix and single-matrix stores.
    for dt in (torch.float16, torch.bfloat16):
        for s, p, dim, heads, k in (
            (1, 1, 32, 4, 64),
            (101, 128, 48, 4, 192),
            (327, 348, 64, 6, 256),
            (1310, 1344, 48, 8, 384),
            (1366, 1408, 48, 16, 768),
            (1031, 1050, 64, 10, 320),
        ):
            x = sample(2, s, k).to(dt).npu()
            w = (sample(3, dim * heads, k) / k**0.5).to(dt).npu()
            bias = sample(3, dim * heads).float().npu()
            y = kernels.project_split(x, w, bias, head_dim=dim, padded=p)
            assert y.shape == (3, 2, heads, p, dim)
            if p > s:
                assert torch.count_nonzero(y[:, :, :, s:]).item() == 0
            if dim * heads % 128 == 0:
                source = (
                    kernels.project_split(x, w, bias)
                    .view(3, 2, s, heads, dim)
                    .transpose(2, 3)
                )
                torch.testing.assert_close(y[:, :, :, :s], source, rtol=0, atol=0)
            else:
                source = (
                    (x.float() @ w.float().flatten(0, 1).T + bias.flatten())
                    .view(2, s, 3, heads, dim)
                    .permute(2, 0, 3, 1, 4)
                )
                assert (
                    float((source - y[:, :, :, :s].float()).norm() / source.norm())
                    < 0.003
                )
            mixed = kernels.project_split(
                x, w, bias, head_dim=dim, padded=p, fp16_group=1
            )
            torch.testing.assert_close(mixed[0], y[0], rtol=0, atol=0)
            assert mixed[1].dtype == torch.float16
            q, z = [
                v[:, :, :s].transpose(1, 2).contiguous().view(2, s, heads * dim)
                for v in (y[0], y[2])
            ]
            expected = kernels.strided_gate(q, z)
            got = kernels.gate_heads(y[0], y[2], s, round_sigmoid=True)
            torch.testing.assert_close(got.flatten(2), expected, rtol=0, atol=0)

    # With implicit padding only valid rows of every head are written.
    for width, length, heads in (
        (64, 1, 2),
        (256, 65, 10),
        (320, 17, 10),
        (320, 513, 10),
        (384, 327, 8),
        (512, 911, 16),
    ):
        x = sample(3, length, width).npu()
        w = sample(4 * heads * 32, width).npu()
        for mixed in (False, True):
            ragged = kernels.project_heads(x, w, value_fp16=mixed)
            extended = kernels.project_heads(
                F.pad(x, (0, 0, 0, (-length) % 128)), w, value_fp16=mixed
            )
            for a, b in zip(ragged, extended):
                torch.testing.assert_close(a, b[:, :, :length], rtol=0, atol=0)
    # Unequal batch waves, two physical layouts, ragged rows and a full
    # tile beyond the valid output. Compare each head against dense FP32.
    for dt in (torch.bfloat16, torch.float16):
        for length, padded, d, layout in (
            (129, 256, 48, "BSND"),
            (221, 320, 32, "BNSD"),
            (327, 384, 48, "BSND"),
            (403, 448, 48, "BNSD"),
            (477, 512, 48, "BSND"),
            (513, 576, 32, "BSND"),
            (576, 576, 48, "BNSD"),
            (624, 640, 32, "BNSD"),
            (625, 640, 32, "BSND"),
            (625, 640, 48, "BNSD"),
            (640, 640, 48, "BSND"),
            (748, 768, 32, "BNSD"),
            (825, 896, 32, "BSND"),
            (932, 960, 48, "BNSD"),
            (513, 640, 48, "BSND"),
            (600, 640, 48, "BSND"),
            (665, 768, 48, "BNSD"),
            (748, 768, 48, "BSND"),
            (825, 896, 48, "BSND"),
            (911, 1024, 48, "BSND"),
            (981, 1024, 32, "BSND"),
        ):
            b, h = 4, 8
            shape = (b, length, h, d) if layout == "BSND" else (b, h, length, d)
            q, k, v = (
                torch.randn(shape, device="npu", dtype=dtype)
                for dtype in (dt, dt, torch.float16)
            )
            bias = torch.randn(
                (1, h, padded, padded), device="npu", dtype=torch.float16
            )
            bias[..., length:] = -10000.0
            bias[..., length:, :] = -10000.0
            y = kernels.bias_attention(q, k, v, bias, layout=layout)

            def heads(z):
                z = z.transpose(1, 2) if layout == "BSND" else z
                return z[:, :, ::19].float()

            key, value = (
                (z.transpose(1, 2) if layout == "BSND" else z).float() for z in (k, v)
            )
            score = (heads(q) @ key.mT) * d**-0.5 + bias[
                :, :, :length:19, :length
            ].float()
            expected = score.softmax(-1) @ value
            rel = float((heads(y) - expected).norm() / expected.norm())
            assert torch.isfinite(y).all() and rel < 0.006, (length, d, layout, dt, rel)
            torch.testing.assert_close(
                y, kernels.bias_attention(q, k, v, bias, layout=layout), rtol=0, atol=0
            )
            single = kernels.bias_attention(q, k, v, bias, layout=layout, tiled=False)
            torch.testing.assert_close(y, single, rtol=0, atol=0)
            print("ff_bias_attention", dt, layout, length, padded, d, rel, flush=True)

    # Large batches select the two fixed-width softmax schedules.
    for length, padded in ((825, 896), (911, 1024)):
        q, k, v = (
            torch.randn((128, 1, length, 32), dtype=dt, device="npu")
            for dt in (torch.bfloat16, torch.bfloat16, torch.float16)
        )
        bias = torch.randn((1, 1, padded, padded), dtype=torch.float16, device="npu")
        bias[:, :, :, length:] = -10000.0
        base = kernels.bias_attention(q, k, v, bias, tiled=False)
        torch.testing.assert_close(
            kernels.bias_attention(q, k, v, bias), base, rtol=0, atol=0
        )

    # Exercise the five output groups with a partial final scheduling span.
    x = torch.randn((512, 513, 320), dtype=torch.bfloat16, device="npu")
    w = sample(1280, 320).npu()
    ref = kernels.project_heads(x, w, value_fp16=True, grouped=False)
    result = kernels.project_heads(x, w, value_fp16=True)
    for left, right in zip(ref, result, strict=True):
        assert torch.equal(left, right)
    del ref, result, x, w, left, right

    # A mixed projection rounds only the requested group to FP16.
    x = sample(2, 73, 256).npu()
    weights = (sample(4, 256, 256) / 16).npu()
    bias = torch.randn(4, 256, device="npu")
    mixed = kernels.project_split(x, weights, bias, fp16_group=2)
    full = kernels.project_split(x, weights, bias)
    for i, v in enumerate(mixed):
        if i == 2:
            target = F.linear(x.float(), weights[i].float(), bias[i])
            assert (
                v.dtype == torch.float16
                and float((v.float() - target).norm() / target.norm()) < 0.0006
            )
        else:
            torch.testing.assert_close(v, full[i], rtol=0, atol=0)

    # Compare the stored sum, its normalization and the optional narrow
    # projection at each rounding point, including empty lanes and partial
    # last groups of Cube cores. Large cases cross the row schedule threshold.
    for c in (256, 320):
        for n in (1, 23, 24, 25, 47, 48, 49, 1153, 3457, 65537, 131073):
            x, other, r = (
                torch.randn((1, n, c), device="npu", dtype=torch.bfloat16)
                for _ in range(3)
            )
            gamma, beta = (sample(c).npu() for _ in range(2))
            matrix = kernels.pack_dual(sample(2 * c, c).npu() * c**-0.5, pad=True)
            pw = sample(16, c).npu() * c**-0.5
            eps = 1e-5 if n % 2 else 1e-3
            skip = kernels.project_residual(x, other, matrix, r, row_tiles=False)
            torch.testing.assert_close(
                kernels.project_residual(x, other, matrix, r), skip, atol=0, rtol=0
            )
            normalized, narrow = kernels.norm_project(skip, gamma, beta, pw, eps)
            for head in (None, pw):
                out = kernels.project_residual_norm(
                    x, other, matrix, r, gamma, beta, eps, projection=head
                )
                expected = (
                    (skip, normalized) if head is None else (skip, normalized, narrow)
                )
                torch.testing.assert_close(out, expected, atol=0, rtol=0)
            check("project_residual_norm", out[-1], narrow.cpu(), exact=True)
            if n == 1:
                for bad in (
                    dict(projection=pw[:8]),
                    dict(eps=float("nan")),
                    dict(eps=0.0),
                ):
                    try:
                        kernels.project_residual_norm(
                            x, other, matrix, r, gamma, beta, **bad
                        )
                    except ValueError:
                        continue
                    raise AssertionError(
                        "Accepted invalid residual normalization arguments"
                    )
            del x, other, r, matrix, skip, normalized, narrow, out, expected

    for n in (1, 63, 64, 65, 1153, 131073):
        c = 448
        value, gate_input, res = (
            torch.randn((n, c), device="npu", dtype=torch.bfloat16) for _ in range(3)
        )
        matrix = kernels.pack_dual(sample(2 * c, c).npu() * c**-0.5, pad=True)
        args = value, gate_input, matrix, res
        torch.testing.assert_close(
            kernels.project_residual(*args),
            kernels.project_residual(*args, row_tiles=False),
            atol=0,
            rtol=0,
        )
        del args, value, gate_input, matrix, res

    # Every valid row of the fused paths must agree with the composition,
    # including the narrow stores between products and a partial last wave.
    reference = Kernels(
        os.environ["FF_NATIVE_LIB"], column_loads=False, shared_scratch=False
    )

    def masked(length, padded, h):
        z = torch.randn(1, h, length, length, dtype=torch.float16, device="npu")
        return F.pad(z, (0, padded - length, 0, padded - length), value=-10000.0)

    for c, h, b, n, p in (
        (64, 2, 1, 384, 512),
        (256, 8, 17, 479, 512),
        (512, 16, 4, 512, 512),
        (320, 10, 9, 706, 768),
        (512, 16, 6, 768, 768),
        (256, 8, 16, 921, 1024),
        (320, 10, 7, 1024, 1024),
    ):
        x = sample(b, n, c).npu()
        w = (sample(4 * h * 32, c) * c**-0.5).npu()
        pack = w.view(4, h, 32, c).transpose(0, 1).contiguous()
        bias = masked(n, p, h)
        q, keys, v, g = reference.project_heads(x, w, value_fp16=True)
        ref = reference.bias_attention(q, keys, v, bias)
        torch.testing.assert_close(
            kernels.bias_attention(q, keys, v, bias), ref, rtol=0, atol=0
        )
        out, gate_result = kernels.self_attention(x, pack, bias)
        check("self_attention", out, ref.cpu(), exact=True)
        check("self_attention", gate_result, g.cpu(), exact=True)
        del x, w, pack, q, keys, v, g, ref, out, gate_result, bias

    for dtype in (torch.float16, torch.bfloat16):
        for b, h, n in (
            (1, 1, 192),
            (5, 16, 324),
            (9, 5, 495),
            (3, 16, 624),
            (1, 8, 625),
            (5, 16, 749),
            (5, 16, 839),
            (5, 16, 985),
        ):
            p = (n + 127) // 128 * 128
            bias = masked(n, p, h)
            q, keys, g = (
                torch.randn(b, h, n, 48, dtype=dtype, device="npu") for _ in range(3)
            )
            v = torch.randn_like(q, dtype=torch.float16)
            ref = reference.bias_attention(q, keys, v, bias)
            expected = reference.gate_heads(ref, g, n, round_sigmoid=True)
            for depth in (None, 3):
                check(
                    "gated_attention",
                    kernels.gated_attention(q, keys, v, bias, g, stages=depth),
                    expected.cpu(),
                    exact=True,
                )
            del q, keys, v, g, ref, expected, bias

    for c in (256, 320, 512):
        for b, s, p in ((1, 1, 1), (17, 37, 41), (15, 333, 384)):
            h = c // 32
            a, g = (sample(b, h, p, 32).npu() for _ in range(2))
            r = sample(b, s, c).npu()
            w = (sample(c, c) * c**-0.5).npu()
            gamma, beta = sample(c).npu(), sample(c).npu()
            proj = (sample(16, c) * c**-0.5).npu()
            for swap in (False, True):
                options = dict(
                    round_sigmoid=swap,
                    transpose=swap,
                    band_rows=128 if c == 512 and swap else 0,
                )
                res = reference.gate_project_add(a, g, w, r, **options)
                norm, scores = reference.norm_project(res, gamma, beta, proj, eps=2e-5)
                for extra in (None, proj):
                    outs = kernels.gate_project_norm(
                        a, g, w, r, gamma, beta, eps=2e-5, projection=extra, **options
                    )
                    refs = (res, norm) if extra is None else (res, norm, scores)
                    for y, ref in zip(outs, refs, strict=True):
                        check("gate_project_norm", y, ref.cpu(), exact=True)
        # Exercise the column load path above its row threshold.
        x = sample(257, 257, c).npu()
        w = (sample(4 * c, c) * c**-0.5).npu()
        pack = kernels.pack_dual(w)
        for actual, expected in (
            (kernels.project_gate(x, pack), reference.project_gate(x, pack)),
            (kernels.project_heads(x, w), reference.project_heads(x, w)),
        ):
            for y, ref in zip(actual, expected, strict=True):
                torch.testing.assert_close(y, ref, atol=0, rtol=0)
        flat = x.view(-1, c)
        torch.testing.assert_close(
            kernels.project_swiglu(flat, pack),
            reference.project_swiglu(flat, pack),
            atol=0,
            rtol=0,
        )
        del x, w, pack, flat, actual, expected

    if seen != set(SIGNATURES):
        raise AssertionError("Native kernel coverage changed")
    print(f"Checked all {len(seen)} kernels")


if __name__ == "__main__":
    main()
