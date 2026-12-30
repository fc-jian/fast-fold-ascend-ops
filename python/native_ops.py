"""Small ABI for the statically compiled Ascend C kernels on Ascend 910_93."""

import os
import torch
import torch_npu  # noqa: F401

from ff_abi import load_library


class Kernels:
    def __init__(self, path=None, *, column_loads=True, shared_scratch=True):
        if type(column_loads) is not bool or type(shared_scratch) is not bool:
            raise ValueError("Expected Boolean tile options")
        self.column_loads = column_loads
        self.shared_scratch = shared_scratch
        if "Ascend910_93" not in torch.npu.get_device_name():
            raise RuntimeError("Kernels require Ascend 910_93")
        self.lib = load_library(path)
        self.grid = int(os.getenv("FF_AIV", "48"))
        if not 1 <= self.grid <= 48:
            raise ValueError("Invalid AIV grid")

    # One Cube core drives two vector subcores. The intermediate projection
    # occupies a fixed three-slot ring per Cube core on the caller's stream.
    cube_grid = 24

    @staticmethod
    def _bf16(*values):
        if any(
            v.device.type != "npu"
            or v.dtype != torch.bfloat16
            or not v.is_contiguous()
            or v.device != values[0].device
            or not 0 < v.numel() < 2**32
            for v in values
        ):
            raise ValueError(
                "Expected nonempty contiguous BF16 tensors on the same NPU"
            )
        if values[0].device.index != torch.npu.current_device():
            raise ValueError("Switch to the input device before launch")

    @staticmethod
    def pack_dual(weight, *, pad=False):
        """Interleave 128-row tiles of two projections in a [2H, K] weight."""
        if (
            pad
            and weight.ndim == 2
            and weight.shape[0] % 128 == 0
            and weight.shape[0] % 256
        ):
            pair = weight.reshape(2, -1, weight.shape[1])
            weight = torch.nn.functional.pad(pair, (0, 0, 0, 64)).flatten(0, 1)
        if (
            weight.ndim != 2
            or weight.dtype not in (torch.bfloat16, torch.float16)
            or weight.shape[0] % 256
            or not 256 <= weight.shape[0] <= 8192
            or weight.shape[1] % 64
            or not 64 <= weight.shape[1] <= 768
        ):
            raise ValueError(
                "Expected BF16 or FP16 weight [2H,K] with H divisible by 128 and K by 64"
            )
        return weight.reshape(2, -1, 128, weight.shape[1]).transpose(0, 1).contiguous()

    def _dual(self, x, packed, *, max_width=512, allow_half=False):
        if allow_half and x.dtype == torch.float16:
            if any(
                v.device != x.device
                or v.device.type != "npu"
                or v.dtype != x.dtype
                or not v.is_contiguous()
                or v.device.index != torch.npu.current_device()
                or not 0 < v.numel() < 2**32
                for v in (x, packed)
            ):
                raise ValueError("Expected dense FP16 inputs on the current NPU")
        else:
            self._bf16(x, packed)
        if x.data_ptr() % 32 or packed.data_ptr() % 32:
            raise ValueError("Projection inputs require 32-byte alignment")
        k = x.shape[-1]
        if (
            packed.ndim != 4
            or packed.shape[1:] != (2, 128, k)
            or not 64 <= k <= max_width
            or k % 64
            or packed.shape[0] > 32
        ):
            raise ValueError("Use pack_dual with the activation width")
        return packed.shape[0] * 128

    @staticmethod
    def _gate_inputs(x, scale, *, allow_float=False):
        if (
            x.ndim != 3
            or x.dtype not in (torch.bfloat16, torch.float16)
            or x.device.type != "npu"
            or x.device.index != torch.npu.current_device()
            or scale.device != x.device
            or (
                scale.dtype != x.dtype
                and not (allow_float and scale.dtype == torch.float32)
            )
            or scale.ndim != 3
            or not 0 < x.numel() < 2**32
            or x.shape[-1] % 16
            or x.shape[-1] > 6144
            or x.data_ptr() % 32
            or scale.data_ptr() % 32
        ):
            raise ValueError(
                "Use aligned [B, N, C] FP16 or BF16 operands on the active NPU"
            )
        return x.shape

    def _scale_inputs(self, value, scale, residual, *, allow_float=False):
        b, n, c = self._gate_inputs(value, scale, allow_float=allow_float)
        if (
            scale.shape != (1, n, c)
            or residual.shape != value.shape
            or residual.dtype not in (torch.float32, value.dtype)
            or residual.device != value.device
            or residual.data_ptr() % 32
            or not all(x.is_contiguous() for x in (value, scale, residual))
        ):
            raise ValueError(
                "Expected dense values, a single scale batch and a matching residual"
            )
        return b, n, c

    def scale_add_norm(self, value, scale, residual, params, eps=1e-5):
        """Update and normalize. FP32 scales preserve the full product with FP32 residuals."""
        b, n, c = self._scale_inputs(
            value, scale, residual, allow_float=residual.dtype == torch.float32
        )
        if (
            c not in (128, 768)
            or value.numel() >= 2**31
            or not 0 < eps < 1
            or params.device != value.device
            or params.dtype != value.dtype
            or params.shape != (1, n, 2 * c)
            or not params.is_contiguous()
            or params.data_ptr() % 32
        ):
            raise ValueError(
                "Expected contiguous modulation parameters and 128 or 768 channels"
            )
        updated = torch.empty_like(residual)
        normalized = torch.empty_like(value)
        flags = int(residual.dtype == value.dtype) | (
            int(value.dtype == torch.float16) << 1
        )
        if scale.dtype == torch.float32:
            flags |= 4
        self.lib.ff_scale_add_norm_launch(
            torch.npu.current_stream().npu_stream,
            value.data_ptr(),
            scale.data_ptr(),
            residual.data_ptr(),
            params.data_ptr(),
            updated.data_ptr(),
            normalized.data_ptr(),
            b,
            n,
            c,
            eps,
            flags,
            self.grid,
        )
        return updated, normalized

    def scale_add(self, value, scale, residual):
        """Add a narrow, batch-broadcast product to a dense narrow or FP32 residual."""
        b, n, c = self._scale_inputs(value, scale, residual)
        y = torch.empty_like(residual)
        self.lib.ff_scale_add_launch(
            torch.npu.current_stream().npu_stream,
            value.data_ptr(),
            scale.data_ptr(),
            residual.data_ptr(),
            y.data_ptr(),
            b,
            n,
            c,
            int(value.dtype == torch.float16) + 2 * int(residual.dtype == value.dtype),
            self.grid,
        )
        return y

    def strided_gate(self, value, logits):
        """Multiply by a narrow sigmoid directly from a strided row of logits."""
        b, n, c = self._gate_inputs(value, logits)
        stride, pitch = logits.stride(1), value.stride(0)
        if (
            logits.shape != value.shape
            or value.stride(1) != c
            or value.stride(2) != 1
            or logits.stride(2) != 1
            or logits.stride(0) != n * stride
            or pitch < n * c
            or pitch % 16
            or b * pitch >= 2**32
            or stride % 16
            or not c <= stride <= c + 65535 * 16
            or b * n * stride >= 2**32
        ):
            raise ValueError(
                "Expected padded batches of values and a constant gate row stride"
            )
        y = value.new_empty(b, n, c)
        self.lib.ff_strided_gate_launch(
            torch.npu.current_stream().npu_stream,
            value.data_ptr(),
            logits.data_ptr(),
            y.data_ptr(),
            b,
            n,
            c,
            pitch,
            stride,
            int(value.dtype == torch.float16),
            self.grid,
        )
        return y

    def scale_rows(self, x, scales, dtype):
        """Form X[None,:,:] * scales[:,None,:] in FP32, then round once."""
        n, c = x.shape
        groups, width = scales.shape
        if (
            x.device.type != "npu"
            or x.device.index != torch.npu.current_device()
            or x.device != scales.device
            or x.dtype != torch.float32
            or scales.dtype != x.dtype
            or not x.is_contiguous()
            or not scales.is_contiguous()
            or dtype not in (torch.bfloat16, torch.float16)
            or c != width
            or not 64 <= c <= 512
            or c % 64
            or not 0 < groups * n * c < 2**32
        ):
            raise ValueError(
                "Expected contiguous FP32 [N,C] and [G,C] on the current NPU"
            )
        y = x.new_empty((groups, n, c), dtype=dtype)
        self.lib.ff_scale_rows_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            scales.data_ptr(),
            y.data_ptr(),
            n,
            c,
            groups,
            int(dtype == torch.float16),
            self.grid,
        )
        return y

    def window_pack(self, q, kv, query_length, key_length):
        """Split interleaved K,V and gather centered, clamped neighborhoods."""
        b, n, c = q.shape
        qlen, klen = query_length, key_length

        def dense_rows(x):
            stride = x.stride(1)
            return (
                x.stride(2) == 1
                and x.stride(0) == n * stride
                and x.shape[2] <= stride <= 65536
                and stride % 16 == 0
                and x.data_ptr() % 32 == 0
                and b * n * stride < 2**32
            )

        if (
            kv.shape != (b, n, 2 * c)
            or q.dtype not in (torch.float16, torch.bfloat16)
            or q.dtype != kv.dtype
            or q.device.type != "npu"
            or kv.device != q.device
            or q.device.index != torch.npu.current_device()
            or min(q.shape) < 1
            or c % 16
            or not dense_rows(q)
            or not dense_rows(kv)
            or type(qlen) is not int
            or type(klen) is not int
            or not 1 <= qlen <= klen
            or (klen - qlen) % 2
            or qlen * c > 8192
            or (qlen + 2 * klen) * c > 40960
        ):
            raise ValueError(
                "Expected aligned [B,N,C] and [B,N,2C] inputs and supported window lengths"
            )
        rows = b * ((n + qlen - 1) // qlen)
        if rows * klen * c >= 2**32:
            raise ValueError("Window output exceeds the device indexing limit")
        oq = q.new_empty((rows, qlen, c))
        ok = q.new_empty((rows, klen, c))
        ov = torch.empty_like(ok)
        self.lib.ff_window_pack_launch(
            torch.npu.current_stream().npu_stream,
            q.data_ptr(),
            kv.data_ptr(),
            oq.data_ptr(),
            ok.data_ptr(),
            ov.data_ptr(),
            b,
            n,
            c,
            qlen,
            klen,
            q.stride(1),
            kv.stride(1),
            self.grid,
        )
        return oq, ok, ov

    def project_add(self, x, weight, residual, *, out=None):
        """Dense BF16 X W.T plus a residual. Round the product before adding."""
        self._bf16(x, weight, residual)
        if (
            x.ndim < 2
            or weight.ndim != 2
            or residual.ndim != x.ndim
            or residual.shape[:-1] != x.shape[:-1]
        ):
            raise ValueError("Expected matching non-channel axes and a weight matrix")
        h, k = weight.shape
        n = x.numel() // x.shape[-1]
        if (
            n > 2**20
            or not 64 <= k <= 4096
            or k % 64
            or h % 256
            or not 256 <= h <= 4096
            or x.shape[-1] != k
            or residual.shape[-1] != h
        ):
            raise ValueError(
                "Expected up to 2^20 rows, K in 64 steps and H in 256 steps"
            )
        if out is None:
            out = torch.empty_like(residual)
        else:
            self._bf16(x, out)
            if out.shape != residual.shape or any(
                out.untyped_storage().data_ptr() == v.untyped_storage().data_ptr()
                for v in (x, weight, residual)
            ):
                raise ValueError(
                    "Expected separate output storage with the residual shape"
                )
        ring = x.new_empty((self.cube_grid, 3, 128, 256))
        self.lib.ff_project_add_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            weight.data_ptr(),
            ring.data_ptr(),
            residual.data_ptr(),
            out.data_ptr(),
            n,
            k,
            h,
            self.cube_grid,
        )
        return out

    def project_add_transpose(self, x, weight, residual):
        """Project the final axis, round to BF16, add the residual and swap the first two axes."""
        self._bf16(x, weight, residual)
        if x.ndim != 3 or residual.ndim != 3 or x.shape[:2] != residual.shape[:2]:
            raise ValueError("Expected inputs [A,B,K] and [A,B,H]")
        a, b, k = x.shape
        h = residual.shape[2]
        if (
            not 64 <= k <= 512
            or k % 64
            or h % 16
            or not 16 <= h <= 4096
            or a * h > 65535 * 16
            or a * b > 2**20
            or weight.shape != (((h + 255) // 256) * 256, k)
        ):
            raise ValueError(
                "Unsupported projection or missing row padding on the weight"
            )
        y = x.new_empty((b, a, h))
        ring = x.new_empty((self.cube_grid, 3, 64, 256))
        self.lib.ff_project_add_transpose_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            weight.data_ptr(),
            ring.data_ptr(),
            residual.data_ptr(),
            y.data_ptr(),
            a,
            b,
            k,
            h,
            self.cube_grid,
        )
        return y

    def project_gate(self, x, packed, *, alignment=64, gap=0):
        """Project [N,N,K] and return a pair of gated, padded [H,P,P] tensors."""
        n, m, k = x.shape
        h = self._dual(x, packed) // 2
        if not (1 <= n <= 1024 and m == n and h <= 768):
            raise ValueError("Expected [N,N,K] with N <= 1024 and H <= 768")
        if (
            type(alignment) is not int
            or alignment not in (64, 128)
            or type(gap) is not int
            or not 0 <= gap <= 65536
            or gap % 16
        ):
            raise ValueError("Use 64 or 128 rows and a nonnegative aligned plane gap")
        p = (n + alignment - 1) // alignment * alignment
        y = x.new_empty((2, h, p * p + gap))
        ring = x.new_empty((self.cube_grid, 3, 128, 256))
        self.lib.ff_project_gate_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            packed.data_ptr(),
            ring.data_ptr(),
            y.data_ptr(),
            n,
            k,
            h,
            p,
            self.cube_grid,
            gap,
            int(self.column_loads),
        )
        a, b = y[:, :, : p * p].view(2, h, p, p).unbind(0)
        return a, b

    def batch_dot(self, a, b, *, transpose_first=False, out_gap=0):
        """Batch X @ Y.T or X.T @ Y. Optional input and output gaps between planes (elements)."""
        if (
            a.ndim != 3
            or a.shape != b.shape
            or a.dtype != torch.bfloat16
            or b.dtype != a.dtype
            or a.device.type != "npu"
            or a.device != b.device
            or a.device.index != torch.npu.current_device()
            or type(transpose_first) is not bool
        ):
            raise ValueError(
                "Expected matching batches of square BF16 matrices on the active NPU"
            )
        count, p, q = a.shape
        stride = a.stride(0)
        if (
            not 64 <= p <= 2048
            or p % 64
            or p != q
            or not 0 < count * stride < 2**32
            or stride < p * p
            or stride % 16
            or b.stride() != a.stride()
            or a.stride()[1:] != (p, 1)
            or a.data_ptr() % 32
            or b.data_ptr() % 32
        ):
            raise ValueError("Use aligned square matrices with a common batch stride")
        if (
            type(out_gap) is not int
            or out_gap < 0
            or out_gap % 16
            or count * (p * p + out_gap) >= 2**32
        ):
            raise ValueError("Use a nonnegative output gap in units of 16 elements")
        out_stride = p * p + out_gap
        y = a.new_empty((count, out_stride))[:, : p * p].view(count, p, p)
        self.lib.ff_batch_dot_launch(
            torch.npu.current_stream().npu_stream,
            a.data_ptr(),
            b.data_ptr(),
            y.data_ptr(),
            count,
            p,
            self.cube_grid,
            stride,
            int(transpose_first),
            out_stride,
        )
        return y

    def project_swiglu(self, x, packed, *, round_silu=False):
        """Return SiLU(X A.T) * (X B.T) using the packed [A; B] weights."""
        n, k = x.shape
        h = self._dual(x, packed, max_width=768, allow_half=True)
        if n > 2**21 or n * h >= 2**32:
            raise ValueError("Unsupported matrix size")
        y = x.new_empty((n, h))
        ring = x.new_empty((self.cube_grid, 3, 128, 256))
        self.lib.ff_project_swiglu_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            packed.data_ptr(),
            ring.data_ptr(),
            y.data_ptr(),
            n,
            k,
            h,
            int(bool(round_silu))
            | 2 * int(x.dtype == torch.float16)
            | 4 * int(self.column_loads),
            self.cube_grid,
        )
        return y

    @staticmethod
    def _check_order(k, pitch):
        if (
            type(pitch) is not int
            or not 0 <= pitch < 2**32
            or (pitch and (k % 128 or pitch % 128))
        ):
            raise ValueError(
                "Ordered projections require K and band_rows to be multiples of 128"
            )

    def project_residual(
        self, value, gate, packed, residual, *, band_rows=0, row_tiles=True
    ):
        """Return residual + (value @ Wv.T) * sigmoid(gate @ Wg.T) with BF16 rounding."""
        self._bf16(value, gate, residual)
        if (
            value.ndim < 2
            or gate.shape != value.shape
            or residual.shape[:-1] != value.shape[:-1]
        ):
            raise ValueError(
                "The projections and the residual must have matching leading dimensions"
            )
        extent = self._dual(value, packed)
        h, k = residual.shape[-1], value.shape[-1]
        n = value.numel() // k
        if n > 2**20 or h % 64 or extent != (h + 127) // 128 * 128:
            raise ValueError(
                "Expected at most 2^20 rows and packed output width matching the residual"
            )
        ring = value.new_empty((self.cube_grid, 3, 128, 256))
        y = torch.empty_like(residual)
        self._check_order(k, band_rows)
        if type(row_tiles) is not bool:
            raise ValueError("row_tiles must be a bool")
        self.lib.ff_project_residual_launch(
            torch.npu.current_stream().npu_stream,
            value.data_ptr(),
            gate.data_ptr(),
            packed.data_ptr(),
            ring.data_ptr(),
            residual.data_ptr(),
            y.data_ptr(),
            n,
            k,
            h,
            self.cube_grid,
            band_rows,
            int(row_tiles),
        )
        return y

    def project_residual_norm(
        self, value, gate, packed, residual, gamma, beta, eps=1e-5, *, projection=None
    ):
        """Gate two linear maps, add the residual and normalize the BF16 sum.

        Return (sum, normalized). A [16,C] projection adds a third return
        value containing the narrow linear map of the normalized tensor.
        """
        if value.ndim < 2 or gate.shape != value.shape or residual.shape != value.shape:
            raise ValueError("Expected matching [...,C] inputs and residual")
        c = value.shape[-1]
        if (
            c not in (256, 320)
            or value.numel() // c > 2**20
            or gamma.shape != (c,)
            or beta.shape != (c,)
        ):
            raise ValueError(
                "Expected 256 or 320 channels, affine vectors and up to 2^20 rows"
            )
        if (
            not isinstance(eps, (int, float))
            or not 0 < eps < 1
            or (projection is not None and projection.shape != (16, c))
        ):
            raise ValueError("Expected eps in (0,1) and an optional [16,C] projection")
        tensors = (value, gate, packed, residual, gamma, beta)
        if projection is not None:
            tensors += (projection,)
        self._bf16(*tensors)
        if (
            any(t.data_ptr() % 32 for t in tensors)
            or self._dual(value, packed) != (c + 127) // 128 * 128
        ):
            raise ValueError(
                "Expected 32-byte alignment and packed dual weights for this width"
            )
        n = value.numel() // c
        scratch = value.new_empty((self.cube_grid, 3, 2, 48, c))
        y, z = torch.empty_like(value), torch.empty_like(value)
        narrow = (
            value.new_empty((*value.shape[:-1], 16)) if projection is not None else None
        )
        self.lib.ff_project_residual_norm_launch(
            torch.npu.current_stream().npu_stream,
            value.data_ptr(),
            gate.data_ptr(),
            packed.data_ptr(),
            scratch.data_ptr(),
            residual.data_ptr(),
            y.data_ptr(),
            gamma.data_ptr(),
            beta.data_ptr(),
            z.data_ptr(),
            projection.data_ptr() if projection is not None else 0,
            narrow.data_ptr() if narrow is not None else 0,
            n,
            c,
            self.cube_grid,
            eps,
            int(projection is not None),
        )
        return (y, z, narrow) if narrow is not None else (y, z)

    def project_split(
        self, x, weight, bias, *, fp16_group=None, head_dim=None, padded=None
    ):
        """Project into G outputs. head_dim selects [G,B,heads,P,D] storage.

        The optional head-major path maps [B,S,K] to P >= S tokens. It
        zero-fills the tail. The caller must mask those keys before softmax.
        """
        if (
            x.ndim < 2
            or weight.ndim != 3
            or weight.dtype != x.dtype
            or x.dtype not in (torch.bfloat16, torch.float16)
            or bias.dtype != torch.float32
            or x.device.type != "npu"
            or x.device.index != torch.npu.current_device()
            or any(
                v.device != x.device
                or not v.is_contiguous()
                or v.data_ptr() % 32
                or not 0 < v.numel() < 2**32
                for v in (x, weight, bias)
            )
        ):
            raise ValueError(
                "Expected aligned BF16 or FP16 activations and weights, FP32 bias"
            )
        g, h, k = weight.shape
        unit = 192 if head_dim == 48 else 128
        if (
            not 1 <= g <= 64
            or not 128 <= h <= 4096
            or h % unit
            or not 64 <= k <= 768
            or k % 64
            or x.shape[-1] != k
            or bias.shape != (g, h)
        ):
            raise ValueError("Expected dense [...,K], [G,H,K] and [G,H] projections")
        n = x.numel() // k
        if n > 2**21 or g * n * h >= 2**32:
            raise ValueError("Projection output is too large")
        if fp16_group is not None and (
            type(fp16_group) is not int or not 0 <= fp16_group < g
        ):
            raise ValueError("Invalid FP16 projection group")
        output_group = 0 if fp16_group is None else 1 + fp16_group
        if head_dim is None:
            if padded is not None:
                raise ValueError("padded needs a head dimension")
            y = x.new_empty((g, *x.shape[:-1], h))
            length = padded = head_dim = 0
        else:
            if type(head_dim) is not int or head_dim not in (32, 48, 64) or x.ndim != 3:
                raise ValueError("Expected [B,S,K] and 32, 48 or 64 channels per head")
            batch, length, _ = x.shape
            if padded is None:
                padded = length
            if (
                type(padded) is not int
                or not length <= padded <= 4096
                or g * batch * padded * h >= 2**32
            ):
                raise ValueError("Invalid padded head layout")
            y = x.new_empty((g, batch, h // head_dim, padded, head_dim))
            if padded > length:
                y[:, :, :, length:].zero_()
        self.lib.ff_project_split_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            weight.data_ptr(),
            bias.data_ptr(),
            y.data_ptr(),
            n,
            k,
            h,
            g,
            self.cube_grid,
            int(x.dtype == torch.float16),
            output_group,
            length,
            padded,
            head_dim,
        )
        if fp16_group is not None:
            return tuple(
                v.view(torch.float16) if j == fp16_group else v
                for j, v in enumerate(y.unbind(0))
            )
        return y

    def project_heads(self, x, weight, *, value_fp16=False, grouped=True):
        """Return four [B,H,S,32] views without allocating a BSND projection."""
        b, n, k = x.shape
        total, width = weight.shape
        self._bf16(x, weight)
        if type(value_fp16) is not bool or type(grouped) is not bool:
            raise ValueError("value_fp16 and grouped must be booleans")
        if (
            width != k
            or not 64 <= k <= 512
            or k % 64
            or not 256 <= total <= 2048
            or total % 256
            or not 1 <= n <= 1024
            or b * n * total >= 2**32
        ):
            raise ValueError(
                "Expected [B,S,K] and [4*H*32,K] with even H and S <= 1024"
            )
        y = x.new_empty((4, b, total // 128, n, 32))
        self.lib.ff_project_heads_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            weight.data_ptr(),
            y.data_ptr(),
            b,
            n,
            k,
            total // 4,
            self.cube_grid,
            int(value_fp16) | (int(grouped) << 1) | 4 * int(self.column_loads),
        )
        q, k, v, g = y.unbind(0)
        return q, k, v.view(torch.float16) if value_fp16 else v, g

    @staticmethod
    def _attention_tiles(bias, length, heads, d, scale, stages, tiled):
        n = bias.shape[-1]
        if scale is None:
            scale = d**-0.5
        if (
            d not in (32, 48)
            or heads * d > 65535
            or not 256 <= n <= 1024
            or n % 64
            or not n - 128 <= length <= n
            or bias.shape != (1, heads, n, n)
            or not isinstance(scale, (float, int))
            or not 0 < scale <= 65504
        ):
            raise ValueError(
                "Expected D=32/48 and bias [1,H,P,P], 256 <= P <= 1024, aligned to 64"
            )
        if type(tiled) is not bool:
            raise ValueError("tiled must be a bool")
        medium = tiled and 512 < n <= 640 and length <= n // 48 * 48
        rows = 64 if n <= 512 else 48 if medium else 32
        if stages is None:
            stages = (
                3
                if n == 256
                else 5
                if (384 < n <= 512 or (n >= 896 and d == 32))
                else 4
            )
        if type(stages) is not int or not 3 <= stages <= 5 or (stages + 1) * rows > n:
            raise ValueError("Need 3–5 stages and space for one extra query tile")
        return n, rows, scale, stages

    @staticmethod
    def _check_attention(q, k, v, bias):
        if (
            q.ndim != 4
            or q.shape != k.shape
            or q.shape != v.shape
            or q.dtype not in (torch.bfloat16, torch.float16)
            or q.dtype != k.dtype
            or q.device.type != "npu"
            or q.device.index != torch.npu.current_device()
            or bias.ndim != 4
            or bias.dtype != torch.float16
            or v.dtype != torch.float16
            or any(
                a.device != q.device
                or not a.is_contiguous()
                or a.data_ptr() % 32
                or not 0 < a.numel() < 2**32
                for a in (q, k, v, bias)
            )
        ):
            raise ValueError(
                "Expected aligned Q/K, FP16 V and dense FP16 bias on one NPU"
            )

    def self_attention(self, x, weight, bias, *, scale=None, stages=None):
        """Project BF16 [B,S,K] with [H,4,32,K] weights in Q,K,V,gate order.

        Return separate [B,H,S,32] attention and gate. The [1,H,P,P]
        additive FP16 bias must mask every extra key and stay finite.
        """
        self._bf16(x, weight)
        if (
            x.ndim != 3
            or weight.ndim != 4
            or bias.ndim != 4
            or bias.dtype != torch.float16
            or bias.device != x.device
            or not bias.is_contiguous()
            or any(a.data_ptr() % 32 for a in (x, weight, bias))
            or not 0 < bias.numel() < 2**32
        ):
            raise ValueError(
                "Expected aligned X, packed weights and a shared FP16 bias"
            )
        b, length, k = x.shape
        h = weight.shape[0]
        n, rows, scale, stages = self._attention_tiles(
            bias, length, h, 32, scale, stages, True
        )
        # L1 holds five P*32 panels, one tile of probabilities, 128*K
        # coefficients and two feature tiles. Keep these bounds in sync
        # with the tile dispatch in ff_self_attention.
        if (
            weight.shape != (h, 4, 32, k)
            or n not in (512, 768, 1024)
            or k % 64
            or not 64 <= k <= (320 if n == 1024 else 512)
            or b * h * length * 32 >= 2**32
        ):
            raise ValueError(
                "Expected [H,4,32,K], P=512/768/1024 and a supported width"
            )
        tmp = bias.new_empty(self.cube_grid, stages * rows * n + 256)
        y = x.new_empty(b, h, length, 32)
        gate = torch.empty_like(y)
        self.lib.ff_self_attention_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            weight.data_ptr(),
            bias.data_ptr(),
            tmp.data_ptr(),
            y.data_ptr(),
            gate.data_ptr(),
            b,
            h,
            n,
            self.cube_grid,
            scale,
            length,
            k,
            stages,
        )
        return y, gate

    def gated_attention(self, q, k, v, bias, gate, *, scale=None, stages=None):
        """Attention and a rounded sigmoid gate. Read BNSD, emit BSND."""
        self._check_attention(q, k, v, bias)
        b, h, length, d = q.shape
        n, rows, scale, stages = self._attention_tiles(
            bias, length, h, d, scale, stages, True
        )
        if (
            d != 48
            or n % 128
            or gate.shape != q.shape
            or gate.dtype != q.dtype
            or gate.device != q.device
            or not gate.is_contiguous()
            or gate.data_ptr() % 32
        ):
            raise ValueError("Expected D=48, P aligned to 128 and a matching BNSD gate")
        tmp = v.new_empty(self.cube_grid, stages * rows * n + 256 + 8 * rows * d)
        y = q.new_empty(b, length, h, d)
        mode = 16 | (int(q.dtype == torch.float16) << 1) | ((stages - 3) << 2)
        self.lib.ff_gated_attention_launch(
            torch.npu.current_stream().npu_stream,
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            bias.data_ptr(),
            gate.data_ptr(),
            tmp.data_ptr(),
            y.data_ptr(),
            b,
            h,
            n,
            self.cube_grid,
            scale,
            length,
            mode,
        )
        return y

    def bias_attention(
        self, q, k, v, bias, *, layout="BNSD", scale=None, stages=None, tiled=True
    ):
        """Attention with a shared additive bias and complete softmax rows.

        Bias determines the padded size and must mask every extra key.
        Use finite logits, including the bias of discarded queries.
        With tiled=True the kernel chooses a query tile and independent
        accumulators according to the padded key and head dimensions.
        """
        if layout not in ("BNSD", "BSND"):
            raise ValueError("Use BNSD or BSND layout")
        self._check_attention(q, k, v, bias)
        b, h, length, d = (
            q.shape
            if layout == "BNSD"
            else (q.shape[0], q.shape[2], q.shape[1], q.shape[3])
        )
        n, rows, scale, stages = self._attention_tiles(
            bias, length, h, d, scale, stages, tiled
        )
        buffers = 1 if self.shared_scratch else 2
        tmp = v.new_empty(buffers, self.cube_grid, stages * rows * n + 256)
        y = torch.empty_like(q)
        mode = (
            int(layout == "BSND")
            | (int(q.dtype == torch.float16) << 1)
            | ((stages - 3) << 2)
            | (int(tiled) << 4)
        )
        self.lib.ff_bias_attention_launch(
            torch.npu.current_stream().npu_stream,
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            bias.data_ptr(),
            tmp[0].data_ptr(),
            tmp[-1].data_ptr(),
            y.data_ptr(),
            b,
            h,
            n,
            self.cube_grid,
            scale,
            length,
            d,
            mode,
        )
        return y

    def _gate_projection(
        self, a, g, weight, residual, round_sigmoid, transpose, band_rows
    ):
        self._bf16(a, g, weight, residual)
        if (
            a.ndim != 4
            or g.shape != a.shape
            or weight.ndim != 2
            or residual.ndim != 3
            or any(z.data_ptr() % 32 for z in (a, g, weight, residual))
        ):
            raise ValueError(
                "Expected aligned activations, gates, projection and residual"
            )
        b, heads, p, d = a.shape
        k = heads * d
        _, s, c = residual.shape
        if (
            d != 32
            or not 64 <= k <= 512
            or k % 64
            or not 64 <= c <= 512
            or c % 64
            or not 1 <= s <= p <= 4096
            or weight.shape != (c, k)
            or residual.shape[0] != b
            or b * c > 65535 * 16
            or type(round_sigmoid) is not bool
            or type(transpose) is not bool
        ):
            raise ValueError(
                "Expected even H <= 16, S <= P <= 4096 and C a multiple of 64 up to 512"
            )
        self._check_order(k, band_rows)
        if c == 320 and k <= 320 and band_rows % 48:
            raise ValueError("This projection also requires band_rows divisible by 48")
        mode = int(round_sigmoid) + 2 * int(transpose)
        return b, s, p, k, c, mode

    def gate_project_add(
        self,
        a,
        g,
        weight,
        residual,
        *,
        round_sigmoid=False,
        transpose=False,
        band_rows=0,
    ):
        """Gate [B,H,P,32], crop to S, project into C, add [B,S,C] and optionally swap B,S."""
        b, s, p, k, c, mode = self._gate_projection(
            a, g, weight, residual, round_sigmoid, transpose, band_rows
        )
        y = a.new_empty((s, b, c) if transpose else (b, s, c))
        # Input and output strips cannot alias. The lanes use a head-major
        # input layout and a token-major output layout.
        ring = a.new_empty((self.cube_grid, 3, 64, k + c))
        self.lib.ff_gate_project_add_launch(
            torch.npu.current_stream().npu_stream,
            a.data_ptr(),
            g.data_ptr(),
            weight.data_ptr(),
            residual.data_ptr(),
            ring.data_ptr(),
            y.data_ptr(),
            b,
            s,
            p,
            k,
            c,
            self.cube_grid,
            mode,
            band_rows,
        )
        return y

    def gate_project_norm(
        self,
        a,
        g,
        weight,
        residual,
        gamma,
        beta,
        eps=1e-5,
        *,
        projection=None,
        round_sigmoid=False,
        transpose=False,
        band_rows=0,
    ):
        """Like gate_project_add with a second, normalized BF16 result.

        Use an optional [16,K] weight for a third, narrow projection.
        All outputs share the row order selected by transpose.
        """
        b, s, p, k, c, mode = self._gate_projection(
            a, g, weight, residual, round_sigmoid, transpose, band_rows
        )
        params = (gamma, beta) if projection is None else (gamma, beta, projection)
        self._bf16(a, *params)
        if (
            k != c
            or k not in (256, 320, 512)
            or gamma.shape != (k,)
            or beta.shape != (k,)
            or (projection is not None and projection.shape != (16, k))
            or any(x.data_ptr() % 32 for x in params)
            or not isinstance(eps, (float, int))
            or not 0 < eps < 1
        ):
            raise ValueError(
                "Expected K=C=256/320/512, two affine vectors and a positive epsilon below 1"
            )
        ring = a.new_empty(self.cube_grid, 3, 64, 2 * k)
        y = a.new_empty((s, b, k) if transpose else (b, s, k))
        z = torch.empty_like(y)
        pw = py = None
        if projection is not None:
            narrow = y.new_empty(*y.shape[:-1], 16)
            pw = projection.data_ptr()
            py = narrow.data_ptr()
            mode |= 4
        self.lib.ff_gate_project_norm_launch(
            torch.npu.current_stream().npu_stream,
            a.data_ptr(),
            g.data_ptr(),
            weight.data_ptr(),
            residual.data_ptr(),
            ring.data_ptr(),
            y.data_ptr(),
            gamma.data_ptr(),
            beta.data_ptr(),
            z.data_ptr(),
            pw,
            py,
            b,
            s,
            p,
            k,
            self.cube_grid,
            mode,
            band_rows,
            eps,
            1.0 / k,
        )
        return (y, z) if projection is None else (y, z, narrow)

    def gate_heads(self, a, g, valid, *, round_sigmoid=False):
        """Gate head-major tensors and write [B,valid,H,D] directly."""
        b, h, p, d = a.shape
        if (
            a.dtype not in (torch.bfloat16, torch.float16)
            or a.dtype != g.dtype
            or a.device.type != "npu"
            or a.device.index != torch.npu.current_device()
            or any(
                v.device != a.device
                or not v.is_contiguous()
                or not 0 < v.numel() < 2**32
                or v.data_ptr() % 32
                for v in (a, g)
            )
            or a.shape != g.shape
            or d not in (32, 48, 64)
            or p > 4096
            or h > 64
            or type(valid) is not int
            or not 1 <= valid <= p
        ):
            raise ValueError(
                "Expected matching [B,H,S,D] with H <= 64, D=32/48/64 and 1 <= valid <= S <= 4096"
            )
        y = a.new_empty((b, valid, h, d))
        self.lib.ff_gate_heads_launch(
            torch.npu.current_stream().npu_stream,
            a.data_ptr(),
            g.data_ptr(),
            y.data_ptr(),
            b,
            valid,
            p,
            h,
            int(bool(round_sigmoid)),
            self.grid,
            d,
            int(a.dtype == torch.float16),
        )
        return y

    def relu_segment(self, x, offsets):
        """Internal call. SegmentMean checks monotonicity and range before capture."""
        if (
            x.ndim != 3
            or x.shape[-1] != 768
            or x.dtype not in (torch.bfloat16, torch.float32)
            or x.device.type != "npu"
            or not x.is_contiguous()
            or offsets.device != x.device
            or offsets.ndim != 1
            or offsets.dtype != torch.int32
            or not offsets.is_contiguous()
        ):
            raise ValueError("Expected contiguous NPU values and offsets")
        b, atoms, c = x.shape
        n = offsets.numel() - 1
        if not (0 < x.numel() < 2**32 and 0 < b * n * c < 2**32):
            raise ValueError("Unsupported segment dimensions")
        y = x.new_empty((b, n, c))
        self.lib.ff_relu_segment_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            offsets.data_ptr(),
            y.data_ptr(),
            b,
            atoms,
            n,
            int(x.dtype == torch.bfloat16),
            self.grid,
        )
        return y

    def gate(self, a, g, *, round_sigmoid=False):
        if (
            a.dtype != torch.bfloat16
            or a.device.type != "npu"
            or a.shape != g.shape
            or a.dtype != g.dtype
            or a.device != g.device
            or not a.is_contiguous()
            or not g.is_contiguous()
            or a.numel() % 16
            or not 0 < a.numel() < 2**32
        ):
            raise ValueError(
                "gate expects aligned contiguous BF16 activations of equal shape"
            )
        y = torch.empty_like(a)
        self.lib.ff_gate_launch(
            torch.npu.current_stream().npu_stream,
            a.data_ptr(),
            g.data_ptr(),
            y.data_ptr(),
            a.numel(),
            int(bool(round_sigmoid)),
            self.grid,
        )
        return y

    def gate_trim(self, a, g, valid, *, round_sigmoid=False):
        if (
            a.ndim != 4
            or a.device.type != "npu"
            or a.shape != g.shape
            or a.device != g.device
            or a.dtype != torch.bfloat16
            or g.dtype != a.dtype
            or not a.is_contiguous()
            or not g.is_contiguous()
            or a.shape[-1] % 16
            or type(valid) is not int
            or not 1 <= valid <= a.shape[1]
            or not 0 < a.numel() < 2**32
        ):
            raise ValueError(
                "Expected two dense BF16 attention operands [B,P,H,D] and a valid query length"
            )
        b, p, h, d = a.shape
        y = a.new_empty((b, valid, h, d))
        self.lib.ff_gate_trim_launch(
            torch.npu.current_stream().npu_stream,
            a.data_ptr(),
            g.data_ptr(),
            y.data_ptr(),
            y.numel(),
            valid * h * d,
            p * h * d,
            int(bool(round_sigmoid)),
            self.grid,
        )
        return y

    def gate_residual(self, a, g, r):
        if (
            a.device.type != "npu"
            or a.numel() % 16
            or not 0 < a.numel() < 2**32
            or any(
                v.device != a.device
                or v.shape != a.shape
                or v.dtype != torch.bfloat16
                or not v.is_contiguous()
                for v in (a, g, r)
            )
        ):
            raise ValueError(
                "Expected three matching dense BF16 arrays with aligned length"
            )
        y = torch.empty_like(a)
        self.lib.ff_gate_residual_launch(
            torch.npu.current_stream().npu_stream,
            a.data_ptr(),
            g.data_ptr(),
            r.data_ptr(),
            y.data_ptr(),
            y.numel(),
            self.grid,
        )
        return y

    def add_transpose(self, a, b):
        if (
            a.ndim != 3
            or a.device.type != "npu"
            or a.shape != b.shape
            or a.device != b.device
            or a.dtype != torch.bfloat16
            or b.dtype != a.dtype
            or not a.is_contiguous()
            or not b.is_contiguous()
            or a.shape[0] != a.shape[1]
            or not 1 <= a.shape[0] <= 2048
            or not 64 <= a.shape[2] <= 512
            or a.shape[2] % 64
        ):
            raise ValueError("Expected matching dense BF16 [N,N,C] tensors")
        y = torch.empty_like(a)
        self.lib.ff_add_transpose_launch(
            torch.npu.current_stream().npu_stream,
            a.data_ptr(),
            b.data_ptr(),
            y.data_ptr(),
            a.shape[0],
            a.shape[2],
            self.grid,
        )
        return y

    def norm_project(self, x, gamma, beta, weight, eps=1e-5, *, ordered=False):
        """Return the normalized activations and a narrow projection of them.

        Both outputs are dense and have the same batch dimensions as x.
        Pad the projection weight to a multiple of 16 output rows if needed.
        """
        self._bf16(x, gamma, beta, weight)
        if (
            x.ndim < 1
            or weight.ndim != 2
            or type(ordered) is not bool
            or not isinstance(eps, (float, int))
            or not 0 < eps < 1
            or any(t.data_ptr() % 32 for t in (x, gamma, beta, weight))
        ):
            raise ValueError(
                "Expected aligned dense normalization and projection inputs"
            )
        h, k = weight.shape
        if (
            not 64 <= k <= 512
            or k % 64
            or x.shape[-1] != k
            or gamma.shape != (k,)
            or beta.shape != (k,)
            or not 16 <= h <= 64
            or h % 16
        ):
            raise ValueError(
                "Expected K divisible by 64 up to 512 and H divisible by 16 up to 64"
            )
        y = torch.empty_like(x)
        z = x.new_empty((*x.shape[:-1], h))
        self.lib.ff_norm_project_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            gamma.data_ptr(),
            beta.data_ptr(),
            weight.data_ptr(),
            y.data_ptr(),
            z.data_ptr(),
            x.numel() // k,
            k,
            h,
            eps,
            self.cube_grid,
            int(ordered),
        )
        return y, z

    def norm(self, x, gamma, beta, eps=1e-5, padded=None, *, ordered=False):
        """Normalize rows. Ordered uses pre-scaling and a 64-lane sum."""
        if type(ordered) is not bool or (ordered and padded is not None):
            raise ValueError("ordered requires a boolean and an unpadded output")
        c = x.shape[-1]
        if (
            x.device.type != "npu"
            or not 64 <= c <= 512
            or c % 64
            or not 0 < x.numel() < 2**32
            or gamma.shape != (c,)
            or beta.shape != (c,)
            or not 0 < eps < 1
            or any(
                a.dtype != torch.bfloat16
                or not a.is_contiguous()
                or a.device != x.device
                for a in (x, gamma, beta)
            )
        ):
            raise ValueError("Expected dense BF16 layer norm operands")
        if padded is not None:
            if (
                x.ndim != 3
                or type(padded) is not int
                or not x.shape[1] <= padded <= 2048
                or padded % 16
                or x.shape[0] * padded * c >= 2**32
            ):
                raise ValueError("Invalid padded width for normalized [batch,n,c]")
            y = x.new_empty((x.shape[0], padded, c))
            self.lib.ff_norm_pad_launch(
                torch.npu.current_stream().npu_stream,
                x.data_ptr(),
                gamma.data_ptr(),
                beta.data_ptr(),
                y.data_ptr(),
                x.numel() // c,
                c,
                eps,
                x.shape[1],
                padded,
                self.grid,
            )
            return y
        y = torch.empty_like(x)
        self.lib.ff_pair_norm_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            gamma.data_ptr(),
            beta.data_ptr(),
            y.data_ptr(),
            x.numel() // c,
            c,
            eps,
            self.grid,
            int(ordered),
        )
        return y

    def transpose(self, x):
        n, m, width = x.shape
        if (
            x.dtype != torch.bfloat16
            or x.device.type != "npu"
            or not x.is_contiguous()
            or n != m
            or width % 256
            or not 256 <= width <= 3072
            or not 1 <= n <= 1024
        ):
            raise ValueError(
                "Expected contiguous BF16 [n,n,4*c] with c a multiple of 64"
            )
        p, c = (n + 63) // 64 * 64, width // 4
        y = x.new_empty((2, c, p, p))
        self.lib.ff_gate_transpose_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            y.data_ptr(),
            n,
            c,
            p,
            self.grid,
        )
        return y[0], y[1]

    def adaptive(self, x, params, eps=1e-5):
        b, n, c = x.shape
        if (
            x.device.type != "npu"
            or c not in (128, 768)
            or not 0 < x.numel() < 2**31
            or not 0 < eps < 1
            or params.shape != (1, n, 2 * c)
            or params.device != x.device
            or x.dtype not in (torch.float32, params.dtype)
            or not x.is_contiguous()
            or params.dtype not in (torch.bfloat16, torch.float16)
            or not params.is_contiguous()
        ):
            raise ValueError(
                "Expected FP32 or matching residuals and shared BF16 or FP16 scale/shift"
            )
        flags = int(x.dtype == params.dtype) | (int(params.dtype == torch.float16) << 1)
        y = params.new_empty(x.shape)
        self.lib.ff_adaptive_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            params.data_ptr(),
            y.data_ptr(),
            b,
            n,
            c,
            eps,
            flags,
            self.grid,
        )
        return y

    def crop_norm(self, x, n, gamma, beta, eps=1e-5, *, grouped=True):
        """Transpose and normalize a [C,P,P] product in vector tiles."""
        c, p, q = x.shape
        self._bf16(gamma, beta)
        plane = x.stride(0)
        if type(grouped) is not bool:
            raise ValueError("grouped must be a bool")
        if (
            x.device != gamma.device
            or x.dtype != torch.bfloat16
            or x.stride()[1:] != (p, 1)
            or plane < p * p
            or plane % 16
            or not 0 < c * plane < 2**32
            or x.data_ptr() % 32
        ):
            raise ValueError("Use aligned square BF16 planes on the current NPU")
        if (
            type(n) is not int
            or not 1 <= n <= 1024
            or p != q
            or p not in ((n + 63) // 64 * 64, (n + 127) // 128 * 128)
            or c % 64
            or c > 512
            or gamma.shape != (c,)
            or beta.shape != (c,)
            or not 0 < eps < 1
        ):
            raise ValueError("Expected a padded square product and two affine vectors")
        y = x.new_empty((n, n, c))
        self.lib.ff_crop_norm_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            gamma.data_ptr(),
            beta.data_ptr(),
            y.data_ptr(),
            n,
            p,
            c,
            eps,
            self.grid,
            plane,
            int(grouped),
        )
        return y

    def crop(self, x, n):
        c, p, q = x.shape
        if (
            x.dtype != torch.bfloat16
            or x.device.type != "npu"
            or not x.is_contiguous()
            or p != q
            or p not in ((n + 63) // 64 * 64, (n + 127) // 128 * 128)
            or c % 64
            or not 64 <= c <= 768
            or not 1 <= n <= 1024
        ):
            raise ValueError("Expected padded contiguous BF16 [c,p,p]")
        y = x.new_empty((n, n, c))
        self.lib.ff_crop_launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            y.data_ptr(),
            n,
            c,
            p,
            self.grid,
        )
        return y
