"""Small ABI for the statically compiled Ascend C vector kernels on Ascend 910_93."""
import os
import torch
import torch_npu  # noqa: F401

from ff_abi import load_library


class Kernels:
    def __init__(self, path=None):
        if "Ascend910_93" not in torch.npu.get_device_name():
            raise RuntimeError("Kernels require Ascend 910_93")
        self.lib = load_library(path)
        self.grid = int(os.getenv("FF_AIV", "48"))
        if not 1 <= self.grid <= 48:
            raise ValueError("Invalid AIV grid")


    def relu_segment(self, x, offsets):
        """Internal call. SegmentMean checks monotonicity and range before capture."""
        if (x.ndim != 3 or x.shape[-1] != 768 or x.dtype not in (torch.bfloat16, torch.float32)
                or x.device.type != "npu" or not x.is_contiguous() or offsets.device != x.device
                or offsets.ndim != 1 or offsets.dtype != torch.int32 or not offsets.is_contiguous()):
            raise ValueError("Expected contiguous NPU values and offsets")
        b, atoms, c = x.shape
        n = offsets.numel() - 1
        if not (0 < x.numel() < 2**32 and 0 < b*n*c < 2**32):
            raise ValueError("Unsupported segment dimensions")
        y = x.new_empty((b, n, c))
        self.lib.ff_relu_segment_launch(torch.npu.current_stream().npu_stream, x.data_ptr(), offsets.data_ptr(),
                      y.data_ptr(), b, atoms, n, int(x.dtype == torch.bfloat16), self.grid)
        return y

    def gate(self, a, g):
        if (a.dtype != torch.bfloat16 or a.device.type != "npu" or a.shape != g.shape or
                a.dtype != g.dtype or a.device != g.device or not a.is_contiguous() or not g.is_contiguous()
                or a.numel()%16 or not 0 < a.numel() < 2**32):
            raise ValueError("gate expects aligned contiguous BF16 activations of equal shape")
        y = torch.empty_like(a)
        self.lib.ff_gate_launch(torch.npu.current_stream().npu_stream, a.data_ptr(),g.data_ptr(),y.data_ptr(),
                   a.numel(), self.grid)
        return y

    def gate_trim(self, a, g, valid):
        if (a.ndim != 4 or a.device.type != "npu" or a.shape != g.shape or a.device != g.device or
            a.dtype != torch.bfloat16 or g.dtype != a.dtype or not a.is_contiguous() or not g.is_contiguous()
            or a.shape[-1] % 16 or type(valid) != int or not 1 <= valid <= a.shape[1] or not 0 < a.numel() < 2**32):
            raise ValueError("Expected two dense BF16 attention operands [B,P,H,D] and a valid query length")
        b,p,h,d = a.shape
        y = a.new_empty((b,valid,h,d))
        self.lib.ff_gate_trim_launch(torch.npu.current_stream().npu_stream,a.data_ptr(),g.data_ptr(),y.data_ptr(),
                        y.numel(),valid*h*d,p*h*d,self.grid)
        return y

    def gate_residual(self, a, g, r):
        if (a.device.type != "npu" or a.numel()%16 or not 0 < a.numel() < 2**32
            or any(v.device != a.device or v.shape != a.shape or v.dtype != torch.bfloat16
                   or not v.is_contiguous() for v in (a,g,r))):
            raise ValueError("Expected three matching dense BF16 arrays with aligned length")
        y = torch.empty_like(a)
        self.lib.ff_gate_residual_launch(torch.npu.current_stream().npu_stream,a.data_ptr(),g.data_ptr(),r.data_ptr(),
                            y.data_ptr(),y.numel(),self.grid)
        return y

    def add_transpose(self, a, b):
        if (a.ndim!=3 or a.device.type!="npu" or a.shape != b.shape or a.device != b.device
            or a.dtype!=torch.bfloat16 or b.dtype!=a.dtype or not a.is_contiguous() or not b.is_contiguous()
            or a.shape[0]!=a.shape[1] or not 1<=a.shape[0]<=2048
            or not 64 <= a.shape[2] <= 512 or a.shape[2]%64):
            raise ValueError("Expected matching dense BF16 [N,N,C] tensors")
        y = torch.empty_like(a)
        self.lib.ff_add_transpose_launch(torch.npu.current_stream().npu_stream,a.data_ptr(),b.data_ptr(),y.data_ptr(),
                            a.shape[0],a.shape[2],self.grid)
        return y

    def norm(self, x, gamma, beta, eps=1e-5, padded=None):
        c = x.shape[-1]
        if (x.device.type != "npu" or not 64 <= c <= 512 or c % 64
                or not 0 < x.numel() < 2**32 or gamma.shape != (c,) or beta.shape != (c,)
                or not 0 < eps < 1 or any(a.dtype!=torch.bfloat16 or not a.is_contiguous()
                or a.device!=x.device for a in (x,gamma,beta))):
            raise ValueError("Expected dense BF16 layer norm operands")
        if padded is not None:
            if (x.ndim != 3 or type(padded) != int or not x.shape[1] <= padded <= 2048 or
                padded%16 or x.shape[0]*padded*c >= 2**32):
                raise ValueError("Invalid padded width for normalized [batch,n,c]")
            y = x.new_empty((x.shape[0],padded,c))
            self.lib.ff_norm_pad_launch(torch.npu.current_stream().npu_stream,x.data_ptr(),gamma.data_ptr(),beta.data_ptr(),
                           y.data_ptr(),x.numel()//c,c,eps,x.shape[1],padded,self.grid)
            return y
        y = torch.empty_like(x)
        self.lib.ff_pair_norm_launch(torch.npu.current_stream().npu_stream,x.data_ptr(),gamma.data_ptr(),beta.data_ptr(),
                   y.data_ptr(),x.numel()//c,c,eps,self.grid)
        return y

    def transpose(self, x):
        n, m, width = x.shape
        if (x.dtype != torch.bfloat16 or x.device.type != "npu" or not x.is_contiguous()
                or n != m or width % 256 or not 256 <= width <= 3072 or not 1 <= n <= 1024):
            raise ValueError("Expected contiguous BF16 [n,n,4*c] with c a multiple of 64")
        p, c = (n+63)//64*64, width//4
        y = x.new_empty((2,c,p,p))
        self.lib.ff_gate_transpose_launch(torch.npu.current_stream().npu_stream,x.data_ptr(),y.data_ptr(),n,c,p,self.grid)
        return y[0], y[1]

    def adaptive(self, x, params, eps=1e-5):
        b,n,c = x.shape
        if (x.device.type != "npu" or c not in (128,768) or not 0 < x.numel() < 2**31
                or not 0 < eps < 1 or params.shape != (1,n,2*c) or params.device!=x.device
                or x.dtype not in (torch.float32,torch.bfloat16) or not x.is_contiguous()
                or params.dtype!=torch.bfloat16 or not params.is_contiguous()):
            raise ValueError("Expected dense FP32 or BF16 residuals and shared BF16 scale/shift pairs")
        y = params.new_empty(x.shape)
        self.lib.ff_adaptive_launch(torch.npu.current_stream().npu_stream,x.data_ptr(),params.data_ptr(),y.data_ptr(),
                       b,n,c,eps,int(x.dtype==torch.bfloat16),self.grid)
        return y

    def crop(self, x, n):
        c, p, q = x.shape
        if (x.dtype != torch.bfloat16 or x.device.type != "npu" or not x.is_contiguous()
                or p != q or p != (n+63)//64*64 or c % 64 or not 64 <= c <= 768
                or not 1 <= n <= 1024):
            raise ValueError("Expected padded contiguous BF16 [c,p,p]")
        y = x.new_empty((n,n,c))
        self.lib.ff_crop_launch(torch.npu.current_stream().npu_stream,x.data_ptr(),y.data_ptr(),n,c,p,self.grid)
        return y
