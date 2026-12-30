// Ascend 910_93 (dav-2201). Forward kernels. See ff_ops.h for the C interface.
#include "kernel_operator.h"
#include "ff_ops.h"

extern "C" uint32_t ff_abi_version() { return FF_ABI_VERSION; }

#include "residual.cpp"
#include "segment.cpp"
#include "batch_dot.cpp"
#include "gates.cpp"
#include "activation.h"
#include "attention.cpp"
#include "projection.cpp"
#include "row_norm.h"
#include "gate_project.cpp"
#include "split.cpp"
#include "project_add.cpp"
#include "project_residual.cpp"
using namespace AscendC;

namespace {
constexpr int T = 8192;
constexpr int BUFFERS = 2;

class Gate {
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFERS> in;
    TQue<QuePosition::VECOUT, BUFFERS> out;
    TBuf<QuePosition::VECCALC> temp;
    GlobalTensor<bfloat16_t> a, g, y;

  public:
    // For padded attention process independent rows of width valid, with
    // input stride >= valid. Skip the padded query outputs on the final store.
    __aicore__ inline void run(GM_ADDR xa, GM_ADDR xg, GM_ADDR dst, uint32_t size, uint32_t rounded,
                               uint32_t valid = 0, uint32_t stride = 0) {
        uint32_t groups = valid == 0 ? 1 : size / valid;
        if (!valid)
            valid = stride = size;
        a.SetGlobalBuffer((__gm__ bfloat16_t*)xa, groups * stride);
        g.SetGlobalBuffer((__gm__ bfloat16_t*)xg, groups * stride);
        y.SetGlobalBuffer((__gm__ bfloat16_t*)dst, size);
        pipe.InitBuffer(in, BUFFERS, 2 * T * sizeof(bfloat16_t));
        pipe.InitBuffer(out, BUFFERS, T * sizeof(bfloat16_t));
        pipe.InitBuffer(temp, 2 * T * sizeof(float));
        auto u = temp.Get<float>();
        auto v = u[T];
        const uint32_t chunks = (valid - 1) / T + 1;
        for (uint32_t tile = GetBlockIdx(); tile < groups * chunks; tile += GetBlockNum()) {
            uint32_t group = tile / chunks;
            uint32_t start = tile % chunks * T;
            uint32_t offset = group * stride + start;
            uint32_t cnt = valid - start < T ? valid - start : T;
            auto src = in.AllocTensor<bfloat16_t>();
            DataCopy(src, a[offset], cnt);
            DataCopy(src[T], g[offset], cnt);
            in.EnQue(src);
            auto x = in.DeQue<bfloat16_t>();
            auto z = out.AllocTensor<bfloat16_t>();
            ffactivation::gate(z, x, x[T], u, v, cnt, rounded);
            in.FreeTensor(x);
            out.EnQue(z);
            auto w = out.DeQue<bfloat16_t>();
            DataCopy(y[group * valid + start], w, cnt);
            out.FreeTensor(w);
        }
    }
};
} // namespace

extern "C" __global__ __aicore__ void ff_gate(GM_ADDR x, GM_ADDR g, GM_ADDR y, uint32_t size,
                                              uint32_t rounded) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Gate gate;
    gate.run(x, g, y, size, rounded);
}

extern "C" void ff_gate_launch(void* stream, void* a, void* g, void* y, uint32_t size, uint32_t rounded,
                               uint32_t grid) {
    ff_gate<<<grid, nullptr, stream>>>((uint8_t*)a, (uint8_t*)g, (uint8_t*)y, size, rounded);
}

extern "C" __global__ __aicore__ void ff_gate_trim(GM_ADDR x, GM_ADDR g, GM_ADDR y, uint32_t size,
                                                   uint32_t valid, uint32_t stride, uint32_t rounded) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Gate gate;
    gate.run(x, g, y, size, rounded, valid, stride);
}

extern "C" void ff_gate_trim_launch(void* stream, void* x, void* g, void* y, uint32_t size,
                                    uint32_t valid, uint32_t stride, uint32_t rounded, uint32_t grid) {
    ff_gate_trim<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)g, (uint8_t*)y, size, valid, stride,
                                            rounded);
}

// Convert [N,N,(A,B,Ga,Gb)] to two contiguous [C,P,P] operands,
// P a multiple of 64. Zero padding never reaches the residual path.
namespace {
class GateTranspose {
    constexpr static int M = 64;
    constexpr static int D = 128;
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFERS> in;
    TQue<QuePosition::VECOUT, BUFFERS> out;
    TBuf<QuePosition::VECCALC> temp;
    GlobalTensor<bfloat16_t> src, dst;

    __aicore__ inline void transpose(LocalTensor<bfloat16_t> a, LocalTensor<bfloat16_t> y) {
        auto xh = a.ReinterpretCast<half>();
        auto yh = y.ReinterpretCast<half>();
#pragma unroll
        for (int j = 0; j < M; j += 16) {
            LocalTensor<half> from[16], to[16];
#pragma unroll
            for (int k = 0; k < 16; k++) {
                from[k] = xh[(j + k) * D];
                to[k] = yh[k * M + j];
            }
            TransDataTo5HD<half>(to, from, TransDataTo5HDParams{false, false, D / 16, M, 1});
        }
    }

  public:
    __aicore__ inline void run(GM_ADDR x, GM_ADDR y, uint32_t n, uint32_t c, uint32_t p) {
        src.SetGlobalBuffer((__gm__ bfloat16_t*)x, n * n * 4 * c);
        dst.SetGlobalBuffer((__gm__ bfloat16_t*)y, 2 * c * p * p);
        pipe.InitBuffer(in, BUFFERS, 2 * T * sizeof(bfloat16_t));
        pipe.InitBuffer(out, BUFFERS, T * sizeof(bfloat16_t));
        pipe.InitBuffer(temp, 2 * T * sizeof(float));
        auto u = temp.Get<float>();
        auto v = u[T];
        const uint32_t tiles = (2 * c / D) * (p / M) * p;
        for (uint32_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
            uint32_t chan = (tile % (2 * c / D)) * D;
            uint32_t cell = tile / (2 * c / D);
            uint32_t i = cell / (p / M), j = cell % (p / M) * M;
            uint32_t rows = i >= n || j >= n ? 0 : (n - j < M ? n - j : M);
            uint32_t offset = (i * n + j) * (4 * c) + chan;
            if (rows) {
                auto a = in.AllocTensor<bfloat16_t>();
                DataCopyParams region{(uint16_t)rows, D / 16, (uint16_t)((4 * c - D) / 16), 0};
                DataCopy(a, src[offset], region);
                DataCopy(a[T], src[offset + 2 * c], region);
                in.EnQue(a);
                auto data = in.DeQue<bfloat16_t>();
                uint32_t count = rows * D;
                Cast(u, data[T], RoundMode::CAST_NONE, count);
                Muls(u, u, -1.0f, count);
                Exp(u, u, count);
                Adds(u, u, 1.0f, count);
                Cast(v, data, RoundMode::CAST_NONE, count);
                Div(v, v, u, count);
                Cast(data, v, RoundMode::CAST_RINT, count);
                if (rows != M)
                    Duplicate(data.ReinterpretCast<half>()[count], (half)0, T - count);
                auto z = out.AllocTensor<bfloat16_t>();
                transpose(data, z);
                in.FreeTensor(data);
                out.EnQue(z);
            } else {
                auto z = out.AllocTensor<bfloat16_t>();
                Duplicate(z.ReinterpretCast<half>(), (half)0, T);
                out.EnQue(z);
            }
            auto w = out.DeQue<bfloat16_t>();
            DataCopy(dst[(chan * p + i) * p + j], w,
                     DataCopyParams{D, M / 16, 0, (uint16_t)((p * p - M) / 16)});
            out.FreeTensor(w);
        }
    }
};
} // namespace

extern "C" __global__ __aicore__ void ff_gate_transpose(GM_ADDR x, GM_ADDR y, uint32_t n, uint32_t c,
                                                        uint32_t p) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GateTranspose kernel;
    kernel.run(x, y, n, c, p);
}

extern "C" void ff_gate_transpose_launch(void* stream, void* x, void* y, uint32_t n, uint32_t c,
                                         uint32_t p, uint32_t grid) {
    ff_gate_transpose<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)y, n, c, p);
}

// Crop the matrix product [C,P,P] back to [N,N,C]. One DMA per side
// of each 64 by 64 block, skipping the padded target rows and columns.
namespace {
class ProductTranspose {
    static constexpr int M = 64;
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFERS> in;
    TQue<QuePosition::VECOUT, BUFFERS> out;
    GlobalTensor<half> src, dst;

  public:
    __aicore__ inline void run(GM_ADDR x, GM_ADDR y, uint32_t n, uint32_t c, uint32_t p) {
        // A bitwise permutation. No conversion between FP16 and BF16.
        src.SetGlobalBuffer((__gm__ half*)x, c * p * p);
        dst.SetGlobalBuffer((__gm__ half*)y, n * n * c);
        pipe.InitBuffer(in, BUFFERS, M * M * sizeof(half));
        pipe.InitBuffer(out, BUFFERS, M * M * sizeof(half));
        const uint32_t tiles = n * (p / M) * (c / M);
        for (uint32_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
            uint32_t chan = tile % (c / M) * M;
            uint32_t cell = tile / (c / M);
            uint32_t i = cell / (p / M), j = cell % (p / M) * M;
            uint32_t rows = n - j < M ? n - j : M;
            auto a = in.AllocTensor<half>();
            DataCopy(a, src[(chan * p + i) * p + j],
                     DataCopyParams{M, M / 16, (uint16_t)((p * p - M) / 16), 0});
            in.EnQue(a);
            auto data = in.DeQue<half>();
            auto z = out.AllocTensor<half>();
#pragma unroll
            for (int r = 0; r < M; r += 16) {
                LocalTensor<half> from[16], to[16];
#pragma unroll
                for (int k = 0; k < 16; k++) {
                    from[k] = data[(r + k) * M];
                    to[k] = z[k * M + r];
                }
                TransDataTo5HD<half>(to, from, TransDataTo5HDParams{false, false, M / 16, M, 1});
            }
            in.FreeTensor(data);
            out.EnQue(z);
            auto w = out.DeQue<half>();
            DataCopy(dst[(i * n + j) * c + chan], w,
                     DataCopyParams{(uint16_t)rows, M / 16, 0, (uint16_t)((c - M) / 16)});
            out.FreeTensor(w);
        }
    }
};
} // namespace

extern "C" __global__ __aicore__ void ff_crop(GM_ADDR x, GM_ADDR y, uint32_t n, uint32_t c, uint32_t p) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ProductTranspose kernel;
    kernel.run(x, y, n, c, p);
}

extern "C" void ff_crop_launch(void* stream, void* x, void* y, uint32_t n, uint32_t c, uint32_t p,
                               uint32_t grid) {
    ff_crop<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)y, n, c, p);
}

#include "norm.cpp"
#include "norm_project.cpp"

extern "C" __global__ __aicore__ void ff_norm_pad(GM_ADDR x, GM_ADDR g, GM_ADDR b, GM_ADDR y, uint32_t n,
                                                  uint32_t c, float eps, float inv, uint32_t valid,
                                                  uint32_t stride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    PairLayerNorm<> kernel;
    kernel.run<true>(x, g, b, y, n, c, eps, inv, valid, stride);
}

extern "C" void ff_norm_pad_launch(void* stream, void* x, void* g, void* b, void* y, uint32_t n,
                                   uint32_t c, float eps, uint32_t valid, uint32_t stride,
                                   uint32_t grid) {
    ff_norm_pad<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)g, (uint8_t*)b, (uint8_t*)y, n, c, eps,
                                           1.0f / c, valid, stride);
}

// Time-conditioned denoising. Keep the residual, statistics, and modulation in
// FP32. Round once at the input to the following low-precision projection.

#include "adaptive.cpp"
#include "transforms.cpp"
