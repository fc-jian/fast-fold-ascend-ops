// Exact BF16 residuals on the unmasked pair stack. Keep the rounding point
// between the gate and addition so the result matches two separate operations.
#include "kernel_operator.h"
using namespace AscendC;

namespace {
template <bool Gated> class PairResidual {
    static constexpr uint32_t S = 6144;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> in;
    TQue<QuePosition::VECOUT, 2> out;
    TBuf<QuePosition::VECCALC> work;
    GlobalTensor<bfloat16_t> a, b, r, dst;

  public:
    __aicore__ inline void run(GM_ADDR xa, GM_ADDR xb, GM_ADDR xr, GM_ADDR y, uint32_t rows,
                               uint32_t length, uint32_t channels) {
        const uint32_t size = rows * length * channels;
        a.SetGlobalBuffer((__gm__ bfloat16_t*)xa, size);
        b.SetGlobalBuffer((__gm__ bfloat16_t*)xb, size);
        if constexpr (Gated)
            r.SetGlobalBuffer((__gm__ bfloat16_t*)xr, size);
        dst.SetGlobalBuffer((__gm__ bfloat16_t*)y, size);
        pipe.InitBuffer(in, 2, (Gated ? 3 : 2) * S * sizeof(bfloat16_t));
        pipe.InitBuffer(out, 2, S * sizeof(bfloat16_t));
        pipe.InitBuffer(work, 2 * S * sizeof(float));
        auto u = work.Get<float>();
        auto v = u[S];
        const uint32_t width = S / channels;
        const uint32_t tiles = (length - 1) / width + 1;
        for (uint32_t tile = GetBlockIdx(); tile < tiles * rows; tile += GetBlockNum()) {
            uint32_t i = tile / tiles;
            uint32_t j = (tile % tiles) * width;
            uint32_t elems = (length - j) < width ? length - j : width;
            uint32_t count = elems * channels;
            uint32_t offset = (i * length + j) * channels;
            auto src = in.AllocTensor<bfloat16_t>();
            DataCopy(src, a[offset], count);
            DataCopy(src[S], b[offset], count);
            if constexpr (Gated)
                DataCopy(src[2 * S], r[offset], count);
            in.EnQue(src);
            auto data = in.DeQue<bfloat16_t>();
            auto yy = out.AllocTensor<bfloat16_t>();
            Cast(u, data[S], RoundMode::CAST_NONE, count);
            Cast(v, data, RoundMode::CAST_NONE, count);
            if constexpr (Gated) {
                Muls(u, u, -1.0f, count);
                Exp(u, u, count);
                Adds(u, u, 1.0f, count);
                Div(v, v, u, count);
                Cast(data, v, RoundMode::CAST_RINT, count);
                Cast(v, data, RoundMode::CAST_NONE, count);
                Cast(u, data[2 * S], RoundMode::CAST_NONE, count);
            }
            Add(u, u, v, count);
            Cast(yy, u, RoundMode::CAST_RINT, count);
            in.FreeTensor(data);
            out.EnQue(yy);
            auto z = out.DeQue<bfloat16_t>();
            if constexpr (Gated)
                DataCopy(dst[offset], z, count);
            else
                DataCopy(dst[(j * rows + i) * channels], z,
                         DataCopyParams{(uint16_t)elems, (uint16_t)(channels / 16), 0,
                                        (uint16_t)((rows - 1) * channels / 16)});
            out.FreeTensor(z);
        }
    }
};
} // namespace

extern "C" __global__ __aicore__ void ff_gate_residual(GM_ADDR a, GM_ADDR b, GM_ADDR r, GM_ADDR y,
                                                       uint32_t size) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    PairResidual<true> op;
    op.run(a, b, r, y, 1, size / 16, 16);
}
extern "C" void ff_gate_residual_launch(void* stream, void* a, void* b, void* r, void* y, uint32_t size,
                                        uint32_t grid) {
    ff_gate_residual<<<grid, nullptr, stream>>>((uint8_t*)a, (uint8_t*)b, (uint8_t*)r, (uint8_t*)y, size);
}

extern "C" __global__ __aicore__ void ff_add_transpose(GM_ADDR a, GM_ADDR b, GM_ADDR y, uint32_t n,
                                                       uint32_t c) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    PairResidual<false> op;
    op.run(a, b, nullptr, y, n, n, c);
}
extern "C" void ff_add_transpose_launch(void* stream, void* a, void* b, void* y, uint32_t n, uint32_t c,
                                        uint32_t grid) {
    ff_add_transpose<<<grid, nullptr, stream>>>((uint8_t*)a, (uint8_t*)b, (uint8_t*)y, n, c);
}
