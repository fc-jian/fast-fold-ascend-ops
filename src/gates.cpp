// Narrow multiply with explicit rounding. Accept packed gate rows and batch-broadcast scales.
using namespace AscendC;
namespace ffgates {
constexpr uint32_t S = 6144;
template <class T, bool AddResidual, class R = float> class Gate {
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> in;
    TQue<QuePosition::VECOUT, 2> out;
    TBuf<QuePosition::VECCALC> temp;
    GlobalTensor<T> value, scale, dst;
    GlobalTensor<R> residual, result;

  public:
    __aicore__ inline void run(GM_ADDR v, GM_ADDR g, GM_ADDR res, GM_ADDR y, uint32_t batch, uint32_t n,
                               uint32_t c, uint32_t pitch, uint32_t stride) {
        uint32_t size = batch * n * c;
        value.SetGlobalBuffer((__gm__ T*)v, (batch - 1) * pitch + n * c);
        if constexpr (AddResidual) {
            residual.SetGlobalBuffer((__gm__ R*)res, size);
            result.SetGlobalBuffer((__gm__ R*)y, size);
            scale.SetGlobalBuffer((__gm__ T*)g, n * c);
        } else {
            scale.SetGlobalBuffer((__gm__ T*)g, (batch * n - 1) * stride + c);
            dst.SetGlobalBuffer((__gm__ T*)y, size);
        }
        pipe.InitBuffer(in, 2, S * (AddResidual ? 8 : 4));
        pipe.InitBuffer(out, 2, S * (AddResidual ? 4 : 2));
        pipe.InitBuffer(temp, 2 * S * sizeof(float));
        auto x = temp.Get<float>();
        auto w = x[S];
        const uint32_t rows = S / c, num = (n + rows - 1) / rows;
        for (uint32_t tile = GetBlockIdx(); tile < num * batch; tile += GetBlockNum()) {
            uint32_t b = tile / num, i = tile % num * rows;
            uint32_t nr = n - i < rows ? n - i : rows;
            uint32_t numel = nr * c;
            uint32_t offset = (b * n + i) * c;
            auto src = in.AllocTensor<T>();
            DataCopy(src, value[b * pitch + i * c], numel);
            if constexpr (AddResidual) {
                DataCopy(src[S], scale[i * c], numel);
                DataCopy(src[2 * S].template ReinterpretCast<R>(), residual[offset], numel);
            } else if (stride == c) {
                DataCopy(src[S], scale[offset], numel);
            } else {
                DataCopy(
                    src[S], scale[(b * n + i) * stride],
                    DataCopyParams{(uint16_t)nr, (uint16_t)(c / 16), (uint16_t)((stride - c) / 16), 0});
            }
            in.EnQue(src);
            auto data = in.DeQue<T>();
            if constexpr (AddResidual) {
                auto z = out.AllocTensor<R>();
                if constexpr (IsSameType<T, half>::value) {
                    Mul(data, data, data[S], numel);
                } else {
                    Cast(w, data[S], RoundMode::CAST_NONE, numel);
                    Cast(x, data, RoundMode::CAST_NONE, numel);
                    Mul(x, x, w, numel);
                    Cast(data, x, RoundMode::CAST_RINT, numel);
                }
                Cast(x, data, RoundMode::CAST_NONE, numel);
                if constexpr (IsSameType<R, float>::value) {
                    Add(z, x, data[2 * S].template ReinterpretCast<float>(), numel);
                } else {
                    Cast(w, data[2 * S], RoundMode::CAST_NONE, numel);
                    Add(x, x, w, numel);
                    Cast(z, x, RoundMode::CAST_RINT, numel);
                }
                in.FreeTensor(data);
                out.EnQue(z);
                auto final = out.DeQue<R>();
                DataCopy(result[offset], final, numel);
                out.FreeTensor(final);
            } else {
                auto z = out.AllocTensor<T>();
                Cast(w, data[S], RoundMode::CAST_NONE, numel);
                Muls(w, w, -1.0f, numel);
                Exp(w, w, numel);
                Adds(w, w, 1.f, numel);
                Duplicate(x, 1.f, numel);
                Div(x, x, w, numel);
                Cast(data[S], x, RoundMode::CAST_RINT, numel);
                if constexpr (IsSameType<T, half>::value) {
                    Mul(z, data, data[S], numel);
                } else {
                    Cast(w, data[S], RoundMode::CAST_NONE, numel);
                    Cast(x, data, RoundMode::CAST_NONE, numel);
                    Mul(x, x, w, numel);
                    Cast(z, x, RoundMode::CAST_RINT, numel);
                }
                in.FreeTensor(data);
                out.EnQue(z);
                auto final = out.DeQue<T>();
                DataCopy(dst[offset], final, numel);
                out.FreeTensor(final);
            }
        }
    }
};
} // namespace ffgates
extern "C" __global__ __aicore__ void ff_scale_add(GM_ADDR v, GM_ADDR g, GM_ADDR r, GM_ADDR y, uint32_t b,
                                                   uint32_t n, uint32_t c, uint32_t mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (mode == 3)
        ffgates::Gate<half, true, half>().run(v, g, r, y, b, n, c, n * c, c);
    else if (mode == 2)
        ffgates::Gate<bfloat16_t, true, bfloat16_t>().run(v, g, r, y, b, n, c, n * c, c);
    else if (mode == 1)
        ffgates::Gate<half, true>().run(v, g, r, y, b, n, c, n * c, c);
    else
        ffgates::Gate<bfloat16_t, true>().run(v, g, r, y, b, n, c, n * c, c);
}
extern "C" __global__ __aicore__ void ff_strided_gate(GM_ADDR v, GM_ADDR g, GM_ADDR y, uint32_t b,
                                                      uint32_t n, uint32_t c, uint32_t pitch,
                                                      uint32_t stride, uint32_t fp16) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (fp16)
        ffgates::Gate<half, false>().run(v, g, nullptr, y, b, n, c, pitch, stride);
    else
        ffgates::Gate<bfloat16_t, false>().run(v, g, nullptr, y, b, n, c, pitch, stride);
}
extern "C" void ff_scale_add_launch(void* stream, void* v, void* g, void* r, void* y, uint32_t b,
                                    uint32_t n, uint32_t c, uint32_t mode, uint32_t grid) {
    ff_scale_add<<<grid, nullptr, stream>>>((uint8_t*)v, (uint8_t*)g, (uint8_t*)r, (uint8_t*)y, b, n, c,
                                            mode);
}
extern "C" void ff_strided_gate_launch(void* stream, void* v, void* g, void* y, uint32_t b, uint32_t n,
                                       uint32_t c, uint32_t pitch, uint32_t stride, uint32_t fp16,
                                       uint32_t grid) {
    ff_strided_gate<<<grid, nullptr, stream>>>((uint8_t*)v, (uint8_t*)g, (uint8_t*)y, b, n, c, pitch,
                                               stride, fp16);
}
