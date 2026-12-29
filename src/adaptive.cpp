// Shared scale and shift across the batch. Preserve FP32 statistics for both narrow types.
namespace {
template <class Narrow, int C, bool Update = false, int Rows = 6144 / C, bool FloatScale = false>
class AdaptiveNorm {
    static constexpr int R = Rows;
    static constexpr int Tiles = (Rows + 7) / 8 * 8;
    static constexpr int S = R * C;
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFERS> in;
    TQue<QuePosition::VECOUT, BUFFERS> out;
    TBuf<QuePosition::VECCALC> temp;
    GlobalTensor<float> src;
    GlobalTensor<Narrow> bfSrc, param, dst, add, scale, nout;
    GlobalTensor<float> fout, wide;
    float inv;

    __aicore__ inline void mean(const LocalTensor<float>& value, const LocalTensor<float>& part,
                                const LocalTensor<float>& scalar, uint32_t c, uint32_t nr) {
        BlockReduceSum(part, value, nr * c / 64, 64, 1, 1, 8);
        if constexpr (C == 768) {
            // 96 partial sums per row. Fold the last 32 into the first vector.
            Add(part, part, part[64], 32, nr, BinaryRepeatParams{1, 1, 1, 12, 12, 12});
            WholeReduceSum(scalar, part, 64, nr, 1, 1, 12);
        } else {
            WholeReduceSum(scalar, part, c / 8, nr, 1, 1, c / 64);
        }
        Muls(scalar, scalar, inv, nr);
    }

  public:
    __aicore__ inline void run(GM_ADDR x, GM_ADDR gb, GM_ADDR y, uint32_t batch, uint32_t n, float eps,
                               float reciprocal, uint32_t bf, GM_ADDR v0 = nullptr, GM_ADDR w0 = nullptr,
                               GM_ADDR newx = nullptr) {
        constexpr uint32_t c = C;
        inv = reciprocal;
        if (bf)
            bfSrc.SetGlobalBuffer((__gm__ Narrow*)x, batch * n * c);
        else
            src.SetGlobalBuffer((__gm__ float*)x, batch * n * c);
        param.SetGlobalBuffer((__gm__ Narrow*)gb, 2 * n * c);
        dst.SetGlobalBuffer((__gm__ Narrow*)y, batch * n * c);
        if constexpr (Update) {
            add.SetGlobalBuffer((__gm__ Narrow*)v0, batch * n * c);
            if constexpr (FloatScale)
                wide.SetGlobalBuffer((__gm__ float*)w0, n * c);
            else
                scale.SetGlobalBuffer((__gm__ Narrow*)w0, n * c);
            if (bf)
                nout.SetGlobalBuffer((__gm__ Narrow*)newx, batch * n * c);
            else
                fout.SetGlobalBuffer((__gm__ float*)newx, batch * n * c);
        }
        pipe.InitBuffer(in, BUFFERS,
                        (FloatScale ? 7 * S / 2
                         : Update   ? 3 * S
                                    : 2 * S + S / 2) *
                            sizeof(float));
        pipe.InitBuffer(out, BUFFERS, (Update ? 3 * S : S) * sizeof(Narrow));
        pipe.InitBuffer(temp, (S + S / 8 + Tiles + 8 * Tiles) * sizeof(float));
        auto v = temp.Get<float>();
        auto part = v[S];
        auto scalar = part[S / 8];
        auto expanded = scalar[Tiles];
        const uint8_t stride = c / 8;
        // For wide inputs traverse each row in full repeats. For narrow
        // inputs a single repeat loop can handle up to 48 rows at once.
        const BinaryRepeatParams row{1, 1, 0, 8, 8, 0};
        const BinaryRepeatParams column{1, 1, 0, stride, stride, 1};
        const uint32_t tiles = (n + R - 1) / R;
        for (uint32_t tile = GetBlockIdx(); tile < batch * tiles; tile += GetBlockNum()) {
            uint32_t i = (tile % tiles) * R;
            uint32_t offset = ((tile / tiles) * n + i) * c;
            uint32_t nr = n - i < R ? n - i : R;
            uint32_t count = nr * c;
            auto a = in.AllocTensor<float>();
            auto gb_in = a[S].ReinterpretCast<Narrow>();
            if constexpr (Update) {
                if (bf)
                    DataCopy(a.ReinterpretCast<Narrow>(), bfSrc[offset], count);
                else
                    DataCopy(a, src[offset], count);
                auto delta = a[2 * S].ReinterpretCast<Narrow>();
                DataCopy(delta, add[offset], count);
                if constexpr (FloatScale)
                    DataCopy(a[5 * S / 2], wide[i * c], count);
                else
                    DataCopy(delta[S], scale[i * c], count);
            } else if (bf)
                DataCopy(a[2 * S].ReinterpretCast<Narrow>(), bfSrc[offset], count);
            else
                DataCopy(a, src[offset], count);
            DataCopyParams region{(uint16_t)nr, (uint16_t)(c / 16), (uint16_t)(c / 16), 0};
            DataCopy(gb_in, param[i * 2 * c], region);
            DataCopy(gb_in[S], param[i * 2 * c + c], region);
            in.EnQue(a);
            auto u = in.DeQue<float>();
            auto data = u[S].ReinterpretCast<Narrow>();
            // Preserve the product dtype. A float scale promotes the multiplication
            // to FP32. Only narrow products round before the residual addition.
            auto z = out.AllocTensor<Narrow>();
            if constexpr (Update) {
                auto delta = u[2 * S].ReinterpretCast<Narrow>();
                auto tmp = z.template ReinterpretCast<float>();
                if constexpr (FloatScale) {
                    Cast(v, delta, RoundMode::CAST_NONE, count);
                    Mul(v, v, u[5 * S / 2], count);
                } else {
                    if constexpr (IsSameType<Narrow, half>::value) {
                        Mul(delta, delta, delta[S], count);
                    } else {
                        Cast(v, delta, RoundMode::CAST_NONE, count);
                        Cast(tmp, delta[S], RoundMode::CAST_NONE, count);
                        Mul(v, v, tmp, count);
                        Cast(delta, v, RoundMode::CAST_RINT, count);
                    }
                    Cast(v, delta, RoundMode::CAST_NONE, count);
                }
                if (bf) {
                    Cast(tmp, u.ReinterpretCast<Narrow>(), RoundMode::CAST_NONE, count);
                    Add(u, v, tmp, count);
                    Cast(z, u, RoundMode::CAST_RINT, count);
                    Cast(u, z, RoundMode::CAST_NONE, count);
                } else {
                    Add(u, u, v, count);
                    Adds(tmp, u, 0.f, count);
                }
            } else if (bf)
                Cast(u, u[2 * S].ReinterpretCast<Narrow>(), RoundMode::CAST_NONE, count);
            mean(u, part, scalar, c, nr);
            Brcb(expanded, scalar, Tiles / 8, BrcbRepeatParams{1, 8});
            if constexpr (C == 768) {
#pragma unroll
                for (uint32_t k = 0; k < R; ++k)
                    Sub(u[k * C], u[k * C], expanded[k * 8], 64, C / 64, row);
            } else {
                for (uint32_t k = 0; k < c; k += 64)
                    Sub(u[k], u[k], expanded, 64, nr, column);
            }
            Mul(v, u, u, count);
            mean(v, part, scalar, c, nr);
            Adds(scalar, scalar, eps, nr);
            Sqrt(scalar, scalar, nr);
            Duplicate(part, 1.0f, nr);
            Div(scalar, part, scalar, nr);
            Brcb(expanded, scalar, Tiles / 8, BrcbRepeatParams{1, 8});
            if constexpr (C == 768) {
#pragma unroll
                for (uint32_t k = 0; k < R; ++k)
                    Mul(u[k * C], u[k * C], expanded[k * 8], 64, C / 64, row);
            } else {
                for (uint32_t k = 0; k < c; k += 64)
                    Mul(u[k], u[k], expanded, 64, nr, column);
            }
            Cast(v, data, RoundMode::CAST_NONE, count);
            Muls(v, v, -1.0f, count);
            Exp(v, v, count);
            Adds(v, v, 1.0f, count);
            Div(u, u, v, count);
            Cast(v, data[S], RoundMode::CAST_NONE, count);
            Add(u, u, v, count);
            Cast(z[Update ? 2 * S : 0], u, RoundMode::CAST_RINT, count);
            in.FreeTensor(u);
            out.EnQue(z);
            auto w = out.DeQue<Narrow>();
            if constexpr (Update) {
                if (bf)
                    DataCopy(nout[offset], w, count);
                else
                    DataCopy(fout[offset], w.template ReinterpretCast<float>(), count);
            }
            DataCopy(dst[offset], w[Update ? 2 * S : 0], count);
            out.FreeTensor(w);
        }
    }
};
} // namespace

extern "C" __global__ __aicore__ void ff_adaptive(GM_ADDR x, GM_ADDR gb, GM_ADDR y, uint32_t batch,
                                                  uint32_t n, uint32_t c, float eps, float inv,
                                                  uint32_t bf) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Bit 0 selects a narrow input, bit 1 selects FP16 parameters/output.
    if (c == 768) {
        if (bf & 2)
            AdaptiveNorm<half, 768>().run(x, gb, y, batch, n, eps, inv, bf & 1);
        else
            AdaptiveNorm<bfloat16_t, 768>().run(x, gb, y, batch, n, eps, inv, bf & 1);
    } else if (c == 128) {
        if (bf & 2)
            AdaptiveNorm<half, 128>().run(x, gb, y, batch, n, eps, inv, bf & 1);
        else
            AdaptiveNorm<bfloat16_t, 128>().run(x, gb, y, batch, n, eps, inv, bf & 1);
    }
}

extern "C" void ff_adaptive_launch(void* stream, void* x, void* gb, void* y, uint32_t batch, uint32_t n,
                                   uint32_t c, float eps, uint32_t bf, uint32_t grid) {
    ff_adaptive<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)gb, (uint8_t*)y, batch, n, c, eps,
                                           1.0f / c, bf);
}

// A smaller tile leaves room for the update and its separately rounded residual.
extern "C" __global__ __aicore__ void ff_scale_add_norm(GM_ADDR v, GM_ADDR w, GM_ADDR x, GM_ADDR gb,
                                                        GM_ADDR res, GM_ADDR y, uint32_t b, uint32_t n,
                                                        uint32_t c, float eps, float inv, uint32_t mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (c == 768) {
        if (mode & 4) {
            if (mode & 2)
                AdaptiveNorm<half, 768, true, 5, true>().run(x, gb, y, b, n, eps, inv, 0, v, w, res);
            else
                AdaptiveNorm<bfloat16_t, 768, true, 5, true>().run(x, gb, y, b, n, eps, inv, 0, v, w,
                                                                   res);
        } else if (mode & 2)
            AdaptiveNorm<half, 768, true, 6>().run(x, gb, y, b, n, eps, inv, mode & 1, v, w, res);
        else
            AdaptiveNorm<bfloat16_t, 768, true, 6>().run(x, gb, y, b, n, eps, inv, mode & 1, v, w, res);
    } else if (c == 128) {
        if (mode & 4) {
            if (mode & 2)
                AdaptiveNorm<half, 128, true, 32, true>().run(x, gb, y, b, n, eps, inv, 0, v, w, res);
            else
                AdaptiveNorm<bfloat16_t, 128, true, 32, true>().run(x, gb, y, b, n, eps, inv, 0, v, w,
                                                                    res);
        } else if (mode & 2)
            AdaptiveNorm<half, 128, true, 32>().run(x, gb, y, b, n, eps, inv, mode & 1, v, w, res);
        else
            AdaptiveNorm<bfloat16_t, 128, true, 32>().run(x, gb, y, b, n, eps, inv, mode & 1, v, w, res);
    }
}
extern "C" void ff_scale_add_norm_launch(void* stream, void* v, void* w, void* x, void* gb, void* res,
                                         void* y, uint32_t b, uint32_t n, uint32_t c, float eps,
                                         uint32_t mode, uint32_t grid) {
    ff_scale_add_norm<<<grid, nullptr, stream>>>((uint8_t*)v, (uint8_t*)w, (uint8_t*)x, (uint8_t*)gb,
                                                 (uint8_t*)res, (uint8_t*)y, b, n, c, eps, 1.f / c, mode);
}
