// A narrow projection consumes two adjacent normalized stripes. Cap the
// stripe height so the combined matrix and a full K tile fit in L0A.
namespace ffnorm {
constexpr uint16_t Written = 4, Consumed = 5;
constexpr uint32_t Ahead = 4;
template <uint32_t C> struct RowShape {
    static constexpr uint32_t L = C ? 12288 / C / 8 * 8 : 8;
    static constexpr uint32_t R = L > 64 ? 64 : L;
};
} // namespace ffnorm
// Row normalization with optional crop and transpose or zero padding.
namespace {
// Crop and padding use the same fixed 16-row transpose. For contiguous
// rows the width is known, so a single input queue leaves room for a
// larger tile and two outstanding writes. Reserve full Brcb groups even
// if the final group has fewer than eight rows.
template <int Features = 0, bool Ordered = false, bool Project = false, int CropWidth = 0>
class PairLayerNorm {
    // The crop path transposes one or two 16-row slices in the same scratch
    // before casting. The wider shape is limited by the two FP32 workspaces.
    static constexpr int CropRows = CropWidth && CropWidth <= 320 ? 32 : 16;
    static_assert(!CropWidth || (CropWidth <= 512 && CropWidth % 64 == 0));
    static constexpr int Tile = CropWidth ? CropRows * CropWidth : Features ? 12288 : T;
    static constexpr int R =
        Project ? ffnorm::RowShape<Features>::R : (Features ? Tile / Features : CropRows);
    static constexpr int Aligned = (R + 7) / 8 * 8;
    constexpr static int C = 512;
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFERS> in;
    TQue<QuePosition::VECOUT, BUFFERS> out;
    TBuf<QuePosition::VECCALC> temp;
    GlobalTensor<bfloat16_t> src, gamma, beta, dst;
    float inv;

    __aicore__ inline void mean(const LocalTensor<float>& value, const LocalTensor<float>& part,
                                const LocalTensor<float>& scalar, uint32_t c, uint32_t nr,
                                const LocalTensor<float>& workspace) {
        if constexpr (Ordered) {
            // Match the BF16 LayerNorm reduction used on our reference device.
            // Scaling before the sum matters even when the output rounds to BF16.
            Muls(workspace, value, inv, nr * c);
            constexpr uint8_t step = Features / 8;
#pragma unroll
            for (uint32_t i = 64; i < Features; i += 64)
                Add(workspace, workspace, workspace[i], 64, nr,
                    BinaryRepeatParams{1, 1, 1, step, step, step});
            WholeReduceSum(scalar, workspace, 64, nr, 1, 1, step);
        } else {
            BlockReduceSum(part, value, nr * c / 64, 64, 1, 1, 8);
            WholeReduceSum(scalar, part, c / 8, nr, 1, 1, c / 64);
            Muls(scalar, scalar, inv, nr);
        }
    }

    __aicore__ inline void normalize(uint32_t nr, uint32_t write, uint32_t c, float eps) {
        if constexpr (CropWidth)
            c = CropWidth;
        auto u = temp.Get<float>();
        auto v = u[Tile];
        auto part = v[Tile];
        auto scalar = part[Tile / 8];
        auto expanded = scalar[Aligned];
        auto weight = expanded[8 * Aligned];
        auto bias = weight[C];
        const uint8_t vecStride = c / 8;
        BinaryRepeatParams row{1, 1, 0, vecStride, vecStride, 1};
        BinaryRepeatParams col{1, 1, 1, vecStride, vecStride, 0};

        const uint32_t count = nr * c;
        mean(u, part, scalar, c, nr, v);
        Brcb(expanded, scalar, (nr + 7) / 8, BrcbRepeatParams{1, 8});
        constexpr uint32_t span = CropWidth ? CropWidth : 64;
        for (uint32_t j = 0; j < c; j += span) {
#pragma unroll
            for (uint32_t i = 0; i < span; i += 64)
                Sub(u[j + i], u[j + i], expanded, 64, nr, row);
        }
        Mul(v, u, u, count);
        mean(v, part, scalar, c, nr, v);
        Adds(scalar, scalar, eps, nr);
        Sqrt(scalar, scalar, nr);
        Duplicate(part, 1.0f, nr);
        Div(scalar, part, scalar, nr);
        Brcb(expanded, scalar, (nr + 7) / 8, BrcbRepeatParams{1, 8});
        for (uint32_t j = 0; j < c; j += span) {
#pragma unroll
            for (uint32_t i = 0; i < span; i += 64) {
                const uint32_t k = j + i;
                Mul(u[k], u[k], expanded, 64, nr, row);
                Mul(u[k], u[k], weight[k], 64, nr, col);
                Add(u[k], u[k], bias[k], 64, nr, col);
            }
        }
        auto z = out.AllocTensor<bfloat16_t>();
        Cast(z, u, RoundMode::CAST_RINT, count);
        out.EnQue(z);
        auto w = out.DeQue<bfloat16_t>();
        DataCopy(dst[write], w, count);
        out.FreeTensor(w);
    }

  public:
    template <bool Pad = false, int Block = 0>
    __aicore__ inline void run(GM_ADDR x, GM_ADDR g, GM_ADDR b, GM_ADDR y, uint32_t n, uint32_t c,
                               float eps, float reciprocal, uint32_t valid = 0, uint32_t stride = 0,
                               uint32_t p = 0, uint32_t plane = 0, uint32_t grid = 0) {
        if constexpr (CropWidth)
            c = CropWidth;
        inv = reciprocal;
        src.SetGlobalBuffer((__gm__ bfloat16_t*)x, Block ? plane * c : n * c);
        gamma.SetGlobalBuffer((__gm__ bfloat16_t*)g, c);
        beta.SetGlobalBuffer((__gm__ bfloat16_t*)b, c);
        uint32_t groups = 1, tiles = (n + R - 1) / R;
        if constexpr (Pad) {
            groups = n / valid;
            tiles = stride / R;
        } else if constexpr (Block != 0) {
            groups = valid = stride = n;
            tiles = (n + Block - 1) / Block;
        } else {
            valid = stride = n;
        }
        dst.SetGlobalBuffer((__gm__ bfloat16_t*)y, groups * stride * c);
        if constexpr (Block != 0) {
            pipe.InitBuffer(in, Block == 64 && c > 256 ? 1 : 2, Block * c * sizeof(bfloat16_t));
        } else {
            pipe.InitBuffer(in, Features ? 1 : BUFFERS, Tile * sizeof(bfloat16_t));
        }
        pipe.InitBuffer(out, BUFFERS, Tile * sizeof(bfloat16_t));
        pipe.InitBuffer(temp, (2 * Tile + Tile / 8 + 9 * Aligned + 2 * C) * sizeof(float));
        auto u = temp.Get<float>();
        auto v = u[Tile];
        auto part = v[Tile];
        auto scalar = part[Tile / 8];
        auto expanded = scalar[Aligned];
        auto weight = expanded[8 * Aligned];
        auto bias = weight[C];
        auto init = in.AllocTensor<bfloat16_t>();
        DataCopy(init, gamma, c);
        DataCopy(init[c], beta, c);
        in.EnQue(init);
        auto params = in.DeQue<bfloat16_t>();
        Cast(weight, params, RoundMode::CAST_NONE, c);
        Cast(bias, params[c], RoundMode::CAST_NONE, c);
        in.FreeTensor(params);

        if constexpr (Project) {
            constexpr uint32_t M = 2 * R;
            uint32_t id = GetBlockIdx() / 2, lane = GetBlockIdx() % 2;
            for (uint32_t i = id * M, seq = 0; i < n; i += M * grid, ++seq) {
                if (seq >= ffnorm::Ahead)
                    CrossCoreWaitFlag(ffnorm::Consumed);
                uint32_t row = i + lane * R;
                if (row < n) {
                    uint32_t nr = n - row < R ? n - row : R;
                    auto a = in.AllocTensor<bfloat16_t>();
                    DataCopy(a, src[row * c], nr * c);
                    in.EnQue(a);
                    auto z = in.DeQue<bfloat16_t>();
                    Cast(u, z, RoundMode::CAST_NONE, nr * c);
                    in.FreeTensor(z);
                    normalize(nr, row * c, c, eps);
                }
                // An empty second stripe still owes a signal for the final tile.
                CrossCoreSetFlag<2, PIPE_MTE3>(ffnorm::Written);
            }
        } else if constexpr (Block != 0) {
            // Read across the contiguous columns of the channel-major product.
            // Keep each 16-row transpose in the vector scratch until Cast has
            // consumed it, then reuse the same buffer for the variance.
            // Adjacent tiles on one core keep the same channel planes hot.
            const uint32_t id = GetBlockIdx(), gridSize = GetBlockNum();
            const uint32_t first = CropWidth ? n * tiles * id / gridSize : id;
            const uint32_t end = CropWidth ? n * tiles * (id + 1) / gridSize : n * tiles;
            for (uint32_t tile = first; tile < end; tile += CropWidth ? 1 : gridSize) {
                const uint32_t batch = tile / tiles, start = tile % tiles * Block;
                auto a = in.AllocTensor<bfloat16_t>();
                // A gap at the end of each matrix can exceed the 16-bit skip in
                // the ordinary copy descriptor at a 1024-column plane.
                if (plane - Block <= 65535u * 16) {
                    DataCopy(
                        a, src[batch * p + start],
                        DataCopyParams{(uint16_t)c, Block / 16, (uint16_t)((plane - Block) / 16), 0});
                } else {
                    DataCopyPad(a, src[batch * p + start],
                                DataCopyExtParams{(uint16_t)c, Block * 2, (plane - Block) * 2, 0, 0},
                                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                }
                in.EnQue(a);
                auto data = in.DeQue<bfloat16_t>();
                auto in_half = data.ReinterpretCast<half>();
                auto tile_half = v.ReinterpretCast<half>();
                for (uint32_t j = 0; j < Block && start + j < n; j += R) {
                    const uint32_t nr = n - start - j < R ? n - start - j : R;
                    const uint32_t count = nr * c, write = (batch * n + start + j) * c;
#pragma unroll
                    for (uint32_t q = 0; q < R; q += 16) {
                        LocalTensor<half> from[16], to[16];
#pragma unroll
                        for (int k = 0; k < 16; k++) {
                            from[k] = in_half[k * Block + j + q];
                            to[k] = tile_half[(k + q) * c];
                        }
                        TransDataTo5HD<half>(
                            to, from, TransDataTo5HDParams{false, false, (uint8_t)(c / 16), 1, Block});
                    }
                    Cast(u, v.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, count);
                    normalize(nr, write, c, eps);
                }
                in.FreeTensor(data);
            }
        } else {
            for (uint32_t tile = GetBlockIdx(); tile < groups * tiles; tile += GetBlockNum()) {
                uint32_t group = tile / tiles;
                uint32_t row0 = tile % tiles * R;
                uint32_t i = group * valid + row0;
                uint32_t write = (group * stride + row0) * c;
                if constexpr (Pad) {
                    if (row0 >= valid) {
                        auto z = out.AllocTensor<bfloat16_t>();
                        Duplicate(z.ReinterpretCast<half>(), (half)0, R * c);
                        out.EnQue(z);
                        auto w = out.DeQue<bfloat16_t>();
                        DataCopy(dst[write], w, R * c);
                        out.FreeTensor(w);
                        continue;
                    }
                }
                uint32_t nr = valid - row0 < R ? valid - row0 : R;
                uint32_t count = nr * c;
                auto a = in.AllocTensor<bfloat16_t>();
                DataCopy(a, src[i * c], count);
                in.EnQue(a);
                auto data = in.DeQue<bfloat16_t>();
                Cast(u, data, RoundMode::CAST_NONE, count);
                in.FreeTensor(data);
                normalize(nr, write, c, eps);
                if constexpr (Pad) {
                    if (nr < R) {
                        auto tail = out.AllocTensor<bfloat16_t>();
                        Duplicate(tail.ReinterpretCast<half>(), (half)0, (R - nr) * c);
                        out.EnQue(tail);
                        auto pad = out.DeQue<bfloat16_t>();
                        DataCopy(dst[write + count], pad, (R - nr) * c);
                        out.FreeTensor(pad);
                    }
                }
            }
        }
    }
};

template <bool Ordered>
__aicore__ inline void pair_norm(GM_ADDR x, GM_ADDR g, GM_ADDR b, GM_ADDR y, uint32_t n, uint32_t c,
                                 float eps, float inv) {
    switch (c) {
    case 64:
        PairLayerNorm<64, Ordered>().run(x, g, b, y, n, 64, eps, inv);
        break;
    case 128:
        PairLayerNorm<128, Ordered>().run(x, g, b, y, n, 128, eps, inv);
        break;
    case 192:
        PairLayerNorm<192, Ordered>().run(x, g, b, y, n, 192, eps, inv);
        break;
    case 256:
        PairLayerNorm<256, Ordered>().run(x, g, b, y, n, 256, eps, inv);
        break;
    case 320:
        PairLayerNorm<320, Ordered>().run(x, g, b, y, n, 320, eps, inv);
        break;
    case 384:
        PairLayerNorm<384, Ordered>().run(x, g, b, y, n, 384, eps, inv);
        break;
    case 448:
        PairLayerNorm<448, Ordered>().run(x, g, b, y, n, 448, eps, inv);
        break;
    case 512:
        PairLayerNorm<512, Ordered>().run(x, g, b, y, n, 512, eps, inv);
        break;
    }
}
} // namespace

extern "C" __global__ __aicore__ void ff_crop_norm(GM_ADDR x, GM_ADDR g, GM_ADDR b, GM_ADDR y, uint32_t n,
                                                   uint32_t p, uint32_t c, float eps, float inv,
                                                   uint32_t plane, uint32_t grouped) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (grouped) {
        switch (c) {
        case 256:
            return PairLayerNorm<0, false, false, 256>().run<false, 32>(x, g, b, y, n, 256, eps, inv, 0,
                                                                        0, p, plane);
        case 320:
            return PairLayerNorm<0, false, false, 320>().run<false, 32>(x, g, b, y, n, 320, eps, inv, 0,
                                                                        0, p, plane);
        case 512:
            return PairLayerNorm<0, false, false, 512>().run<false, 32>(x, g, b, y, n, 512, eps, inv, 0,
                                                                        0, p, plane);
        }
    }
    PairLayerNorm<> kernel;
    if (c > 256 && (p % 512 || plane != p * p))
        kernel.run<false, 32>(x, g, b, y, n, c, eps, inv, 0, 0, p, plane);
    else
        kernel.run<false, 64>(x, g, b, y, n, c, eps, inv, 0, 0, p, plane);
}
extern "C" void ff_crop_norm_launch(void* stream, void* x, void* g, void* b, void* y, uint32_t n,
                                    uint32_t p, uint32_t c, float eps, uint32_t grid, uint32_t plane,
                                    uint32_t grouped) {
    ff_crop_norm<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)g, (uint8_t*)b, (uint8_t*)y, n, p, c,
                                            eps, 1.f / c, plane, grouped);
}

extern "C" __global__ __aicore__ void ff_pair_norm(GM_ADDR x, GM_ADDR g, GM_ADDR b, GM_ADDR y, uint32_t n,
                                                   uint32_t c, float eps, float inv, uint32_t ordered) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (ordered)
        pair_norm<true>(x, g, b, y, n, c, eps, inv);
    else
        pair_norm<false>(x, g, b, y, n, c, eps, inv);
}

extern "C" void ff_pair_norm_launch(void* stream, void* x, void* g, void* b, void* y, uint32_t n,
                                    uint32_t c, float eps, uint32_t grid, uint32_t ordered) {
    ff_pair_norm<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)g, (uint8_t*)b, (uint8_t*)y, n, c, eps,
                                            1.0f / c, ordered);
}
