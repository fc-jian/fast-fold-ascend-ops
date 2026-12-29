// Two independent activations feed the value and gate projections.
// Each vector core consumes half a tile and commits the residual once.
using namespace AscendC;
namespace ffdual {
using BF = bfloat16_t;
constexpr uint32_t B = ffproj::B;
constexpr uint16_t Ready = 12, Done = 13;
#ifdef SPLIT_CORE_CUBE
template <uint32_t M, uint32_t N, uint32_t S> class Producer {
    static constexpr uint32_t L = M * N;
    TPipe pipe;
    TQue<QuePosition::A1, 1> qa1;
    TQue<QuePosition::B1, 1> qb1;
    TQue<QuePosition::A2, 1> qa2;
    TQue<QuePosition::B2, 1> qb2;
    TQue<QuePosition::CO1, 1> qc;
    GlobalTensor<BF> x, x2, weight, tmp;

  public:
    __aicore__ inline void run(GM_ADDR xi, GM_ADDR gate, GM_ADDR wi, GM_ADDR ti, uint32_t n, uint32_t k,
                               uint32_t h, uint32_t grid, uint32_t pitch) {
        const uint32_t id = GetBlockIdx(), blocks = (n + M - 1) / M, groups = (h + N - 1) / N;
        ffproj::Schedule work;
        work.init(blocks, groups, grid, id, 0);
        x.SetGlobalBuffer((__gm__ BF*)xi, n * k);
        x2.SetGlobalBuffer((__gm__ BF*)gate, n * k);
        weight.SetGlobalBuffer((__gm__ BF*)wi, ((h + 127) / 128) * 256 * k);
        tmp.SetGlobalBuffer((__gm__ BF*)ti + id * B * L * 2, B * L * 2);
        pipe.InitBuffer(qa1, 2, M * k * 2);
        pipe.InitBuffer(qb1, 1, 2 * N * k * 2);
        pipe.InitBuffer(qa2, 2, M * S * 2);
        pipe.InitBuffer(qb2, 2, N * S * 2);
        pipe.InitBuffer(qc, 2, L * 4);
        uint32_t seq = 0;
        while (work.next()) {
            const uint32_t group = work.group;
            auto b1 = qb1.AllocTensor<BF>();
            if constexpr (N == 128) {
                Nd2NzParams desc{1, N, (uint16_t)k, 0, (uint16_t)k, N, 1, 0};
                DataCopy(b1, weight[group * 2 * N * k], desc);
                DataCopy(b1[N * k], weight[(group * 2 + 1) * N * k], desc);
            } else {
                // The external weight format always interleaves 128-row halves.
                // Gather the segments that cover this tile directly into the L1 panel.
                for (uint32_t side = 0; side < 2; ++side) {
                    for (uint32_t col = 0; col < N;) {
                        uint32_t at = group * N + col;
                        uint32_t limit = 128 - at % 128;
                        uint32_t count = (N - col < limit) ? N - col : limit;
                        uint32_t offset = (at / 128 * 256 + side * 128 + at % 128) * k;
                        Nd2NzParams desc{1, (uint16_t)count, (uint16_t)k, 0, (uint16_t)k, N, 1, 0};
                        DataCopy(b1[side * N * k + col * 16], weight[offset], desc);
                        col += count;
                    }
                }
            }
            qb1.EnQue(b1);
            auto w = qb1.DeQue<BF>();
            for (uint32_t r = work.begin; r < work.end; ++r, ++seq) {
                const uint32_t i = r * M;
                const uint32_t take = n - i < M ? n - i : M;
                for (uint32_t side = 0; side < 2; side++) {
                    auto a1 = qa1.AllocTensor<BF>();
                    Nd2NzParams shape{1, (uint16_t)take, (uint16_t)k, 0, (uint16_t)k, M, 1, 0};
                    if (side == 0)
                        DataCopy(a1, x[i * k], shape);
                    else
                        DataCopy(a1, x2[i * k], shape);
                    qa1.EnQue(a1);
                    auto a = qa1.DeQue<BF>();
                    auto c = qc.AllocTensor<float>();
                    ffproj::product<M, N, S>(qa2, qb2, a, w[side * k * N], c, k, true, false,
                                             ffproj::reduction(i, pitch, k));
                    qa1.FreeTensor(a);
                    qc.EnQue(c);
                    auto co = qc.DeQue<float>();
                    FixpipeParamsV220 par{N, M, M, N, false};
                    par.quantPre = QuantMode_t::F322BF16;
                    if (side == 0 && seq >= B)
                        CrossCoreWaitFlag(Done);
                    Fixpipe<BF, float, CFG_ROW_MAJOR>(tmp[((seq % B) * 2 + side) * L], co, par);
                    if (side == 1)
                        CrossCoreSetFlag<2, PIPE_FIX>(Ready);
                    qc.FreeTensor(co);
                }
            }
            qb1.FreeTensor(w);
        }
    }
};
#endif
#ifdef SPLIT_CORE_VEC
template <uint32_t M, uint32_t N> class Consumer {
    static constexpr uint32_t L = M * N, H = M / 2, V = H * N;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in;
    TQue<QuePosition::VECOUT, 1> out;
    TBuf<QuePosition::VECCALC> temp;
    GlobalTensor<BF> src, dst, res;

  public:
    __aicore__ inline void run(GM_ADDR ti, GM_ADDR ri, GM_ADDR yi, uint32_t n, uint32_t h,
                               uint32_t grid) {
        const uint32_t id = GetBlockIdx() / 2, sub = GetBlockIdx() % 2, blocks = (n + M - 1) / M,
                       groups = (h + N - 1) / N;
        const uint32_t first = blocks * groups * id / grid, last = blocks * groups * (id + 1) / grid;
        src.SetGlobalBuffer((__gm__ BF*)ti + id * B * L * 2, B * L * 2);
        res.SetGlobalBuffer((__gm__ BF*)ri, n * h);
        dst.SetGlobalBuffer((__gm__ BF*)yi, n * h);
        pipe.InitBuffer(in, 2, 3 * V * 2);
        pipe.InitBuffer(out, 2, V * 2);
        pipe.InitBuffer(temp, 2 * V * 4);
        auto u = temp.Get<float>();
        auto v = u[V];
        for (uint32_t i = first; i < last; i++) {
            const uint32_t off = ((i - first) % B) * L * 2 + sub * V;
            const uint32_t row = i % blocks * M + sub * H, chan = i / blocks * N;
            const uint32_t rows = row >= n      ? 0
                                  : n - row < H ? n - row
                                                : H,
                           take = h - chan < N ? h - chan : N;
            auto a = in.AllocTensor<BF>();
            if (rows)
                DataCopy(a[2 * V], res[row * h + chan],
                         DataCopyParams{(uint16_t)rows, (uint16_t)(take / 16),
                                        (uint16_t)((h - take) / 16), (uint16_t)((N - take) / 16)});
            CrossCoreWaitFlag(Ready);
            DataCopy(a, src[off], V);
            DataCopy(a[V], src[off + L], V);
            // Signal only when the producer will reuse this pair of tiles.
            if (i + B < last)
                CrossCoreSetFlag<2, PIPE_MTE2>(Done);
            in.EnQue(a);
            auto data = in.DeQue<BF>();
            auto z = out.AllocTensor<BF>();
            Cast(u, data[V], RoundMode::CAST_NONE, V);
            Cast(v, data, RoundMode::CAST_NONE, V);
            Muls(u, u, -1.f, V);
            Exp(u, u, V);
            Adds(u, u, 1.f, V);
            Div(v, v, u, V);
            // Match the standalone BF16 gate before summing with the residual.
            Cast(data, v, RoundMode::CAST_RINT, V);
            Cast(v, data, RoundMode::CAST_NONE, V);
            Cast(u, data[2 * V], RoundMode::CAST_NONE, V);
            Add(u, u, v, V);
            Cast(z, u, RoundMode::CAST_RINT, V);
            in.FreeTensor(data);
            out.EnQue(z);
            auto y = out.DeQue<BF>();
            if (rows)
                DataCopy(dst[row * h + chan], y,
                         DataCopyParams{(uint16_t)rows, (uint16_t)(take / 16),
                                        (uint16_t)((N - take) / 16), (uint16_t)((h - take) / 16)});
            out.FreeTensor(y);
        }
    }
};
#endif
} // namespace ffdual
extern "C" __global__ __aicore__ void ff_project_residual(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR t,
                                                          GM_ADDR r, GM_ADDR y, uint32_t n, uint32_t k,
                                                          uint32_t h, uint32_t grid, uint32_t pitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    // For wide row batches, two full 160-wide tiles beat three padded
    // 128-wide tiles. Short batches retain the taller tile.
    if (k == 320 && h == 320 && n >= 98304) {
#ifdef SPLIT_CORE_CUBE
        ffdual::Producer<64, 160, 64> op;
        op.run(a, b, w, t, n, k, h, grid, pitch);
#elif defined(SPLIT_CORE_VEC)
        ffdual::Consumer<64, 160> op;
        op.run(t, r, y, n, h, grid);
#endif
    } else {
#ifdef SPLIT_CORE_CUBE
        ffdual::Producer<128, 128, 128> op;
        op.run(a, b, w, t, n, k, h, grid, pitch);
#elif defined(SPLIT_CORE_VEC)
        ffdual::Consumer<128, 128> op;
        op.run(t, r, y, n, h, grid);
#endif
    }
}
extern "C" void ff_project_residual_launch(void* stream, void* a, void* b, void* w, void* t, void* r,
                                           void* y, uint32_t n, uint32_t k, uint32_t h, uint32_t grid,
                                           uint32_t pitch) {
    ff_project_residual<<<grid, nullptr, stream>>>((uint8_t*)a, (uint8_t*)b, (uint8_t*)w, (uint8_t*)t,
                                                   (uint8_t*)r, (uint8_t*)y, n, k, h, grid, pitch);
}
