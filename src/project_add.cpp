// Project the last axis and add a residual, optionally transposing the output.
using namespace AscendC;
namespace ffsum {
using ffproj::B;
using ffproj::BF;
// Long K cannot keep all the weights resident in L1. Double buffer
// slices of both operands and accumulate into one FP32 tile in L0C.
#ifdef SPLIT_CORE_CUBE
template <uint32_t M, uint32_t N, uint32_t S, uint32_t depth> class StreamedProjection {
    TPipe pipe;
    TQue<QuePosition::A1, 1> qa;
    TQue<QuePosition::B1, 1> qw;
    TQue<QuePosition::A2, 1> qa2;
    TQue<QuePosition::B2, 1> qb2;
    TQue<QuePosition::CO1, 1> qc;
    GlobalTensor<BF> x, weight, tmp;

  public:
    __aicore__ inline void run(GM_ADDR xi, GM_ADDR wi, GM_ADDR ti, uint32_t n, uint32_t k, uint32_t h,
                               uint32_t grid, uint32_t strip) {
        constexpr uint32_t L = M * N;
        const uint32_t id = GetBlockIdx(), blocks = (n + M - 1) / M, groups = (h + N - 1) / N;
        ffproj::Schedule work;
        work.init(blocks, groups, grid, id, strip);
        x.SetGlobalBuffer((__gm__ BF*)xi, n * k);
        weight.SetGlobalBuffer((__gm__ BF*)wi, groups * N * k);
        tmp.SetGlobalBuffer((__gm__ BF*)ti + id * B * L, B * L);
        pipe.InitBuffer(qa, 2, M * depth * 2);
        pipe.InitBuffer(qw, 2, N * depth * 2);
        pipe.InitBuffer(qa2, 2, M * S * 2);
        pipe.InitBuffer(qb2, 2, N * S * 2);
        pipe.InitBuffer(qc, 1, L * 4);
        uint32_t seq = 0;
        while (work.next()) {
            const uint32_t group = work.group;
            for (uint32_t tile = work.begin; tile < work.end; ++tile, ++seq) {
                const uint32_t row = tile * M;
                const uint32_t take = n - row < M ? n - row : M;
                auto c = qc.AllocTensor<float>();
                for (uint32_t off = 0; off < k; off += depth) {
                    const uint32_t d = k - off < depth ? k - off : depth;
                    auto a1 = qa.AllocTensor<BF>();
                    auto b1 = qw.AllocTensor<BF>();
                    DataCopy(a1, x[row * k + off],
                             Nd2NzParams{1, (uint16_t)take, (uint16_t)d, 0, (uint16_t)k, M, 1, 0});
                    DataCopy(b1, weight[group * N * k + off],
                             Nd2NzParams{1, N, (uint16_t)d, 0, (uint16_t)k, N, 1, 0});
                    qa.EnQue(a1);
                    qw.EnQue(b1);
                    auto a = qa.DeQue<BF>();
                    auto w = qw.DeQue<BF>();
                    ffproj::product<M, N, S>(qa2, qb2, a, w, c, d, off == 0);
                    qa.FreeTensor(a);
                    qw.FreeTensor(w);
                }
                qc.EnQue(c);
                auto z = qc.DeQue<float>();
                FixpipeParamsV220 par{N, M, M, N, false};
                par.quantPre = QuantMode_t::F322BF16;
                if (seq >= B)
                    CrossCoreWaitFlag(ffproj::EMPTY);
                Fixpipe<BF, float, CFG_ROW_MAJOR>(tmp[(seq % B) * L], z, par);
                CrossCoreSetFlag<2, PIPE_FIX>(ffproj::READY);
                qc.FreeTensor(z);
            }
        }
    }
};
#endif

#ifdef SPLIT_CORE_VEC
template <uint32_t M, uint32_t N, bool linear = false> class Consumer {
    // Limit each vector transfer to 8192 elements. A full 128x256
    // projection therefore consumes two pieces per vector subcore.
    static constexpr uint32_t pieces = M * N > 16384 ? 2 : 1;
    static constexpr uint32_t H = M / (2 * pieces), V = H * N, L = M * N;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in;
    TQue<QuePosition::VECOUT, 1> out;
    TBuf<QuePosition::VECCALC> tmp;
    GlobalTensor<BF> source, residual, dest;

  public:
    __aicore__ inline void run(GM_ADDR ti, GM_ADDR ri, GM_ADDR yi, uint32_t a, uint32_t b, uint32_t h,
                               uint32_t grid, uint32_t strip) {
        const uint32_t id = GetBlockIdx() / 2, lane = GetBlockIdx() % 2;
        const uint32_t n = a * b, blocks = (n + M - 1) / M, groups = (h + N - 1) / N;
        ffproj::Schedule s;
        s.init(blocks, groups, grid, id, strip);
        const uint32_t total = s.size();
        source.SetGlobalBuffer((__gm__ BF*)ti + id * B * L, B * L);
        residual.SetGlobalBuffer((__gm__ BF*)ri, n * h);
        dest.SetGlobalBuffer((__gm__ BF*)yi, n * h);
        pipe.InitBuffer(in, 2, 4 * V);
        pipe.InitBuffer(out, 2, 2 * V);
        pipe.InitBuffer(tmp, 8 * V);
        auto u = tmp.Get<float>();
        auto v = u[V];
        uint32_t seq = 0;
        while (s.next()) {
            const uint32_t ch = s.group * N, width = h - ch < N ? h - ch : N;
            for (uint32_t tile = s.begin; tile < s.end; ++tile, ++seq) {
                for (uint32_t part = 0; part < pieces; ++part) {
                    const uint32_t section = lane * pieces + part;
                    uint32_t r = tile * M + section * H;
                    uint32_t rows = r >= n ? 0 : n - r < H ? n - r : H;
                    auto x = in.AllocTensor<BF>();
                    if (rows)
                        DataCopy(x, residual[r * h + ch],
                                 DataCopyParams{(uint16_t)rows, (uint16_t)(width / 16),
                                                (uint16_t)((h - width) / 16),
                                                (uint16_t)((N - width) / 16)});
                    if (part == 0)
                        CrossCoreWaitFlag(ffproj::READY);
                    DataCopy(x[V], source[(seq % B) * L + section * V], V);
                    if (part + 1 == pieces && seq + B < total)
                        CrossCoreSetFlag<2, PIPE_MTE2>(ffproj::EMPTY);
                    in.EnQue(x);
                    auto f = in.DeQue<BF>();
                    auto z = out.AllocTensor<BF>();
                    Cast(u, f, RoundMode::CAST_NONE, V);
                    Cast(v, f[V], RoundMode::CAST_NONE, V);
                    Add(u, u, v, V);
                    Cast(z, u, RoundMode::CAST_RINT, V);
                    in.FreeTensor(f);
                    out.EnQue(z);
                    auto y = out.DeQue<BF>();
                    if constexpr (linear) {
                        if (rows)
                            DataCopy(dest[r * h + ch], y,
                                     DataCopyParams{(uint16_t)rows, N / 16, 0, (uint16_t)((h - N) / 16)});
                    } else
                        for (uint32_t j = 0; j < rows;) {
                            uint32_t i = (r + j) / b, k = (r + j) % b;
                            uint32_t take = rows - j < b - k ? rows - j : b - k;
                            DataCopy(dest[(k * a + i) * h + ch], y[j * N],
                                     DataCopyParams{(uint16_t)take, (uint16_t)(width / 16),
                                                    (uint16_t)((N - width) / 16),
                                                    (uint16_t)((a * h - width) / 16)});
                            j += take;
                        }
                    out.FreeTensor(y);
                }
            }
        }
    }
};
#endif
constexpr uint32_t M = 64, N = ffproj::N;
} // namespace ffsum
extern "C" __global__ __aicore__ void ff_project_add_transpose(GM_ADDR x, GM_ADDR w, GM_ADDR t, GM_ADDR r,
                                                               GM_ADDR y, uint32_t a, uint32_t b,
                                                               uint32_t k, uint32_t h, uint32_t grid) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef SPLIT_CORE_CUBE
    ffproj::Producer<ffsum::M, false> op;
    op.run(x, w, t, 1, a * b, k, (h + ffsum::N - 1) / ffsum::N, grid);
#elif defined(SPLIT_CORE_VEC)
    ffsum::Consumer<ffsum::M, ffsum::N> op;
    op.run(t, r, y, a, b, h, grid, 0);
#endif
}
extern "C" void ff_project_add_transpose_launch(void* stream, void* x, void* w, void* t, void* r, void* y,
                                                uint32_t a, uint32_t b, uint32_t k, uint32_t h,
                                                uint32_t grid) {
    ff_project_add_transpose<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)w, (uint8_t*)t,
                                                        (uint8_t*)r, (uint8_t*)y, a, b, k, h, grid);
}

extern "C" __global__ __aicore__ void ff_project_add(GM_ADDR x, GM_ADDR w, GM_ADDR t, GM_ADDR r,
                                                     GM_ADDR y, uint32_t n, uint32_t k, uint32_t h,
                                                     uint32_t grid) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef SPLIT_CORE_CUBE
    ffsum::StreamedProjection<128, 256, 64, 256> op;
    op.run(x, w, t, n, k, h, grid, 0);
#elif defined(SPLIT_CORE_VEC)
    ffsum::Consumer<128, 256, true> op;
    op.run(t, r, y, 1, n, h, grid, 0);
#endif
}
extern "C" void ff_project_add_launch(void* stream, void* x, void* w, void* t, void* r, void* y,
                                      uint32_t n, uint32_t k, uint32_t h, uint32_t grid) {
    ff_project_add<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)w, (uint8_t*)t, (uint8_t*)r,
                                              (uint8_t*)y, n, k, h, grid);
}
