// Two independent activations feed the value and gate projections.
// Each vector core consumes half a tile and commits the residual once.
using namespace AscendC;
namespace ffdual {
using BF = bfloat16_t;
constexpr uint32_t B = ffproj::B;
constexpr uint16_t Ready = 12, Done = 13, Normalized = 14;
// Only full rows support the optional normalization. Both output heads
// use the same packed value and gate weights as the unfused operation.
// A narrow projection can read the normalized output three tiles later.
// Credit for its read is separate from the incoming scratch-ring credit.
#ifdef SPLIT_CORE_CUBE
template <uint32_t M, uint32_t N, uint32_t S, bool Project = false> class Producer {
    static constexpr uint32_t L = M * N;
    TPipe pipe;
    TQue<QuePosition::A1, 1> qa1;
    TQue<QuePosition::B1, 1> qb1;
    TQue<QuePosition::A2, 1> qa2;
    TQue<QuePosition::B2, 1> qb2;
    TQue<QuePosition::CO1, 1> qc;
    GlobalTensor<BF> x, x2, weight, tmp, normalized, projw, projected;
    TQue<QuePosition::A2, 1> qa2n;
    TQue<QuePosition::B1, 1> narrow;
    __aicore__ inline void project(LocalTensor<BF> w, uint32_t i, uint32_t n) {
        const uint32_t rows = n - i < M ? n - i : M;
        auto v = qa1.AllocTensor<BF>();
        CrossCoreWaitFlag(Normalized);
        DataCopy(v, normalized[i * N], Nd2NzParams{1, (uint16_t)rows, N, 0, N, M, 1, 0});
        qa1.EnQue(v);
        auto y = qa1.DeQue<BF>();
        auto c = qc.AllocTensor<float>();
        ffproj::product<M, 16, N>(qa2n, qb2, y, w, c, N);
        qa1.FreeTensor(y);
        qc.EnQue(c);
        auto out = qc.DeQue<float>();
        FixpipeParamsV220 par{16, (uint16_t)rows, M, 16, false};
        par.quantPre = QuantMode_t::F322BF16;
        Fixpipe<BF, float, CFG_ROW_MAJOR>(projected[i * 16], out, par);
        qc.FreeTensor(out);
    }

  public:
    __aicore__ inline void run(GM_ADDR xi, GM_ADDR gate, GM_ADDR wi, GM_ADDR ti, uint32_t n, uint32_t k,
                               uint32_t h, uint32_t grid, uint32_t pitch, GM_ADDR z = nullptr,
                               GM_ADDR pw = nullptr, GM_ADDR pv = nullptr) {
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
        constexpr uint32_t delay = B;
        LocalTensor<BF> W;
        if constexpr (Project) {
            static_assert(M == 48 && (N == 256 || N == 320));
            normalized.SetGlobalBuffer((__gm__ BF*)z, n * N);
            projw.SetGlobalBuffer((__gm__ BF*)pw, N * 16);
            projected.SetGlobalBuffer((__gm__ BF*)pv, n * 16);
            pipe.InitBuffer(qa2n, 1, M * N * 2);
            pipe.InitBuffer(narrow, 1, N * 16 * 2);
            auto nw = narrow.AllocTensor<BF>();
            DataCopy(nw, projw, Nd2NzParams{1, 16, N, 0, N, 16, 1, 0});
            narrow.EnQue(nw);
            W = narrow.DeQue<BF>();
        }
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
                if constexpr (Project) {
                    if (seq >= delay)
                        project(W, (r - delay) * M, n);
                }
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
            if constexpr (Project) {
                for (uint32_t r = work.end - work.begin < delay ? work.begin : work.end - delay;
                     r < work.end; r++)
                    project(W, r * M, n);
            }
        }
        if constexpr (Project)
            narrow.FreeTensor(W);
    }
};
#endif
#ifdef SPLIT_CORE_VEC
template <uint32_t M, uint32_t N, bool Normalize = false, bool Project = false> class Consumer {
    static constexpr uint32_t L = M * N, H = M / 2, V = H * N;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in;
    TQue<QuePosition::VECOUT, 1> out;
    TBuf<QuePosition::VECCALC> temp;
    GlobalTensor<BF> src, dst, res, norm, g, bias;

  public:
    __aicore__ inline void run(GM_ADDR ti, GM_ADDR ri, GM_ADDR yi, uint32_t n, uint32_t h, uint32_t grid,
                               GM_ADDR ga = nullptr, GM_ADDR be = nullptr, GM_ADDR dest = nullptr,
                               float eps = 0) {
        const uint32_t id = GetBlockIdx() / 2, sub = GetBlockIdx() % 2, blocks = (n + M - 1) / M,
                       groups = (h + N - 1) / N;
        const uint32_t first = blocks * groups * id / grid, last = blocks * groups * (id + 1) / grid;
        src.SetGlobalBuffer((__gm__ BF*)ti + id * B * L * 2, B * L * 2);
        res.SetGlobalBuffer((__gm__ BF*)ri, n * h);
        dst.SetGlobalBuffer((__gm__ BF*)yi, n * h);
        pipe.InitBuffer(in, 2, 3 * V * 2);
        pipe.InitBuffer(out, 2, V * 2);
        static_assert(!Normalize || (M == 48 && (N == 256 || N == 320)));
        static_assert(!Project || Normalize);
        pipe.InitBuffer(temp, (2 * V + (Normalize ? V / 8 + 9 * H + 2 * N : 0)) * sizeof(float));
        if constexpr (Normalize) {
            norm.SetGlobalBuffer((__gm__ BF*)dest, n * h);
            g.SetGlobalBuffer((__gm__ BF*)ga, N);
            bias.SetGlobalBuffer((__gm__ BF*)be, N);
        }
        auto u = temp.Get<float>();
        auto v = u[V];
        LocalTensor<float> part, scalar, expanded, weight, shift;
        if constexpr (Normalize) {
            part = v[V];
            scalar = part[V / 8];
            expanded = scalar[H];
            weight = expanded[H * 8];
            shift = weight[N];
            auto ab = in.AllocTensor<BF>();
            DataCopy(ab, g, N);
            DataCopy(ab[N], bias, N);
            in.EnQue(ab);
            auto t = in.DeQue<BF>();
            Cast(weight, t, RoundMode::CAST_NONE, 2 * N);
            in.FreeTensor(t);
        }
        constexpr uint8_t stride = N / 8;
        BinaryRepeatParams rowwise{1, 1, 0, stride, stride, 1};
        BinaryRepeatParams col{1, 1, 1, stride, stride, 0};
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
            // The next normalization sees exactly the stored BF16 sum.
            if constexpr (Normalize)
                Cast(u, z, RoundMode::CAST_NONE, V);
            in.FreeTensor(data);
            out.EnQue(z);
            auto y = out.DeQue<BF>();
            if (rows)
                DataCopy(dst[row * h + chan], y,
                         DataCopyParams{(uint16_t)rows, (uint16_t)(take / 16),
                                        (uint16_t)((N - take) / 16), (uint16_t)((h - take) / 16)});
            out.FreeTensor(y);
            if constexpr (Normalize) {
                // All reductions stay inside one row. The last tile also
                // sends a completion flag from an empty vector lane.
                BlockReduceSum(part, u, V / 64, 64, 1, 1, 8);
                WholeReduceSum(scalar, part, N / 8, H, 1, 1, N / 64);
                Muls(scalar, scalar, 1.f / N, H);
                Brcb(expanded, scalar, H / 8, BrcbRepeatParams{1, 8});
#pragma unroll
                for (uint32_t j = 0; j < N; j += 64)
                    Sub(u[j], u[j], expanded, 64, H, rowwise);
                Mul(v, u, u, V);
                BlockReduceSum(part, v, V / 64, 64, 1, 1, 8);
                WholeReduceSum(scalar, part, N / 8, H, 1, 1, N / 64);
                Muls(scalar, scalar, 1.f / N, H);
                Adds(scalar, scalar, eps, H);
                Sqrt(scalar, scalar, H);
                Duplicate(part, 1.f, H);
                Div(scalar, part, scalar, H);
                Brcb(expanded, scalar, H / 8, BrcbRepeatParams{1, 8});
#pragma unroll
                for (uint32_t j = 0; j < N; j += 64) {
                    Mul(u[j], u[j], expanded, 64, H, rowwise);
                    Mul(u[j], u[j], weight[j], 64, H, col);
                    Add(u[j], u[j], shift[j], 64, H, col);
                }
                auto zz = out.AllocTensor<BF>();
                Cast(zz, u, RoundMode::CAST_RINT, V);
                out.EnQue(zz);
                auto yy = out.DeQue<BF>();
                if (rows)
                    DataCopy(norm[row * N], yy, rows * N);
                out.FreeTensor(yy);
                if constexpr (Project)
                    CrossCoreSetFlag<2, PIPE_MTE3>(Normalized);
            }
        }
    }
};
#endif

template <uint32_t M, uint32_t N, uint32_t Step>
__aicore__ inline void residual(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR t, GM_ADDR r, GM_ADDR y,
                                uint32_t n, uint32_t k, uint32_t h, uint32_t grid, uint32_t pitch) {
#ifdef SPLIT_CORE_CUBE
    Producer<M, N, Step>().run(a, b, w, t, n, k, h, grid, pitch);
#elif defined(SPLIT_CORE_VEC)
    Consumer<M, N>().run(t, r, y, n, h, grid);
#endif
}

template <uint32_t K, bool Project>
__aicore__ inline void finish(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR t, GM_ADDR r, GM_ADDR y, GM_ADDR g,
                              GM_ADDR offset, GM_ADDR z, GM_ADDR pw, GM_ADDR pv, uint32_t n,
                              uint32_t grid, float eps) {
#ifdef SPLIT_CORE_CUBE
    Producer<48, K, K == 256 ? 64 : 32, Project>().run(a, b, w, t, n, K, K, grid, 0, z, pw, pv);
#elif defined(SPLIT_CORE_VEC)
    Consumer<48, K, true, Project>().run(t, r, y, n, K, grid, g, offset, z, eps);
#endif
}

} // namespace ffdual

extern "C" __global__ __aicore__ void ff_project_residual(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR t,
                                                          GM_ADDR r, GM_ADDR y, uint32_t n, uint32_t k,
                                                          uint32_t h, uint32_t grid, uint32_t pitch,
                                                          uint32_t row_tiles) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    // Wider tiles reduce rereads of both inputs once the row count
    // outgrows cache. Preserve band boundaries for reordered products.
    if (row_tiles && !pitch && k == h && k == 256 && n >= 131072)
        ffdual::residual<64, 256, 64>(a, b, w, t, r, y, n, k, h, grid, pitch);
    else if (row_tiles && !pitch && k == h && k == 320 && n >= 65536)
        ffdual::residual<48, 320, 32>(a, b, w, t, r, y, n, k, h, grid, pitch);
    else if (row_tiles && !pitch && k == 448 && h == 448)
        ffdual::residual<64, 224, 64>(a, b, w, t, r, y, n, k, h, grid, pitch);
    else if (k == 320 && h == 320 && n >= 98304)
        ffdual::residual<64, 160, 64>(a, b, w, t, r, y, n, k, h, grid, pitch);
    else
        ffdual::residual<128, 128, 128>(a, b, w, t, r, y, n, k, h, grid, pitch);
}

extern "C" void ff_project_residual_launch(void* stream, void* a, void* b, void* w, void* t, void* r,
                                           void* y, uint32_t n, uint32_t k, uint32_t h, uint32_t grid,
                                           uint32_t pitch, uint32_t row_tiles) {
    ff_project_residual<<<grid, nullptr, stream>>>((uint8_t*)a, (uint8_t*)b, (uint8_t*)w, (uint8_t*)t,
                                                   (uint8_t*)r, (uint8_t*)y, n, k, h, grid, pitch,
                                                   row_tiles);
}

extern "C" __global__ __aicore__ void
ff_project_residual_norm(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR t, GM_ADDR r, GM_ADDR y, GM_ADDR g,
                         GM_ADDR offset, GM_ADDR z, GM_ADDR pw, GM_ADDR pv, uint32_t n, uint32_t k,
                         uint32_t grid, float eps, uint32_t project) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (k == 256) {
        if (project)
            ffdual::finish<256, true>(a, b, w, t, r, y, g, offset, z, pw, pv, n, grid, eps);
        else
            ffdual::finish<256, false>(a, b, w, t, r, y, g, offset, z, pw, pv, n, grid, eps);
    } else if (k == 320) {
        if (project)
            ffdual::finish<320, true>(a, b, w, t, r, y, g, offset, z, pw, pv, n, grid, eps);
        else
            ffdual::finish<320, false>(a, b, w, t, r, y, g, offset, z, pw, pv, n, grid, eps);
    }
}
extern "C" void ff_project_residual_norm_launch(void* stream, void* a, void* b, void* w, void* t, void* r,
                                                void* y, void* g, void* offset, void* z, void* pw,
                                                void* pv, uint32_t n, uint32_t k, uint32_t grid,
                                                float eps, uint32_t project) {
    ff_project_residual_norm<<<grid, nullptr, stream>>>(
        (uint8_t*)a, (uint8_t*)b, (uint8_t*)w, (uint8_t*)t, (uint8_t*)r, (uint8_t*)y, (uint8_t*)g,
        (uint8_t*)offset, (uint8_t*)z, (uint8_t*)pw, (uint8_t*)pv, n, k, grid, eps, project);
}
