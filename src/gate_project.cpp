// Head-major gating -> dense projection -> residual add and optional transpose.
// Keep each intermediate in a disjoint per-core ring. The two vector lanes
// exchange rows with the matrix unit and may consume them at different rates.
// No global tensor of shape [batch,valid,input_channels] is needed.
using namespace AscendC;
namespace ffgateproj {
using BF = bfloat16_t;
constexpr uint32_t R = 3, T = 8192;
constexpr uint16_t Pre = 8, Post = 9;

#ifdef SPLIT_CORE_CUBE
template <uint32_t M, uint32_t N, uint32_t Step, bool Alternate = false, bool Project = false>
class Gemm {
    TPipe pipe;
    TQue<QuePosition::A1, 1> qa;
    TQue<QuePosition::B1, 1> qb, tail;
    TQue<QuePosition::A2, 1> qa2;
    TQue<QuePosition::B2, 1> qb2;
    TQue<QuePosition::CO1, 1> qc;
    GlobalTensor<BF> source;
    GlobalTensor<BF> weights, extra, projection;
    TQue<QuePosition::A2, 1> qa2n;
    __aicore__ inline void narrow(LocalTensor<BF> wt, uint32_t id, uint32_t pos, uint32_t nr, uint32_t k,
                                  uint32_t batch, uint32_t s, bool transpose) {
        // The second half of this ring slot now holds normalized BF16
        // values. Consume it before writing the new main projection.
        uint32_t slot = id * M * (2 * k) + M * k;
        auto buf = qa.AllocTensor<BF>();
        DataCopy(buf, source[slot], Nd2NzParams{1, (uint16_t)nr, (uint16_t)k, 0, (uint16_t)k, M, 1, 0});
        qa.EnQue(buf);
        auto act = qa.DeQue<BF>();
        auto co = qc.AllocTensor<float>();
        // Keep this short projection in one full-depth matrix product.
        // Split its rows at width 512 to fit alongside the main L0A tiles.
        constexpr uint32_t Height = Alternate ? 32 : M;
        for (uint32_t row = 0; row < M; row += Height) {
            auto a2 = qa2n.AllocTensor<BF>();
            auto b2 = qb2.AllocTensor<BF>();
#pragma unroll
            for (uint32_t i = 0; i < Height; i += 16)
                LoadData(a2[i * k], act[(i + row) * 16],
                         LoadData2DParams{0, (uint8_t)(k / 16), M / 16, 0, 0, false, 0});
            LoadData(b2, wt, LoadData2DParams{0, (uint8_t)(k / 16), 1, 0, 0, false, 0});
            qa2n.EnQue(a2);
            qb2.EnQue(b2);
            auto la = qa2n.DeQue<BF>();
            auto lb = qb2.DeQue<BF>();
            MmadParams p;
            p.m = Height;
            p.n = 16;
            p.k = k;
            p.cmatrixInitVal = true;
            Mmad(co[row * 16], la, lb, p);
            qa2n.FreeTensor(la);
            qb2.FreeTensor(lb);
        }
        qa.FreeTensor(act);
        qc.EnQue(co);
        auto z = qc.DeQue<float>();
        for (uint32_t j = 0; j < nr;) {
            const uint32_t b = (pos + j) / s, t = (pos + j) % s, take = nr - j < s - t ? nr - j : s - t;
            FixpipeParamsV220 cfg{16, (uint16_t)take, M, transpose ? batch * 16 : 16, false};
            cfg.quantPre = QuantMode_t::F322BF16;
            Fixpipe<BF, float, CFG_ROW_MAJOR>(projection[(transpose ? t * batch + b : pos + j) * 16],
                                              z[j * 16], cfg);
            j += take;
        }
        qc.FreeTensor(z);
    }

  public:
    __aicore__ inline void run(GM_ADDR w, GM_ADDR t, uint32_t batch, uint32_t s, uint32_t k, uint32_t h,
                               uint32_t grid, uint32_t pitch, GM_ADDR pw = nullptr, GM_ADDR py = nullptr,
                               bool transpose = false) {
        const uint32_t rows = batch * s, total = (rows + M - 1) / M, id = GetBlockIdx(), col = h / N;
        const uint32_t area = M * (k + h);
        source.SetGlobalBuffer((__gm__ BF*)t + id * R * area, R * area);
        weights.SetGlobalBuffer((__gm__ BF*)w, h * k);
        pipe.InitBuffer(qa, Project && Alternate ? 1 : 2, 2 * M * k);
        if constexpr (Project) {
            projection.SetGlobalBuffer((__gm__ BF*)py, batch * s * 16);
            extra.SetGlobalBuffer((__gm__ BF*)pw, k * 16);
            pipe.InitBuffer(qa2n, 1, 2 * (Alternate ? 32 : M) * k);
        }
        // For a 512 x 512 weight the full matrix alone would occupy all
        // of L1. Pin two column tiles and alternate the two remaining tiles.
        // Starting each row strip with the last tile of the preceding strip
        // requires only one new tile per iteration.
        const uint32_t keep = Alternate ? 2 : col;
        pipe.InitBuffer(qb, 1, 2 * (keep * N + (Project ? 16 : 0)) * k);
        if constexpr (Alternate)
            pipe.InitBuffer(tail, 1, 2 * N * k);
        pipe.InitBuffer(qa2, 2, 2 * M * Step);
        pipe.InitBuffer(qb2, 2, 2 * N * Step);
        pipe.InitBuffer(qc, 2, 4 * M * N);
        Nd2NzParams par{1, N, (uint16_t)k, 0, (uint16_t)k, N, 1, 0};
        auto fixed = qb.AllocTensor<BF>();
        for (uint32_t j = 0; j < keep; j++)
            DataCopy(fixed[j * N * k], weights[j * N * k], par);
        if constexpr (Project)
            DataCopy(fixed[keep * N * k], extra,
                     Nd2NzParams{1, 16, (uint16_t)k, 0, (uint16_t)k, 16, 1, 0});
        qb.EnQue(fixed);
        auto loaded = qb.DeQue<BF>();
        LocalTensor<BF> pending;
        if constexpr (Alternate) {
            auto dyn = tail.AllocTensor<BF>();
            DataCopy(dyn, weights[2 * N * k], par);
            tail.EnQue(dyn);
            pending = tail.DeQue<BF>();
        }
        const uint32_t count = (total + grid - 1 - id) / grid;
        for (uint32_t seq = 0, tile = id; seq < count + (Project ? R : 0); ++seq, tile += grid) {
            if constexpr (Project) {
                // The same credit acknowledges the previous normalized
                // output and the current gated input. Drain short waves too.
                if (seq >= R || seq < count)
                    CrossCoreWaitFlag(Pre);
                if (seq >= R) {
                    const uint32_t prev = (tile - R * grid) * M;
                    narrow(loaded[keep * N * k], seq % R, prev, rows - prev < M ? rows - prev : M, k,
                           batch, s, transpose);
                }
                if (seq >= count)
                    continue;
            }
            const uint32_t slot = (seq % R) * area;
            const uint32_t pos = tile * M, nr = rows - pos < M ? rows - pos : M;
            const uint32_t band = ffproj::reduction(pos, pitch, k);
            auto in = qa.AllocTensor<BF>();
            if constexpr (!Project)
                CrossCoreWaitFlag(Pre);
            // Copy each head straight to the matrix operand. The NZ
            // matrix stride concatenates heads along K without a GM transpose.
            DataCopy(in, source[slot],
                     Nd2NzParams{(uint16_t)(k / 32), (uint16_t)nr, 32, M * 32, 32, M, 1, M * 32});
            qa.EnQue(in);
            auto a = qa.DeQue<BF>();
            for (uint32_t index = 0; index < col; ++index) {
                uint32_t j = !Alternate   ? index
                             : index == 0 ? 2 + (seq & 1)
                             : index == 3 ? 3 - (seq & 1)
                                          : index - 1;
                auto c = qc.AllocTensor<float>();
                if (Alternate && index == 0) {
                    ffproj::product<M, N, Step>(qa2, qb2, a, pending, c, k, true, false, band);
                    tail.FreeTensor(pending);
                    auto nx = tail.AllocTensor<BF>();
                    DataCopy(nx, weights[(3 - (seq & 1)) * N * k], par);
                    tail.EnQue(nx);
                } else if (Alternate && index == 3) {
                    pending = tail.DeQue<BF>();
                    ffproj::product<M, N, Step>(qa2, qb2, a, pending, c, k, true, false, band);
                } else {
                    ffproj::product<M, N, Step>(qa2, qb2, a, loaded[j * N * k], c, k, true, false, band);
                }
                qc.EnQue(c);
                auto out = qc.DeQue<float>();
                FixpipeParamsV220 cfg{N, (uint16_t)nr, M, h, false};
                cfg.quantPre = QuantMode_t::F322BF16;
                Fixpipe<BF, float, CFG_ROW_MAJOR>(source[slot + M * k + j * N], out, cfg);
                qc.FreeTensor(out);
            }
            qa.FreeTensor(a);
            CrossCoreSetFlag<2, PIPE_FIX>(Post);
        }
        qb.FreeTensor(loaded);
        if constexpr (Alternate)
            tail.FreeTensor(pending);
    }
};
#endif
#ifdef SPLIT_CORE_VEC
template <uint32_t M, uint32_t Pieces = 1, uint32_t Width = 0, bool Project = false> class Gate {
    static constexpr uint32_t H = M / (2 * Pieces);
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> input;
    TQue<QuePosition::VECOUT, 1> output;
    TBuf<QuePosition::VECCALC> scratch;
    GlobalTensor<BF> act, gate, res, tmp, out, normalized;
    static constexpr uint32_t Aligned = 32, C = 512;
    static_assert(H <= Aligned && (!Project || Width != 0));
    float eps, inv;
    LocalTensor<float> u, v;
    uint32_t id, lane, batch, s, p, k, h, grid, mode;
    __aicore__ inline void produce(uint32_t i, uint32_t slot) {
        for (uint32_t step = 0; step < Pieces; ++step) {
            const uint32_t section = step * 2 + lane;
            const uint32_t tile = id + i * grid, row = tile * M + section * H;
            const uint32_t len = row >= batch * s ? 0 : batch * s - row < H ? batch * s - row : H;
            if (len) {
                auto x = input.AllocTensor<BF>();
                uint32_t head = k / 32;
                // The input has a separate, possibly padded sequence per batch
                // item. A tile may intersect more than one of these sequences.
                for (uint32_t j = 0; j < len;) {
                    const uint32_t b = (row + j) / s, pos = (row + j) % s,
                                   take = len - j < s - pos ? len - j : s - pos;
                    const uint32_t off = (b * head * p + pos) * 32;
                    DataCopyParams par{(uint16_t)head, (uint16_t)(take * 2), (uint16_t)((p - take) * 2),
                                       (uint16_t)((len - take) * 2)};
                    DataCopy(x[j * 32], act[off], par);
                    DataCopy(x[T + j * 32], gate[off], par);
                    j += take;
                }
                input.EnQue(x);
                auto data = input.DeQue<BF>();
                auto z = output.AllocTensor<BF>();
                ffactivation::gate(z, data, data[T], u, v, len * k, mode & 1);
                input.FreeTensor(data);
                output.EnQue(z);
                auto y = output.DeQue<BF>();
                DataCopy(
                    tmp[slot + section * H * 32], y,
                    DataCopyParams{(uint16_t)head, (uint16_t)(len * 2), 0, (uint16_t)((M - len) * 2)});
                output.FreeTensor(y);
            }
        }
        CrossCoreSetFlag<2, PIPE_MTE3>(Pre);
    }
    __aicore__ inline void store(GlobalTensor<BF> dest, LocalTensor<BF> y, uint32_t row, uint32_t len) {
        if (mode & 2) {
            for (uint32_t j = 0; j < len;) {
                const uint32_t b = (row + j) / s, pos = (row + j) % s,
                               take = len - j < s - pos ? len - j : s - pos;
                DataCopy(dest[(pos * batch + b) * h], y[j * h],
                         DataCopyParams{(uint16_t)take, (uint16_t)(h / 16), 0,
                                        (uint16_t)((batch - 1) * h / 16)});
                j += take;
            }
        } else
            DataCopy(dest[row * h], y, len * h);
    }
    __aicore__ inline void consume(uint32_t i, uint32_t slot) {
        for (uint32_t step = 0; step < Pieces; ++step) {
            const uint32_t section = step * 2 + lane;
            const uint32_t tile = id + i * grid, row = tile * M + section * H;
            const uint32_t len = row >= batch * s ? 0 : batch * s - row < H ? batch * s - row : H;
            if (!step)
                CrossCoreWaitFlag(Post);
            if (len) {
                uint32_t count = len * h;
                auto x = input.AllocTensor<BF>();
                DataCopy(x, res[row * h], count);
                DataCopy(x[T], tmp[slot + M * k + section * H * h], count);
                input.EnQue(x);
                auto data = input.DeQue<BF>();
                auto z = output.AllocTensor<BF>();
                Cast(u, data, RoundMode::CAST_NONE, count);
                Cast(v, data[T], RoundMode::CAST_NONE, count);
                Add(u, u, v, count);
                Cast(z, u, RoundMode::CAST_RINT, count);
                input.FreeTensor(data);
                // Preserve the BF16 residual boundary before computing moments.
                if constexpr (Width)
                    Cast(u, z, RoundMode::CAST_NONE, count);
                output.EnQue(z);
                auto y = output.DeQue<BF>();
                store(out, y, row, len);
                output.FreeTensor(y);
                if constexpr (Width) {
                    ffnorm::normalize_rows<T, Aligned, Width>(u, len, Width, eps, inv);
                    auto yn = output.AllocTensor<BF>();
                    Cast(yn, u, RoundMode::CAST_RINT, count);
                    output.EnQue(yn);
                    auto norm = output.DeQue<BF>();
                    if constexpr (Project)
                        DataCopy(tmp[slot + M * k + section * H * h], norm, count);
                    store(normalized, norm, row, len);
                    output.FreeTensor(norm);
                }
            }
        }
    }

  public:
    __aicore__ inline void run(GM_ADDR a, GM_ADDR g, GM_ADDR r, GM_ADDR t, GM_ADDR y, uint32_t batch_,
                               uint32_t s_, uint32_t p_, uint32_t k_, uint32_t h_, uint32_t grid_,
                               uint32_t mode_, GM_ADDR gamma_ = nullptr, GM_ADDR beta_ = nullptr,
                               GM_ADDR ny = nullptr, float eps_ = 0, float inv_ = 0) {
        id = GetBlockIdx() / 2;
        lane = GetBlockIdx() % 2;
        batch = batch_;
        s = s_;
        p = p_;
        k = k_;
        h = h_;
        grid = grid_;
        mode = mode_;
        const uint32_t blocks = (batch * s + M - 1) / M;
        uint32_t area = M * (k + h);
        uint32_t count = (blocks + grid - 1 - id) / grid;
        act.SetGlobalBuffer((__gm__ BF*)a, batch * k * p);
        gate.SetGlobalBuffer((__gm__ BF*)g, batch * k * p);
        res.SetGlobalBuffer((__gm__ BF*)r, batch * s * h);
        tmp.SetGlobalBuffer((__gm__ BF*)t + id * R * area, R * area);
        out.SetGlobalBuffer((__gm__ BF*)y, batch * s * h);
        pipe.InitBuffer(input, 2, T * 4);
        pipe.InitBuffer(output, 2, T * 2);
        pipe.InitBuffer(scratch, 8 * T + (Width ? 4 * (T / 8 + 9 * Aligned + 2 * C) : 0));
        u = scratch.Get<float>();
        v = u[T];
        if constexpr (Width) {
            eps = eps_;
            inv = inv_;
            GlobalTensor<BF> gamma, beta;
            gamma.SetGlobalBuffer((__gm__ BF*)gamma_, Width);
            beta.SetGlobalBuffer((__gm__ BF*)beta_, Width);
            normalized.SetGlobalBuffer((__gm__ BF*)ny, batch * s * Width);
            auto weight = v[T + T / 8 + 9 * Aligned];
            auto bias = weight[C];
            auto init = input.AllocTensor<BF>();
            DataCopy(init, gamma, Width);
            DataCopy(init[Width], beta, Width);
            input.EnQue(init);
            auto params = input.DeQue<BF>();
            Cast(weight, params, RoundMode::CAST_NONE, Width);
            Cast(bias, params[Width], RoundMode::CAST_NONE, Width);
            input.FreeTensor(params);
        }
        for (uint32_t i = 0; i < count + R; ++i) {
            if (i >= R)
                consume(i - R, (i % R) * area);
            if (i < count)
                produce(i, (i % R) * area);
            else if constexpr (Project) {
                if (i >= R)
                    CrossCoreSetFlag<2, PIPE_MTE3>(Pre);
            }
        }
    }
};
#endif
} // namespace ffgateproj
extern "C" __global__ __aicore__ void ff_gate_project_add(GM_ADDR a, GM_ADDR g, GM_ADDR w, GM_ADDR r,
                                                          GM_ADDR t, GM_ADDR y, uint32_t batch,
                                                          uint32_t s, uint32_t p, uint32_t k, uint32_t h,
                                                          uint32_t grid, uint32_t mode, uint32_t pitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef SPLIT_CORE_CUBE
    if (h == 512)
        ffgateproj::Gemm<64, 128, 128, true>().run(w, t, batch, s, k, h, grid, pitch);
    else if (h == 256 && k <= 256)
        ffgateproj::Gemm<64, 256, 64>().run(w, t, batch, s, k, h, grid, pitch);
    else if (h == 320 && k <= 320)
        ffgateproj::Gemm<48, 160, 64>().run(w, t, batch, s, k, h, grid, pitch);
    else if (h % 128 == 0)
        ffgateproj::Gemm<32, 128, 128>().run(w, t, batch, s, k, h, grid, pitch);
    else
        ffgateproj::Gemm<32, 64, 128>().run(w, t, batch, s, k, h, grid, pitch);
#elif defined(SPLIT_CORE_VEC)
    if (h == 512)
        ffgateproj::Gate<64, 2>().run(a, g, r, t, y, batch, s, p, k, h, grid, mode);
    else if (h == 256 && k <= 256)
        ffgateproj::Gate<64>().run(a, g, r, t, y, batch, s, p, k, h, grid, mode);
    else if (h == 320 && k <= 320)
        ffgateproj::Gate<48>().run(a, g, r, t, y, batch, s, p, k, h, grid, mode);
    else
        ffgateproj::Gate<32>().run(a, g, r, t, y, batch, s, p, k, h, grid, mode);
#endif
}
extern "C" void ff_gate_project_add_launch(void* stream, void* a, void* g, void* w, void* r, void* t,
                                           void* y, uint32_t batch, uint32_t s, uint32_t p, uint32_t k,
                                           uint32_t h, uint32_t grid, uint32_t mode, uint32_t pitch) {
    ff_gate_project_add<<<grid, nullptr, stream>>>((uint8_t*)a, (uint8_t*)g, (uint8_t*)w, (uint8_t*)r,
                                                   (uint8_t*)t, (uint8_t*)y, batch, s, p, k, h, grid,
                                                   mode, pitch);
}

namespace ffgateproj {
template <bool Project>
__aicore__ inline void run_norm(GM_ADDR a, GM_ADDR g, GM_ADDR w, GM_ADDR r, GM_ADDR t, GM_ADDR y,
                                GM_ADDR gamma, GM_ADDR beta, GM_ADDR z, GM_ADDR pw, GM_ADDR py,
                                uint32_t batch, uint32_t s, uint32_t p, uint32_t k, uint32_t grid,
                                uint32_t mode, uint32_t pitch, float eps, float inv) {
#ifdef SPLIT_CORE_CUBE
    if (k == 512)
        Gemm<64, 128, 128, true, Project>().run(w, t, batch, s, k, k, grid, pitch, pw, py, mode & 2);
    else if (k == 256)
        Gemm<64, 256, 64, false, Project>().run(w, t, batch, s, k, k, grid, pitch, pw, py, mode & 2);
    else
        Gemm<48, 160, 64, false, Project>().run(w, t, batch, s, k, k, grid, pitch, pw, py, mode & 2);
#elif defined(SPLIT_CORE_VEC)
    if (k == 512)
        Gate<64, 2, 512, Project>().run(a, g, r, t, y, batch, s, p, k, k, grid, mode, gamma, beta, z, eps,
                                        inv);
    else if (k == 256)
        Gate<64, 1, 256, Project>().run(a, g, r, t, y, batch, s, p, k, k, grid, mode, gamma, beta, z, eps,
                                        inv);
    else
        Gate<48, 1, 320, Project>().run(a, g, r, t, y, batch, s, p, k, k, grid, mode, gamma, beta, z, eps,
                                        inv);
#endif
}
} // namespace ffgateproj
extern "C" __global__ __aicore__ void
ff_gate_project_norm(GM_ADDR a, GM_ADDR g, GM_ADDR w, GM_ADDR r, GM_ADDR t, GM_ADDR y, GM_ADDR gamma,
                     GM_ADDR beta, GM_ADDR z, GM_ADDR pw, GM_ADDR py, uint32_t batch, uint32_t s,
                     uint32_t p, uint32_t k, uint32_t grid, uint32_t mode, uint32_t pitch, float eps,
                     float inv) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (mode & 4)
        ffgateproj::run_norm<true>(a, g, w, r, t, y, gamma, beta, z, pw, py, batch, s, p, k, grid, mode,
                                   pitch, eps, inv);
    else
        ffgateproj::run_norm<false>(a, g, w, r, t, y, gamma, beta, z, pw, py, batch, s, p, k, grid, mode,
                                    pitch, eps, inv);
}
extern "C" void ff_gate_project_norm_launch(void* stream, void* a, void* g, void* w, void* r, void* t,
                                            void* y, void* gamma, void* beta, void* z, void* pw, void* py,
                                            uint32_t batch, uint32_t s, uint32_t p, uint32_t k,
                                            uint32_t grid, uint32_t mode, uint32_t pitch, float eps,
                                            float inv) {
    ff_gate_project_norm<<<grid, nullptr, stream>>>(
        (uint8_t*)a, (uint8_t*)g, (uint8_t*)w, (uint8_t*)r, (uint8_t*)t, (uint8_t*)y, (uint8_t*)gamma,
        (uint8_t*)beta, (uint8_t*)z, (uint8_t*)pw, (uint8_t*)py, batch, s, p, k, grid, mode, pitch, eps,
        inv);
}
