// Scaled attention with an additive bias shared by every item in a batch.
// A Cube core alternates QK^T and PV. Two vector subcores each normalize
// complete rows. The GM scratch keeps a few row tiles per core, never B*H*S*S.
using namespace AscendC;
namespace ffbias {
using BF = bfloat16_t;
constexpr uint32_t Gap = 256;
constexpr uint16_t Ready = 10, Computed = 11, ResultReady = 12;
constexpr uint32_t Slots = 8;
enum class Fusion { None, Project, Gate };

// Skip complete padding-only query tiles. The normal prefetch schedule
// needs one more iteration than the ring depth to release the previous V.
template <uint32_t M> __aicore__ inline uint32_t query_tiles(uint32_t valid, uint32_t stages) {
    return (valid + M - 1) / M < stages + 1 ? stages + 1 : (valid + M - 1) / M;
}

// For the last incomplete wave split a head by rows when all cores can
// participate. All preceding waves visit complete heads. The Cube and both
// vector subcores derive their offsets from this same schedule.
struct Schedule {
    uint32_t full, rem, parts, stop, tiles;
    __aicore__ inline void init(uint32_t count, uint32_t grid, uint32_t rows) {
        tiles = rows;
        full = count / grid * grid;
        rem = count - full;
        parts = full && rem && grid % rem == 0 && rows >= grid / rem ? grid / rem : 1;
        stop = parts == 1 ? count : full + grid;
    }
    __aicore__ inline uint32_t index(uint32_t work) const {
        return parts > 1 && work >= full ? full + (work - full) % rem : work;
    }
    __aicore__ inline void range(uint32_t work, uint32_t& first, uint32_t& end) const {
        first = 0;
        end = tiles;
        if (parts > 1 && work >= full) {
            const auto piece = (work - full) / rem;
            first = tiles * piece / parts;
            end = tiles * (piece + 1) / parts;
        }
    }
};

#ifdef SPLIT_CORE_CUBE
// With 48-wide heads, a full K or V no longer fits L0B above 682 keys.
// Split the key axis, keep both partial products in FP32 and stream Q.
template <uint32_t M, uint32_t D, bool Split = false, bool Stripes = false, Fusion F = Fusion::None>
struct Dot {
    static constexpr bool Gated = F == Fusion::Gate;
    static_assert(!Gated || D == 48);
    static_assert(F != Fusion::Project || (Stripes && D == 32));
    // Split also partitions PV along K. Stripes partitions only the output
    // columns of QK. Two separate stores preserve the softmax row order.
    static constexpr uint32_t ScoreTiles = Stripes ? 2 : (Split ? 2 : 1);
    static constexpr uint32_t Chunks = Split || F == Fusion::Project ? 2 : 1;
    TPipe pipe;
    TQue<QuePosition::A1, 1> q1;
    TQue<QuePosition::B1, 1> kv1;
    TQue<QuePosition::A1, 1> prob;
    TQue<QuePosition::A2, 1> a;
    TQue<QuePosition::B2, 1> w;
    TQue<QuePosition::CO1, 1> c, result;
    // Use the same queues for 16-bit DMA. Interpret the operands according
    // to the requested type only at the matrix products and output store.
    GlobalTensor<BF> q, k, v, soft, out;
    GlobalTensor<half> score, halfOut;
    uint32_t heads, length, rowStep, n, emitted;
    // The vector store of P follows the load of the same score. The next
    // QK store in that slot follows the PV read. These two dependencies
    // allow the caller to share one bounded exchange buffer in both directions.
    __aicore__ inline void exchange(GM_ADDR s_, GM_ADDR p_, uint32_t id, uint32_t size) {
        soft.SetGlobalBuffer((__gm__ BF*)p_ + id * (size + Gap), size);
        score.SetGlobalBuffer((__gm__ half*)s_ + id * (size + Gap), size);
    }
    bool interleaved, fp16, separate;

    __aicore__ inline uint32_t offset(uint32_t bh) const {
        return interleaved ? ((bh / heads) * length * heads + bh % heads) * D : bh * length * D;
    }
    __aicore__ inline Nd2NzParams copy(uint32_t rows, uint32_t stride) const {
        return Nd2NzParams{1, (uint16_t)rows, D, 0, (uint16_t)rowStep, (uint16_t)stride, 1, 0};
    }

    __aicore__ inline void load(uint32_t bh) {
        const uint32_t span = n * D;
        const uint32_t start = offset(bh);
        LocalTensor<BF> x;
        if constexpr (!Split)
            x = q1.AllocTensor<BF>();
        auto u = kv1.AllocTensor<BF>();
        // Fill the tail first. All extra keys are masked by the bias and
        // their rows are never written. Align the NZ destination to 16 rows.
        const uint32_t base = length / 16 * 16;
        if (base < n) {
            auto extra = copy(n - base, n);
            if constexpr (!Split)
                DataCopy(x[base * 16], q[start], extra);
            DataCopy(u[base * 16], k[start], extra);
            DataCopy(u[span + base * 16], v[start], extra);
        }
        auto desc = copy(length, n);
        if constexpr (!Split)
            DataCopy(x, q[start], desc);
        DataCopy(u, k[start], desc);
        DataCopy(u[span], v[start], desc);
        if constexpr (!Split)
            q1.EnQue(x);
        kv1.EnQue(u);
    }

    __aicore__ inline void multiply(LocalTensor<float> dst, uint32_t inner, uint32_t width, bool useHalf,
                                    bool initialize) {
        auto x = a.DeQue<BF>();
        auto y = w.DeQue<BF>();
        MmadParams par;
        par.m = M;
        par.k = inner;
        par.n = width;
        par.cmatrixInitVal = initialize;
        if (useHalf)
            Mmad(dst, x.ReinterpretCast<half>(), y.ReinterpretCast<half>(), par);
        else
            Mmad(dst, x, y, par);
        a.FreeTensor(x);
        w.FreeTensor(y);
    }

    __aicore__ inline void values(LocalTensor<BF> uv, uint32_t bh, uint32_t row, uint32_t off) {
        auto& accum = separate ? result : c;
        auto r = prob.AllocTensor<BF>();
        CrossCoreWaitFlag(Computed);
        DataCopy(r, soft[off], Nd2NzParams{1, M, (uint16_t)n, 0, (uint16_t)n, M, 1, 0});
        prob.EnQue(r);
        auto R = prob.DeQue<BF>();
        auto d = accum.AllocTensor<float>();
        const uint32_t depth = n / Chunks;
#pragma unroll
        for (uint32_t part = 0; part < Chunks; part++) {
            uint32_t begin = part * depth;
            auto A = a.AllocTensor<BF>();
            auto W = w.AllocTensor<BF>();
            // Transpose V on its way into L0B. No transposed global copy.
#pragma unroll
            for (uint32_t col = 0; col < D; col += 16)
                LoadData(W[col * 16], uv[n * D + n * col + begin * 16],
                         LoadData2DParams{0, (uint8_t)(depth / 16), 1, 0, D / 16 - 1, true, 0});
#pragma unroll
            for (uint32_t j = 0; j < M; j += 16)
                LoadData(A[j * depth], R[j * 16 + begin * M],
                         LoadData2DParams{0, (uint8_t)(depth / 16), M / 16, 0, 0, false, 0});
            a.EnQue(A);
            w.EnQue(W);
            multiply(d, depth, D, true, part == 0);
        }
        prob.FreeTensor(R);
        accum.EnQue(d);
        auto z = accum.DeQue<float>();
        // The final tile can be completely outside the requested output.
        if (row < length) {
            const uint32_t count = length - row < M ? length - row : M;
            FixpipeParamsV220 cfg{D, (uint16_t)count, M, rowStep, false};
            uint32_t dest = Gated ? (emitted % Slots) * M * D : offset(bh) + row * rowStep;
            if (fp16) {
                cfg.quantPre = QuantMode_t::F322F16;
                Fixpipe<half, float, CFG_ROW_MAJOR>(halfOut[dest], z, cfg);
            } else {
                cfg.quantPre = QuantMode_t::F322BF16;
                Fixpipe<BF, float, CFG_ROW_MAJOR>(out[dest], z, cfg);
            }
        }
        accum.FreeTensor(z);
        if constexpr (Gated) {
            ++emitted;
            CrossCoreSetFlag<2, PIPE_FIX>(ResultReady);
        }
    }

    __aicore__ inline void write_scores(LocalTensor<float> d, uint32_t off, uint32_t width) {
        c.EnQue(d);
        auto z = c.DeQue<float>();
        FixpipeParamsV220 cfg{(uint16_t)width, M, M, n, false};
        cfg.quantPre = QuantMode_t::F322F16;
        Fixpipe<half, float, CFG_ROW_MAJOR>(score[off], z, cfg);
        c.FreeTensor(z);
    }

    __aicore__ inline void scores(LocalTensor<BF> X, LocalTensor<BF> U, uint32_t bh, uint32_t row,
                                  uint32_t off) {
        if constexpr (Split) {
            auto x = q1.AllocTensor<BF>();
            uint32_t count = row + M <= length || row >= length ? M : length - row;
            if (count < M)
                DataCopy(x, q[offset(bh)], copy(M, M));
            DataCopy(x, q[offset(bh) + (row >= length ? 0 : row) * rowStep], copy(count, M));
            q1.EnQue(x);
            X = q1.DeQue<BF>();
        }
        const uint32_t first = Split ? 0 : row, stride = Split ? M : n;
        LocalTensor<float> d;
        if constexpr (!Stripes)
            d = c.AllocTensor<float>();
        const uint32_t width = n / ScoreTiles;
#pragma unroll
        for (uint32_t part = 0; part < ScoreTiles; part++) {
            if constexpr (Stripes)
                d = c.AllocTensor<float>();
            const uint32_t begin = part * width;
            auto A = a.AllocTensor<BF>();
            auto W = w.AllocTensor<BF>();
#pragma unroll
            for (uint32_t j = 0; j < M; j += 16)
                LoadData(A[j * D], X[(first + j) * 16],
                         LoadData2DParams{0, D / 16, (uint16_t)(stride / 16), 0, 0, false, 0});
            if constexpr (ScoreTiles == 2) {
#pragma unroll
                for (uint32_t col = 0; col < D; col += 16)
                    LoadData(W[col * width], U[n * col + begin * 16],
                             LoadData2DParams{0, (uint8_t)(width / 16), 1, 0, 0, false, 0});
            } else {
                LoadData(W, U, LoadData2DParams{0, (uint8_t)(D * n / 256), 1, 0, 0, false, 0});
            }
            a.EnQue(A);
            w.EnQue(W);
            multiply(d[Stripes ? 0 : M * begin], D, width, fp16, true);
            if constexpr (Stripes)
                write_scores(d, off + begin, width);
        }
        if constexpr (Split)
            q1.FreeTensor(X);
        if constexpr (!Stripes)
            write_scores(d, off, n);
        CrossCoreSetFlag<2, PIPE_FIX>(Ready);
    }

  public:
    __aicore__ inline void run(GM_ADDR q_, GM_ADDR k_, GM_ADDR v_, GM_ADDR s_, GM_ADDR p_, GM_ADDR out_,
                               uint32_t b, uint32_t h, uint32_t padded, uint32_t grid, uint32_t valid,
                               uint32_t mode) {
        const uint32_t stages = 3 + ((mode >> 2) & 3);
        n = padded;
        heads = h;
        length = valid;
        interleaved = mode & 1;
        fp16 = mode & 2;
        rowStep = interleaved ? h * D : D;
        const uint32_t id = GetBlockIdx(), total = b * h * length * D, span = n * D, tmp = M * n;
        if (id >= b * h)
            return;
        q.SetGlobalBuffer((__gm__ BF*)q_, total);
        k.SetGlobalBuffer((__gm__ BF*)k_, total);
        v.SetGlobalBuffer((__gm__ BF*)v_, total);
        if constexpr (Gated) {
            emitted = 0;
            auto base = (__gm__ BF*)s_ + grid * (stages * tmp + Gap) + id * Slots * M * D;
            out.SetGlobalBuffer(base, Slots * M * D);
            halfOut.SetGlobalBuffer((__gm__ half*)base, Slots * M * D);
        } else {
            out.SetGlobalBuffer((__gm__ BF*)out_, total);
            halfOut.SetGlobalBuffer((__gm__ half*)out_, total);
        }
        exchange(s_, p_, id, stages * tmp);
        pipe.InitBuffer(q1, 2, 2 * (Split ? M * D : span));
        pipe.InitBuffer(kv1, 2, 4 * span);
        pipe.InitBuffer(prob, 1, 2 * tmp);
        pipe.InitBuffer(a, Chunks, 2 * tmp / Chunks);
        pipe.InitBuffer(w, 1, 2 * span / Chunks);
        // L0C holds 32,768 floats. Let the value product run while Fixpipe
        // drains scores when both fit, or alternate two half-width slots.
        separate = !Stripes && (mode & 16) && M * (n + D) <= 32768;
        pipe.InitBuffer(c, Stripes ? 2 : 1, Stripes ? 2 * tmp : 4 * tmp);
        if (separate)
            pipe.InitBuffer(result, 1, 4 * M * D);
        Schedule schedule;
        schedule.init(b * h, grid, query_tiles<M>(valid, stages));
        load(id);
        // Keep the last V of one head alive for the first few PV updates
        // of the next head. Only the last head needs a drain.
        LocalTensor<BF> previous, X;
        uint32_t slot = 0;
        for (uint32_t work = id; work < schedule.stop; work += grid) {
            uint32_t bh = schedule.index(work), begin, end;
            schedule.range(work, begin, end);
            if constexpr (!Split)
                X = q1.DeQue<BF>();
            auto U = kv1.DeQue<BF>();
            const uint32_t rows = end - begin;
            bool last = work + grid >= schedule.stop;
            for (uint32_t i = 0; i < rows + (last ? stages : 0); i++) {
                uint32_t off = slot * tmp;
                if (++slot == stages)
                    slot = 0;
                // Wait for the previous V to drain before prefetching a new head.
                // Each head except the split final wave has at least stages+1 tiles.
                if (!last && i == (rows < stages * 2 ? rows - 1 : rows - stages))
                    load(schedule.index(work + grid));
                if (work != id || i >= stages) {
                    bool old = i < stages;
                    uint32_t row = ((old ? schedule.tiles : begin) + i - stages) * M;
                    values(old ? previous : U, old ? work - grid : bh, row, off);
                    if (i + 1 == stages)
                        kv1.FreeTensor(previous);
                }
                if (i < rows)
                    scores(X, U, bh, (i + begin) * M, off);
            }
            if constexpr (!Split)
                q1.FreeTensor(X);
            if (last)
                kv1.FreeTensor(U);
            else
                previous = U;
        }
    }
};

#include "projected_attention.h"
#endif
#ifdef SPLIT_CORE_VEC
#include "attention_gate.h"
template <uint32_t M, uint32_t P = 0, Fusion F = Fusion::None> class Soft {
    static constexpr bool Gated = F == Fusion::Gate;
    static constexpr uint32_t H = M / 2;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in, extra;
    TQue<QuePosition::VECOUT, 1> out;
    TBuf<QuePosition::VECCALC> aux, skew;

    GlobalTensor<half> scores, bias, probs;

  public:
    __aicore__ inline void run(GM_ADDR b_, GM_ADDR s_, GM_ADDR p_, uint32_t b, uint32_t h, uint32_t width,
                               uint32_t grid, float scale, uint32_t valid, uint32_t stages,
                               GM_ADDR gate = nullptr, GM_ADDR output = nullptr, bool fp16 = false) {
        const uint32_t n = P ? P : width;
        const uint32_t id = GetBlockIdx() / 2, lane = GetBlockIdx() % 2, num = H * n;
        bias.SetGlobalBuffer((__gm__ half*)b_, h * n * n);
        scores.SetGlobalBuffer((__gm__ half*)s_ + id * (stages * M * n + Gap), stages * M * n);
        probs.SetGlobalBuffer((__gm__ half*)p_ + id * (stages * M * n + Gap), stages * M * n);
        const uint32_t nbuf = num <= 14336 ? 2 : 1;
        pipe.InitBuffer(in, 2, num * 2);
        // Offset simultaneous reads in UB for the static wide tiles.
        if constexpr (P == 1024 || (P && F != Fusion::None))
            pipe.InitBuffer(skew, 256);
        pipe.InitBuffer(extra, nbuf, num * 2);
        pipe.InitBuffer(out, 2, num * 2);
        // With 24 rows, a second contiguous vector of 24 halves would
        // start at a 16-byte offset. Align both scalar arrays to 32 bytes.
        constexpr uint32_t Span = (H + 15) / 16 * 16;
        pipe.InitBuffer(aux, 2 * (H * (128 + 16) + 2 * Span));
        GateTail<M> tail;
        if constexpr (Gated)
            tail.init(pipe, gate, s_, output, b, h, valid, stages, grid, stages * M * n, fp16);
        auto part = aux.Get<half>();
        auto scalar = part[H * 128];
        auto ones = scalar[Span];
        auto expanded = ones[Span];
        const uint8_t stride = n / 16;
        BinaryRepeatParams row{1, 1, 0, stride, stride, 1};
        Duplicate(ones, (half)1.0f, H);
        uint32_t slot = 0;
        Schedule schedule;
        schedule.init(b * h, grid, query_tiles<M>(valid, stages));
        // A projected head belongs to a single core for its entire lifetime.
        if constexpr (F == Fusion::Project) {
            schedule.parts = 1;
            schedule.stop = b * h;
        }
        for (uint32_t work = id; work < schedule.stop; work += grid) {
            uint32_t head = schedule.index(work) % h, begin, end;
            schedule.range(work, begin, end);
            for (uint32_t i = begin; i < end; i++) {
                auto x = in.AllocTensor<half>();
                uint32_t off = (slot * 2 + lane) * num;
                if (++slot == stages)
                    slot = 0;
                DataCopy(x, bias[head * n * n + (i * 2 + lane) * num], num);
                CrossCoreWaitFlag(Ready);
                auto y = extra.AllocTensor<half>();
                DataCopy(y, scores[off], num);
                extra.EnQue(y);
                in.EnQue(x);
                auto f = in.DeQue<half>();
                auto z = out.AllocTensor<half>();
                auto y0 = extra.DeQue<half>();
                Axpy(f, y0, (half)scale, num);
                extra.FreeTensor(y0);

                // Fold each row in 128-column strips before horizontal reduction.
                Max(part, f, f[128], 128, H, BinaryRepeatParams{1, 1, 1, 8, stride, stride});
                for (uint32_t k = 256; k < n; k += 128) {
                    uint32_t span = n - k < 128 ? n - k : 128;
                    Max(part, part, f[k], span, H, BinaryRepeatParams{1, 1, 1, 8, 8, stride});
                }
                WholeReduceMax(scalar, part, 128, H, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);

                Brcb(expanded, scalar, H / 8, BrcbRepeatParams{1, 8});
                for (uint32_t j = 0; j < n; j += 128)
                    Sub(f[j], f[j], expanded, n - j < 128 ? n - j : 128, H, row);
                Exp(f, f, num);

                Add(part, f, f[128], 128, H, BinaryRepeatParams{1, 1, 1, 8, stride, stride});
                for (uint32_t k = 256; k < n; k += 128) {
                    uint32_t span = n - k < 128 ? n - k : 128;
                    Add(part, part, f[k], span, H, BinaryRepeatParams{1, 1, 1, 8, 8, stride});
                }
                WholeReduceSum(scalar, part, 128, H, 1, 1, 8);

                Div(scalar, ones, scalar, H);
                Brcb(expanded, scalar, H / 8, BrcbRepeatParams{1, 8});
                for (uint32_t j = 0; j < n; j += 128)
                    Mul(z[j], f[j], expanded, n - j < 128 ? n - j : 128, H, row);
                in.FreeTensor(f);
                out.EnQue(z);
                auto p = out.DeQue<half>();
                DataCopy(probs[off], p, num);
                CrossCoreSetFlag<2, PIPE_MTE3>(Computed);
                out.FreeTensor(p);
                if constexpr (Gated)
                    tail.submit(in, out, schedule.index(work), i * M);
            }
        }
        if constexpr (Gated)
            tail.drain(in, out);
    }
};
#endif
} // namespace ffbias
extern "C" __global__ __aicore__ void ff_bias_attention(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR a,
                                                        GM_ADDR t, GM_ADDR p, GM_ADDR y, uint32_t b,
                                                        uint32_t h, uint32_t n, uint32_t grid,
                                                        float scale, uint32_t valid, uint32_t d,
                                                        uint32_t mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const bool tiled = mode & 16;
    // An incomplete final query tile must still fit in padded Q and bias.
    const bool medium = tiled && n > 512 && n <= 640 && valid <= n / 48 * 48;
#ifdef SPLIT_CORE_CUBE
    if (d == 32) {
        if (n <= 512)
            ffbias::Dot<64, 32>().run(q, k, v, t, p, y, b, h, n, grid, valid, mode);
        else if (medium)
            ffbias::Dot<48, 32>().run(q, k, v, t, p, y, b, h, n, grid, valid, mode);
        else if (tiled && n == 768)
            ffbias::Dot<32, 32, false, true>().run(q, k, v, t, p, y, b, h, n, grid, valid, mode);
        else
            ffbias::Dot<32, 32>().run(q, k, v, t, p, y, b, h, n, grid, valid, mode);
    } else {
        if (n == 512 && tiled)
            ffbias::Dot<64, 48, false, true>().run(q, k, v, t, p, y, b, h, n, grid, valid, mode);
        else if (n <= 512)
            ffbias::Dot<64, 48>().run(q, k, v, t, p, y, b, h, n, grid, valid, mode);
        else if (medium)
            ffbias::Dot<48, 48>().run(q, k, v, t, p, y, b, h, n, grid, valid, mode);
        else if (n <= 640)
            ffbias::Dot<32, 48>().run(q, k, v, t, p, y, b, h, n, grid, valid, mode);
        else if (tiled && n == 1024)
            ffbias::Dot<32, 48, true, true>().run(q, k, v, t, p, y, b, h, n, grid, valid, mode);
        else
            ffbias::Dot<32, 48, true>().run(q, k, v, t, p, y, b, h, n, grid, valid, mode);
    }
#elif defined(SPLIT_CORE_VEC)
    const uint32_t stages = 3 + ((mode >> 2) & 3);
    if (n <= 512)
        ffbias::Soft<64>().run(a, t, p, b, h, n, grid, scale, valid, stages);
    else if (medium)
        ffbias::Soft<48>().run(a, t, p, b, h, n, grid, scale, valid, stages);
    // Full-width 128-column strips allow the compiler to remove the
    // tail masks in long, compute-heavy 32-channel attention.
    else if (tiled && d == 32 && n == 896 && b >= 128)
        ffbias::Soft<32, 896>().run(a, t, p, b, h, n, grid, scale, valid, stages);
    else if (tiled && d == 32 && n == 1024 && b >= 128)
        ffbias::Soft<32, 1024>().run(a, t, p, b, h, n, grid, scale, valid, stages);
    else
        ffbias::Soft<32>().run(a, t, p, b, h, n, grid, scale, valid, stages);
#endif
}
extern "C" void ff_bias_attention_launch(void* stream, void* q, void* k, void* v, void* a, void* t,
                                         void* p, void* y, uint32_t b, uint32_t h, uint32_t n,
                                         uint32_t grid, float scale, uint32_t valid, uint32_t d,
                                         uint32_t mode) {
    ff_bias_attention<<<grid, nullptr, stream>>>((uint8_t*)q, (uint8_t*)k, (uint8_t*)v, (uint8_t*)a,
                                                 (uint8_t*)t, (uint8_t*)p, (uint8_t*)y, b, h, n, grid,
                                                 scale, valid, d, mode);
}

// Input and parameters are BF16. Parameters are packed [H,4,32,K] in
// query, key, value, gate order. Scores and probabilities share a ring.
extern "C" __global__ __aicore__ void ff_self_attention(GM_ADDR x, GM_ADDR w, GM_ADDR a, GM_ADDR t,
                                                        GM_ADDR y, GM_ADDR g, uint32_t b, uint32_t h,
                                                        uint32_t n, uint32_t grid, float scale,
                                                        uint32_t valid, uint32_t k, uint32_t stages) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef SPLIT_CORE_CUBE
    if (n == 512)
        ffbias::Projected<64, 64>().run(x, w, t, y, g, b, h, n, grid, valid, k, stages);
    else if ((n == 768 && k <= 320) || (n == 1024 && k <= 256))
        ffbias::Projected<32, 64>().run(x, w, t, y, g, b, h, n, grid, valid, k, stages);
    else
        ffbias::Projected<32, 32>().run(x, w, t, y, g, b, h, n, grid, valid, k, stages);
#elif defined(SPLIT_CORE_VEC)
    if (n == 512)
        ffbias::Soft<64, 512, ffbias::Fusion::Project>().run(a, t, t, b, h, n, grid, scale, valid,
                                                             stages);
    else if (n == 768)
        ffbias::Soft<32, 768, ffbias::Fusion::Project>().run(a, t, t, b, h, n, grid, scale, valid,
                                                             stages);
    else
        ffbias::Soft<32, 1024, ffbias::Fusion::Project>().run(a, t, t, b, h, n, grid, scale, valid,
                                                              stages);
#endif
}
extern "C" void ff_self_attention_launch(void* stream, void* x, void* w, void* a, void* t, void* y,
                                         void* g, uint32_t b, uint32_t h, uint32_t n, uint32_t grid,
                                         float scale, uint32_t valid, uint32_t k, uint32_t stages) {
    ff_self_attention<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)w, (uint8_t*)a, (uint8_t*)t,
                                                 (uint8_t*)y, (uint8_t*)g, b, h, n, grid, scale, valid, k,
                                                 stages);
}

// D=48. Read head-major Q/K/V and gate. Write the gated result in
// sequence-major order. Bit 1 selects half precision for Q, K, gate and Y.
extern "C" __global__ __aicore__ void ff_gated_attention(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR a,
                                                         GM_ADDR g, GM_ADDR t, GM_ADDR y, uint32_t b,
                                                         uint32_t h, uint32_t n, uint32_t grid,
                                                         float scale, uint32_t valid, uint32_t mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const bool medium = n == 640 && valid <= 624;
#ifdef SPLIT_CORE_CUBE
    if (n == 512)
        ffbias::Dot<64, 48, false, true, ffbias::Fusion::Gate>().run(q, k, v, t, t, y, b, h, n, grid,
                                                                     valid, mode);
    else if (n < 512)
        ffbias::Dot<64, 48, false, false, ffbias::Fusion::Gate>().run(q, k, v, t, t, y, b, h, n, grid,
                                                                      valid, mode);
    else if (medium)
        ffbias::Dot<48, 48, false, false, ffbias::Fusion::Gate>().run(q, k, v, t, t, y, b, h, n, grid,
                                                                      valid, mode);
    else if (n <= 640)
        ffbias::Dot<32, 48, false, false, ffbias::Fusion::Gate>().run(q, k, v, t, t, y, b, h, n, grid,
                                                                      valid, mode);
    else if (n == 1024)
        ffbias::Dot<32, 48, true, true, ffbias::Fusion::Gate>().run(q, k, v, t, t, y, b, h, n, grid,
                                                                    valid, mode);
    else
        ffbias::Dot<32, 48, true, false, ffbias::Fusion::Gate>().run(q, k, v, t, t, y, b, h, n, grid,
                                                                     valid, mode);
#elif defined(SPLIT_CORE_VEC)
    const uint32_t stages = 3 + ((mode >> 2) & 3);
    if (n == 256)
        ffbias::Soft<64, 256, ffbias::Fusion::Gate>().run(a, t, t, b, h, n, grid, scale, valid, stages, g,
                                                          y, mode & 2);
    else if (n == 384)
        ffbias::Soft<64, 384, ffbias::Fusion::Gate>().run(a, t, t, b, h, n, grid, scale, valid, stages, g,
                                                          y, mode & 2);
    else if (n == 512)
        ffbias::Soft<64, 512, ffbias::Fusion::Gate>().run(a, t, t, b, h, n, grid, scale, valid, stages, g,
                                                          y, mode & 2);
    else if (medium)
        ffbias::Soft<48, 640, ffbias::Fusion::Gate>().run(a, t, t, b, h, n, grid, scale, valid, stages, g,
                                                          y, mode & 2);
    else
        ffbias::Soft<32, 0, ffbias::Fusion::Gate>().run(a, t, t, b, h, n, grid, scale, valid, stages, g,
                                                        y, mode & 2);
#endif
}
extern "C" void ff_gated_attention_launch(void* stream, void* q, void* k, void* v, void* a, void* g,
                                          void* t, void* y, uint32_t b, uint32_t h, uint32_t n,
                                          uint32_t grid, float scale, uint32_t valid, uint32_t mode) {
    ff_gated_attention<<<grid, nullptr, stream>>>((uint8_t*)q, (uint8_t*)k, (uint8_t*)v, (uint8_t*)a,
                                                  (uint8_t*)g, (uint8_t*)t, (uint8_t*)y, b, h, n, grid,
                                                  scale, valid, mode);
}
