// Common BF16/FP16 projection engine for dav-2201. W is stored by output row.
// Matrix products accumulate in FP32. The Fixpipe store preserves the same
// narrow rounding boundary as a separate dense linear operation.
using namespace AscendC;
namespace ffproj {
using BF = bfloat16_t;
constexpr uint32_t D = 128, N = 2 * D, S = 64, B = 3;
constexpr uint16_t READY = 8, EMPTY = 9;

// Divide a group of columns into contiguous row spans. With a nonzero strip
// size the cores visit nearby input rows for different groups at the same
// time. The short final strip has no dummy tiles or associated signals.
struct Schedule {
    uint32_t per, groups, grid, id, strip, cursor, limit;
    uint32_t group, begin, end;
    __aicore__ inline void init(uint32_t tiles, uint32_t g, uint32_t count, uint32_t core,
                                uint32_t width) {
        per = tiles;
        groups = g;
        grid = count;
        id = core;
        strip = width;
        cursor = strip ? id : per * groups * id / grid;
        limit = strip ? ((per + strip - 1) / strip) * groups : per * groups * (id + 1) / grid;
    }
    __aicore__ inline uint32_t size() const {
        if (!strip)
            return limit - cursor;
        uint32_t total = 0;
        for (uint32_t t = cursor; t < limit; t += grid) {
            const uint32_t left = per - t / groups * strip;
            total += left < strip ? left : strip;
        }
        return total;
    }
    __aicore__ inline bool next() {
        if (cursor >= limit)
            return false;
        if (strip) {
            group = cursor % groups;
            begin = cursor / groups * strip;
            end = begin + strip < per ? begin + strip : per;
            cursor += grid;
        } else {
            group = cursor / per;
            begin = cursor - group * per;
            end = limit - group * per < per ? limit - group * per : per;
            cursor = group * per + end;
        }
        return true;
    }
};

#ifdef SPLIT_CORE_CUBE
// Optional ordering of 128-channel reduction groups. Adjacent bands of
// rows rotate the first group every other band and alternate direction.
// Rows outside the schedule use the usual increasing order.
__aicore__ inline uint32_t reduction(uint32_t row, uint32_t pitch, uint32_t k) {
    if (!pitch)
        return 0;
    uint32_t band = row / pitch;
    return band < k / 128 ? band : 0;
}
__aicore__ inline uint32_t ordered_k(uint32_t off, uint32_t k, uint32_t band) {
    if (!band)
        return off;
    const uint32_t group = off / 128, groups = k / 128;
    uint32_t idx = (band >> 1) + ((band & 1) ? groups - 1 - group : group);
    if (idx >= groups)
        idx -= groups;
    return idx * 128 + (off % 128);
}
// L1 stores [K / 16, rows, 16]. Pack the L0A tail with its actual K
// stride. This keeps 64-channel tails valid with 128-channel inner tiles.
template <uint32_t M, uint32_t N, uint32_t Step, bool Columns = false, class Narrow = BF>
__aicore__ inline void product(TQue<QuePosition::A2, 1>& qa2, TQue<QuePosition::B2, 1>& qb2,
                               LocalTensor<Narrow> a, LocalTensor<Narrow> w, LocalTensor<float> c,
                               uint32_t k, bool init = true, bool bias = false, uint32_t band = 0,
                               uint32_t columns = N) {
    for (uint32_t l = 0; l < k; l += Step) {
        const uint32_t depth = Step == 64 || k - l >= Step ? Step : k - l;
        const uint32_t source = ordered_k(l, k, band);
        auto a2 = qa2.AllocTensor<Narrow>();
        auto b2 = qb2.AllocTensor<Narrow>();
        if constexpr (Columns) {
            // The same NZ-to-ZZ permutation can walk either axis. An entire
            // column of eight contiguous L1 blocks takes one instruction
            // when the destination skips the other three depth blocks.
            static_assert(M == 128 && Step == 64);
#pragma unroll
            for (uint32_t j = 0; j < Step; j += 16)
                LoadData(a2[j * 16], a[(source + j) * M],
                         LoadData2DParams{0, M / 16, 1, 0, Step / 16 - 1, false, 0});
        } else {
#pragma unroll
            for (uint32_t m = 0; m < M; m += 16)
                LoadData(a2[m * depth], a[source * M + m * 16],
                         LoadData2DParams{0, (uint8_t)(depth / 16), M / 16, 0, 0, false, 0});
        }
        LoadData(b2, w[source * columns],
                 LoadData2DParams{0, (uint8_t)(depth * columns / 256), 1, 0, 0, false, 0});
        qa2.EnQue(a2);
        qb2.EnQue(b2);
        auto la = qa2.DeQue<Narrow>();
        auto lb = qb2.DeQue<Narrow>();
        MmadParams par;
        par.m = M;
        par.n = columns;
        par.k = depth;
        par.cmatrixInitVal = !bias && init && l == 0;
        par.cmatrixSource = bias && init && l == 0;
        Mmad(c, la, lb, par);
        qa2.FreeTensor(la);
        qb2.FreeTensor(lb);
    }
}

template <uint32_t M, bool heads, bool tiled = false, class Narrow = BF, bool Columns = false>
class Producer {
    TPipe pipe;
    TQue<QuePosition::A1, 1> qa1;
    TQue<QuePosition::B1, 1> qb1;
    TQue<QuePosition::A2, 1> qa2;
    TQue<QuePosition::B2, 1> qb2;
    TQue<QuePosition::CO1, 1> qc;
    GlobalTensor<Narrow> x, weight, tmp;
    GlobalTensor<half> halfView;

  public:
    __aicore__ inline void run(GM_ADDR xi, GM_ADDR wi, GM_ADDR ti, uint32_t batch, uint32_t n, uint32_t k,
                               uint32_t groups, uint32_t grid, uint32_t strip = 0,
                               uint32_t valueFp16 = 0) {
        constexpr uint32_t L = M * N;
        const uint32_t id = GetBlockIdx(), blocks = (n + M - 1) / M;
        Schedule work;
        work.init(heads ? (batch * n + M - 1) / M : batch * blocks, groups, grid, id, strip);
        x.SetGlobalBuffer((__gm__ Narrow*)xi, batch * n * k);
        weight.SetGlobalBuffer((__gm__ Narrow*)wi, groups * N * k);
        if constexpr (heads) {
            tmp.SetGlobalBuffer((__gm__ Narrow*)ti, batch * n * groups * N);
            halfView.SetGlobalBuffer((__gm__ half*)ti, batch * n * groups * N);
        } else
            tmp.SetGlobalBuffer((__gm__ Narrow*)ti + id * B * L, B * L);

        // At K=768 the weights occupy 384 KiB of L1. Stream 256 input
        // columns at a time with two 64 KiB buffers, keeping C in FP32.
        const uint32_t stage = tiled ? 256 : k;
        pipe.InitBuffer(qa1, 2, M * stage * 2);
        pipe.InitBuffer(qb1, 1, N * k * 2);
        pipe.InitBuffer(qa2, 2, M * S * 2);
        pipe.InitBuffer(qb2, 2, N * S * 2);
        pipe.InitBuffer(qc, M == 64 ? 2 : 1, L * 4);
        uint32_t seq = 0;
        while (work.next()) {
            const uint32_t group = work.group;
            auto b1 = qb1.AllocTensor<Narrow>();
            DataCopy(b1, weight[group * N * k], Nd2NzParams{1, N, (uint16_t)k, 0, (uint16_t)k, N, 1, 0});
            qb1.EnQue(b1);
            auto w = qb1.DeQue<Narrow>();
            for (uint32_t r = work.begin; r < work.end; ++r, ++seq) {
                // Head output tiles can span two or more sequences. The
                // product sees a single flat row range and the store handles
                // the discontinuities. The gate path pads each row separately.
                const uint32_t first = heads ? r * M : (r / blocks) * n + (r % blocks) * M;
                const uint32_t left = heads ? batch * n - first : n - (r % blocks) * M;
                const uint32_t take = left < M ? left : M;
                LocalTensor<float> c;
                if constexpr (!Columns)
                    c = qc.AllocTensor<float>();
                for (uint32_t off = 0; off < k; off += stage) {
                    const uint32_t depth = k - off < stage ? k - off : stage;
                    auto a1 = qa1.AllocTensor<Narrow>();
                    DataCopy(a1, x[first * k + off],
                             Nd2NzParams{1, (uint16_t)take, (uint16_t)depth, 0, (uint16_t)k, M, 1, 0});
                    qa1.EnQue(a1);
                    auto a = qa1.DeQue<Narrow>();
                    // Load the next rows while Fixpipe owns the previous accumulator.
                    if constexpr (Columns) {
                        if (!off)
                            c = qc.AllocTensor<float>();
                    }
                    product<M, N, S, Columns>(qa2, qb2, a, w[off * N], c, depth, off == 0);
                    qa1.FreeTensor(a);
                    if constexpr (!tiled)
                        break;
                }
                qc.EnQue(c);
                auto co = qc.DeQue<float>();
                if constexpr (heads) {
                    for (uint32_t offset = 0; offset < take;) {
                        const uint32_t pos = first + offset, row = pos / n, col = pos % n;
                        const uint32_t span = take - offset < n - col ? take - offset : n - col;
                        // Each projection starts a separate [batch, heads, tokens, 32]
                        // slab. Break a tile at the next projection boundary.
                        for (uint32_t j = 0; j < N;) {
                            const uint32_t start = group * N + j, w = groups * N / 4;
                            const uint32_t channel = (start / w * batch + row) * w + start % w;
                            const uint32_t step = N - j < w - start % w ? N - j : w - start % w;
                            FixpipeParamsV220 par{32, (uint16_t)span, M, 32, false};
                            par.quantPre = IsSameType<Narrow, half>::value ? QuantMode_t::F322F16
                                                                           : QuantMode_t::F322BF16;
                            par.ndNum = step / 32;
                            par.srcNdStride = M * 32 / 256;
                            par.dstNdStride = n * 32;
                            if (valueFp16 && start / w == 2) {
                                par.quantPre = QuantMode_t::F322F16;
                                Fixpipe<half, float, CFG_ROW_MAJOR>(halfView[channel * n + col * 32],
                                                                    co[M * j + offset * 16], par);
                            } else {
                                Fixpipe<Narrow, float, CFG_ROW_MAJOR>(tmp[channel * n + col * 32],
                                                                      co[M * j + offset * 16], par);
                            }
                            j += step;
                        }
                        offset += span;
                    }
                } else {
                    FixpipeParamsV220 par{N, M, M, N, false};
                    par.quantPre =
                        IsSameType<Narrow, half>::value ? QuantMode_t::F322F16 : QuantMode_t::F322BF16;
                    if (seq >= B)
                        CrossCoreWaitFlag(EMPTY);
                    Fixpipe<Narrow, float, CFG_ROW_MAJOR>(tmp[(seq % B) * L], co, par);
                    CrossCoreSetFlag<2, PIPE_FIX>(READY);
                }
                qc.FreeTensor(co);
            }
            qb1.FreeTensor(w);
        }
    }
};
#endif
#ifdef SPLIT_CORE_VEC
template <bool swiglu, class Narrow = BF> class Consumer {
    static constexpr uint32_t M = 128, H = M / 2, V = H * D, L = M * N;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in;
    TQue<QuePosition::VECOUT, 1> out;
    TBuf<QuePosition::VECCALC> temp;
    GlobalTensor<Narrow> src, dst;
    __aicore__ inline void transpose(LocalTensor<bfloat16_t> a, LocalTensor<bfloat16_t> y) {
        auto xh = a.ReinterpretCast<half>();
        auto yh = y.ReinterpretCast<half>();
#pragma unroll
        for (int j = 0; j < H; j += 16) {
            LocalTensor<half> from[16], to[16];
#pragma unroll
            for (int k = 0; k < 16; k++) {
                from[k] = xh[(j + k) * D];
                to[k] = yh[k * H + j];
            }
            TransDataTo5HD<half>(to, from, TransDataTo5HDParams{false, false, D / 16, H, 1});
        }
    }

  public:
    __aicore__ inline void run(GM_ADDR ti, GM_ADDR yi, uint32_t batch, uint32_t n, uint32_t p,
                               uint32_t groups, uint32_t grid, uint32_t strip, uint32_t gap = 0,
                               uint32_t roundSilu = 0) {
        const uint32_t id = GetBlockIdx() / 2, sub = GetBlockIdx() % 2, blocks = (n + M - 1) / M;
        Schedule work;
        work.init(batch * blocks, groups, grid, id, strip);
        const uint32_t total = work.size();
        src.SetGlobalBuffer((__gm__ Narrow*)ti + id * B * L, B * L);
        dst.SetGlobalBuffer((__gm__ Narrow*)yi, groups * D * (swiglu ? n : (p * p + gap)));
        pipe.InitBuffer(in, 2, 2 * V * 2);
        pipe.InitBuffer(out, 2, V * 2);
        pipe.InitBuffer(temp, 2 * V * 4);
        auto u = temp.Get<float>();
        auto v = u[V];
        uint32_t seq = 0;
        while (work.next()) {
            for (uint32_t idx = work.begin; idx < work.end; ++idx, ++seq) {
                const uint32_t chan = work.group * D;
                const uint32_t i = idx / blocks, j = idx % blocks * M + sub * H;
                const uint32_t rows = j >= n ? 0 : n - j < H ? n - j : H;
                const uint32_t off = (seq % B) * L + sub * H * N;
                CrossCoreWaitFlag(READY);
                auto a = in.AllocTensor<Narrow>();
                DataCopy(a, src[off], DataCopyParams{H, D / 16, D / 16, 0});
                DataCopy(a[V], src[off + D], DataCopyParams{H, D / 16, D / 16, 0});
                // Both vector subcores must finish their DMA before the Cube
                // core can reuse this slot. Never send unused trailing signals.
                if (seq + B < total)
                    CrossCoreSetFlag<2, PIPE_MTE2>(EMPTY);
                in.EnQue(a);
                auto data = in.DeQue<Narrow>();
                auto z = out.AllocTensor<Narrow>();
                if constexpr (swiglu) {
                    Cast(u, data, RoundMode::CAST_NONE, V);
                    Silu(v, u, V);
                    if (roundSilu) {
                        // Some callers materialize the activation before the product.
                        Cast(z, v, RoundMode::CAST_RINT, V);
                        Cast(v, z, RoundMode::CAST_NONE, V);
                    }
                    Cast(u, data[V], RoundMode::CAST_NONE, V);
                    Mul(v, v, u, V);
                    Cast(z, v, RoundMode::CAST_RINT, V);
                } else {
                    Cast(u, data[V], RoundMode::CAST_NONE, V);
                    Muls(u, u, -1.0f, V);
                    Exp(u, u, V);
                    Adds(u, u, 1.0f, V);
                    Cast(v, data, RoundMode::CAST_NONE, V);
                    Div(v, v, u, V);
                    Cast(data, v, RoundMode::CAST_RINT, V);
                    if (rows < H)
                        Duplicate(data.template ReinterpretCast<half>()[rows * D], (half)0, V - rows * D);
                    transpose(data, z);
                }
                in.FreeTensor(data);
                out.EnQue(z);
                auto y = out.DeQue<Narrow>();
                if constexpr (swiglu) {
                    if (rows)
                        DataCopy(
                            dst[j * groups * D + chan], y,
                            DataCopyParams{(uint16_t)rows, D / 16, 0, (uint16_t)((groups - 1) * D / 16)});
                } else {
                    if (j < p && p * p + gap > 1048576) {
                        DataCopyPad(dst[chan * (p * p + gap) + i * p + j], y,
                                    DataCopyExtParams{D, H * 2, 0, (p * p + gap - H) * 2, 0});
                    } else if (j < p)
                        DataCopy(dst[chan * (p * p + gap) + i * p + j], y,
                                 DataCopyParams{D, H / 16, 0, (uint16_t)((p * p + gap - H) / 16)});
                }
                out.FreeTensor(y);
            }
        }
        if (!swiglu && p > n) {
            auto z = out.AllocTensor<Narrow>();
            Duplicate(z.template ReinterpretCast<half>(), (half)0, V);
            out.EnQue(z);
            auto y = out.DeQue<Narrow>();
            const uint32_t pad = p * (p - n);
            const uint32_t step = (pad + V - 1) / V;
            for (uint32_t v0 = GetBlockIdx(); v0 < groups * D * step; v0 += grid * 2) {
                uint32_t c = v0 / step, begin = v0 % step * V;
                DataCopy(dst[c * (p * p + gap) + n * p + begin], y, pad - begin < V ? pad - begin : V);
            }
            out.FreeTensor(y);
        }
    }
};
constexpr int T = 8192, BUFFERS = 2;

template <uint32_t Dim, class T0 = bfloat16_t> class Gate {
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFERS> in;
    TQue<QuePosition::VECOUT, BUFFERS> out;
    TBuf<QuePosition::VECCALC> temp;
    GlobalTensor<T0> a, g, y;

  public:
    __aicore__ inline void run(GM_ADDR xa, GM_ADDR xg, GM_ADDR dst, uint32_t groups, uint32_t valid,
                               uint32_t stride, uint32_t heads, uint32_t rounded) {
        uint32_t size = groups * valid * heads * Dim;
        a.SetGlobalBuffer((__gm__ T0*)xa, groups * stride * heads * Dim);
        g.SetGlobalBuffer((__gm__ T0*)xg, groups * stride * heads * Dim);
        y.SetGlobalBuffer((__gm__ T0*)dst, size);
        pipe.InitBuffer(in, BUFFERS, 2 * T * sizeof(T0));
        pipe.InitBuffer(out, BUFFERS, T * sizeof(T0));
        pipe.InitBuffer(temp, 2 * T * sizeof(float));
        auto u = temp.Get<float>();
        auto v = u[T];
        // Small batches of wide heads favor contiguous reads plus one
        // strided store. A grouped tile keeps stores dense on large batches.
        const bool single = Dim != 32 || groups <= 8;
        const uint32_t lanes = single ? 1 : heads;
        const uint32_t step = T / (lanes * Dim), parts = heads / lanes;
        const uint32_t chunks = (valid + step - 1) / step;
        for (uint32_t tile = GetBlockIdx(); tile < groups * chunks * parts; tile += GetBlockNum()) {
            uint32_t item = tile / parts, group = item / chunks, start = item % chunks * step;
            uint32_t base = (tile % parts) * lanes;
            uint32_t offset = ((group * heads + base) * stride + start) * Dim;
            uint32_t len = valid - start < step ? valid - start : step;
            uint32_t cnt = len * lanes * Dim;
            auto src = in.AllocTensor<T0>();
            if (single) {
                DataCopy(src, a[offset], cnt);
                DataCopy(src[T], g[offset], cnt);
            } else {
                for (uint32_t j = 0; j < lanes; j++) {
                    const DataCopyParams par{(uint16_t)len, Dim / 16, 0,
                                             (uint16_t)((lanes - 1) * Dim / 16)};
                    DataCopy(src[j * Dim], a[offset + j * stride * Dim], par);
                    DataCopy(src[T + j * Dim], g[offset + j * stride * Dim], par);
                }
            }
            in.EnQue(src);
            auto x = in.DeQue<T0>();
            auto z = out.AllocTensor<T0>();
            ffactivation::gate(z, x, x[T], u, v, cnt, rounded);
            in.FreeTensor(x);
            out.EnQue(z);
            auto w = out.DeQue<T0>();
            uint32_t write = ((group * valid + start) * heads + base) * Dim;
            if (single)
                DataCopy(y[write], w,
                         DataCopyParams{(uint16_t)len, Dim / 16, 0, (uint16_t)((heads - 1) * Dim / 16)});
            else
                DataCopy(y[write], w, cnt);
            out.FreeTensor(w);
        }
    }
};

#endif
} // namespace ffproj

extern "C" __global__ __aicore__ void ff_project_gate(GM_ADDR x, GM_ADDR w, GM_ADDR t, GM_ADDR y,
                                                      uint32_t n, uint32_t k, uint32_t h, uint32_t p,
                                                      uint32_t grid, uint32_t gap, uint32_t columns) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const uint32_t strip = k > 256 && k < 512 && n > 704 ? 64 : 0;
#ifdef SPLIT_CORE_CUBE
    if (columns && k >= 320)
        ffproj::Producer<128, false, false, ffproj::BF, true>().run(x, w, t, n, n, k, 2 * h / ffproj::D,
                                                                    grid, strip);
    else
        ffproj::Producer<128, false>().run(x, w, t, n, n, k, 2 * h / ffproj::D, grid, strip);
#elif defined(SPLIT_CORE_VEC)
    ffproj::Consumer<false> op;
    op.run(t, y, n, n, p, 2 * h / ffproj::D, grid, strip, gap);
#endif
}
namespace ffproj {
template <class Narrow>
__aicore__ inline void swiglu(GM_ADDR x, GM_ADDR w, GM_ADDR t, GM_ADDR y, uint32_t n, uint32_t k,
                              uint32_t h, uint32_t mode, uint32_t grid) {
    const uint32_t strip = k == 512 || (k > 256 && n >= 98304) ? 24 : 0;
#ifdef SPLIT_CORE_CUBE
    if (k > 512) {
        ffproj::Producer<128, false, true, Narrow> op;
        op.run(x, w, t, 1, n, k, h / ffproj::D, grid, strip);
    } else if ((mode & 4) && k >= 320 && n >= 32768) {
        ffproj::Producer<128, false, false, Narrow, true>().run(x, w, t, 1, n, k, h / ffproj::D, grid,
                                                                strip);
    } else {
        ffproj::Producer<128, false, false, Narrow> op;
        op.run(x, w, t, 1, n, k, h / ffproj::D, grid, strip);
    }
#elif defined(SPLIT_CORE_VEC)
    ffproj::Consumer<true, Narrow> op;
    op.run(t, y, 1, n, 0, h / ffproj::D, grid, strip, 0, mode & 1);
#endif
}
} // namespace ffproj
extern "C" __global__ __aicore__ void ff_project_swiglu(GM_ADDR x, GM_ADDR w, GM_ADDR t, GM_ADDR y,
                                                        uint32_t n, uint32_t k, uint32_t h, uint32_t mode,
                                                        uint32_t grid) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (mode & 2)
        ffproj::swiglu<half>(x, w, t, y, n, k, h, mode, grid);
    else
        ffproj::swiglu<bfloat16_t>(x, w, t, y, n, k, h, mode, grid);
}
extern "C" __global__ __aicore__ void ff_project_heads(GM_ADDR x, GM_ADDR w, GM_ADDR y, uint32_t b,
                                                       uint32_t n, uint32_t k, uint32_t h, uint32_t grid,
                                                       uint32_t mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#ifdef SPLIT_CORE_CUBE
    // Five output groups do not divide the 24 Cube cores evenly. Process
    // short spans together so multiple groups share the same rows in L2.
    const uint32_t value_fp16 = mode & 1;
    const uint32_t strip = (mode & 2) && k == 320 && h == 320 && b * n >= 262144 ? 48 : 0;
    if ((mode & 4) && k >= 320 && b * n >= 65536) {
        uint32_t group = (mode & 2) && k == 320 && h == 320 ? 32 : 0;
        ffproj::Producer<128, true, false, ffproj::BF, true>().run(x, w, y, b, n, k, 4 * h / ffproj::N,
                                                                   grid, group, value_fp16);
    } else if (k <= 256 || (k == 320 && n < 512) || strip) {
        ffproj::Producer<64, true> op;
        op.run(x, w, y, b, n, k, 4 * h / ffproj::N, grid, strip, value_fp16);
    } else {
        ffproj::Producer<128, true> op;
        op.run(x, w, y, b, n, k, 4 * h / ffproj::N, grid, 0, value_fp16);
    }
#endif
}
extern "C" __global__ __aicore__ void ff_gate_heads(GM_ADDR x, GM_ADDR w, GM_ADDR y, uint32_t b,
                                                    uint32_t n, uint32_t p, uint32_t h, uint32_t rounded,
                                                    uint32_t dim, uint32_t fp16) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef SPLIT_CORE_VEC
    if (dim == 32 && fp16 == 0)
        ffproj::Gate<32, bfloat16_t>().run(x, w, y, b, n, p, h, rounded);
    if (dim == 48 && fp16 == 0)
        ffproj::Gate<48, bfloat16_t>().run(x, w, y, b, n, p, h, rounded);
    if (dim == 64 && fp16 == 0)
        ffproj::Gate<64, bfloat16_t>().run(x, w, y, b, n, p, h, rounded);
    if (dim == 32 && fp16 == 1)
        ffproj::Gate<32, half>().run(x, w, y, b, n, p, h, rounded);
    if (dim == 48 && fp16 == 1)
        ffproj::Gate<48, half>().run(x, w, y, b, n, p, h, rounded);
    if (dim == 64 && fp16 == 1)
        ffproj::Gate<64, half>().run(x, w, y, b, n, p, h, rounded);

#endif
}
extern "C" void ff_project_gate_launch(void* stream, void* x, void* w, void* t, void* y, uint32_t n,
                                       uint32_t k, uint32_t h, uint32_t p, uint32_t grid, uint32_t gap,
                                       uint32_t columns) {
    ff_project_gate<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)w, (uint8_t*)t, (uint8_t*)y, n, k,
                                               h, p, grid, gap, columns);
}
extern "C" void ff_project_swiglu_launch(void* stream, void* x, void* w, void* t, void* y, uint32_t n,
                                         uint32_t k, uint32_t h, uint32_t mode, uint32_t grid) {
    ff_project_swiglu<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)w, (uint8_t*)t, (uint8_t*)y, n, k,
                                                 h, mode, grid);
}
extern "C" void ff_project_heads_launch(void* stream, void* x, void* w, void* y, uint32_t b, uint32_t n,
                                        uint32_t k, uint32_t h, uint32_t grid, uint32_t mode) {
    ff_project_heads<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)w, (uint8_t*)y, b, n, k, h, grid,
                                                mode);
}
extern "C" void ff_gate_heads_launch(void* stream, void* x, void* g, void* y, uint32_t b, uint32_t n,
                                     uint32_t p, uint32_t h, uint32_t rounded, uint32_t grid,
                                     uint32_t dim, uint32_t fp16) {
    ff_gate_heads<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)g, (uint8_t*)y, b, n, p, h, rounded,
                                             dim, fp16);
}
