// Project the next head while applying attention to the previous head.
// Q is overwritten only after the corresponding score tiles have read it.
// Alternate K and V banks until all the preceding value products finish.
// A normal call emits only the rounded attention and the separate gate.
template <uint32_t M, uint32_t Rows> class Projected {
    static constexpr uint32_t D = 32, Width = 4 * D, Depth = 128;
    static_assert(Rows % M == 0 && Rows <= 128);
    Dot<M, D, false, true, Fusion::Project> core;
    GlobalTensor<BF> x, weight, gate;
    TQue<QuePosition::A1, 1> features;
    TQue<QuePosition::B1, 1> coefficients;
    TBuf<QuePosition::C1> storage;
    uint32_t k, length, heads, n, span, stages, tiles, slot;
    LocalTensor<BF> bank;

    __aicore__ inline LocalTensor<BF> keys(uint32_t which) { return bank[(1 + 2 * which) * span]; }

    __aicore__ inline void advance(uint32_t bh, uint32_t which, uint32_t& step, uint32_t limit) {
        auto kv = keys(which);
        while (step < limit) {
            const uint32_t off = slot * M * n;
            if (++slot == stages)
                slot = 0;
            if (step >= stages)
                core.values(kv, bh, (step - stages) * M, off);
            if (step < tiles)
                core.scores(bank, kv, bh, step * M, off);
            ++step;
        }
    }

    __aicore__ inline void load(uint32_t source, uint32_t row, uint32_t count) {
        auto dst = features.AllocTensor<BF>();
        Nd2NzParams desc{1, Rows, (uint16_t)k, 0, (uint16_t)k, Rows, 1, 0};
        // The caller masks extra keys. Fill the ragged last block with
        // finite rows from this sequence before copying the valid prefix.
        if (count < Rows)
            DataCopy(dst, x[source], desc);
        if (count) {
            desc.nValue = count;
            DataCopy(dst, x[source + row * k], desc);
        }
        features.EnQue(dst);
    }

    __aicore__ inline void project(LocalTensor<BF> w, uint32_t bh, uint32_t which, uint32_t row,
                                   uint32_t count) {
        auto a1 = features.DeQue<BF>();
        auto c = core.c.template AllocTensor<float>();
        for (uint32_t l = 0; l < k; l += Depth) {
            const uint32_t depth = k - l < Depth ? k - l : Depth;
            auto a = core.a.template AllocTensor<BF>();
            auto b = core.w.template AllocTensor<BF>();
#pragma unroll
            for (uint32_t r = 0; r < Rows; r += 16)
                LoadData(a[r * depth], a1[l * Rows + r * 16],
                         LoadData2DParams{0, (uint8_t)(depth / 16), Rows / 16, 0, 0, false, 0});
            LoadData(b, w[l * Width],
                     LoadData2DParams{0, (uint8_t)(depth * Width / 256), 1, 0, 0, false, 0});
            core.a.EnQue(a);
            core.w.EnQue(b);
            auto left = core.a.template DeQue<BF>();
            auto right = core.w.template DeQue<BF>();
            MmadParams p;
            p.m = Rows;
            p.n = Width;
            p.k = depth;
            p.cmatrixInitVal = l == 0;
            Mmad(c, left, right, p);
            core.a.FreeTensor(left);
            core.w.FreeTensor(right);
        }
        features.FreeTensor(a1);
        core.c.EnQue(c);
        auto z = core.c.template DeQue<float>();
        // L0C -> L1 directly. Preserve the FP16 value rounding and the
        // BF16 query, key and gate rounding of the separate projection.
        FixpipeParamsV220 cfg{D, Rows, Rows, n, false};
        cfg.quantPre = QuantMode_t::F322BF16;
        Fixpipe<BF, float, CFG_NZ>(bank[row * 16], z, cfg);
        Fixpipe<BF, float, CFG_NZ>(keys(which)[row * 16], z[Rows * D], cfg);
        cfg.quantPre = QuantMode_t::F322F16;
        auto v = keys(which)[span + row * 16];
        Fixpipe<half, float, CFG_NZ>(v.template ReinterpretCast<half>(), z[Rows * D * 2], cfg);
        if (count) {
            FixpipeParamsV220 g{D, (uint16_t)count, Rows, D, false};
            g.quantPre = QuantMode_t::F322BF16;
            Fixpipe<BF, float, CFG_ROW_MAJOR>(gate[(bh * length + row) * D], z[Rows * D * 3], g);
        }
        core.c.FreeTensor(z);
    }

  public:
    __aicore__ inline void run(GM_ADDR x_, GM_ADDR w_, GM_ADDR scratch, GM_ADDR y_, GM_ADDR g_,
                               uint32_t b, uint32_t h, uint32_t width, uint32_t grid, uint32_t valid,
                               uint32_t channels, uint32_t depth) {
        uint32_t id = GetBlockIdx();
        if (id >= b * h)
            return;
        stages = depth;
        tiles = query_tiles<M>(valid, stages);
        k = channels;
        n = width;
        length = valid;
        heads = h;
        span = D * n;
        slot = 0;
        const uint32_t tmp = M * n, size = b * h * length * D;
        x.SetGlobalBuffer((__gm__ BF*)x_, b * length * k);
        weight.SetGlobalBuffer((__gm__ BF*)w_, h * Width * k);
        gate.SetGlobalBuffer((__gm__ BF*)g_, size);
        core.n = n;
        core.heads = h;
        core.length = length;
        core.interleaved = false;
        core.fp16 = false;
        core.separate = false;
        core.rowStep = D;
        core.out.SetGlobalBuffer((__gm__ BF*)y_, size);
        core.exchange(scratch, scratch, id, stages * tmp);
        core.pipe.InitBuffer(features, 2, 2 * Rows * k);
        core.pipe.InitBuffer(coefficients, 1, 2 * Width * k);
        core.pipe.InitBuffer(storage, 10 * span);
        core.pipe.InitBuffer(core.prob, 1, 2 * tmp);
        core.pipe.InitBuffer(core.a, 2, 2 * 16384);
        core.pipe.InitBuffer(core.w, 2, 2 * 16384);
        core.pipe.InitBuffer(core.c, 2, 4 * 16384);
        bank = storage.Get<BF>();
        uint32_t which = 0;
        for (uint32_t bh = id; bh < b * h; bh += grid) {
            auto block = coefficients.AllocTensor<BF>();
            DataCopy(block, weight[(bh % heads) * Width * k],
                     Nd2NzParams{1, Width, (uint16_t)k, 0, (uint16_t)k, Width, 1, 0});
            coefficients.EnQue(block);
            auto coeff = coefficients.DeQue<BF>();
            const uint32_t base = (bh / heads) * length * k;
            uint32_t step = 0;
            for (uint32_t row = 0; row < n; row += Rows) {
                const uint32_t count = row >= length ? 0 : (length - row < Rows ? length - row : Rows);
                load(base, row, count);
                if (bh != id) {
                    const uint32_t lead = (row + Rows) / M + 2;
                    advance(bh - grid, 1 - which, step, lead < tiles + stages ? lead : tiles + stages);
                }
                project(coeff, bh, which, row, count);
            }
            coefficients.FreeTensor(coeff);
            if (bh != id)
                advance(bh - grid, 1 - which, step, tiles + stages);
            SetFlag<HardEvent::FIX_MTE1>(0);
            WaitFlag<HardEvent::FIX_MTE1>(0);
            if (bh + grid >= b * h) {
                step = 0;
                advance(bh, which, step, tiles + stages);
            }
            SetFlag<HardEvent::MTE1_FIX>(0);
            WaitFlag<HardEvent::MTE1_FIX>(0);
            which = 1 - which;
        }
    }
};
