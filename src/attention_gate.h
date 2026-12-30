// Drain value products on the same vector subcores as the softmax.
// For 32-row products, each lane takes one complete tile from a pair.
// Otherwise it takes half a tile. Both lanes consume each credit, even
// if a ragged tile has no live rows on the second lane.
template <uint32_t M> class GateTail {
    static constexpr uint32_t D = 48, Group = M == 32 ? 2 : 1, Rows = Group * M / 2;
    TBuf<QuePosition::VECCALC> scratch;
    GlobalTensor<half> gates, products, dst;
    uint32_t which[Slots], begin[Slots];
    uint32_t lane, heads, valid, delay, next, seen;
    bool fp16;
    using Read = TQue<QuePosition::VECIN, 1>;
    using Write = TQue<QuePosition::VECOUT, 1>;

    __aicore__ inline void emit(Read& in, Write& out, uint32_t available) {
        CrossCoreWaitFlag(ResultReady);
        if (available > 1)
            CrossCoreWaitFlag(ResultReady);
        uint32_t slot = (next + (Group == 2 ? lane : 0)) % Slots;
        next += available;
        if (Group == 2 && lane >= available)
            return;
        const uint32_t first = Group == 2 ? 0 : lane * Rows;
        const uint32_t bh = which[slot], row = begin[slot] + first;
        if (row >= valid)
            return;
        const uint32_t take = valid - row < Rows ? valid - row : Rows, count = take * D;
        auto x = in.AllocTensor<half>();
        DataCopy(x, products[(slot * M + first) * D], count);
        DataCopy(x[Rows * D], gates[(bh * valid + row) * D], count);
        in.EnQue(x);
        auto data = in.DeQue<half>();
        auto z = out.AllocTensor<half>();
        auto u = scratch.Get<float>();
        auto v = u[Rows * D];
        if (fp16)
            ffactivation::gate(z, data, data[Rows * D], u, v, count, 1);
        else
            ffactivation::gate(z.ReinterpretCast<BF>(), data.ReinterpretCast<BF>(),
                               data[Rows * D].ReinterpretCast<BF>(), u, v, count, 1);
        in.FreeTensor(data);
        out.EnQue(z);
        auto y = out.DeQue<half>();
        uint32_t dest = ((bh / heads * valid + row) * heads + bh % heads) * D;
        DataCopy(dst[dest], y,
                 DataCopyParams{(uint16_t)take, D / 16, 0, (uint16_t)((heads - 1) * D / 16)});
        out.FreeTensor(y);
    }

  public:
    __aicore__ inline void init(TPipe& pipe, GM_ADDR g, GM_ADDR buffer, GM_ADDR y, uint32_t b, uint32_t h,
                                uint32_t length, uint32_t stages, uint32_t grid, uint32_t span,
                                bool halfInput) {
        const uint32_t id = GetBlockIdx() / 2;
        heads = h;
        valid = length;
        fp16 = halfInput;
        lane = GetBlockIdx() % 2;
        // At most five softmax tiles, one tile of slack and two pending
        // output tiles. The Cube cannot recycle the oldest product until
        // a later softmax from each lane has returned its credit.
        delay = stages + (M == 48 ? 0 : 1);
        seen = next = 0;
        pipe.InitBuffer(scratch, 8 * Rows * D);
        gates.SetGlobalBuffer((__gm__ half*)g, b * h * valid * D);
        auto base = (__gm__ half*)buffer + grid * (span + Gap);
        products.SetGlobalBuffer(base + id * Slots * M * D, Slots * M * D);
        dst.SetGlobalBuffer((__gm__ half*)y, b * h * valid * D);
    }
    __aicore__ inline void submit(Read& in, Write& out, uint32_t bh, uint32_t row) {
        which[seen % Slots] = bh;
        begin[seen % Slots] = row;
        if (++seen >= next + delay + Group)
            emit(in, out, Group);
    }
    __aicore__ inline void drain(Read& in, Write& out) {
        while (next < seen)
            emit(in, out, seen - next < Group ? seen - next : Group);
    }
};
