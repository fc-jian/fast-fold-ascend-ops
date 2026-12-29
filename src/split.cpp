// G biased projections share X and write to independent contiguous outputs.
// Map columns to groups in the Fixpipe destination, avoiding a transpose.
namespace ffproj {
#ifdef SPLIT_CORE_CUBE
template <class T, uint32_t M, uint32_t Col, uint32_t KStage, uint32_t Dim = 0> class Split {
    TPipe pipe;
    TQue<QuePosition::A1, 1> qa;
    TQue<QuePosition::B1, 1> qb;
    TQue<QuePosition::A2, 1> qa2;
    TQue<QuePosition::B2, 1> qb2;
    TQue<QuePosition::CO1, 1> qc;
    TQue<QuePosition::C1, 1> biasQ;
    // One table per core. C2 supplies an FP32 initializer only on the
    // first K tile, before the narrow Fixpipe conversion.
    TQue<QuePosition::C2, 1> table;
    GlobalTensor<T> src, w, dst;
    GlobalTensor<half> halfView;
    GlobalTensor<float> bias;

    // A single multi-matrix store is sufficient until the destination
    // stride exceeds the 16-bit element count supported by Fixpipe.
    template <class Out>
    __aicore__ inline void emit(GlobalTensor<Out> output, LocalTensor<float> co, uint32_t offset,
                                uint32_t padded, uint32_t count) {
        FixpipeParamsV220 cfg{Dim, (uint16_t)count, M, Dim, false};
        cfg.quantPre = IsSameType<Out, half>::value ? QuantMode_t::F322F16 : QuantMode_t::F322BF16;
        if (padded * Dim < 65536) {
            cfg.ndNum = Col / Dim;
            cfg.srcNdStride = M * Dim / 256;
            cfg.dstNdStride = padded * Dim;
            Fixpipe<Out, float, CFG_ROW_MAJOR>(output[offset], co, cfg);
        } else {
#pragma unroll
            for (uint32_t jh = 0; jh < Col; jh += Dim)
                Fixpipe<Out, float, CFG_ROW_MAJOR>(output[offset + jh * padded], co[jh * M], cfg);
        }
    }

  public:
    __aicore__ inline void run(GM_ADDR xi, GM_ADDR wi, GM_ADDR bi, GM_ADDR yi, uint32_t rows, uint32_t k,
                               uint32_t h, uint32_t g, uint32_t grid, uint32_t fp16Group,
                               uint32_t length = 0, uint32_t padded = 0) {
        const uint32_t tiles = h / Col;
        const uint32_t batch = Dim ? rows / length : 1;
        const uint32_t token = Dim ? length : rows;
        const uint32_t blocks = (token + M - 1) / M;
        const uint32_t outRows = Dim ? batch * padded : rows;
        src.SetGlobalBuffer((__gm__ T*)xi, rows * k);
        w.SetGlobalBuffer((__gm__ T*)wi, h * g * k);
        bias.SetGlobalBuffer((__gm__ float*)bi, h * g);
        dst.SetGlobalBuffer((__gm__ T*)yi, outRows * h * g);
        halfView.SetGlobalBuffer((__gm__ half*)yi, outRows * h * g);
        pipe.InitBuffer(qa, 2, M * KStage * 2);
        pipe.InitBuffer(qb, 1, Col * k * 2);
        pipe.InitBuffer(qa2, 2, M * S * 2);
        pipe.InitBuffer(qb2, 2, Col * S * 2);
        pipe.InitBuffer(qc, M * Col <= 16384 ? 2 : 1, M * Col * 4);
        pipe.InitBuffer(biasQ, 1, Col * 4);
        pipe.InitBuffer(table, 1, Col * 4);
        Schedule work;
        work.init(batch * blocks, g * tiles, grid, GetBlockIdx(), 0);
        while (work.next()) {
            uint32_t i = work.group;
            auto b = biasQ.AllocTensor<float>();
            DataCopy(b, bias[i * Col], Col);
            biasQ.EnQue(b);
            auto wt = qb.AllocTensor<T>();
            DataCopy(wt, w[i * Col * k], Nd2NzParams{1, Col, (uint16_t)k, 0, (uint16_t)k, Col, 1, 0});
            qb.EnQue(wt);
            auto bb = biasQ.DeQue<float>();
            auto table0 = table.AllocTensor<float>();
            DataCopy(table0, bb, DataCopyParams{1, Col / 16, 0, 0});
            biasQ.FreeTensor(bb);
            table.EnQue(table0);
            auto weights = qb.DeQue<T>();
            auto init = table.DeQue<float>();
            for (uint32_t j = work.begin; j < work.end; ++j) {
                uint32_t seq = j / blocks, start = j % blocks * M, begin = seq * token + start;
                uint32_t count = token - start < M ? token - start : M;
                auto c = qc.AllocTensor<float>();
                for (uint32_t off = 0; off < k; off += KStage) {
                    uint32_t depth = k - off < KStage ? k - off : KStage;
                    auto in = qa.AllocTensor<T>();
                    DataCopy(in, src[begin * k + off],
                             Nd2NzParams{1, (uint16_t)count, (uint16_t)depth, 0, (uint16_t)k, M, 1, 0});
                    qa.EnQue(in);
                    auto a = qa.DeQue<T>();
                    product<M, Col, S>(qa2, qb2, a, weights[off * Col], c, depth, off == 0, true);
                    qa.FreeTensor(a);
                }
                qc.EnQue(c);
                auto co = qc.DeQue<float>();
                if constexpr (Dim > 0) {
                    const uint32_t offset =
                        ((i / tiles * batch + seq) * h + i % tiles * Col) * padded + start * Dim;
                    if (fp16Group == i / tiles + 1)
                        emit(halfView, co, offset, padded, count);
                    else
                        emit(dst, co, offset, padded, count);
                } else {
                    FixpipeParamsV220 cfg{Col, (uint16_t)count, M, h, false};
                    cfg.quantPre =
                        IsSameType<T, half>::value ? QuantMode_t::F322F16 : QuantMode_t::F322BF16;
                    const auto offset = (i / tiles * rows + begin) * h + i % tiles * Col;
                    if (fp16Group == i / tiles + 1) {
                        cfg.quantPre = QuantMode_t::F322F16;
                        Fixpipe<half, float, CFG_ROW_MAJOR>(halfView[offset], co, cfg);
                    } else {
                        Fixpipe<T, float, CFG_ROW_MAJOR>(dst[offset], co, cfg);
                    }
                }
                qc.FreeTensor(co);
            }
            qb.FreeTensor(weights);
            table.FreeTensor(init);
        }
    }
};

template <class T>
__aicore__ inline void split(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, uint32_t n, uint32_t k,
                             uint32_t h, uint32_t g, uint32_t grid, uint32_t fp16Group, uint32_t length,
                             uint32_t padded, uint32_t dim) {
    if (dim == 48) {
        if (padded * 48 >= 65536)
            Split<T, 80, 192, 256, 48>().run(x, w, b, y, n, k, h, g, grid, fp16Group, length, padded);
        else
            Split<T, 128, 192, 256, 48>().run(x, w, b, y, n, k, h, g, grid, fp16Group, length, padded);
    } else if (dim == 32)
        Split<T, 128, 128, 512, 32>().run(x, w, b, y, n, k, h, g, grid, fp16Group, length, padded);
    else if (dim == 64)
        Split<T, 128, 128, 512, 64>().run(x, w, b, y, n, k, h, g, grid, fp16Group, length, padded);
    else if (h % 256 == 0)
        Split<T, 96, 256, 256>().run(x, w, b, y, n, k, h, g, grid, fp16Group);
    else
        Split<T, 128, 128, 512>().run(x, w, b, y, n, k, h, g, grid, fp16Group);
}
#endif
} // namespace ffproj
extern "C" __global__ __aicore__ void ff_project_split(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                       uint32_t n, uint32_t k, uint32_t h, uint32_t g,
                                                       uint32_t grid, uint32_t fp16, uint32_t fp16Group,
                                                       uint32_t length, uint32_t padded, uint32_t dim) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#ifdef SPLIT_CORE_CUBE
    if (fp16)
        ffproj::split<half>(x, w, b, y, n, k, h, g, grid, fp16Group, length, padded, dim);
    else
        ffproj::split<bfloat16_t>(x, w, b, y, n, k, h, g, grid, fp16Group, length, padded, dim);
#endif
}
extern "C" void ff_project_split_launch(void* stream, void* x, void* w, void* b, void* y, uint32_t n,
                                        uint32_t k, uint32_t h, uint32_t g, uint32_t grid, uint32_t fp16,
                                        uint32_t fp16Group, uint32_t length, uint32_t padded,
                                        uint32_t dim) {
    ff_project_split<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)w, (uint8_t*)b, (uint8_t*)y, n, k,
                                                h, g, grid, fp16, fp16Group, length, padded, dim);
}
