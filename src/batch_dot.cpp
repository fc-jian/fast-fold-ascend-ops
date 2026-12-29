// Independent X @ Y.T or X.T @ Y products. Both operands may have a
// gap between adjacent matrices. Transfer only logical entries to L1.
using namespace AscendC;
namespace ffbmm {
using BF = bfloat16_t;
#ifdef SPLIT_CORE_CUBE
template <uint32_t M, uint32_t N, uint32_t S, uint32_t Chunk, bool trans> class Bmm {
    TPipe pipe;
    TQue<QuePosition::A1, 1> qa1;
    TQue<QuePosition::B1, 1> qb1;
    TQue<QuePosition::A2, 1> qa2;
    TQue<QuePosition::B2, 1> qb2;
    TQue<QuePosition::CO1, 1> qc;
    GlobalTensor<BF> a, b, y;

    __aicore__ inline void op(LocalTensor<float> co, LocalTensor<BF> left, LocalTensor<BF> right,
                              uint32_t total, uint32_t z) {
        for (uint32_t i = 0; i < total; i += S) {
            const uint32_t k = total - i < S ? total - i : S;
            auto x = qa2.AllocTensor<BF>();
            auto w = qb2.AllocTensor<BF>();
            if constexpr (trans) {
                if constexpr (S == Chunk) {
                    LoadData(x, left, LoadData2DParams{0, (uint8_t)(M * k / 256), 1, 0, 0, true, 0});
                } else {
#pragma unroll
                    for (uint32_t j = 0; j < M; j += 16)
                        LoadData(x[j * k], left[(j * total + i * 16)],
                                 LoadData2DParams{0, (uint8_t)(k / 16), 1, 0, 0, true, 0});
                }
                for (uint32_t j = 0; j < k; j += 16) {
                    LoadData(w[j * N], right[(i + j) * 16],
                             LoadData2DParams{0, N / 16, (uint16_t)(total / 16), 0, 0, true, 0});
                }
            } else {
#pragma unroll
                for (uint32_t j = 0; j < M; j += 16)
                    LoadData(x[j * k], left[i * M + j * 16],
                             LoadData2DParams{0, (uint8_t)(k / 16), M / 16, 0, 0, false, 0});
                LoadData(w, right[i * N], LoadData2DParams{0, (uint8_t)(N * k / 256), 1, 0, 0, false, 0});
            }
            qa2.EnQue(x);
            qb2.EnQue(w);
            auto la = qa2.DeQue<BF>();
            auto lb = qb2.DeQue<BF>();
            MmadParams par;
            par.m = M;
            par.n = N;
            par.k = k;
            par.cmatrixInitVal = (i == 0 && z == 0);
            Mmad(co, la, lb, par);
            qa2.FreeTensor(la);
            qb2.FreeTensor(lb);
        }
    }

  public:
    __aicore__ inline void run(GM_ADDR x, GM_ADDR w, GM_ADDR dest, uint32_t count, uint32_t p,
                               uint32_t grid, uint32_t stride, uint32_t out_stride) {
        const uint32_t id = GetBlockIdx(), r = (p + M - 1) / M, c = (p + N - 1) / N, size = out_stride;
        const uint32_t first = count * r * c * id / grid, last = count * r * c * (id + 1) / grid;
        a.SetGlobalBuffer((__gm__ BF*)x, count * stride);
        b.SetGlobalBuffer((__gm__ BF*)w, count * stride);
        y.SetGlobalBuffer((__gm__ BF*)dest, count * size);
        pipe.InitBuffer(qa1, 2, M * Chunk * 2);
        pipe.InitBuffer(qb1, 2, N * Chunk * 2);
        pipe.InitBuffer(qa2, 2, M * S * 2);
        pipe.InitBuffer(qb2, 2, N * S * 2);
        pipe.InitBuffer(qc, M * N > 16384 ? 1 : 2, M * N * 4);
        for (uint32_t t = first; t < last; ++t) {
            uint32_t batch = t / (r * c);
            uint32_t row = t / c % r * M, col = t % c * N;
            uint32_t m = p - row < M ? p - row : M, n = p - col < N ? p - col : N;
            auto co = qc.AllocTensor<float>();
            for (uint32_t z = 0; z < p; z += Chunk) {
                uint32_t k = p - z < Chunk ? p - z : Chunk;
                auto A = qa1.AllocTensor<BF>();
                auto W = qb1.AllocTensor<BF>();
                if constexpr (trans) {
                    DataCopy(A, a[batch * stride + z * p + row],
                             Nd2NzParams{1, (uint16_t)k, (uint16_t)m, 0, (uint16_t)p, (uint16_t)k, 1, 0});
                    DataCopy(W, b[batch * stride + z * p + col],
                             Nd2NzParams{1, (uint16_t)k, (uint16_t)n, 0, (uint16_t)p, (uint16_t)k, 1, 0});
                } else {
                    DataCopy(A, a[batch * stride + row * p + z],
                             Nd2NzParams{1, (uint16_t)m, (uint16_t)k, 0, (uint16_t)p, M, 1, 0});
                    DataCopy(W, b[batch * stride + col * p + z],
                             Nd2NzParams{1, (uint16_t)n, (uint16_t)k, 0, (uint16_t)p, N, 1, 0});
                }
                qa1.EnQue(A);
                qb1.EnQue(W);
                auto aa = qa1.DeQue<BF>();
                auto ww = qb1.DeQue<BF>();
                op(co, aa, ww, k, z);
                qa1.FreeTensor(aa);
                qb1.FreeTensor(ww);
            }
            qc.EnQue(co);
            auto out = qc.DeQue<float>();
            FixpipeParamsV220 par{(uint16_t)n, (uint16_t)m, M, p, false};
            par.quantPre = QuantMode_t::F322BF16;
            Fixpipe<BF, float, CFG_ROW_MAJOR>(y[batch * size + row * p + col], out, par);
            qc.FreeTensor(out);
        }
    }
};
template <bool trans>
__aicore__ inline void compute(GM_ADDR a, GM_ADDR b, GM_ADDR y, uint32_t count, uint32_t p, uint32_t grid,
                               uint32_t stride, uint32_t out_stride) {
    // All tiles fit the local L1 buffers with double buffering.
    Bmm<128, 256, 64, 256, trans>().run(a, b, y, count, p, grid, stride, out_stride);
}
#endif
} // namespace ffbmm
extern "C" __global__ __aicore__ void ff_batch_dot(GM_ADDR a, GM_ADDR b, GM_ADDR y, uint32_t count,
                                                   uint32_t p, uint32_t grid, uint32_t stride,
                                                   uint32_t inc, uint32_t out_stride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#ifdef SPLIT_CORE_CUBE
    if (inc)
        ffbmm::compute<true>(a, b, y, count, p, grid, stride, out_stride);
    else
        ffbmm::compute<false>(a, b, y, count, p, grid, stride, out_stride);
#endif
}
extern "C" void ff_batch_dot_launch(void* stream, void* a, void* b, void* y, uint32_t count, uint32_t p,
                                    uint32_t grid, uint32_t stride, uint32_t inc, uint32_t out_stride) {
    ff_batch_dot<<<grid, nullptr, stream>>>((uint8_t*)a, (uint8_t*)b, (uint8_t*)y, count, p, grid, stride,
                                            inc, out_stride);
}
