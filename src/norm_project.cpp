// Two vector lanes emit their BF16 layer-normalized rows. The Cube
// projects the same data from the output buffer, without a private
// normalized copy. Credits bound the number of pending cross-core flags.
namespace ffnorm {
#ifdef SPLIT_CORE_CUBE
using BF = bfloat16_t;
template <uint32_t K> class ReadProjection {
    static constexpr uint32_t M = 2 * RowShape<K>::R;
    TPipe pipe;
    TQue<QuePosition::A1, 1> qa1;
    TQue<QuePosition::B1, 1> qb1;
    TQue<QuePosition::A2, 1> qa2;
    TQue<QuePosition::B2, 1> qb2;
    TQue<QuePosition::CO1, 1> qc;
    GlobalTensor<BF> src, weight, dst;

  public:
    __aicore__ inline void run(GM_ADDR x, GM_ADDR w, GM_ADDR y, uint32_t n, uint32_t N, uint32_t grid) {
        src.SetGlobalBuffer((__gm__ BF*)x, n * K);
        weight.SetGlobalBuffer((__gm__ BF*)w, N * K);
        dst.SetGlobalBuffer((__gm__ BF*)y, n * N);
        pipe.InitBuffer(qa1, 2, M * K * 2);
        pipe.InitBuffer(qb1, 1, N * K * 2);
        pipe.InitBuffer(qa2, 1, M * K * 2);
        pipe.InitBuffer(qb2, 1, N * K * 2);
        pipe.InitBuffer(qc, 1, M * N * 4);
        auto wt = qb1.AllocTensor<BF>();
        DataCopy(wt, weight, Nd2NzParams{1, (uint16_t)N, K, 0, K, (uint16_t)N, 1, 0});
        qb1.EnQue(wt);
        auto W = qb1.DeQue<BF>();
        for (uint32_t i = GetBlockIdx() * M; i < n; i += grid * M) {
            uint32_t take = n - i < M ? n - i : M;
            auto a1 = qa1.AllocTensor<BF>();
            CrossCoreWaitFlag(Written);
            DataCopy(a1, src[i * K], Nd2NzParams{1, (uint16_t)take, K, 0, K, M, 1, 0});
            if (i + Ahead * grid * M < n)
                CrossCoreSetFlag<2, PIPE_MTE2>(Consumed);
            qa1.EnQue(a1);
            auto A = qa1.DeQue<BF>();
            auto c = qc.AllocTensor<float>();
            // Keep K whole. Several short accumulations into the same small
            // L0C matrix can conflict on this architecture.
            ffproj::product<M, 0, K>(qa2, qb2, A, W, c, K, true, false, 0, N);
            qa1.FreeTensor(A);
            qc.EnQue(c);
            auto v = qc.DeQue<float>();
            FixpipeParamsV220 par{(uint16_t)N, (uint16_t)take, M, N, false};
            par.quantPre = QuantMode_t::F322BF16;
            Fixpipe<BF, float, CFG_ROW_MAJOR>(dst[i * N], v, par);
            qc.FreeTensor(v);
        }
        qb1.FreeTensor(W);
    }
};
#endif
template <int Features>
__aicore__ inline void calc(GM_ADDR x, GM_ADDR g, GM_ADDR b, GM_ADDR w, GM_ADDR y, GM_ADDR z, uint32_t n,
                            uint32_t h, float eps, uint32_t grid, uint32_t ordered) {
#ifdef SPLIT_CORE_CUBE
    ReadProjection<Features>().run(y, w, z, n, h, grid);
#elif defined(SPLIT_CORE_VEC)
    if (ordered)
        PairLayerNorm<Features, true, true>().run(x, g, b, y, n, Features, eps, 1.f / Features, 0, 0, 0,
                                                  0, grid);
    else
        PairLayerNorm<Features, false, true>().run(x, g, b, y, n, Features, eps, 1.f / Features, 0, 0, 0,
                                                   0, grid);
#endif
}
} // namespace ffnorm
extern "C" __global__ __aicore__ void ff_norm_project(GM_ADDR x, GM_ADDR g, GM_ADDR b, GM_ADDR w,
                                                      GM_ADDR y, GM_ADDR z, uint32_t n, uint32_t k,
                                                      uint32_t h, float eps, uint32_t grid,
                                                      uint32_t ordered) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    switch (k) {
    case 64:
        ffnorm::calc<64>(x, g, b, w, y, z, n, h, eps, grid, ordered);
        break;
    case 128:
        ffnorm::calc<128>(x, g, b, w, y, z, n, h, eps, grid, ordered);
        break;
    case 192:
        ffnorm::calc<192>(x, g, b, w, y, z, n, h, eps, grid, ordered);
        break;
    case 256:
        ffnorm::calc<256>(x, g, b, w, y, z, n, h, eps, grid, ordered);
        break;
    case 320:
        ffnorm::calc<320>(x, g, b, w, y, z, n, h, eps, grid, ordered);
        break;
    case 384:
        ffnorm::calc<384>(x, g, b, w, y, z, n, h, eps, grid, ordered);
        break;
    case 448:
        ffnorm::calc<448>(x, g, b, w, y, z, n, h, eps, grid, ordered);
        break;
    case 512:
        ffnorm::calc<512>(x, g, b, w, y, z, n, h, eps, grid, ordered);
        break;
    }
}
extern "C" void ff_norm_project_launch(void* stream, void* x, void* g, void* b, void* w, void* y, void* z,
                                       uint32_t n, uint32_t k, uint32_t h, float eps, uint32_t grid,
                                       uint32_t ordered) {
    ff_norm_project<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)g, (uint8_t*)b, (uint8_t*)w,
                                               (uint8_t*)y, (uint8_t*)z, n, k, h, eps, grid, ordered);
}
