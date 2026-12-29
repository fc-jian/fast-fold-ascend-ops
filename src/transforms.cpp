// Independent, read-only input transforms. The API describes data layouts only.
namespace fftransform {
// Broadcast one matrix against a small bank of channel scales without
// materializing the [group, row, channel] FP32 intermediate in device memory.
template <class Out> class ScaleRows {
    static constexpr uint32_t T = 8192, G = 8, C = 512;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputs;
    TQue<QuePosition::VECOUT, 1> outputs;
    TBuf<QuePosition::VECCALC> tmp;
    GlobalTensor<float> x, w;
    GlobalTensor<Out> y;

  public:
    __aicore__ inline void run(GM_ADDR xi, GM_ADDR wi, GM_ADDR yi, uint32_t n, uint32_t c,
                               uint32_t groups) {
        x.SetGlobalBuffer((__gm__ float*)xi, n * c);
        w.SetGlobalBuffer((__gm__ float*)wi, groups * c);
        y.SetGlobalBuffer((__gm__ Out*)yi, groups * n * c);
        pipe.InitBuffer(inputs, 2, (T + G * C) * sizeof(float));
        pipe.InitBuffer(outputs, 2, T * sizeof(Out));
        pipe.InitBuffer(tmp, T * sizeof(float));
        auto u = tmp.Get<float>();
        uint32_t step = T / c, blocks = (n + step - 1) / step;
        const uint8_t stride = c / 8;
        BinaryRepeatParams broadcast{1, 1, 1, stride, stride, 0};
        for (uint32_t tile = GetBlockIdx(); tile < blocks * ((groups + G - 1) / G);
             tile += GetBlockNum()) {
            uint32_t g = tile / blocks * G, i = tile % blocks * step;
            uint32_t take = groups - g < G ? groups - g : G, nr = n - i < step ? n - i : step;
            auto in = inputs.AllocTensor<float>();
            DataCopy(in, x[i * c], nr * c);
            DataCopy(in[T], w[g * c], take * c);
            inputs.EnQue(in);
            auto data = inputs.DeQue<float>();
            for (uint32_t j = 0; j < take; ++j) {
                for (uint32_t k = 0; k < c; k += 64)
                    Mul(u[k], data[k], data[T + j * c + k], 64, nr, broadcast);
                auto dst = outputs.AllocTensor<Out>();
                Cast(dst, u, RoundMode::CAST_RINT, nr * c);
                outputs.EnQue(dst);
                auto out = outputs.DeQue<Out>();
                DataCopy(y[((g + j) * n + i) * c], out, nr * c);
                outputs.FreeTensor(out);
            }
            inputs.FreeTensor(data);
        }
    }
};

// Copy Q and the two strided halves of KV directly into window-major
// buffers. No arithmetic on the operands, so FP16 and BF16 share one path.
class WindowPack {
    TPipe pipe;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 1> tiles;
    TQue<QuePosition::VECOUT, 1> zeros;
    GlobalTensor<half> q, kv, qo, ko, vo;
    __aicore__ inline void rows(LocalTensor<half> dst, GlobalTensor<half> src, uint32_t count,
                                uint32_t width, uint32_t stride) {
        DataCopy(dst, src,
                 DataCopyParams{(uint16_t)count, (uint16_t)(width / 16),
                                (uint16_t)((stride - width) / 16), 0});
    }

  public:
    __aicore__ inline void run(GM_ADDR qi, GM_ADDR kvi, GM_ADDR outq, GM_ADDR outk, GM_ADDR outv,
                               uint32_t b, uint32_t n, uint32_t c, uint32_t qs, uint32_t ks,
                               uint32_t qstep, uint32_t kvstep) {
        uint32_t windows = (n - 1) / qs + 1, count = b * windows, halo = (ks - qs) / 2;
        q.SetGlobalBuffer((__gm__ half*)qi, (b * n - 1) * qstep + c);
        kv.SetGlobalBuffer((__gm__ half*)kvi, (b * n - 1) * kvstep + 2 * c);
        qo.SetGlobalBuffer((__gm__ half*)outq, count * qs * c);
        ko.SetGlobalBuffer((__gm__ half*)outk, count * ks * c);
        vo.SetGlobalBuffer((__gm__ half*)outv, count * ks * c);
        pipe.InitBuffer(tiles, 2, (qs + 2 * ks) * c * sizeof(half));
        pipe.InitBuffer(zeros, 1, qs * c * sizeof(half));
        auto init = zeros.AllocTensor<half>();
        Duplicate(init, (half)0, qs * c);
        zeros.EnQue(init);
        auto pad = zeros.DeQue<half>();
        for (uint32_t t = GetBlockIdx(); t < count; t += GetBlockNum()) {
            const uint32_t i = t % windows * qs, base = t / windows * n;
            const uint32_t start = i >= halo ? i - halo : 0, left = i < halo ? halo - i : 0;
            const uint32_t valid = n - i < qs ? n - i : qs;
            const uint32_t core = n - start < ks - left ? n - start : ks - left;
            auto buf = tiles.AllocTensor<half>();
            rows(buf, q[(base + i) * qstep], valid, c, qstep);
            for (uint32_t j = 0; j < 2; ++j) {
                auto dst = buf[(qs + j * ks) * c];
                rows(dst[left * c], kv[(base + start) * kvstep + j * c], core, c, kvstep);
                // The reference gather clamps its indices at the two ends.
                for (uint32_t r = 0; r < left; ++r)
                    DataCopy(dst[r * c], kv[base * kvstep + j * c], c);
                for (uint32_t r = left + core; r < ks; ++r)
                    DataCopy(dst[r * c], kv[(base + n - 1) * kvstep + j * c], c);
            }
            tiles.EnQue(buf);
            auto out = tiles.DeQue<half>();
            DataCopy(qo[t * qs * c], out, valid * c);
            if (valid < qs)
                DataCopy(qo[(t * qs + valid) * c], pad, (qs - valid) * c);
            DataCopy(ko[t * ks * c], out[qs * c], ks * c);
            DataCopy(vo[t * ks * c], out[(qs + ks) * c], ks * c);
            tiles.FreeTensor(out);
        }
        zeros.FreeTensor(pad);
    }
};
} // namespace fftransform

extern "C" __global__ __aicore__ void ff_scale_rows(GM_ADDR x, GM_ADDR w, GM_ADDR y, uint32_t n,
                                                    uint32_t c, uint32_t g, uint32_t fp16) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (fp16)
        fftransform::ScaleRows<half>().run(x, w, y, n, c, g);
    else
        fftransform::ScaleRows<bfloat16_t>().run(x, w, y, n, c, g);
}
extern "C" void ff_scale_rows_launch(void* stream, void* x, void* w, void* y, uint32_t n, uint32_t c,
                                     uint32_t g, uint32_t fp16, uint32_t grid) {
    ff_scale_rows<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)w, (uint8_t*)y, n, c, g, fp16);
}
extern "C" __global__ __aicore__ void ff_window_pack(GM_ADDR q, GM_ADDR kv, GM_ADDR oq, GM_ADDR ok,
                                                     GM_ADDR ov, uint32_t b, uint32_t n, uint32_t c,
                                                     uint32_t qs, uint32_t ks, uint32_t sq, uint32_t sk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    fftransform::WindowPack op;
    op.run(q, kv, oq, ok, ov, b, n, c, qs, ks, sq, sk);
}
extern "C" void ff_window_pack_launch(void* stream, void* q, void* kv, void* oq, void* ok, void* ov,
                                      uint32_t b, uint32_t n, uint32_t c, uint32_t qs, uint32_t ks,
                                      uint32_t sq, uint32_t sk, uint32_t grid) {
    ff_window_pack<<<grid, nullptr, stream>>>((uint8_t*)q, (uint8_t*)kv, (uint8_t*)oq, (uint8_t*)ok,
                                              (uint8_t*)ov, b, n, c, qs, ks, sq, sk);
}
