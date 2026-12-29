// Contiguous segment sums of positive channels. Each token is owned by one
// vector core. No atomics, gather expansion or write races between cores.
#include "kernel_operator.h"

namespace ff_segment {
using namespace AscendC;
constexpr uint32_t C = 768;
constexpr uint32_t TILE = 16;

template <typename T, bool BF> class Segment {
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> input;
    TQue<QuePosition::VECOUT, 1> output;
    TBuf<QuePosition::VECCALC> values, sum;
    GlobalTensor<T> x, y;

  public:
    __aicore__ inline void run(GM_ADDR src, GM_ADDR ranges, GM_ADDR dst, uint32_t batch, uint32_t atoms,
                               uint32_t tokens) {
        x.SetGlobalBuffer((__gm__ T*)src, batch * atoms * C);
        y.SetGlobalBuffer((__gm__ T*)dst, batch * tokens * C);
        auto starts = (__gm__ uint32_t*)ranges;
        pipe.InitBuffer(input, 1, TILE * C * sizeof(T));
        pipe.InitBuffer(output, 1, C * sizeof(T));
        pipe.InitBuffer(values, TILE * C * sizeof(float));
        pipe.InitBuffer(sum, C * sizeof(float));
        auto acc = sum.Get<float>();
        auto v = values.Get<float>();
        for (uint32_t row = GetBlockIdx(); row < batch * tokens; row += GetBlockNum()) {
            uint32_t token = row % tokens, base = row / tokens * atoms;
            uint32_t start = starts[token], end = starts[token + 1];
            Duplicate(acc, 0.0f, C);
            if (start <= end && end <= atoms) {
                for (uint32_t pos = start; pos < end; pos += TILE) {
                    uint32_t count = end - pos < TILE ? end - pos : TILE;
                    auto buf = input.AllocTensor<T>();
                    DataCopy(buf, x[(base + pos) * C], count * C);
                    input.EnQue(buf);
                    auto z = input.DeQue<T>();
                    if constexpr (BF) {
                        Cast(v, z, RoundMode::CAST_NONE, count * C);
                        Relu(v, v, count * C);
                    } else {
                        Relu(v, z, count * C);
                    }
                    for (uint32_t j = 0; j < count; ++j) {
                        Add(acc, acc, v[j * C], C);
                    }
                    input.FreeTensor(z);
                }
            }
            auto dstbuf = output.AllocTensor<T>();
            if constexpr (BF)
                Cast(dstbuf, acc, RoundMode::CAST_RINT, C);
            else
                Adds(dstbuf, acc, 0.0f, C);
            output.EnQue(dstbuf);
            auto result = output.DeQue<T>();
            DataCopy(y[row * C], result, C);
            output.FreeTensor(result);
        }
    }
};
} // namespace ff_segment

extern "C" __global__ __aicore__ void ff_relu_segment(GM_ADDR x, GM_ADDR idx, GM_ADDR y, uint32_t b,
                                                      uint32_t a, uint32_t n, uint32_t mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (mode) {
        ff_segment::Segment<bfloat16_t, true> op;
        op.run(x, idx, y, b, a, n);
    } else {
        ff_segment::Segment<float, false> op;
        op.run(x, idx, y, b, a, n);
    }
}

extern "C" void ff_relu_segment_launch(void* stream, void* x, void* idx, void* y, uint32_t b, uint32_t a,
                                       uint32_t n, uint32_t mode, uint32_t grid) {
    ff_relu_segment<<<grid, nullptr, stream>>>((uint8_t*)x, (uint8_t*)idx, (uint8_t*)y, b, a, n, mode);
}
