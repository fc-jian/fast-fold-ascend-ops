// Vector-side FP32 row normalization shared by the standalone kernel
// and projection epilogues. The workspace has two Tile-sized buffers,
// Tile/8 partials, nine Aligned-row vectors and two affine vectors.
namespace ffnorm {
template <int Features>
__aicore__ inline void mean(const LocalTensor<float>& value, const LocalTensor<float>& part,
                            const LocalTensor<float>& scalar, uint32_t c, uint32_t nr,
                            const LocalTensor<float>& workspace, float inv) {
    if constexpr (Features != 0) {
        // Match the BF16 LayerNorm reduction used on our reference device.
        // Scaling before the sum matters even when the output rounds to BF16.
        Muls(workspace, value, inv, nr * c);
        constexpr uint8_t step = Features / 8;
#pragma unroll
        for (uint32_t i = 64; i < Features; i += 64)
            Add(workspace, workspace, workspace[i], 64, nr,
                BinaryRepeatParams{1, 1, 1, step, step, step});
        WholeReduceSum(scalar, workspace, 64, nr, 1, 1, step);
    } else {
        BlockReduceSum(part, value, nr * c / 64, 64, 1, 1, 8);
        WholeReduceSum(scalar, part, c / 8, nr, 1, 1, c / 64);
        Muls(scalar, scalar, inv, nr);
    }
}

template <int Tile, int Aligned, int CropWidth = 0, int OrderedChannels = 0>
__aicore__ inline void normalize_rows(LocalTensor<float> u, uint32_t nr, uint32_t c, float eps,
                                      float inv) {
    constexpr uint32_t C = 512;
    if constexpr (CropWidth)
        c = CropWidth;

    auto v = u[Tile];
    auto part = v[Tile];
    auto scalar = part[Tile / 8];
    auto expanded = scalar[Aligned];
    auto weight = expanded[8 * Aligned];
    auto bias = weight[C];
    const uint8_t vecStride = c / 8;
    BinaryRepeatParams row{1, 1, 0, vecStride, vecStride, 1};
    BinaryRepeatParams col{1, 1, 1, vecStride, vecStride, 0};

    const uint32_t count = nr * c;
    mean<OrderedChannels>(u, part, scalar, c, nr, v, inv);
    Brcb(expanded, scalar, (nr + 7) / 8, BrcbRepeatParams{1, 8});
    constexpr uint32_t span = CropWidth ? CropWidth : 64;
    for (uint32_t j = 0; j < c; j += span) {
#pragma unroll
        for (uint32_t i = 0; i < span; i += 64)
            Sub(u[j + i], u[j + i], expanded, 64, nr, row);
    }
    Mul(v, u, u, count);
    mean<OrderedChannels>(v, part, scalar, c, nr, v, inv);
    Adds(scalar, scalar, eps, nr);
    Sqrt(scalar, scalar, nr);
    Duplicate(part, 1.0f, nr);
    Div(scalar, part, scalar, nr);
    Brcb(expanded, scalar, (nr + 7) / 8, BrcbRepeatParams{1, 8});
    for (uint32_t j = 0; j < c; j += span) {
#pragma unroll
        for (uint32_t i = 0; i < span; i += 64) {
            const uint32_t k = j + i;
            Mul(u[k], u[k], expanded, 64, nr, row);
            Mul(u[k], u[k], weight[k], 64, nr, col);
            Add(u[k], u[k], bias[k], 64, nr, col);
        }
    }
}
} // namespace ffnorm
