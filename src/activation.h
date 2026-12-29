// A materialized sigmoid has its own BF16 rounding point. Keep the
// alternate single-round path for callers that use a full-precision gate.
using namespace AscendC;
namespace ffactivation {
template <class T>
__aicore__ inline void gate(LocalTensor<T> z, LocalTensor<T> a, LocalTensor<T> g, LocalTensor<float> u,
                            LocalTensor<float> v, uint32_t n, uint32_t rounded) {
    Cast(u, g, RoundMode::CAST_NONE, n);
    Muls(u, u, -1.0f, n);
    Exp(u, u, n);
    Adds(u, u, 1.0f, n);
    if (rounded) {
        Duplicate(v, 1.f, n);
        Div(v, v, u, n);
        Cast(g, v, RoundMode::CAST_RINT, n);
        Cast(u, g, RoundMode::CAST_NONE, n);
        Cast(v, a, RoundMode::CAST_NONE, n);
        Mul(v, v, u, n);
    } else {
        Cast(v, a, RoundMode::CAST_NONE, n);
        Div(v, v, u, n);
    }
    Cast(z, v, RoundMode::CAST_RINT, n);
}
} // namespace ffactivation
