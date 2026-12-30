// MIT, Fast Fold NPU contributors. Asynchronous launches on a caller-owned stream.
// Tensors must reside on the same NPU. See docs/operators.md for layouts and bounds.
#ifndef FF_OPS_H
#define FF_OPS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FF_ABI_VERSION 23u
uint32_t ff_abi_version(void);
// mode bits indicate narrow residual (1), FP16 operands (2), FP32 scale (4).
// The wide scale requires an FP32 residual and uses an FP32 product.
void ff_scale_add_norm_launch(void* stream, void* v, void* w, void* x, void* gb, void* res, void* y,
                              uint32_t b, uint32_t n, uint32_t c, float eps, uint32_t mode,
                              uint32_t grid);
void ff_scale_add_launch(void* stream, void* v, void* g, void* r, void* y, uint32_t b, uint32_t n,
                         uint32_t c, uint32_t mode, uint32_t grid);
void ff_strided_gate_launch(void* stream, void* v, void* g, void* y, uint32_t b, uint32_t n, uint32_t c,
                            uint32_t pitch, uint32_t stride, uint32_t fp16, uint32_t grid);
void ff_scale_rows_launch(void* stream, void* x, void* w, void* y, uint32_t n, uint32_t c, uint32_t g,
                          uint32_t fp16, uint32_t grid);
void ff_window_pack_launch(void* stream, void* q, void* kv, void* oq, void* ok, void* ov, uint32_t b,
                           uint32_t n, uint32_t c, uint32_t qs, uint32_t ks, uint32_t sq, uint32_t sk,
                           uint32_t grid);
void ff_project_add_launch(void* stream, void* x, void* w, void* t, void* r, void* y, uint32_t n,
                           uint32_t k, uint32_t h, uint32_t grid);
void ff_project_add_transpose_launch(void* stream, void* x, void* w, void* t, void* r, void* y,
                                     uint32_t a, uint32_t b, uint32_t k, uint32_t h, uint32_t grid);
void ff_batch_dot_launch(void* stream, void* a, void* b, void* y, uint32_t count, uint32_t p,
                         uint32_t grid, uint32_t stride, uint32_t inc, uint32_t out_stride);
void ff_project_gate_launch(void* stream, void* x, void* w, void* t, void* y, uint32_t n, uint32_t k,
                            uint32_t h, uint32_t p, uint32_t grid, uint32_t gap, uint32_t columns);
// K = 64..768 in steps of 64. Mode bit 2 permits column loads on wide projections.
void ff_project_swiglu_launch(void* stream, void* x, void* w, void* t, void* y, uint32_t n, uint32_t k,
                              uint32_t h, uint32_t mode, uint32_t grid);
void ff_project_residual_launch(void* stream, void* a, void* b, void* w, void* t, void* r, void* y,
                                uint32_t n, uint32_t k, uint32_t h, uint32_t grid, uint32_t pitch,
                                uint32_t row_tiles);
void ff_project_residual_norm_launch(void* stream, void* a, void* b, void* w, void* t, void* r, void* y,
                                     void* g, void* offset, void* z, void* pw, void* pv, uint32_t n,
                                     uint32_t k, uint32_t grid, float eps, uint32_t project);
void ff_gate_project_add_launch(void* stream, void* a, void* g, void* w, void* r, void* t, void* y,
                                uint32_t batch, uint32_t s, uint32_t p, uint32_t k, uint32_t h,
                                uint32_t grid, uint32_t mode, uint32_t pitch);
// Same-width BF16 gate and projection at K=256/320/512. gamma/beta have
// K entries. mode bit 2 requests the optional [16,K] projection pw and
// its BF16 output py in the same row order as the normalized output z.
void ff_gate_project_norm_launch(void* stream, void* a, void* g, void* w, void* r, void* t, void* y,
                                 void* gamma, void* beta, void* z, void* pw, void* py, uint32_t batch,
                                 uint32_t s, uint32_t p, uint32_t k, uint32_t grid, uint32_t mode,
                                 uint32_t pitch, float eps, float inv);
void ff_project_split_launch(void* stream, void* x, void* w, void* b, void* y, uint32_t n, uint32_t k,
                             uint32_t h, uint32_t g, uint32_t grid, uint32_t fp16, uint32_t fp16Group,
                             uint32_t length, uint32_t padded, uint32_t dim);
// mode bit 0 stores V as FP16. Bit 1 groups nearby rows. Bit 2 permits column loads.
void ff_project_heads_launch(void* stream, void* x, void* w, void* y, uint32_t b, uint32_t n, uint32_t k,
                             uint32_t h, uint32_t grid, uint32_t mode);
// mode = BSND | (FP16_QK << 1) | ((stages - 3) << 2) | (tiled << 4).
// t, p each have grid * (stages * rows * n + 256) half elements.
// rows = 64 for n <= 512. Otherwise use 48 if tiled && n <= 640
// && valid <= n / 48 * 48, or 32 elsewhere (integer division).
// Require 3 <= stages <= 5 and (stages + 1) * rows <= n.
void ff_bias_attention_launch(void* stream, void* q, void* k, void* v, void* a, void* t, void* p, void* y,
                              uint32_t b, uint32_t h, uint32_t n, uint32_t grid, float scale,
                              uint32_t valid, uint32_t d, uint32_t mode);
// t and p may alias above. The projected variant below uses a single
// ring and [H,4,32,K] weights. n=512/768/1024, K is a multiple of 64,
// 64..512 for n<=768 or 64..320 for n=1024. rows=64 for n=512 else 32.
void ff_self_attention_launch(void* stream, void* x, void* w, void* a, void* t, void* y, void* g,
                              uint32_t b, uint32_t h, uint32_t n, uint32_t grid, float scale,
                              uint32_t valid, uint32_t k, uint32_t stages);
// D=48, n divisible by 128, BNSD inputs, BSND output, tiled mode.
// t contains grid*(stages*rows*n+256+8*rows*48) half elements.
void ff_gated_attention_launch(void* stream, void* q, void* k, void* v, void* a, void* g, void* t,
                               void* y, uint32_t b, uint32_t h, uint32_t n, uint32_t grid, float scale,
                               uint32_t valid, uint32_t mode);
void ff_gate_heads_launch(void* stream, void* x, void* g, void* y, uint32_t b, uint32_t n, uint32_t p,
                          uint32_t h, uint32_t rounded, uint32_t grid, uint32_t dim, uint32_t fp16);
void ff_gate_launch(void* stream, void* a, void* g, void* y, uint32_t size, uint32_t rounded,
                    uint32_t grid);
void ff_gate_trim_launch(void* stream, void* x, void* g, void* y, uint32_t size, uint32_t valid,
                         uint32_t stride, uint32_t rounded, uint32_t grid);
void ff_gate_transpose_launch(void* stream, void* x, void* y, uint32_t n, uint32_t c, uint32_t p,
                              uint32_t grid);
// grouped selects contiguous scheduling and wider transposes where supported.
void ff_crop_norm_launch(void* stream, void* x, void* g, void* b, void* y, uint32_t n, uint32_t p,
                         uint32_t c, float eps, uint32_t grid, uint32_t plane, uint32_t grouped);
void ff_crop_launch(void* stream, void* x, void* y, uint32_t n, uint32_t c, uint32_t p, uint32_t grid);
// Store Y = LN(X) and Z = Y @ W.T. Each uses the original row count n.
// X, Y [n,k], W [h,k], Z [n,h]. 1-4 groups of 16 columns. All are BF16.
void ff_norm_project_launch(void* stream, void* x, void* g, void* b, void* w, void* y, void* z,
                            uint32_t n, uint32_t k, uint32_t h, float eps, uint32_t grid,
                            uint32_t ordered);
void ff_pair_norm_launch(void* stream, void* x, void* g, void* b, void* y, uint32_t n, uint32_t c,
                         float eps, uint32_t grid, uint32_t ordered);
void ff_norm_pad_launch(void* stream, void* x, void* g, void* b, void* y, uint32_t n, uint32_t c,
                        float eps, uint32_t valid, uint32_t stride, uint32_t grid);
void ff_adaptive_launch(void* stream, void* x, void* gb, void* y, uint32_t batch, uint32_t n, uint32_t c,
                        float eps, uint32_t bf, uint32_t grid);
void ff_gate_residual_launch(void* stream, void* a, void* b, void* r, void* y, uint32_t size,
                             uint32_t grid);
void ff_add_transpose_launch(void* stream, void* a, void* b, void* y, uint32_t n, uint32_t c,
                             uint32_t grid);
void ff_relu_segment_launch(void* stream, void* x, void* idx, void* y, uint32_t b, uint32_t a, uint32_t n,
                            uint32_t mode, uint32_t grid);

#ifdef __cplusplus
}
#endif
#endif
