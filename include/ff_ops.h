// MIT, Fast Fold NPU contributors. Asynchronous launches on a caller-owned stream.
// Tensors must reside on the same NPU. See docs/operators.md for layouts and bounds.
#ifndef FF_OPS_H
#define FF_OPS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FF_ABI_VERSION 1u
uint32_t ff_abi_version(void);
void ff_gate_launch(void* stream, void* a, void* g, void* y, uint32_t size, uint32_t grid);
void ff_gate_trim_launch(void* stream, void* x, void* g, void* y, uint32_t size, uint32_t valid, uint32_t stride, uint32_t grid);
void ff_gate_transpose_launch(void* stream, void* x, void* y, uint32_t n, uint32_t c, uint32_t p, uint32_t grid);
void ff_crop_launch(void* stream, void* x, void* y, uint32_t n, uint32_t c, uint32_t p, uint32_t grid);
void ff_pair_norm_launch(void* stream, void* x, void* g, void* b, void* y, uint32_t n, uint32_t c, float eps, uint32_t grid);
void ff_norm_pad_launch(void* stream, void* x, void* g, void* b, void* y, uint32_t n, uint32_t c, float eps, uint32_t valid, uint32_t stride, uint32_t grid);
void ff_adaptive_launch(void* stream, void* x, void* gb, void* y, uint32_t batch, uint32_t n, uint32_t c, float eps, uint32_t bf, uint32_t grid);
void ff_gate_residual_launch(void* stream, void* a, void* b, void* r, void* y, uint32_t size, uint32_t grid);
void ff_add_transpose_launch(void* stream, void* a, void* b, void* y, uint32_t n, uint32_t c, uint32_t grid);
void ff_relu_segment_launch(void* stream, void* x, void* idx, void* y, uint32_t b, uint32_t a, uint32_t n, uint32_t mode, uint32_t grid);

#ifdef __cplusplus
}
#endif
#endif
