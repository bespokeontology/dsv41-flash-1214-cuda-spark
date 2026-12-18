// SPDX-License-Identifier: Apache-2.0
#pragma once
// Host-Callable Pure-C++17 Interfaces for Blackwell (sm_120 & sm_121a) DeepSeek-V4.1-Flash-1214 Kernels
// Zero stack frame, zero register spills, zero device sinf/cosf, zero FP32 atomicAdd reductions.

#include "dsv41_config.hpp"
#include <cstdint>

#if (defined(DSV41_ENABLE_CUDA) && DSV41_ENABLE_CUDA) || defined(__CUDACC__)
#include <cuda_runtime.h>
using Dsv41CudaStream = cudaStream_t;
#else
using Dsv41CudaStream = void*;
#endif

namespace dsv41 {

// Upload 8-entry symmetric Lloyd-Max HLUT4 centroid LUT into constant memory
void cuda_upload_hlut4_lut(const float levels8[8], Dsv41CudaStream stream);

// In-register 32-lane warp WHT128 (+ optional packed uint64 sign vector) on FP32 rows [M, K]
void cuda_launch_wht128_f32(
    const float* d_in,
    float* d_out,
    const uint64_t* d_signs_or_null,
    int M, int K,
    Dsv41CudaStream stream);

// Exact 528 B Hlut4Tile32x32 warp GEMV/GEMM: Y[M, N] = X_rot[M, K] * W_hlut4[N, K]^T (FP32 accumulators)
// Row 0 is guaranteed bit-identical across M = 1..10 (zero atomicAdd, deterministic K-order accumulation).
void cuda_launch_hlut4_matmul_f32(
    const float* d_x_rot,
    const Hlut4Tile32x32* d_tiles,
    float* d_y,
    int M, int N, int K,
    Dsv41CudaStream stream);

// Fused exact bounded SwiGLU10 (clamp +-10.0) on [M, I]
void cuda_launch_swiglu10_f32(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    int total,
    Dsv41CudaStream stream);

// Deterministic canonical MoE slot reduction: sums [M, K_slots, H] in fixed slot order -> [M, H] (0 atomicAdd)
void cuda_launch_reduce_moe_slots_f32(
    const float* d_slots,
    const float* d_weights,
    float* d_out,
    int M, int n_slots, int H,
    Dsv41CudaStream stream);

// Chunked-256 double-recurrence 1M-RoPE kernel (zero device sinf/cosf in PTX!)
// Uses host-precomputed chunk anchors [num_chunks, D/2] and single-step cos_step/sin_step [D/2].
void cuda_launch_rope1m_chunked_f32(
    const float* d_x,
    float* d_y,
    const double* d_anchor_cos,
    const double* d_anchor_sin,
    const double* d_step_cos,
    const double* d_step_sin,
    int M, int D, int pos_offset, int chunk_stride,
    Dsv41CudaStream stream);

// Dumitrescu Cap. 5 Applied Ontology Safe-Subspace Projection on GPU (Layers 36..39):
// h_out = h_in - (h_in @ U^T) @ U, where U is [rank, H] orthonormal basis (T_safe = I - U^T U).
void cuda_launch_tsafe_project_f32(
    const float* d_h_in,
    const float* d_u_basis, // [rank, H]
    float* d_h_out,
    float* d_coeff_scratch, // [M, rank]
    int M, int H, int rank,
    Dsv41CudaStream stream);

// Register-fused 129,280-vocab LM-head S9 epilogue anomaly guard (0 extra memory pass):
// Counts NaN, Inf, -0.0f, and finds argmax + top1 value cleanly on device.
struct LogitGuardDeviceOut {
    uint32_t nan_count;
    uint32_t inf_count;
    uint32_t negzero_count;
    int32_t  argmax_id;
    float    max_val;
};

void cuda_launch_logit_s9_guard_f32(
    const float* d_logits,
    int vocab,
    LogitGuardDeviceOut* d_out,
    Dsv41CudaStream stream);

} // namespace dsv41
