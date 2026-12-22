// SPDX-License-Identifier: Apache-2.0
// Pure Blackwell (sm_120 & sm_121a) CUDA Kernels for DeepSeek-V4.1-Flash-1214 WHT128-HLUT4
// Invariants enforced by PTX audit:
//   - 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
//   - 0 device sinf/cosf/__sinf/__cosf calls (chunked-256 double recurrence for 1M RoPE)
//   - 0 non-deterministic FP32 atomicAdd reductions (canonical slot reduction -> row0 bit-exact M=1..10)

#include "dsv41_blackwell_kernels.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace dsv41 {

__constant__ float c_hlut4_lut16[16];

namespace {

__device__ __forceinline__ float decode_lut4_const(uint32_t nib) {
    return c_hlut4_lut16[nib & 0xFu];
}

// In-register 32-lane warp WHT128 over 4 elements/lane (zero shared memory, zero spills)
__global__ void kernel_wht128_f32(
    const float* __restrict__ in,
    float* __restrict__ out,
    const uint64_t* __restrict__ signs,
    int M, int K)
{
    const int n_blocks_per_row = K >> 7; // K / 128
    const int gid = int(blockIdx.x);
    const int row = gid / n_blocks_per_row;
    const int blk = gid - row * n_blocks_per_row;
    if (row >= M) return;

    const int lane = int(threadIdx.x); // 0..31
    const int base = row * K + (blk << 7);

    // Each lane holds 4 elements spaced by 32: idx = lane + {0, 32, 64, 96}
    float v0 = in[base + lane];
    float v1 = in[base + lane + 32];
    float v2 = in[base + lane + 64];
    float v3 = in[base + lane + 96];

    if (signs != nullptr) {
        const uint64_t w0 = signs[(blk << 1) + 0];
        const uint64_t w1 = signs[(blk << 1) + 1];
        if ((w0 >> lane) & 1ULL) v0 = -v0;
        if ((w0 >> (lane + 32)) & 1ULL) v1 = -v1;
        if ((w1 >> lane) & 1ULL) v2 = -v2;
        if ((w1 >> (lane + 32)) & 1ULL) v3 = -v3;
    }

    // 5 warp-shuffle stages for lower 32 indices (strides 1, 2, 4, 8, 16)
    const unsigned mask = 0xFFFFFFFFu;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const int is_hi = (lane & s) != 0;
        const float p0 = __shfl_xor_sync(mask, v0, s);
        const float p1 = __shfl_xor_sync(mask, v1, s);
        const float p2 = __shfl_xor_sync(mask, v2, s);
        const float p3 = __shfl_xor_sync(mask, v3, s);
        v0 = is_hi ? (p0 - v0) : (v0 + p0);
        v1 = is_hi ? (p1 - v1) : (v1 + p1);
        v2 = is_hi ? (p2 - v2) : (v2 + p2);
        v3 = is_hi ? (p3 - v3) : (v3 + p3);
    }

    // Stage 6 (stride 32): pairs (v0,v1) and (v2,v3)
    {
        const float a0 = v0 + v1, a1 = v0 - v1;
        const float a2 = v2 + v3, a3 = v2 - v3;
        // Stage 7 (stride 64): pairs (a0,a2) and (a1,a3)
        const float inv_sqrt128 = 0.08838834764831844655f;
        out[base + lane]      = (a0 + a2) * inv_sqrt128;
        out[base + lane + 32] = (a1 + a3) * inv_sqrt128;
        out[base + lane + 64] = (a0 - a2) * inv_sqrt128;
        out[base + lane + 96] = (a1 - a3) * inv_sqrt128;
    }
}

// Deterministic 528 B Hlut4Tile32x32 GEMV/GEMM:
// One 32-lane warp computes one output row (m, out_row), accumulating in strict K-tile order.
// Guarantees row 0 is bit-identical across M = 1..10 (zero atomicAdd, zero spills).
__global__ void kernel_hlut4_matmul_f32(
    const float* __restrict__ x_rot,
    const Hlut4Tile32x32* __restrict__ tiles,
    float* __restrict__ y,
    int M, int N, int K)
{
    const int warp_in_blk = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31);
    const int out_row = int(blockIdx.x) * 4 + warp_in_blk;
    const int m = int(blockIdx.y);
    if (out_row >= N || m >= M) return;

    const int kt = K >> 5;           // K / 32
    const int nt_idx = out_row >> 5; // tile row
    const int r_in_t = out_row & 31; // row inside 32x32 tile
    const int scale_idx = r_in_t >> 2;
    const int word_in_row = lane >> 3;         // 0..3
    const uint32_t nib_shift = uint32_t((lane & 7) << 2);

    const float* x_row = x_rot + size_t(m) * size_t(K);
    const Hlut4Tile32x32* tile_row = tiles + size_t(nt_idx) * size_t(kt);

    float acc = 0.0f;
    for (int k_tile = 0; k_tile < kt; ++k_tile) {
        const Hlut4Tile32x32* t = tile_row + k_tile;
        const uint32_t qword = t->q_nib4[(r_in_t << 2) + word_in_row];
        const uint32_t nib = (qword >> nib_shift) & 0xFu;
        const __half h_sc = *reinterpret_cast<const __half*>(&t->scales_f16[scale_idx]);
        const float sc = __half2float(h_sc);
        const float w = decode_lut4_const(nib) * sc;
        const float xv = x_row[(k_tile << 5) + lane];
        acc = fmaf(xv, w, acc);
    }

    // Deterministic binary tree warp reduction
    const unsigned mask = 0xFFFFFFFFu;
    acc += __shfl_down_sync(mask, acc, 16);
    acc += __shfl_down_sync(mask, acc, 8);
    acc += __shfl_down_sync(mask, acc, 4);
    acc += __shfl_down_sync(mask, acc, 2);
    acc += __shfl_down_sync(mask, acc, 1);

    if (lane == 0) {
        y[size_t(m) * size_t(N) + size_t(out_row)] = acc;
    }
}

__global__ void kernel_swiglu10_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int total)
{
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= total) return;
    float g = fminf(fmaxf(gate[idx], -10.0f), 10.0f);
    float u = fminf(fmaxf(up[idx],   -10.0f), 10.0f);
    float sig = 1.0f / (1.0f + expf(-g));
    float val = (g * sig) * u;
    out[idx] = fminf(fmaxf(val, -10.0f), 10.0f);
}

__global__ void kernel_reduce_moe_slots_f32(
    const float* __restrict__ slots,
    const float* __restrict__ weights,
    float* __restrict__ out,
    int M, int n_slots, int H)
{
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int m = int(blockIdx.y);
    if (idx >= H || m >= M) return;
    float acc = 0.0f;
    for (int s = 0; s < n_slots; ++s) {
        const float w = weights[size_t(m) * size_t(n_slots) + size_t(s)];
        const float v = slots[(size_t(m) * size_t(n_slots) + size_t(s)) * size_t(H) + size_t(idx)];
        acc = fmaf(w, v, acc);
    }
    out[size_t(m) * size_t(H) + size_t(idx)] = acc;
}

// Chunked-256 double-recurrence 1M-RoPE kernel: ZERO device sinf/cosf calls!
__global__ void kernel_rope1m_chunked_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    const double* __restrict__ anchor_cos,
    const double* __restrict__ anchor_sin,
    const double* __restrict__ step_cos,
    const double* __restrict__ step_sin,
    int M, int D, int pos_offset, int chunk_stride)
{
    const int half = D >> 1;
    const int j = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int m = int(blockIdx.y);
    if (j >= half || m >= M) return;

    const int pos = pos_offset + m;
    const int chunk = pos / chunk_stride;
    const int rem = pos - chunk * chunk_stride;

    double c = anchor_cos[size_t(chunk) * size_t(half) + size_t(j)];
    double s = anchor_sin[size_t(chunk) * size_t(half) + size_t(j)];
    const double cs = step_cos[j];
    const double ss = step_sin[j];

    for (int t = 0; t < rem; ++t) {
        const double nc = fma(c, cs, -s * ss);
        const double ns = fma(s, cs,  c * ss);
        c = nc;
        s = ns;
    }

    const size_t base = size_t(m) * size_t(D) + size_t(j << 1);
    const double x0 = double(x[base]);
    const double x1 = double(x[base + 1]);
    y[base]     = float(fma(x0, c, -x1 * s));
    y[base + 1] = float(fma(x0, s,  x1 * c));
}

// Stage 1 of T_safe projection: coeff[m, r] = dot(h_in[m, :], U[r, :])
__global__ void kernel_tsafe_dot_f32(
    const float* __restrict__ h_in,
    const float* __restrict__ u_basis,
    float* __restrict__ coeff,
    int M, int H, int rank)
{
    const int r = int(blockIdx.x);
    const int m = int(blockIdx.y);
    if (r >= rank || m >= M) return;

    const float* h = h_in + size_t(m) * size_t(H);
    const float* u = u_basis + size_t(r) * size_t(H);
    double acc = 0.0;
    for (int i = int(threadIdx.x); i < H; i += int(blockDim.x)) {
        acc = fma(double(h[i]), double(u[i]), acc);
    }

    // Warp reduce in double via hi/lo int shuffles
    const unsigned mask = 0xFFFFFFFFu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int lo = __double2loint(acc);
        int hi = __double2hiint(acc);
        lo = __shfl_down_sync(mask, lo, off);
        hi = __shfl_down_sync(mask, hi, off);
        acc += __hiloint2double(hi, lo);
    }
    __shared__ double smem[8];
    const int wid = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31);
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        const int nwarps = int(blockDim.x >> 5);
        double total = (lane < nwarps) ? smem[lane] : 0.0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            int lo = __double2loint(total);
            int hi = __double2hiint(total);
            lo = __shfl_down_sync(mask, lo, off);
            hi = __shfl_down_sync(mask, hi, off);
            total += __hiloint2double(hi, lo);
        }
        if (lane == 0) coeff[size_t(m) * size_t(rank) + size_t(r)] = float(total);
    }
}

// Stage 2 of T_safe projection: h_out[m, j] = h_in[m, j] - sum_r coeff[m, r] * U[r, j]
__global__ void kernel_tsafe_sub_f32(
    const float* __restrict__ h_in,
    const float* __restrict__ u_basis,
    const float* __restrict__ coeff,
    float* __restrict__ h_out,
    int M, int H, int rank)
{
    const int j = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int m = int(blockIdx.y);
    if (j >= H || m >= M) return;

    double sub = 0.0;
    const float* cm = coeff + size_t(m) * size_t(rank);
    for (int r = 0; r < rank; ++r) {
        sub = fma(double(cm[r]), double(u_basis[size_t(r) * size_t(H) + size_t(j)]), sub);
    }
    const size_t idx = size_t(m) * size_t(H) + size_t(j);
    h_out[idx] = float(double(h_in[idx]) - sub);
}

// Register-fused 129,280-vocab S9 epilogue anomaly guard (1 block, 256 threads, 0 extra memory pass)
__global__ void kernel_logit_s9_guard_f32(
    const float* __restrict__ logits,
    int vocab,
    LogitGuardDeviceOut* __restrict__ out)
{
    uint32_t loc_nan = 0u;
    uint32_t loc_inf = 0u;
    uint32_t loc_nz  = 0u;
    float best_val = -CUDART_INF_F;
    int32_t best_id = 0;

    for (int i = int(threadIdx.x); i < vocab; i += int(blockDim.x)) {
        const float v = logits[i];
        const uint32_t bits = __float_as_uint(v);
        const uint32_t abs_bits = bits & 0x7FFFFFFFu;
        if (abs_bits > 0x7F800000u) {
            ++loc_nan;
        } else if (abs_bits == 0x7F800000u) {
            ++loc_inf;
        } else {
            if (bits == 0x80000000u) ++loc_nz;
            if (v > best_val || (v == best_val && i < best_id)) {
                best_val = v;
                best_id = i;
            }
        }
    }

    __shared__ uint32_t s_nan[256];
    __shared__ uint32_t s_inf[256];
    __shared__ uint32_t s_nz[256];
    __shared__ float    s_val[256];
    __shared__ int32_t  s_id[256];

    const int tid = int(threadIdx.x);
    s_nan[tid] = loc_nan;
    s_inf[tid] = loc_inf;
    s_nz[tid]  = loc_nz;
    s_val[tid] = best_val;
    s_id[tid]  = best_id;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_nan[tid] += s_nan[tid + stride];
            s_inf[tid] += s_inf[tid + stride];
            s_nz[tid]  += s_nz[tid + stride];
            const float ov = s_val[tid + stride];
            const int32_t oi = s_id[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_id[tid])) {
                s_val[tid] = ov;
                s_id[tid]  = oi;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out->nan_count     = s_nan[0];
        out->inf_count     = s_inf[0];
        out->negzero_count = s_nz[0];
        out->argmax_id     = s_id[0];
        out->max_val       = s_val[0];
    }
}

} // namespace

void cuda_upload_hlut4_lut(const float levels8[8], Dsv41CudaStream stream) {
    float lut16[16];
    for (int i = 0; i < 8; ++i) {
        lut16[i]     =  levels8[i];
        lut16[i + 8] = -levels8[i];
    }
    cudaMemcpyToSymbolAsync(c_hlut4_lut16, lut16, sizeof(lut16), 0, cudaMemcpyHostToDevice, stream);
}

void cuda_launch_wht128_f32(
    const float* d_in, float* d_out, const uint64_t* d_signs_or_null,
    int M, int K, Dsv41CudaStream stream)
{
    const int grid_x = M * (K >> 7);
    kernel_wht128_f32<<<grid_x, 32, 0, stream>>>(d_in, d_out, d_signs_or_null, M, K);
}

void cuda_launch_hlut4_matmul_f32(
    const float* d_x_rot, const Hlut4Tile32x32* d_tiles, float* d_y,
    int M, int N, int K, Dsv41CudaStream stream)
{
    dim3 grid((N + 3) / 4, M);
    kernel_hlut4_matmul_f32<<<grid, 128, 0, stream>>>(d_x_rot, d_tiles, d_y, M, N, K);
}

void cuda_launch_swiglu10_f32(
    const float* d_gate, const float* d_up, float* d_out,
    int total, Dsv41CudaStream stream)
{
    const int blocks = (total + 255) / 256;
    kernel_swiglu10_f32<<<blocks, 256, 0, stream>>>(d_gate, d_up, d_out, total);
}

void cuda_launch_reduce_moe_slots_f32(
    const float* d_slots, const float* d_weights, float* d_out,
    int M, int n_slots, int H, Dsv41CudaStream stream)
{
    dim3 grid((H + 255) / 256, M);
    kernel_reduce_moe_slots_f32<<<grid, 256, 0, stream>>>(d_slots, d_weights, d_out, M, n_slots, H);
}

void cuda_launch_rope1m_chunked_f32(
    const float* d_x, float* d_y,
    const double* d_anchor_cos, const double* d_anchor_sin,
    const double* d_step_cos, const double* d_step_sin,
    int M, int D, int pos_offset, int chunk_stride,
    Dsv41CudaStream stream)
{
    const int half = D >> 1;
    dim3 grid((half + 127) / 128, M);
    kernel_rope1m_chunked_f32<<<grid, 128, 0, stream>>>(
        d_x, d_y, d_anchor_cos, d_anchor_sin, d_step_cos, d_step_sin,
        M, D, pos_offset, chunk_stride);
}

void cuda_launch_tsafe_project_f32(
    const float* d_h_in, const float* d_u_basis,
    float* d_h_out, float* d_coeff_scratch,
    int M, int H, int rank, Dsv41CudaStream stream)
{
    dim3 grid1(rank, M);
    kernel_tsafe_dot_f32<<<grid1, 256, 0, stream>>>(d_h_in, d_u_basis, d_coeff_scratch, M, H, rank);
    dim3 grid2((H + 255) / 256, M);
    kernel_tsafe_sub_f32<<<grid2, 256, 0, stream>>>(d_h_in, d_u_basis, d_coeff_scratch, d_h_out, M, H, rank);
}

void cuda_launch_logit_s9_guard_f32(
    const float* d_logits, int vocab,
    LogitGuardDeviceOut* d_out, Dsv41CudaStream stream)
{
    kernel_logit_s9_guard_f32<<<1, 256, 0, stream>>>(d_logits, vocab, d_out);
}

} // namespace dsv41
