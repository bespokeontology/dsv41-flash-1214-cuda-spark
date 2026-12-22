// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure-C++17 Blackwell (sm_120 & sm_121a) + Dual-ISA Host (x86_64 & aarch64) Runtime for DeepSeek-V4.1-Flash-1214

#include "dsv41_config.hpp"
#include "dsv41_sub_isa_invariant_gate.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

struct ExpertShardSlice {
    std::vector<Hlut4Tile32x32> w1;
    std::vector<Hlut4Tile32x32> w3;
    std::vector<Hlut4Tile32x32> w2;
    std::vector<uint64_t> signs_h;
    std::vector<uint64_t> signs_i;
    float levels8[8]{};
    uint64_t data_start = 8192ULL;
    bool real_shard = false;
};

struct Gate0BlackwellMetrics {
    std::string device_name;
    int gpu_count = 0;
    int sm_major = 0;
    int sm_minor = 0;
    bool cuda_enabled = false;
    bool real_shard = false;
    uint64_t data_start_bytes = 8192ULL;
    double min_cos_vs_fp64 = 0.0;
    double mean_cos_vs_fp64 = 0.0;
    bool row0_bit_exact_m1_to_m10 = false;
    double swiglu10_max_abs = 0.0;
    double rope1m_circle_err = 0.0;
    double expert_latency_ms = 0.0;
    double expert_effective_gbps = 0.0;
    bool tp2_p2p_verified = false;
    double tp2_max_abs_diff = 0.0;
    bool pass = false;
};

struct StageDPlusBlackwellMetrics {
    Gate0BlackwellMetrics gate0;
    sub_isa::StartupCanaryReport sub_isa_report;
    double tsafe_device_idem_err = 0.0;
    double tsafe_device_orth_err = 0.0;
    double tsafe_post_rmsnorm_delta_kld = 0.0;
    uint32_t s9_gpu_nan = 0u;
    uint32_t s9_gpu_inf = 0u;
    uint32_t s9_gpu_negzero = 0u;
    int32_t  s9_gpu_argmax = 0;
    bool hsi_1m_3of3_pass = false;
    bool kvblk_v2_cold_restore_pass = false;
    bool vit_32l_pass = false;
    bool dspark_3l_pass = false;
    bool pass = false;
};

bool load_expert_slice_from_safetensors(const std::string& path, int expert_idx, int layer_id, ExpertShardSlice& out);
void make_synthetic_expert_slice(uint64_t seed, ExpertShardSlice& out);

void host_expert_fp64_reference(
    const float* x_in, int M, const ExpertShardSlice& ex, std::vector<double>& y_fp64);

bool run_blackwell_gate0_and_stage_dplus(
    const std::string& shard_path,
    const std::string& overlay_path,
    const std::string& real_logits_path,
    const std::string& vit_shard_path,
    int bench_m,
    StageDPlusBlackwellMetrics& out);

} // namespace dsv41
