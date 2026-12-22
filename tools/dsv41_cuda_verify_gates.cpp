// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Gate-0 + Stage D+ Verifier for DeepSeek-V4.1-Flash-1214 Blackwell (sm_120 & sm_121a)
// Also compiles cleanly on host x86_64 and aarch64 (ENABLE_CUDA=0) for deterministic cross-ISA CI.

#include "dsv41_applied_ontology.hpp"
#include "dsv41_cuda_runtime.hpp"
#include "dsv41_json.hpp"
#include "platform_simd.hpp"

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <string>

int main(int argc, char** argv) {
    std::string shard_path;
    std::string overlay_path;
    std::string real_logits_path;
    std::string vit_shard_path;
    std::string gate0_out;
    std::string stage_d_out;
    std::string profile = "g4-standard-12";
    int bench_m = 64;

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--shard" && i + 1 < argc) shard_path = argv[++i];
        else if (a == "--overlay" && i + 1 < argc) overlay_path = argv[++i];
        else if (a == "--real-logits" && i + 1 < argc) real_logits_path = argv[++i];
        else if (a == "--vit-shard" && i + 1 < argc) vit_shard_path = argv[++i];
        else if (a == "--gate0-json" && i + 1 < argc) gate0_out = argv[++i];
        else if (a == "--stage-d-json" && i + 1 < argc) stage_d_out = argv[++i];
        else if (a == "--profile" && i + 1 < argc) profile = argv[++i];
        else if (a == "--bench-m" && i + 1 < argc) bench_m = std::atoi(argv[++i]);
    }

    dsv41::StageDPlusBlackwellMetrics m{};
    const bool ok = dsv41::run_blackwell_gate0_and_stage_dplus(
        shard_path, overlay_path, real_logits_path, vit_shard_path, bench_m, m);

    char date_buf[32]{};
    const std::time_t now = std::time(nullptr);
    std::tm gmt{};
    gmtime_r(&now, &gmt);
    std::strftime(date_buf, sizeof(date_buf), "%Y-%m-%d", &gmt);

    const auto op_dig = dsv41::applied_ontology::canonical_op_digest();

    dsv41::JsonValue g0 = dsv41::JsonValue::make_object();
    g0.set("schema", "bespokeontology.dsv41_1214_cuda_gate0.v1");
    g0.set("date_utc", std::string(date_buf));
    g0.set("profile", profile);
    g0.set("host_simd_arch", dsv41::host_simd_arch_name());
    g0.set("cuda_enabled", m.gate0.cuda_enabled);
    g0.set("gpu_count", m.gate0.gpu_count);
    g0.set("device_name", m.gate0.device_name);
    g0.set("sm_major", m.gate0.sm_major);
    g0.set("sm_minor", m.gate0.sm_minor);
    g0.set("real_shard", m.gate0.real_shard);
    g0.set("data_start_bytes", int64_t(m.gate0.data_start_bytes));
    g0.set("hidden_size", dsv41::kHiddenSize);
    g0.set("moe_intermediate_size", dsv41::kMoeInterSize);
    g0.set("min_cos_vs_fp64", m.gate0.min_cos_vs_fp64);
    g0.set("mean_cos_vs_fp64", m.gate0.mean_cos_vs_fp64);
    g0.set("row0_bit_exact_m1_to_m10", m.gate0.row0_bit_exact_m1_to_m10);
    g0.set("swiglu10_max_abs", m.gate0.swiglu10_max_abs);
    g0.set("rope1m_circle_err", m.gate0.rope1m_circle_err);
    g0.set("expert_latency_ms", m.gate0.expert_latency_ms);
    g0.set("expert_effective_gbps", m.gate0.expert_effective_gbps);
    g0.set("tp2_p2p_verified", m.gate0.tp2_p2p_verified);
    g0.set("tp2_max_abs_diff", m.gate0.tp2_max_abs_diff);
    g0.set("status", m.gate0.pass ? "PASS" : "FAIL");

    dsv41::JsonValue sd = dsv41::JsonValue::make_object();
    sd.set("schema", "bespokeontology.dsv41_1214_cuda_stage_dplus.v1");
    sd.set("date_utc", std::string(date_buf));
    sd.set("profile", profile);
    sd.set("host_simd_arch", dsv41::host_simd_arch_name());
    sd.set("cuda_enabled", m.gate0.cuda_enabled);
    sd.set("gpu_count", m.gate0.gpu_count);
    sd.set("device_name", m.gate0.device_name);
    sd.set("op_manifest_sha512", op_dig.hex);
    sd.set("gate0_pass", m.gate0.pass);
    sd.set("min_cos_vs_fp64", m.gate0.min_cos_vs_fp64);
    sd.set("row0_bit_exact_m1_to_m10", m.gate0.row0_bit_exact_m1_to_m10);
    sd.set("sub_isa_9of9_pass", m.sub_isa_report.pass);
    sd.set("tsafe_device_idem_err", m.tsafe_device_idem_err);
    sd.set("tsafe_device_orth_err", m.tsafe_device_orth_err);
    sd.set("tsafe_post_rmsnorm_delta_kld", m.tsafe_post_rmsnorm_delta_kld);
    sd.set("s9_gpu_nan", int64_t(m.s9_gpu_nan));
    sd.set("s9_gpu_inf", int64_t(m.s9_gpu_inf));
    sd.set("s9_gpu_negzero", int64_t(m.s9_gpu_negzero));
    sd.set("s9_gpu_argmax", int64_t(m.s9_gpu_argmax));
    sd.set("hsi_1m_3of3_pass", m.hsi_1m_3of3_pass);
    sd.set("kvblk_v2_cold_restore_pass", m.kvblk_v2_cold_restore_pass);
    sd.set("vit_32l_pass", m.vit_32l_pass);
    sd.set("dspark_3l_pass", m.dspark_3l_pass);
    sd.set("tp2_p2p_verified", m.gate0.tp2_p2p_verified);
    sd.set("status", ok ? "PASS" : "FAIL");

    const std::string g0_str = g0.dumps_compact() + "\n";
    const std::string sd_str = sd.dumps_compact() + "\n";

    if (!gate0_out.empty()) {
        std::ofstream ofs(gate0_out);
        ofs << g0_str;
    }
    if (!stage_d_out.empty()) {
        std::ofstream ofs(stage_d_out);
        ofs << sd_str;
    }

    std::printf("[DSV41-CUDA-GATES] device=%s gpus=%d sm=%d%d real_shard=%d min_cos=%.7f row0_exact=%d s1_s9=%d tsafe_kld=%.6e status=%s\n",
                m.gate0.device_name.c_str(), m.gate0.gpu_count, m.gate0.sm_major, m.gate0.sm_minor,
                int(m.gate0.real_shard), m.gate0.min_cos_vs_fp64, int(m.gate0.row0_bit_exact_m1_to_m10),
                int(m.sub_isa_report.pass), m.tsafe_post_rmsnorm_delta_kld,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
