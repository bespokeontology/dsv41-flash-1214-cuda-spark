// SPDX-License-Identifier: Apache-2.0
#pragma once
// DeepSeek-V4.1-Flash-1214 Blackwell (sm_120 & sm_121a) Pure-C++17 Configuration
// Uniform 4.125 bpw WHT128-HLUT4 across all 15,744 routed experts (zero HLUT2/HLUT3).

#include <cstddef>
#include <cstdint>

namespace dsv41 {

inline constexpr int kHiddenSize = 5120;
inline constexpr int kMoeInterSize = 2304;
inline constexpr int kDenseInterSize = 18432;
inline constexpr int kNumLayers = 40;
inline constexpr int kNumMlaLayers = 20;
inline constexpr int kNumCsa2Layers = 20;
inline constexpr int kNumRoutedExperts = 384;
inline constexpr int kTopK = 8;
inline constexpr int kNumMtpLayers = 3;
inline constexpr int kNumMtpExperts = 128;
inline constexpr int kTotalRoutedExperts = kNumLayers * kNumRoutedExperts + kNumMtpLayers * kNumMtpExperts; // 15,744
inline constexpr int kVocabSize = 129280;
inline constexpr int kMaxSeqLen = 1048576;
inline constexpr int kWhtBlock = 128;
inline constexpr int kTileDim = 32;
inline constexpr int kTileBytes = 528;
inline constexpr int kProjTiles = (kMoeInterSize / kTileDim) * (kHiddenSize / kTileDim); // 72 * 160 = 11,520
inline constexpr size_t kProjBytes = size_t(kProjTiles) * size_t(kTileBytes);            // 6,082,560 B
inline constexpr size_t kExpertBytes = 3u * kProjBytes;                                  // 18,247,680 B
inline constexpr int kSignsHWords = kHiddenSize / 64;                                    // 80
inline constexpr int kSignsIWords = kMoeInterSize / 64;                                  // 36
inline constexpr float kSwigluLimit = 10.0f;
inline constexpr int kVitLayers = 32;
inline constexpr int kVitHidden = 1152;
inline constexpr int kAppliedOntologyStartLayer = 36;
inline constexpr int kAppliedOntologyEndLayer = 39;

struct BlackwellProfileSpec {
    const char* name;
    const char* host_isa;
    const char* cuda_arch;
    int gpu_count;
    int gpu_vram_gib;
    int host_ram_gib;
    const char* parallelism;
};

inline constexpr BlackwellProfileSpec kBlackwellProfiles[3] = {
    {"g4-standard-96",  "x86_64",  "sm_120",  2, 192, 384, "TP2/EP2/CP2 + PCIe P2P / NCCL + DDR5 Engram"},
    {"g4-standard-192", "x86_64",  "sm_120",  4, 384, 768, "TP4/EP4/CP4 + 100% HBM/GDDR7 Spine + Experts"},
    {"dgx-spark-gb10",  "aarch64", "sm_121a", 2, 256, 256, "2x/4x Grace Blackwell GB10 Unified LPDDR5X + ConnectX-7"},
};

// Canonical 8 positive symmetric Gaussian Lloyd-Max HLUT4 centroids
inline constexpr float kHlut4Levels8[8] = {
    0.12840031f, 0.38805506f, 0.65678930f, 0.94234383f,
    1.25620780f, 1.61802685f, 2.06902575f, 2.73262072f
};

// Exact 528-byte 32x32 uniform 4.125 bpw WHT128-HLUT4 tile (bit-identical to Track 1 & Track 2)
struct alignas(16) Hlut4Tile32x32 {
    uint32_t q_nib4[128];
    uint16_t scales_f16[8];
};
static_assert(sizeof(Hlut4Tile32x32) == 528, "Hlut4Tile32x32 must be exactly 528 bytes");

} // namespace dsv41
