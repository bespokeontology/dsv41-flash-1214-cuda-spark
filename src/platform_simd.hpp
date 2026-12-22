// SPDX-License-Identifier: Apache-2.0
#pragma once
// Dual-Architecture Host SIMD & Hardware CRC32C Primitives (x86_64 AVX2/SSE4.2 & aarch64 NEON/CRC32)
// Zero Python anywhere.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(__CUDACC__)
#if defined(__x86_64__) || defined(_M_X64)
  #include <immintrin.h>
  #include <nmmintrin.h>
  #define DSV41_ARCH_X86_64 1
#elif defined(__aarch64__) || defined(_M_ARM64)
  #include <arm_acle.h>
  #include <arm_neon.h>
  #define DSV41_ARCH_AARCH64 1
#endif
#endif

namespace dsv41 {

inline const char* host_simd_arch_name() noexcept {
#if defined(DSV41_ARCH_X86_64)
    return "x86_64-avx2-sse42";
#elif defined(DSV41_ARCH_AARCH64)
    return "aarch64-neon-crc32cd";
#else
    return "generic-cpp17";
#endif
}

inline uint32_t simd_crc32c_sw(uint32_t crc, const void* data, size_t len) noexcept {
    static const std::array<uint32_t, 256> tbl = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return ~c;
}

inline uint32_t simd_crc32c_hw(uint32_t crc, const void* data, size_t len) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
#if defined(DSV41_ARCH_X86_64) && defined(__SSE4_2__)
    while (len > 0 && (reinterpret_cast<uintptr_t>(p) & 7u) != 0u) {
        c = _mm_crc32_u8(c, *p++);
        --len;
    }
    uint64_t c64 = uint64_t(c);
    while (len >= 8u) {
        uint64_t v = 0;
        std::memcpy(&v, p, 8);
        c64 = _mm_crc32_u64(c64, v);
        p += 8;
        len -= 8;
    }
    c = uint32_t(c64);
    while (len > 0) {
        c = _mm_crc32_u8(c, *p++);
        --len;
    }
    return ~c;
#elif defined(DSV41_ARCH_AARCH64) && (defined(__ARM_FEATURE_CRC32) || defined(__ARM_ARCH_8A))
    while (len > 0 && (reinterpret_cast<uintptr_t>(p) & 7u) != 0u) {
        c = __crc32cb(c, *p++);
        --len;
    }
    while (len >= 8u) {
        uint64_t v = 0;
        std::memcpy(&v, p, 8);
        c = __crc32cd(c, v);
        p += 8;
        len -= 8;
    }
    while (len > 0) {
        c = __crc32cb(c, *p++);
        --len;
    }
    return ~c;
#else
    (void)c;
    return simd_crc32c_sw(crc, data, len);
#endif
}

inline void simd_bf16_to_f32(const uint16_t* src, float* dst, size_t count) noexcept {
    size_t i = 0;
#if defined(DSV41_ARCH_X86_64) && defined(__AVX2__)
    for (; i + 8 <= count; i += 8) {
        __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u));
    }
#elif defined(DSV41_ARCH_AARCH64)
    for (; i + 4 <= count; i += 4) {
        uint16x4_t b = vld1_u16(src + i);
        uint32x4_t u = vshlq_n_u32(vmovl_u16(b), 16);
        vst1q_f32(dst + i, vreinterpretq_f32_u32(u));
    }
#endif
    for (; i < count; ++i) {
        uint32_t u = uint32_t(src[i]) << 16;
        std::memcpy(dst + i, &u, 4);
    }
}

inline void simd_f32_to_bf16_rne(const float* src, uint16_t* dst, size_t count) noexcept {
    size_t i = 0;
#if defined(DSV41_ARCH_X86_64) && defined(__AVX2__)
    const __m256i kBias = _mm256_set1_epi32(0x00007FFF);
    const __m256i kOne  = _mm256_set1_epi32(1);
    const __m256i kNanM = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i kInf  = _mm256_set1_epi32(0x7F800000);
    for (; i + 8 <= count; i += 8) {
        __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i is_nan = _mm256_cmpgt_epi32(_mm256_and_si256(u, kNanM), kInf);
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), kOne);
        __m256i r = _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(kBias, lsb)), 16);
        __m256i qnan = _mm256_or_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(0x0040));
        __m256i res = _mm256_blendv_epi8(r, qnan, is_nan);
        __m128i lo = _mm256_castsi256_si128(res);
        __m128i hi = _mm256_extracti128_si256(res, 1);
        __m128i packed = _mm_packus_epi32(lo, hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), packed);
    }
#endif
    for (; i < count; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, src + i, 4);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            dst[i] = uint16_t((u >> 16) | 0x0040u);
        } else {
            u += 0x00007FFFu + ((u >> 16) & 1u);
            dst[i] = uint16_t(u >> 16);
        }
    }
}

} // namespace dsv41
