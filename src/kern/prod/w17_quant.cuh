// Common W17 activation rounding for the standalone pass, WY norm and QSA epilogues.
#pragma once

#include <cuda_fp8.h>
#include <cstdint>

namespace fp4::kern::w17 {

__device__ __forceinline__ float away(float v) {
    return __uint_as_float(v == 0.0f ? 0u : (__float_as_uint(v) | 1u));
}

__device__ __forceinline__ unsigned e2m1_pair_away(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    unsigned x;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; cvt.u32.u8 %0, p; }"
        : "=r"(x)
        : "f"(away(a)), "f"(away(b)));
    return x;
#else
    auto q1 = [](float v) -> unsigned {
        const float a = fabsf(v);
        const unsigned m = (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.0f);
        return ((v < 0.0f && m) ? 8u : 0u) | m;
    };
    return q1(a) | (q1(b) << 4);
#endif
}

// One scale per 16 BF16-rounded values. The reciprocal is RN in all three paths.
__device__ __forceinline__ float inverse_scale(float am, uint8_t& bits) {
    const float raw = fminf(fmaxf(__fmul_rn(am, 1.0f / 6.0f), 1e-12f), 448.0f);
    const __nv_fp8_e4m3 sc(raw);
    bits = sc.__x;
    const float sf = static_cast<float>(sc);
    return sf > 0.0f ? __fdiv_rn(1.0f, sf) : 0.0f;
}

}  // namespace fp4::kern::w17
