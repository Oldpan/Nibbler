// moe_a8.cuh - part of moe.cu (included inside its anonymous namespace, after ExpertTile): the routed experts as
// W4A8 on the 8-bit tensor rate (stage 2 group moe_a8, MoeLayer::a8; README "W4A8"). Not the bits of A16: a
// budgeted quality loss for speed.
//
// Arithmetic (one form for the prompt and the decode path, design A1):
// - Activations (x = the f16 rows xh; h = silu(c g) (c u) in f32) as MXFP8: per 32 values k = ceil(log2(amax / 448))
//   as frexp(amax * (1 / 448)) gives it (k - 1 when the mantissa is exactly 0.5), clamped to [-127, 127], the scale
//   byte k + 127 (UE8M0; an all-zero block gets byte 0 and zero codes), each value E4M3(v 2^-k), RN, satfinite.
// - Weights: NVFP4 as stored, transcoded per 16-value block: e = floor(log2(max(s_a, s_b))) of the block pair that
//   forms a 32-value MX block, r = E4M3(s_own 2^-e) (RN), each weight E4M3(code r) (RN; exact unless code r needs a
//   5th significant bit). The mma applies 2^e (UE8M0) to A and 2^k to B; weight_scale_2 in the epilogue.
// - Product: kind::mxf8f6f4.block_scale m16n8k32 (e4m3 x e4m3), one chain over K: per 64-value step the mma of
//   values 0..31, then the one of values 32..63, steps ascending (no K-plan tree). K slots inside an mma are
//   permuted (lane t holds values 8t..8t+7 of the half-step, A and B alike), which does not change the sum.
// The row layout of the 8-bit activations ("lane order"): per 64-value step 64 bytes, chunk t (16 bytes) = values
// 8t..8t+7 then 32+8t..39+8t, so a lane's B fragments of both mma of a step are one 16-byte load. Scales: one byte
// per 32 values, in value order.
//
// The gate+up product is always the above. h and the down product (form H4):
// - h = f16(silu(c g) (c u)) as int8 with a power-of-two scale per 32 values: 2^k = the smallest power of two >=
//   amax / 127 (amax of the f16 values), code = RN(h 2^-k) clamped to +-127 (the gate emulation's kAfI8G, tests/gate
//   README "h forms"), scale byte k + 127 (127 for an all-zero block). Down weights: int8 with a power of two per 32
//   values, transcoded in registers (as the emulation's wfake_i8): w = code s16 (exact), 2^e = the smallest power of
//   two >= amax / 127 of the 32 values, weight = RN(w 2^-e) clamped. Product: s8 x s8 m16n8k32 per 32-value block
//   (the integer sum exact), then acc = fma(dot 2^e_w, 2^k_h, acc) in f32, blocks ascending (one rounding per block:
//   the scaling is exact).
// (Forms E1, h as MXFP8 with the down as gate+up, and E2, h as f16 with the A16 down, were removed 2026-12-22.)
#pragma once

namespace a8 {

constexpr int kH4 = 0;   // the prompt kernel's FORM: MoeLayer::a8 (W4A8, h and down int8)
constexpr int kK4 = 3;   // MoeLayer::a4 (k4x2, prompt kernel only; below "k4x2")
constexpr int kK4x1 = 4;                    // MoeLayer::a4 == 2 (opt-in 1-term NVFP4 prefill, Phase 2 --prompt-fp4-moe)

constexpr int kBN = 64, kNI = 8, kST = 4, kU = 2, kLA = kST - kU;
constexpr int kABytes = 8 * 512, kBBytes = kBN * 64, kStage = kABytes + kBBytes;
constexpr int kOffRA = kST * kStage;            // A scale ring: 2 slots of 8 tiles x 256 B (4 steps)
constexpr int kOffRB = kOffRA + 2 * 2048;       // B scale ring: 2 slots of 64 rows x 16 B (8 steps)
constexpr int kOffLut = kOffRB + 2 * 1024;      // 64 x uint2: E4M3(r m) for the 8 code magnitudes m
constexpr int kOffWmax = kOffLut + 64 * 8;      // [8 m16 tiles][64 columns] f32: block maxima of h (gate+up epilogue)
constexpr int kOffInv = kOffWmax + 8 * kBN * 4; // [2 blocks][64 columns] f32: 2^-k of h
constexpr int kOffLut8 = kOffInv + 2 * kBN * 4; // 97 x uint2: int8 codes of the 8 code magnitudes per residual (H4)
constexpr int kOffPrep = kOffLut8 + 100 * 8;
constexpr int kXRow = kMoeHidden, kXScale = kMoeHidden / 32;   // bytes per x row: codes, scales
constexpr int kHRow = kMoeInner, kHScale = kMoeInner / 32;

// ---- single instructions -------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t e4m3x2_from_f16x2(uint32_t v) {   // RN, satfinite; low half -> low byte
    uint16_t d;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(v));
    return d;
}
__device__ __forceinline__ uint32_t e4m3x2_from_f32(float lo, float hi) {   // RN, satfinite; lo -> low byte
    uint16_t d;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(hi), "f"(lo));
    return d;
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
    return d;
}
// D += (A 2^ea) (B 2^eb), E4M3 x E4M3, K = 32. Scale bytes: BA / BB of sa / sb; lane 4g gives row g's (A) and column
// g's (B) scale, lane 4g + 1 row g + 8's (thread-id 0).
template <int BA, int BB>
__device__ __forceinline__ void mma8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                     uint32_t b1, uint32_t sa, uint32_t sb) {
    asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "n"(BA), "n"(0), "n"(BB), "n"(0));
}

// ---- the arithmetic's pieces -------------------------------------------------------------------------------------
// MX block exponent of a block whose largest magnitude is amax (Flux's / b12x's form), and 2^-k.
__device__ __forceinline__ int mx_k(float amax) {
    if (!(amax > 0.f)) return -127;
    int e;
    const float m = frexpf(__fmul_rn(amax, 1.0f / 448.0f), &e);
    const int k = m == 0.5f ? e - 1 : e;
    return max(-127, min(127, k));
}
__device__ __forceinline__ uint32_t mx_byte(float amax) { return amax > 0.f ? static_cast<uint32_t>(mx_k(amax) + 127) : 0u; }
__device__ __forceinline__ float mx_inv(int k) { return __int_as_float((127 - k) << 23); }

// LUT entry for residual r (E4M3 byte < 64): bytes E4M3(r m) for m = 0, 0.5, 1, 1.5 (lo) and 2, 3, 4, 6 (hi).
__device__ __forceinline__ uint2 lut_entry(uint32_t r) {
    const float v = __half2float(__ushort_as_half(static_cast<uint16_t>(ptx::e4m3x2_to_f16x2(r) & 0xffffu)));
    return make_uint2(e4m3x2_from_f32(0.f, 0.5f * v) | e4m3x2_from_f32(v, 1.5f * v) << 16,
                      e4m3x2_from_f32(2.f * v, 3.f * v) | e4m3x2_from_f32(4.f * v, 6.f * v) << 16);
}
// 8 E2M1 codes (value i in nibble i) to E4M3 through the residual's LUT entry: lo = values 0..3, hi = 4..7.
__device__ __forceinline__ void tc8(uint32_t w, uint2 L, uint32_t& lo, uint32_t& hi) {
    const uint32_t m = w & 0x77777777u, w4 = w << 4;
    lo = prmt(L.x, L.y, m) | (prmt(w, w4, 0x9D8Cu) & 0x80808080u);
    hi = prmt(L.x, L.y, m >> 16) | (prmt(w, w4, 0xBFAEu) & 0x80808080u);
}
// Lane (g, t)'s scale word of a weight step (fragment-order scale bytes {(g, b), (g, b + 2), (g + 8, b), (g + 8, b + 2)},
// b = t / 2, the 16-value blocks of the step) -> the residuals (r01: row g blocks b, b + 2; r23: row g + 8) and the
// A scale word of the lane (bytes 0, 1: the UE8M0 of values 0..31 and 32..63 of row g (t even) or g + 8 (t odd)).
// Partner blocks b ^ 1 come from lane t ^ 2.
__device__ __forceinline__ void wscale(uint32_t s4, int t, uint32_t& r01, uint32_t& r23, uint32_t& sa) {
    const uint32_t c01 = ptx::e4m3x2_to_f16x2(s4), c23 = ptx::e4m3x2_to_f16x2(s4 >> 16);
    const uint32_t p01 = __shfl_xor_sync(0xffffffffu, c01, 2), p23 = __shfl_xor_sync(0xffffffffu, c23, 2);
    const uint32_t E01 = hmax2(c01 & 0x7C007C00u, p01 & 0x7C007C00u), E23 = hmax2(c23 & 0x7C007C00u, p23 & 0x7C007C00u);
    r01 = e4m3x2_from_f16x2(ptx::hmul2(c01, 0x78007800u - E01));
    r23 = e4m3x2_from_f16x2(ptx::hmul2(c23, 0x78007800u - E23));
    const uint32_t E = t & 1 ? E23 : E01;
    sa = (((E >> 10) & 0x1fu) | ((E >> 18) & 0x1f00u)) + 0x7070u;
}

// ---- H4: int8 with a power of two per 32 values ---------------------------------------------------------------------
constexpr int kLut8 = 97;
constexpr float kMagic = 12582912.f;   // 1.5 2^23: the mma's s32 sum + its bits = this float + the sum (|sum| < 2^22)
constexpr uint32_t kMagicBits = 0x4B400000u;
// The smallest k with m <= 127 2^k, for m > 0: equals pow2_at_least(RN(m / 127)) of the emulation for every m with at
// most 11 significant bits (no such m lies in (127 2^k, (127 + 2^-17) 2^k]). From the f32 bits / the f16 bits.
__device__ __forceinline__ int i8_k(float m) {
    const uint32_t b = __float_as_uint(m);
    return static_cast<int>(b >> 23) - 133 + ((b & 0x7fffffu) > 0x7e0000u);
}
__device__ __forceinline__ int i8_k16(uint32_t b) { return static_cast<int>(b >> 10) - 21 + ((b & 0x3ffu) > 0x3f0u); }
__device__ __forceinline__ float pow2f(int k) { return __int_as_float((k + 127) << 23); }
// LUT entry i (residual r = s_own 2^-e = (1 + c / 8) 2^d, i = 8 (d + 4) + c + 1; i = 0: r < 2^-4, every code 0): bytes
// min(RN(m r), 127) for the magnitudes m = 0, 0.5, 1, 1.5 (x) and 2, 3, 4, 6 (y).
__device__ __forceinline__ uint2 lut8_entry(int i) {
    if (i <= 0) return make_uint2(0u, 0u);
    const float r = ldexpf(1.f + 0.125f * static_cast<float>((i - 1) & 7), (i - 1) / 8 - 4);
    const float m[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    uint32_t b[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 8; ++j) b[j >> 2] |= static_cast<uint32_t>(fminf(rintf(m[j] * r), 127.f)) << (8 * (j & 3));
    return make_uint2(b[0], b[1]);
}
// 8 E2M1 codes (value i in nibble i, sign in bit 3) to int8 through LUT entry L: lo = values 0..3, hi = 4..7. P picks
// the magnitude's code for positive nibbles (a negative nibble's selector replicates the code's sign bit: 0); N the
// one of negative nibbles; -q per byte = (0x80 - q) ^ 0x80 (no borrow between bytes, q = 0 stays 0).
__device__ __forceinline__ void tci8(uint32_t w, uint2 L, uint32_t& lo, uint32_t& hi) {
    const uint32_t wn = w ^ 0x88888888u;
    lo = prmt(L.x, L.y, w) | ((0x80808080u - prmt(L.x, L.y, wn)) ^ 0x80808080u);
    hi = prmt(L.x, L.y, w >> 16) | ((0x80808080u - prmt(L.x, L.y, wn >> 16)) ^ 0x80808080u);
}
// Largest code magnitude of the 8 codes of w, as f16 (both halves).
__device__ __forceinline__ uint32_t cmax8(uint32_t w) {
    uint32_t o[4];
    tilecore::e2m1x8_to_f16x2(w & 0x77777777u, o);
    return hmax2(hmax2(o[0], o[1]), hmax2(o[2], o[3]));
}
// A lane's weight step (fragment order: wv.x row g values 8t.. of the half step 0, y row g + 8, z / w the same of half
// step 1; s4 the scale word as wscale's) to the int8 A fragments of the two mma and 2^e of the lane's blocks: sw[0], [1]
// half step 0 rows g, g + 8; sw[2], [3] half step 1. The 32-value block of a row lies in the 4 lanes of a quad.
__device__ __forceinline__ void tc_i8(const uint4& wv, uint32_t s4, const uint2* lut, uint32_t (&A0)[4], uint32_t (&A1)[4],
                                      float (&sw)[4]) {
    const uint32_t c01 = ptx::e4m3x2_to_f16x2(s4), c23 = ptx::e4m3x2_to_f16x2(s4 >> 16);
    const uint32_t S0 = prmt(c01, c23, 0x5410u), S1 = prmt(c01, c23, 0x7632u);   // own scales: (g, g + 8) per half step
    const uint32_t mx = cmax8(wv.x), my = cmax8(wv.y), mz = cmax8(wv.z), mw = cmax8(wv.w);
    uint32_t M0 = ptx::hmul2(hmax2(prmt(mx, my, 0x5410u), prmt(mx, my, 0x7632u)), S0);   // exact (6 bits, f16 range)
    uint32_t M1 = ptx::hmul2(hmax2(prmt(mz, mw, 0x5410u), prmt(mz, mw, 0x7632u)), S1);
    M0 = hmax2(M0, __shfl_xor_sync(0xffffffffu, M0, 1));
    M1 = hmax2(M1, __shfl_xor_sync(0xffffffffu, M1, 1));
    M0 = hmax2(M0, __shfl_xor_sync(0xffffffffu, M0, 2));
    M1 = hmax2(M1, __shfl_xor_sync(0xffffffffu, M1, 2));
    auto one = [&](uint32_t m, uint32_t sc, uint32_t w, uint32_t& lo, uint32_t& hi, float& e) {
        const int k = m ? i8_k16(m) : 0;
        const int i = m && sc ? min(max(static_cast<int>(sc >> 7) - 8 * k - 87, 0), kLut8 - 1) : 0;
        e = pow2f(k);
        tci8(w, lut[i], lo, hi);
    };
    one(M0 & 0xffffu, S0 & 0xffffu, wv.x, A0[0], A0[2], sw[0]);
    one(M0 >> 16, S0 >> 16, wv.y, A0[1], A0[3], sw[1]);
    one(M1 & 0xffffu, S1 & 0xffffu, wv.z, A1[0], A1[2], sw[2]);
    one(M1 >> 16, S1 >> 16, wv.w, A1[1], A1[3], sw[3]);
}
// d = the s32 sum + kMagicBits (the C operand), K = 32.
__device__ __forceinline__ void mma_i8(uint32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(kMagicBits));
}
// acc += sum 2^e_row 2^k_col: x = fma(sum + kMagic, 2^e, -kMagic 2^e) = sum 2^e exactly, then one rounding.
// d / acc: [0] row g col 2t, [1] row g col 2t + 1, [2] row g + 8 col 2t, [3] row g + 8 col 2t + 1.
__device__ __forceinline__ void acc_i8(float (&acc)[4], const uint32_t (&d)[4], float e0, float e1, float h0, float h1) {
    acc[0] = __fmaf_rn(__fmaf_rn(__uint_as_float(d[0]), e0, -kMagic * e0), h0, acc[0]);
    acc[1] = __fmaf_rn(__fmaf_rn(__uint_as_float(d[1]), e0, -kMagic * e0), h1, acc[1]);
    acc[2] = __fmaf_rn(__fmaf_rn(__uint_as_float(d[2]), e1, -kMagic * e1), h0, acc[2]);
    acc[3] = __fmaf_rn(__fmaf_rn(__uint_as_float(d[3]), e1, -kMagic * e1), h1, acc[3]);
}
// h (f32, rounded to f16 here) of a block with amax a (of the f16 values) -> its int8 code; the block's scale byte.
__device__ __forceinline__ float h16r(float h) { return __half2float(__float2half_rn(h)); }
__device__ __forceinline__ float i8_inv(float a) { return a > 0.f ? pow2f(-i8_k(a)) : 0.f; }
__device__ __forceinline__ uint32_t i8_byte(float a) { return a > 0.f ? static_cast<uint32_t>(i8_k(a) + 127) : 127u; }
__device__ __forceinline__ uint32_t i8_code(float h, float inv) {
    return static_cast<uint32_t>(min(max(__float2int_rn(h * inv), -127), 127)) & 0xffu;
}
// 2^k of scale byte b (byte j of v).
__device__ __forceinline__ float sbyte(uint32_t v, int j) { return __uint_as_float(((v >> (8 * j)) & 0xffu) << 23); }

// ---- x -> MXFP8 rows (lane order) ---------------------------------------------------------------------------------
// Values 8 j .. 8 j + 7 of row r (f16 words w), by the thread of lane 4 i + (j % 4) of a full warp whose 4 lanes
// 4 i .. 4 i + 3 hold the 4 groups of one 32-value block.
__device__ __forceinline__ void quant_x8(const uint32_t (&w)[4], size_t r, int j, uint8_t* xq, uint8_t* xs) {
    float v[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w[p]));
        v[2 * p] = f.x, v[2 * p + 1] = f.y;
    }
    float a = 0.f;
#pragma unroll
    for (int p = 0; p < 8; ++p) a = fmaxf(a, fabsf(v[p]));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    const float inv = mx_inv(mx_k(a));
    uint2 o = make_uint2(0u, 0u);
    if (a > 0.f) {
        o.x = e4m3x2_from_f32(v[0] * inv, v[1] * inv) | e4m3x2_from_f32(v[2] * inv, v[3] * inv) << 16;
        o.y = e4m3x2_from_f32(v[4] * inv, v[5] * inv) | e4m3x2_from_f32(v[6] * inv, v[7] * inv) << 16;
    }
    const int s = j >> 3, jj = j & 7;
    *reinterpret_cast<uint2*>(xq + r * kXRow + s * 64 + (jj & 3) * 16 + (jj >> 2) * 8) = o;
    if ((j & 3) == 0) xs[r * kXScale + (j >> 2)] = static_cast<uint8_t>(mx_byte(a));
}

// Prompt chunks: thread i of the grid = values 8 (i % 256) .. of row i / 256 (a row is 8 whole warps).
__global__ void __launch_bounds__(256) xq_kernel(const uint16_t* xh, int ldx, int ncap, const int* n_live, uint8_t* xq,
                                                 uint8_t* xs) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    const size_t r = i >> 8;
    if (r >= static_cast<size_t>(n)) return;
    const uint4 q = *reinterpret_cast<const uint4*>(xh + r * ldx + 8 * (i & 255));
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
    quant_x8(w, r, static_cast<int>(i & 255), xq, xs);
}

// ---- k4x2 (MoeLayer::a4, prompt chunks only; README "k4x2") -------------------------------------------------------
// Activations x (the f16 rows) and h (f16(silu(c g) (c u)), as A16 rounds it) as two NVFP4 terms. Per 16-value block
// with largest magnitude m, unit s (the layer's input_scale) and r6 = RN(1 / (6 s)) (host): k = E4M3(m r6) (RN,
// satfinite), q = k s, inv = RN(1 / q) (0 when q = 0), code = E2M1(v inv) (RN, ties to the even code, satfinite, sign
// kept), and the residual RN(v - value(code) q) (one fma). Term 0 on v, term 1 the same on term 0's residual (same s).
// Products: kind::mxf4nvf4 m16n8k64 (scale_vec::4X: an E4M3 scale per 16 values on both sides), the weights exactly as
// stored (codes and E4M3 block scales of the checkpoint, K3 fragment order), per K step term 0's mma then term 1's
// into one accumulator, steps ascending; the epilogue multiplies by weight_scale_2 s. Row form: moe.h moe_a4_row_bytes.
constexpr int kA4X = moe_a4_row_bytes(kMoeHidden), kA4H = moe_a4_row_bytes(kMoeInner);   // 2,304 and 576 bytes
constexpr int kA4X1 = kMoeHidden / 2 + kMoeHidden / 16, kA4H1 = kMoeInner / 2 + kMoeInner / 16;   // 1,152 and 288 bytes (k4x1)

// D += A B, A = 16 weight rows (codes, scales sa: lane 4g row g's 4 block bytes, lane 4g + 1 row g + 8's), B = 8 columns
// (b0 values 8t.., b1 values 32 + 8t.. of the step; scales sb: lane 4g column g's 4 block bytes). K = 64.
__device__ __forceinline__ void mma_fp4(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa,
                                        uint32_t sb) {
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
// Four f32 to E2M1 codes in nibbles 0..3 (a0, a1, b0, b1), RN, satfinite.
__device__ __forceinline__ uint32_t e2m1x4(float a0, float a1, float b0, float b1) {
    uint32_t d;
    asm("{ .reg .b8 x, y; .reg .b16 h; cvt.rn.satfinite.e2m1x2.f32 x, %2, %1; cvt.rn.satfinite.e2m1x2.f32 y, %4, %3; "
        "mov.b16 h, {x, y}; cvt.u32.u16 %0, h; }"
        : "=r"(d)
        : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
    return d;
}
// The block scale of largest magnitude m: its E4M3 byte, q = k s and inv = RN(1 / q).
__device__ __forceinline__ uint32_t k4_scale(float m, float s, float r6, float& q, float& inv) {
    const uint32_t kb = e4m3x2_from_f32(__fmul_rn(m, r6), 0.f) & 0xffu;
    q = __fmul_rn(__half2float(__ushort_as_half(static_cast<uint16_t>(ptx::e4m3x2_to_f16x2(kb) & 0xffffu))), s);
    inv = q > 0.f ? __frcp_rn(q) : 0.f;
    return kb;
}
// v0, v1 -= the values of code byte c (low nibble v0) times q.
__device__ __forceinline__ void k4_residual(uint32_t c, float q, float& v0, float& v1) {
    const uint32_t d = ptx::e2m1x2_to_f16x2(c);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&d));
    v0 = __fmaf_rn(-f.x, q, v0);
    v1 = __fmaf_rn(-f.y, q, v1);
}

// x -> k4x2 rows, one CTA per row: thread i = values 8 i .. 8 i + 7 (step i / 8; a 16-value block is lanes i, i ^ 1).
__global__ void __launch_bounds__(256) xq4_kernel(const uint16_t* xh, int ldx, int ncap, const int* n_live, float s,
                                                  float r6, uint8_t* xq) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap, r = blockIdx.x;
    if (r >= n) return;
    const int i = threadIdx.x, st = i >> 3, j = i & 7, lane = i & 31;
    const uint4 u = *reinterpret_cast<const uint4*>(xh + static_cast<size_t>(r) * ldx + 8 * i);
    const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
    float v[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&uw[p]));
        v[2 * p] = f.x, v[2 * p + 1] = f.y;
    }
    uint8_t* row = xq + static_cast<size_t>(r) * kA4X;
    uint32_t kb[2];
#pragma unroll
    for (int term = 0; term < 2; ++term) {
        float a = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) a = fmaxf(a, fabsf(v[p]));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        float q, inv;
        kb[term] = k4_scale(a, s, r6, q, inv);
        const uint32_t c = e2m1x4(__fmul_rn(v[0], inv), __fmul_rn(v[1], inv), __fmul_rn(v[2], inv), __fmul_rn(v[3], inv)) |
                           e2m1x4(__fmul_rn(v[4], inv), __fmul_rn(v[5], inv), __fmul_rn(v[6], inv), __fmul_rn(v[7], inv)) << 16;
        *reinterpret_cast<uint32_t*>(row + st * 64 + 16 * (j & 3) + 4 * (j >> 2) + 8 * term) = c;
        if (term == 0)
#pragma unroll
            for (int p = 0; p < 4; ++p) k4_residual(c >> (8 * p), q, v[2 * p], v[2 * p + 1]);
    }
    const int base = lane & ~7;   // the step's 8 lanes; block b's scale is in lane base + 2 b
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        w0 |= __shfl_sync(0xffffffffu, kb[0], base + 2 * b) << (8 * b);
        w1 |= __shfl_sync(0xffffffffu, kb[1], base + 2 * b) << (8 * b);
    }
    if (j == 0) *reinterpret_cast<uint2*>(row + kMoeHidden + (st >> 2) * 32 + (st & 3) * 8) = make_uint2(w0, w1);
}

// Opt-in 1-term NVFP4 x quantizer (MoeLayer::a4 == 2, k4x1): half the bytes and bandwidth of xq4_kernel.
__global__ void __launch_bounds__(256) xq4x1_kernel(const uint16_t* xh, int ldx, int ncap, const int* n_live, float s,
                                                    float r6, uint8_t* xq) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap, r = blockIdx.x;
    if (r >= n) return;
    const int i = threadIdx.x, st = i >> 3, j = i & 7, lane = i & 31;
    const uint4 u = *reinterpret_cast<const uint4*>(xh + static_cast<size_t>(r) * ldx + 8 * i);
    const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
    float v[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&uw[p]));
        v[2 * p] = f.x, v[2 * p + 1] = f.y;
    }
    uint8_t* row = xq + static_cast<size_t>(r) * kA4X1;
    float a = 0.f;
#pragma unroll
    for (int p = 0; p < 8; ++p) a = fmaxf(a, fabsf(v[p]));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    float q, inv;
    const uint32_t kb = k4_scale(a, s, r6, q, inv);
    const uint32_t c = e2m1x4(__fmul_rn(v[0], inv), __fmul_rn(v[1], inv), __fmul_rn(v[2], inv), __fmul_rn(v[3], inv)) |
                       e2m1x4(__fmul_rn(v[4], inv), __fmul_rn(v[5], inv), __fmul_rn(v[6], inv), __fmul_rn(v[7], inv)) << 16;
    *reinterpret_cast<uint32_t*>(row + st * 32 + 8 * (j & 3) + 4 * (j >> 2)) = c;
    const int base = lane & ~7;
    uint32_t w0 = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) w0 |= __shfl_sync(0xffffffffu, kb, base + 2 * b) << (8 * b);
    if (j == 0) *reinterpret_cast<uint32_t*>(row + kMoeHidden / 2 + (st >> 2) * 16 + (st & 3) * 4) = w0;
}

// ---- decode (moe(), 1..32 rows): routed gate+up and down on the jobs of the top-k kernel ------------------------
// One CTA item = 4 m16 tiles (64 weight rows: for gate+up one 32-unit block of h) of one job, warp w = tile w; every
// warp runs the whole K for its 16 rows and the job's columns (NI n8 tiles): the same mma sequence per column as the
// prompt kernel, so the same bits (A1). Weights stream from memory (fragment order, 16 B per lane and step, in
// double-buffered groups of 4 steps), the 8-bit activations come from L2/L1. Gate+up writes h as int8 rows, the down
// product runs s8 x s8 (H4). SC5 (MoeLayer::sc5): scales = the sc5 codes, ovf = the escape table (sc5.h).
// Launched as dec_kernel, or for the down at 9..32 rows as dec_dn3_kernel (below).
template <int NI, bool DOWN, bool SC5>
__device__ __forceinline__ void dec_body(const MoeJob* jobs, const int* njobs, const uint8_t* codes, const uint8_t* scales,
                                         const uint8_t* ovf, const float* scale2, const uint8_t* bq, const uint8_t* bs,
                                         uint8_t* hq, uint8_t* hs, void* y, int yf) {
    constexpr int K = DOWN ? kMoeInner : kMoeHidden, S = K / 64, PER = DOWN ? 32 : 16;   // items per job
    constexpr int BROW = DOWN ? kHRow : kXRow, BSC = DOWN ? kHScale : kXScale;
    constexpr bool I8 = DOWN;
    __shared__ uint2 lut[I8 ? kLut8 : 64];
    __shared__ float wmax[4][32];
    ptx::pdl_trigger();
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    if (I8 ? tid < kLut8 : tid < 64) lut[tid] = I8 ? lut8_entry(tid) : lut_entry(static_cast<uint32_t>(tid));
    ptx::pdl_wait();
    __syncthreads();
    const int items = *njobs * PER;
    for (int it = blockIdx.x; it < items; it += gridDim.x) {
        const MoeJob& jb = jobs[it / PER];
        const int mb = it % PER, n = jb.n, e = jb.expert;
        const int m16 = mb * 4 + w;
        const TileRef tr = DOWN ? expert_tile<SC5>(codes, scales, ovf, e, kMoeDnCodeBytes, kMoeDnScaleBytes, kMoeDnSc5Bytes, K, m16)
                                : expert_tile<SC5>(codes, scales, ovf, e, kMoeGuCodeBytes, kMoeGuScaleBytes, kMoeGuSc5Bytes, K, m16);
        const uint8_t* wp = tr.w + lane * 16;
        // group g4's scales: 16 raw bytes, or its coded quad: the nibbles, and at even quads the oct's plane word (the
        // tile header with the row bases loads once); an escaped tile (esc = its header, known once group 0 has
        // arrived) loads its K3 words from the side table instead
        uint32_t esc = 0, hdr = 0, pl = 0, B = 0;
        auto sload = [&](int q) {
            if constexpr (SC5) {
                if (esc) return ptx::ldw(sc5::raw(ovf, make_uint4(0u, 0u, 0u, esc), K, q, g, t));
                const int e5 = 2 * g + (t >> 1);
                const uint2 nb = sc5::ld8(tr.s + sc5::nib_off(q, e5));
                if ((q & 1) == 0) pl = sc5::ld4(tr.s + sc5::pl_off(K, q, e5));
                return make_uint4(nb.x, nb.y, pl, 0u);
            } else {
                return ptx::ldw(tr.s + (2 * g + (t >> 1)) * 16 + q * 256);
            }
        };
        auto sexp = [&](const uint4& c, int q) {   // odd quads: the plane word's high nibbles
            return sc5::expand(make_uint4(c.x, c.y, (q & 1) ? c.z >> 4 : c.z, 0u), B);
        };
        const uint8_t* brow[NI];
        const uint8_t* bsr[NI];
        const uint8_t* hsc[NI][2];   // I8: the h scales of columns 2t, 2t + 1 (the epilogue's)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int c = ni * 8 + g;
            const size_t r = c < n ? static_cast<size_t>(DOWN ? jb.pair[c] : jb.pair[c] >> 3) : 0;
            brow[ni] = c < n ? bq + r * BROW + t * 16 : nullptr;
            bsr[ni] = c < n ? bs + r * BSC : nullptr;
            if constexpr (I8)
#pragma unroll
                for (int pp = 0; pp < 2; ++pp) {
                    const int cc = ni * 8 + 2 * t + pp;
                    hsc[ni][pp] = cc < n ? bs + static_cast<size_t>(jb.pair[cc]) * BSC : nullptr;
                }
        }
        float cur[NI][4];
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) cur[ni][0] = cur[ni][1] = cur[ni][2] = cur[ni][3] = 0.f;
        // SC5: the coded scales load two groups ahead (s2) and expand at the end of the group before theirs, so the
        // expansion is off the path from a group's loads to its mma; sv = group g4's K3 words. Expanded at arrival,
        // and with the header and plane loaded every group, the codes lost 0-2.8 % of the decode layer to K3 at
        // 32 rows (kern_moe_tests sc5speed; src/kern/moe README "Scale codes")
        uint4 wv[4], sw4, wn[4], swn, sv = make_uint4(0u, 0u, 0u, 0u), s2 = sv;
#pragma unroll
        for (int k = 0; k < 4; ++k) wv[k] = ptx::ldw(wp + k * 512);
        sw4 = sload(0);
        if constexpr (SC5) {
            hdr = sc5::ld2(tr.s + 2 * g);
            if (S / 4 > 1) swn = sload(1);
        }
        for (int g4 = 0; g4 < S / 4; ++g4) {
            if (g4 + 1 < S / 4) {
#pragma unroll
                for (int k = 0; k < 4; ++k) wn[k] = ptx::ldw(wp + (4 * g4 + 4 + k) * 512);
                if constexpr (SC5) {
                    if (g4 + 2 < S / 4) s2 = sload(g4 + 2);
                } else {
                    swn = sload(g4 + 1);
                }
            }
            if constexpr (SC5) {
                if (g4 == 0) {   // group 0 on arrival; an escaped tile (warp-uniform, rare) waits once here and
                    if (hdr & sc5::kEsc) {   // reloads groups 1 and 2 raw at once, the later ones load raw
                        esc = hdr;
                        sv = ptx::ldw(sc5::raw(ovf, make_uint4(0u, 0u, 0u, esc), K, 0, g, t));
                        if (S / 4 > 1) swn = sload(1);
                        if (S / 4 > 2) s2 = sload(2);
                    } else {
                        B = sc5::bases(hdr);
                        sv = sexp(sw4, 0);
                    }
                }
            } else {
                sv = sw4;
            }
            if (!FP4_PROBE(::fp4::gpu::probe::kNoMath)) {   // bound probe (src/gpu/probe.h): loads kept, maths skipped
                uint4 bv[4][NI];
                uint32_t sb[4][NI];
#pragma unroll
                for (int k = 0; k < 4; ++k)
#pragma unroll
                    for (int ni = 0; ni < NI; ++ni) {
                        const int st = 4 * g4 + k;
                        bv[k][ni] = brow[ni] ? *reinterpret_cast<const uint4*>(brow[ni] + st * 64) : make_uint4(0u, 0u, 0u, 0u);
                        if constexpr (I8)   // bytes: column 2t half steps 0, 1; column 2t + 1 half steps 0, 1
                            sb[k][ni] = (hsc[ni][0] ? *reinterpret_cast<const uint16_t*>(hsc[ni][0] + 2 * st) : 0u) |
                                        (hsc[ni][1] ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(hsc[ni][1] + 2 * st)) << 16 : 0u);
                        else
                            sb[k][ni] = bsr[ni] ? *reinterpret_cast<const uint16_t*>(bsr[ni] + 2 * st) : 0x7f7fu;
                    }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t s4 = k == 0 ? sv.x : k == 1 ? sv.y : k == 2 ? sv.z : sv.w;
                    if constexpr (I8) {
                        uint32_t A0[4], A1[4];
                        float e[4];
                        tc_i8(wv[k], s4, lut, A0, A1, e);
#pragma unroll
                        for (int ni = 0; ni < NI; ++ni) {   // the mma first, then their scaling (as the prompt kernel)
                            uint32_t d0[4], d1[4];
                            mma_i8(d0, A0[0], A0[1], A0[2], A0[3], bv[k][ni].x, bv[k][ni].y);
                            mma_i8(d1, A1[0], A1[1], A1[2], A1[3], bv[k][ni].z, bv[k][ni].w);
                            acc_i8(cur[ni], d0, e[0], e[1], sbyte(sb[k][ni], 0), sbyte(sb[k][ni], 2));
                            acc_i8(cur[ni], d1, e[2], e[3], sbyte(sb[k][ni], 1), sbyte(sb[k][ni], 3));
                        }
                        continue;
                    }
                    uint32_t r01, r23, sa, A0[4], A1[4];
                    wscale(s4, t, r01, r23, sa);
                    tc8(wv[k].x, lut[r01 & 0xffu], A0[0], A0[2]);
                    tc8(wv[k].y, lut[r23 & 0xffu], A0[1], A0[3]);
                    tc8(wv[k].z, lut[r01 >> 8], A1[0], A1[2]);
                    tc8(wv[k].w, lut[r23 >> 8], A1[1], A1[3]);
#pragma unroll
                    for (int ni = 0; ni < NI; ++ni) mma8<0, 0>(cur[ni], A0[0], A0[1], A0[2], A0[3], bv[k][ni].x, bv[k][ni].y, sa, sb[k][ni]);
#pragma unroll
                    for (int ni = 0; ni < NI; ++ni) mma8<1, 1>(cur[ni], A1[0], A1[1], A1[2], A1[3], bv[k][ni].z, bv[k][ni].w, sa, sb[k][ni]);
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) wv[k] = wn[k];
            if constexpr (SC5) {
                if (g4 + 1 < S / 4) sv = esc ? swn : sexp(swn, g4 + 1);
                swn = s2;
            } else {
                sw4 = swn;
                (void)s2;
            }
        }
        if constexpr (DOWN) {
            const float sc = scale2[e];
#pragma unroll
            for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                for (int pp = 0; pp < 2; ++pp) {
                    const int c = ni * 8 + 2 * t + pp;
                    if (c >= n) continue;
                    const size_t o = static_cast<size_t>(jb.pair[c]) * kMoeHidden + 16 * m16 + g;
                    y_store(y, o, yf, sc * cur[ni][pp]);
                    y_store(y, o + 8, yf, sc * cur[ni][pp + 2]);
                }
        } else {   // h of units 8 m16 + g: the item is h block mb (step mb / 2 of down's K, half mb % 2, chunk w)
            const float sc = scale2[e];
            float hv[NI][2];
#pragma unroll
            for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                for (int pp = 0; pp < 2; ++pp) {
                    float h = silu(sc * cur[ni][pp]) * (sc * cur[ni][pp + 2]);
                    h = h16r(h);
                    hv[ni][pp] = h;
                    float a = fabsf(h);
                    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
                    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
                    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
                    if (g == 0) wmax[w][ni * 8 + 2 * t + pp] = a;
                }
            __syncthreads();
#pragma unroll
            for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                for (int pp = 0; pp < 2; ++pp) {
                    const int c = ni * 8 + 2 * t + pp;
                    const float a = fmaxf(fmaxf(wmax[0][c], wmax[1][c]), fmaxf(wmax[2][c], wmax[3][c]));
                    const uint32_t b = i8_code(hv[ni][pp], i8_inv(a));
                    const uint32_t pr = b | __shfl_down_sync(0xffffffffu, b, 4) << 8;
                    const uint32_t wd = pr | __shfl_down_sync(0xffffffffu, pr, 8) << 16;
                    if (c < n) {
                        const size_t pq = static_cast<size_t>(jb.pair[c]);
                        if ((g & 3) == 0) *reinterpret_cast<uint32_t*>(hq + pq * kHRow + (mb >> 1) * 64 + w * 16 + 8 * (mb & 1) + g) = wd;
                        if (w == 0 && g == 0) hs[pq * kHScale + mb] = static_cast<uint8_t>(i8_byte(a));
                    }
                }
            __syncthreads();   // wmax of the next item
        }
    }
}
// Gate+up at every size and the down product at 1..8 rows: the compiler's register choice (96-168 registers, 3-5
// CTAs per SM).
template <int NI, bool DOWN, bool SC5>
__global__ void __launch_bounds__(128) dec_kernel(const MoeJob* jobs, const int* njobs, const uint8_t* codes,
                                                  const uint8_t* scales, const uint8_t* ovf, const float* scale2, const uint8_t* bq,
                                                  const uint8_t* bs, uint8_t* hq, uint8_t* hs, void* y, int yf) {
    dec_body<NI, DOWN, SC5>(jobs, njobs, codes, scales, ovf, scale2, bq, bs, hq, hs, y, yf);
}
// The down product at 9..32 rows (NI >= 2) with at least 3 CTAs per SM (lever 17, README "Routed grids at decode
// sizes"): left alone ptxas gives it 128 / 136 / 255 registers at NI = 2 / 3 / 4 (4 / 3 / 2 CTAs per SM); capped at 168
// it runs 3 per SM and its time falls by about 1 / 4-6 / 7-15 %. At NI = 1 the cap would cost 4 -> 3 CTAs per SM and
// does not pay.
template <int NI, bool SC5>
__global__ void __launch_bounds__(128, 3) dec_dn3_kernel(const MoeJob* jobs, const int* njobs, const uint8_t* codes,
                                                         const uint8_t* scales, const uint8_t* ovf, const float* scale2,
                                                         const uint8_t* bq, const uint8_t* bs, uint8_t* hq, uint8_t* hs, void* y,
                                                         int yf) {
    dec_body<NI, true, SC5>(jobs, njobs, codes, scales, ovf, scale2, bq, bs, hq, hs, y, yf);
}

}  // namespace a8
