// head2.cu - the stage-2 output head (design A15, spec 07 7.2): two byte planes of an int16 fixed-point head in
// place of the BF16 lm_head. Pass 1 multiplies the high plane, pass 2 rescores with both planes the ids whose upper
// bound reaches the K-th largest lower bound (proof in README "Stage 2"), the full pass multiplies both planes for
// rows that need every logit. Every product of a weight row is one function of that row and the activation row (the
// same mma chain in pass 1, the rescoring and the full pass), so a row's results never depend on n or the others.
#include "src/kern/head/head2.h"
#include "src/kern/prod/prod_core.cuh"
#include "src/kern/prod/rows_core.cuh"
#include "src/kern/prod/tile_core.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace fp4::kern {
namespace {

constexpr int V = kHeadVocab, H = kHeadHidden, R = kHeadMaxRows, M = kHead2MaxCand, BL = kHead2BitsLd;
constexpr int kChunks = 485, kChunk = V / kChunks;   // 512 ids (32 tiles) per selection chunk
static_assert(kChunk * kChunks == V);
static_assert(kChunk % 32 == 0 && BL * 32 == V);     // a chunk is 16 whole words of a bitmask row
constexpr int kChunkWords = kChunk / 32;
constexpr int kSteps = H / 64;                       // 32 chunks of 64 values along K
constexpr uint32_t kLoOff = 32768;                   // low plane of a tile, after the high plane
// Slack of the bound beyond the low plane (README "Stage 2", condition 1): eps = s (min(e2 n2, 128 n1) + kKappa n1).
// gamma = 4 (K/16 + 8 + 1) 2^-24 bounds one f32 mma chain over K = 2048 relative to sum |p| (2x the prod bound);
// kKappa = 512 * 127 gamma (two high-plane chains) + 128 gamma (low chain) + 3.03 * 32768 * 2^-24 (final roundings).
constexpr float kKappa = 2.14f;

struct Scr {
    uint16_t* x16;   // [R][H] f16 activation rows
    float2* norms;   // [R] {n1, n2} of the f16 rows, rounded up
    uint2* cstat;    // [R][kChunks] {max lo, max up} as ordered integers (enc), atomically by pass 1
    float* tau;      // [R]
    int* cnt;        // [R] candidates collected (may exceed M)
    int* need;       // [R] 0 screened, 1 the row runs the full pass, 2 masked (kHead2Masked: the candidates are given),
                     // 3 a bitmask row screened within its mask (kHead2Bits)
    int* ctr;        // tiles claimed by pass 1 beyond the first per warp
    int* cand;       // [R][M]
    float* candz;    // [R][M]
    void* sel;       // stage-1 selection scratch (head_scratch_bytes)
    int* bm;         // [R] 1: a bitmask row (kHead2Bits, kHead2BitsFull), its words in `bits`
    uint32_t* bits;  // [R][BL] the bitmask rows' words, copied by prep
};
constexpr size_t kOffX = 0, kOffN = kOffX + size_t(R) * H * 2, kOffC = kOffN + 256, kOffT = kOffC + size_t(R) * kChunks * 8,
                 kOffCnt = kOffT + 256, kOffNeed = kOffCnt + 256, kOffBm = kOffNeed + 256, kOffCand = kOffBm + 256,
                 kOffZ = kOffCand + size_t(R) * M * 4, kOffBits = kOffZ + size_t(R) * M * 4,
                 kOffSel = kOffBits + size_t(R) * BL * 4;
static_assert(kOffBits % 256 == 0 && kOffSel % 256 == 0);
Scr split(void* base) {
    char* b = static_cast<char*>(base);
    return {reinterpret_cast<uint16_t*>(b + kOffX), reinterpret_cast<float2*>(b + kOffN), reinterpret_cast<uint2*>(b + kOffC),
            reinterpret_cast<float*>(b + kOffT),    reinterpret_cast<int*>(b + kOffCnt),  reinterpret_cast<int*>(b + kOffNeed),
            reinterpret_cast<int*>(b + kOffNeed + 128), reinterpret_cast<int*>(b + kOffCand),   reinterpret_cast<float*>(b + kOffZ),  b + kOffSel,
            reinterpret_cast<int*>(b + kOffBm),     reinterpret_cast<uint32_t*>(b + kOffBits)};
}
__device__ __forceinline__ bool allowed(const uint32_t* w, int v) { return (w[v >> 5] >> (v & 31)) & 1u; }

__device__ __forceinline__ int live(int ncap, const int* n_live) { return n_live ? min(ncap, *n_live) : ncap; }
// f32 <-> unsigned with the same order (for atomicMax of floats); -0 < +0, fine for maxima.
__device__ __forceinline__ uint32_t enc(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : b | 0x80000000u;
}
__device__ __forceinline__ float dec(uint32_t u) { return __uint_as_float((u & 0x80000000u) ? u & 0x7fffffffu : ~u); }
__device__ __forceinline__ int krow(const int* k_row, int k, int j) { return k_row ? max(1, min(k, k_row[j])) : k; }
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

// Two offset-binary bytes of w (selector 0x4140: bytes 0, 1; 0x4342: bytes 2, 3) -> f16x2 of (byte - 128), exact:
// f16 0x64bb is 1024 + bb, minus 1152.
__device__ __forceinline__ uint32_t dec2(uint32_t w, uint32_t sel) {
    uint32_t r = __byte_perm(w, 0x64646464u, sel), d;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(r), "r"(0x64806480u));
    return d;
}

// The interval half-width of id v for one activation row (rounded up at every step).
__device__ __forceinline__ float eps_of(float2 sv, float2 nm) {
    const float m = fminf(__fmul_ru(sv.y, nm.y), __fmul_ru(128.f, nm.x));
    return __fmul_ru(sv.x, __fadd_ru(m, __fmul_ru(kKappa, nm.x)));
}

// ---- The canonical chain of one 16-row tile (rows may be gathered): lane (g, t) holds row g's and row g + 8's 16 bytes
// of chunk c at 64 c + 16 t; mma i takes K 64 c + 16 t + 4 i .. + 3 (the K0 slot order of prod_core). P_h (high plane)
// and P_l (low plane) are two accumulators, each in ascending k: pass 1 runs only the first, with the same steps.
template <int PLANES, int G>
struct Unit {
    uint4 w[G * PLANES * 2];
};

template <int PLANES, int G>
__device__ __forceinline__ void load_unit(Unit<PLANES, G>& u, const uint8_t* rg, const uint8_t* rg8, int s0, int t) {
#pragma unroll
    for (int jj = 0; jj < G; ++jj) {
        const int off = (s0 + jj) * 64 + 16 * t;
        u.w[(jj * PLANES) * 2] = ptx::ldw(rg + off);
        u.w[(jj * PLANES) * 2 + 1] = ptx::ldw(rg8 + off);
        if constexpr (PLANES == 2) {
            u.w[(jj * 2 + 1) * 2] = ptx::ldw(rg + kLoOff + off);
            u.w[(jj * 2 + 1) * 2 + 1] = ptx::ldw(rg8 + kLoOff + off);
        }
    }
}

template <int PLANES, int NT, int G>
__device__ __forceinline__ void work_unit(const Unit<PLANES, G>& u, int s0, const uint16_t* const (&xp)[NT], int ncol, int t,
                                          float (&dh)[NT][4], float (&dl)[NT][4]) {
#pragma unroll
    for (int jj = 0; jj < G; ++jj) {
        const int k0 = (s0 + jj) * 64;
        uint32_t ah[4][4], al[4][4];
        {
            const uint4 a = u.w[(jj * PLANES) * 2], b = u.w[(jj * PLANES) * 2 + 1];
            const uint32_t wa[4] = {a.x, a.y, a.z, a.w}, wb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ah[i][0] = dec2(wa[i], 0x4140), ah[i][1] = dec2(wb[i], 0x4140), ah[i][2] = dec2(wa[i], 0x4342),
                ah[i][3] = dec2(wb[i], 0x4342);
        }
        if constexpr (PLANES == 2) {
            const uint4 a = u.w[(jj * 2 + 1) * 2], b = u.w[(jj * 2 + 1) * 2 + 1];
            const uint32_t wa[4] = {a.x, a.y, a.z, a.w}, wb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
                al[i][0] = dec2(wa[i], 0x4140), al[i][1] = dec2(wb[i], 0x4140), al[i][2] = dec2(wa[i], 0x4342),
                al[i][3] = dec2(wb[i], 0x4342);
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if (nt > 0 && 8 * nt >= ncol) break;
            uint32_t xb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (xp[nt]) {
                prodcore::ldx8<prodcore::kNVFP4>(xp[nt] + k0 + 16 * t, xb);
                prodcore::ldx8<prodcore::kNVFP4>(xp[nt] + k0 + 16 * t + 8, xb + 4);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t B[2] = {xb[2 * i], xb[2 * i + 1]};
                ptx::mma_f16(dh[nt], ah[i], B);
                if constexpr (PLANES == 2) ptx::mma_f16(dl[nt], al[i], B);
            }
        }
    }
}

// The whole chain of one tile with two units in flight. `before` runs after the first unit's loads are issued
// (the PDL wait and the column setup for static weights); it fills xp and ncol.
template <int PLANES, int NT, int G, class F>
__device__ __forceinline__ void tile_chain(const uint8_t* rg, const uint8_t* rg8, int t, const uint16_t* (&xp)[NT], int& ncol,
                                           float (&dh)[NT][4], float (&dl)[NT][4], F&& before) {
    constexpr int NU = kSteps / G;
    static_assert(NU % 2 == 0);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) dh[nt][i] = dl[nt][i] = 0.f;
    Unit<PLANES, G> A, B;
    load_unit<PLANES, G>(A, rg, rg8, 0, t);
    load_unit<PLANES, G>(B, rg, rg8, G, t);
    before();
#pragma unroll 1
    for (int u = 0; u < NU; u += 2) {
        work_unit<PLANES, NT, G>(A, u * G, xp, ncol, t, dh, dl);
        if (u + 2 < NU) load_unit<PLANES, G>(A, rg, rg8, (u + 2) * G, t);
        work_unit<PLANES, NT, G>(B, (u + 1) * G, xp, ncol, t, dh, dl);
        if (u + 3 < NU) load_unit<PLANES, G>(B, rg, rg8, (u + 3) * G, t);
    }
}

__device__ __forceinline__ float value_a(float s, float ph) { return __fmul_rn(s, __fmul_rn(256.f, ph)); }
__device__ __forceinline__ float value_z(float s, float ph, float pl) { return __fmul_rn(s, __fadd_rn(__fmul_rn(256.f, ph), pl)); }

// ---- prep: f16 rows, their norms, the per-row state of the selection. A masked row's listed ids become its candidate
// list here, as if collect had found exactly them: rescore and rank then treat it as a screened row (tau and collect
// skip it, the full pass and its selection too).
// A bitmask row's words are copied into the scratch, so the later kernels read device memory, not the host's.
template <class XT>
__global__ void __launch_bounds__(256) prep_kernel(const XT* x, int ldx, int ncap, const int* n_live, const int* full_rows,
                                                   int full_all, const int* masks, const uint32_t* bits, Scr s) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int j = blockIdx.x, tid = threadIdx.x;
    if (j == 0 && tid == 0) *s.ctr = 0;
    if (j >= live(ncap, n_live)) return;
    float v[8];
    if constexpr (sizeof(XT) == 4) {
        const float4 a = *reinterpret_cast<const float4*>(x + size_t(j) * ldx + 8 * tid);
        const float4 b = *reinterpret_cast<const float4*>(x + size_t(j) * ldx + 8 * tid + 4);
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    } else {   // bf16 rows
        const uint4 a = *reinterpret_cast<const uint4*>(x + size_t(j) * ldx + 8 * tid);
        const uint32_t w[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) v[2 * i] = __uint_as_float(w[i] << 16), v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
    uint32_t o[4];
    double s1 = 0, s2 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[i] = ptx::pack_f16(v[2 * i], v[2 * i + 1]);
        const __half2 hh = *reinterpret_cast<const __half2*>(&o[i]);
        const double a = __low2float(hh), b = __high2float(hh);
        s1 += fabs(a) + fabs(b), s2 += a * a + b * b;
    }
    *reinterpret_cast<uint4*>(s.x16 + size_t(j) * H + 8 * tid) = make_uint4(o[0], o[1], o[2], o[3]);
#pragma unroll
    for (int d = 16; d; d >>= 1) s1 += __shfl_xor_sync(0xffffffffu, s1, d), s2 += __shfl_xor_sync(0xffffffffu, s2, d);
    __shared__ double r1[8], r2[8];
    if ((tid & 31) == 0) r1[tid >> 5] = s1, r2[tid >> 5] = s2;
    const int fr = full_all ? 1 : full_rows ? full_rows[j] : 0;
    const int* mk = fr == kHead2Masked && masks ? masks + size_t(j) * kHead2MaskLd : nullptr;
    const int mc = mk ? max(0, min(mk[0], M)) : 0;
    for (int i = tid; i < mc; i += 256) s.cand[size_t(j) * M + i] = mk[1 + i];
    const bool bmr = (fr == kHead2Bits || fr == kHead2BitsFull) && bits;
    if (bmr)
        for (int i = tid; i < BL; i += 256) s.bits[size_t(j) * BL + i] = bits[size_t(j) * BL + i];
    __syncthreads();
    if (tid == 0) {
        double a = 0, b = 0;
        for (int w = 0; w < 8; ++w) a += r1[w], b += r2[w];
        // n1, n2 only enter the bounds: rounded up (a slack of 1e-9 relative covers the double sums' own rounding)
        s.norms[j] = make_float2(__double2float_ru(a * (1 + 1e-9)), __double2float_ru(__dsqrt_ru(b * (1 + 1e-9))));
        s.cnt[j] = mc;
        s.need[j] = mk ? 2 : bmr && fr == kHead2Bits ? 3 : fr != 0;
        s.bm[j] = bmr;
        s.tau[j] = -INFINITY;
    }
    for (int c = tid; c < kChunks; c += 256) s.cstat[size_t(j) * kChunks + c] = make_uint2(enc(-INFINITY), enc(-INFINITY));
}

// ---- pass 1, persistent: warp w starts with tile w, then claims tiles from a counter (reset by prep); the unit
// pipeline runs on across tile boundaries, so a warp never drains between tiles.
// With STATS the epilogue also folds each tile's lower and upper bounds into its chunk's maxima (selection step 1).
template <int NT, int G, bool STATS>
__global__ void __launch_bounds__(256) pass1p_kernel(const uint8_t* planes, const float2* table, int ncap,
                                                     const int* n_live, Scr s, float* out, int ldo) {
    constexpr int NU = kSteps / G;
    ptx::pdl_trigger();
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wpb = blockDim.x >> 5, nw = gridDim.x * wpb;
    int Ta = blockIdx.x * wpb + (threadIdx.x >> 5), ua = 0;
    int next = -1;   // the tile after the current one (claimed after the wait)
    auto rows = [&](int T, const uint8_t*& rg, const uint8_t*& rg8) {
        const uint8_t* tile = planes + size_t(T) * kHead2TileBytes;
        rg = tile + g * 2048, rg8 = tile + (g + 8) * 2048;
    };
    auto claim = [&]() {
        int v = 0;
        if (lane == 0) v = nw + atomicAdd(s.ctr, 1);
        return __shfl_sync(0xffffffffu, v, 0);
    };
    Unit<1, G> A, B;
    const uint8_t *ra, *ra8, *rb, *rb8;
    rows(Ta, ra, ra8);
    load_unit<1, G>(A, ra, ra8, 0, t);
    int Tb = Ta, ub = 1;
    rb = ra, rb8 = ra8;
    load_unit<1, G>(B, rb, rb8, G, t);
    ptx::pdl_wait();
    const int n = live(ncap, n_live);
    const uint16_t* xp[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) xp[nt] = 8 * nt + g < n ? s.x16 + size_t(8 * nt + g) * H : nullptr;
    next = claim();
    float2 nm[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int p = 0; p < 2; ++p) nm[nt][p] = STATS && 8 * nt + 2 * t + p < n ? s.norms[8 * nt + 2 * t + p] : make_float2(0.f, 0.f);
    float dh[NT][4], dl[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) dh[nt][i] = dl[nt][i] = 0.f;
    auto finish = [&](int T) {
        const int v0 = T * 16 + g;
        const float2 t0 = table[v0], t8 = table[v0 + 8];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if (nt > 0 && 8 * nt >= n) break;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = 8 * nt + 2 * t + p;
                const float a0 = value_a(t0.x, dh[nt][p]), a8 = value_a(t8.x, dh[nt][p + 2]);
                if (col < n) out[size_t(col) * ldo + v0] = a0, out[size_t(col) * ldo + v0 + 8] = a8;
                if constexpr (STATS) {
                    const float e0 = eps_of(t0, nm[nt][p]), e8 = eps_of(t8, nm[nt][p]);
                    float lo = fmaxf(__fsub_rd(a0, e0), __fsub_rd(a8, e8)), up = fmaxf(__fadd_ru(a0, e0), __fadd_ru(a8, e8));
#pragma unroll
                    for (int d = 4; d < 32; d <<= 1)
                        lo = fmaxf(lo, __shfl_xor_sync(0xffffffffu, lo, d)), up = fmaxf(up, __shfl_xor_sync(0xffffffffu, up, d));
                    if (g == 0 && col < n) {
                        uint2* cs = s.cstat + size_t(col) * kChunks + (T >> 5);
                        atomicMax(&cs->x, enc(lo));
                        atomicMax(&cs->y, enc(up));
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) dh[nt][i] = 0.f;
        }
    };
    // advance (T, u) by one unit; a new tile takes `next` and claims the one after it
    auto advance = [&](int& T, int& u, const uint8_t*& r, const uint8_t*& r8) {
        if (++u == NU) {
            u = 0, T = next;
            if (T < kHead2Tiles) {
                rows(T, r, r8);
                next = claim();
            }
        }
    };
#pragma unroll 1
    for (;;) {   // A holds (Ta, ua); B holds its successor (Tb, ub) unless Tb is past the end
        work_unit<1, NT, G>(A, ua * G, xp, n, t, dh, dl);
        if (ua == NU - 1) finish(Ta);
        if (Tb >= kHead2Tiles) break;
        Ta = Tb, ua = ub, ra = rb, ra8 = rb8;
        advance(Ta, ua, ra, ra8);
        if (Ta < kHead2Tiles) load_unit<1, G>(A, ra, ra8, ua * G, t);
        work_unit<1, NT, G>(B, ub * G, xp, n, t, dh, dl);
        if (ub == NU - 1) finish(Tb);
        if (Ta >= kHead2Tiles) break;
        Tb = Ta, ub = ua, rb = ra, rb8 = ra8;
        advance(Tb, ub, rb, rb8);
        if (Tb < kHead2Tiles) load_unit<1, G>(B, rb, rb8, ub * G, t);
    }
}

// ---- full pass for the rows with need[j]: persistent warps over all tiles, both planes, z into out[j].
// approx: out holds the screen's y; an id with y < tau of its row gets -inf (read before the same thread writes it).
// ex (Head2::exact_full, may be null): rows with ex[j] != 0 keep every exact logit (no screen, no tau).
// A bitmask row (s.bm) sets every id outside its mask to -inf.
template <int NT>
__global__ void __launch_bounds__(256) full_kernel(const uint8_t* planes, const float2* table, int ncap, const int* n_live,
                                                   Scr s, float* out, int ldo, int approx, const int* ex) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    __shared__ int fl[R], fb[R], nf;
    const int n = live(ncap, n_live);
    if (threadIdx.x == 0) {
        int c = 0;
        for (int j = 0; j < n; ++j)
            if (s.need[j] == 1) fb[c] = s.bm[j], fl[c++] = j;
        nf = c;
    }
    __syncthreads();
    const int nc = nf;
    if (nc == 0) return;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wpb = blockDim.x >> 5;
    for (int T = blockIdx.x * wpb + (threadIdx.x >> 5); T < kHead2Tiles; T += gridDim.x * wpb) {
        const uint8_t* tile = planes + size_t(T) * kHead2TileBytes;
        const uint16_t* xp[NT];
        int ncol = nc;
        float dh[NT][4], dl[NT][4];
        tile_chain<2, NT, 2>(tile + g * 2048, tile + (g + 8) * 2048, t, xp, ncol, dh, dl, [&] {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) xp[nt] = 8 * nt + g < nc ? s.x16 + size_t(fl[8 * nt + g]) * H : nullptr;
        });
        const int v0 = T * 16 + g;
        const float s0 = table[v0].x, s8 = table[v0 + 8].x;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = 8 * nt + 2 * t + p;
                if (col < nc) {
                    float* o = out + size_t(fl[col]) * ldo;
                    float z0 = value_z(s0, dh[nt][p], dl[nt][p]), z8 = value_z(s8, dh[nt][p + 2], dl[nt][p + 2]);
                    if (approx && !(ex && ex[fl[col]])) {
                        const float tau = s.tau[fl[col]];
                        if (o[v0] < tau) z0 = -INFINITY;
                        if (o[v0 + 8] < tau) z8 = -INFINITY;
                    }
                    if (fb[col]) {
                        const uint32_t* bw = s.bits + size_t(fl[col]) * BL;
                        if (!allowed(bw, v0)) z0 = -INFINITY;
                        if (!allowed(bw, v0 + 8)) z8 = -INFINITY;
                    }
                    o[v0] = z0;
                    o[v0 + 8] = z8;
                }
            }
    }
}

// ---- selection 2: tau = the k-th largest lower bound of the row. L = the k-th largest chunk maximum (bitonic sort of
// the 485 maxima, thread c = chunk c) is a lower bound of it; the lower bounds >= L are gathered and ranked. If there
// are too many (near-constant rows), tau = L, which is still valid (k ids have lo >= L), only less tight.
constexpr int kTauCap = 2048, kTauThreads = 512, kStatThreads = 256;

// A bitmask row's chunk maxima over its allowed ids only (README "Bitmask rows"), in place of the ones pass 1 or the
// screen wrote over every id: warp w takes chunks w, w + 16, ..; lane l id 32 i + l of the chunk for i < 16 (word i of
// the chunk's 16, read once by lanes 0-15 and passed round; a word without an allowed id is skipped by the whole warp,
// so a sparse mask reads few values). Maxima are exact whatever the order, so the result is that of any other order. A
// chunk without an allowed id gets -inf.
__device__ void masked_maxima(const float* aj, const float2* table, float2 nm, const uint32_t* bw, uint2* cs, int approx) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int ch = warp; ch < kChunks; ch += kTauThreads / 32) {
        const uint32_t mw = lane < kChunkWords ? bw[ch * kChunkWords + lane] : 0u;
        float lo = -INFINITY, up = -INFINITY;
#pragma unroll
        for (int i = 0; i < kChunkWords; ++i) {
            const uint32_t w = __shfl_sync(0xffffffffu, mw, i);
            if (w == 0u) continue;   // the same w in every lane
            const int v = ch * kChunk + 32 * i + lane;
            if ((w >> lane) & 1u) {
                const float av = aj[v];
                if (approx) {
                    lo = fmaxf(lo, av), up = fmaxf(up, av);
                } else {
                    const float e = eps_of(table[v], nm);
                    lo = fmaxf(lo, __fsub_rd(av, e)), up = fmaxf(up, __fadd_ru(av, e));
                }
            }
        }
#pragma unroll
        for (int d = 16; d; d >>= 1)
            lo = fmaxf(lo, __shfl_xor_sync(0xffffffffu, lo, d)), up = fmaxf(up, __shfl_xor_sync(0xffffffffu, up, d));
        if (lane == 0) cs[ch] = make_uint2(enc(lo), enc(up));
    }
}

// approx > 0 (Head2::approx): a holds the screen's y, no interval (eps = 0), K = approx, and full rows get tau too
// (their full pass keeps only the ids with y >= tau).
// A bitmask row's tau is the K-th largest lower bound among its allowed ids: its chunk maxima are made again over them
// (masked_maxima, also for collect's chunk test) and only allowed ids are gathered. Any allowed id of the K best by z
// over the allowed ids has z >= that K-th lower bound, so the rule stays exact over them.
__global__ void __launch_bounds__(kTauThreads) tau_kernel(const float* a, int lda, const float2* table, int ncap, const int* n_live,
                                                          int k, const int* k_row, Scr s, int approx, const int* ex) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int j = blockIdx.x, c = threadIdx.x;
    if (j >= live(ncap, n_live)) return;
    const int nd = s.need[j];   // masked rows (2) have their candidates; full rows need tau only for the screen
    if (nd == 2 || (nd == 1 && (!approx || (ex && ex[j])))) return;
    const int K = approx ? approx : krow(k_row, k, j);
    __shared__ float srt[kTauThreads];
    __shared__ int qual[kChunks];
    __shared__ float cv[kTauCap];
    __shared__ int ci[kTauCap];
    __shared__ int nq, ncand;
    const bool bmr = s.bm[j] != 0;
    const uint32_t* bw = s.bits + size_t(j) * BL;
    if (bmr) {
        masked_maxima(a + size_t(j) * lda, table, s.norms[j], bw, s.cstat + size_t(j) * kChunks, approx);
        __syncthreads();
    }
    const float m = c < kChunks ? dec(s.cstat[size_t(j) * kChunks + c].x) : -INFINITY;
    srt[c] = m;
    if (c == 0) nq = 0, ncand = 0;
    __syncthreads();
    for (int size = 2; size <= kTauThreads; size <<= 1)   // descending bitonic sort
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int o = c ^ stride;
            if (o > c) {
                const float x = srt[c], y = srt[o];
                const bool desc = (c & size) == 0;
                if (desc ? x < y : x > y) srt[c] = y, srt[o] = x;
            }
            __syncthreads();
        }
    const float L = srt[K - 1];
    // a bitmask row with fewer than K chunks that hold an allowed id has L = -inf: only those chunks are gathered
    if (c < kChunks && m >= L && (!bmr || m != -INFINITY)) qual[atomicAdd(&nq, 1)] = c;
    __syncthreads();
    // Thread c takes id c of every qualifying chunk, kTauU chunks' loads in flight at once (one dependent L2 round trip
    // per chunk made this loop most of the kernel's ~50 us at 1 row). The candidates' order in cv / ci depends on the
    // atomics anyway; the rank below is a total order, so tau does not.
    static_assert(kChunk == kTauThreads);
    constexpr int kTauU = 32;   // lever 6: 8 left nq / 8 dependent L2 round trips, nq >= K = 128 at approx 128
    const float2 nm = s.norms[j];
    const float* aj = a + size_t(j) * lda;
    for (int q0 = 0; q0 < nq; q0 += kTauU) {
        float lo[kTauU];
        uint32_t ok = ~0u;   // bit u: id u of this pass is allowed (a bitmask row: only its allowed ids)
#pragma unroll
        for (int u = 0; u < kTauU; ++u)
            if (q0 + u < nq) {
                const int v = qual[q0 + u] * kChunk + c;
                lo[u] = approx ? aj[v] : __fsub_rd(aj[v], eps_of(table[v], nm));
                if (bmr && !allowed(bw, v)) ok &= ~(1u << u);
            }
#pragma unroll
        for (int u = 0; u < kTauU; ++u)
            if (q0 + u < nq && ((ok >> u) & 1u) && lo[u] >= L) {
                const int slot = atomicAdd(&ncand, 1);
                if (slot < kTauCap) cv[slot] = lo[u], ci[slot] = qual[q0 + u] * kChunk + c;
            }
    }
    __syncthreads();
    const int cnt = ncand;
    if (cnt > kTauCap) {
        if (c == 0) s.tau[j] = L;
        return;
    }
    // tau = the candidate of rank K - 1 in the total order `better` (value desc, id asc): a bitonic sort of the list
    // (padded to a power of two with entries after every candidate), then element K - 1. Lever 6: the count of better
    // ones per candidate cost cnt x 4 dependent compares per thread, the sort log2(P) (log2(P) + 1) / 2 barriers.
    if (cnt < K) return;   // no candidate has rank K - 1 (tau stays as prep set it)
    int P = 2;
    while (P < cnt) P <<= 1;
    for (int i = cnt + c; i < P; i += kTauThreads) cv[i] = -INFINITY, ci[i] = 0x7fffffff;
    __syncthreads();
    for (int size = 2; size <= P; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = c; i < P; i += kTauThreads) {
                const int o = i ^ stride;
                if (o > i) {
                    const float x = cv[i], y = cv[o];
                    const int xi = ci[i], yi = ci[o];
                    const bool first = (i & size) == 0;   // this run best-first, the other best-last
                    if (first ? better(y, yi, x, xi) : better(x, xi, y, yi)) cv[i] = y, cv[o] = x, ci[i] = yi, ci[o] = xi;
                }
            }
            __syncthreads();
        }
    if (c == 0) s.tau[j] = cv[K - 1];
}

// ---- selection 3: every id with up >= tau into the row's candidate list (any order; the ranking below is total).
// A bitmask row (need 3) takes only its allowed ids (its chunk maxima are over them, tau_kernel).
__global__ void __launch_bounds__(kStatThreads) collect_kernel(const float* a, int lda, const float2* table, int ncap,
                                                               const int* n_live, Scr s, int approx) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int j = blockIdx.x / kChunks, c = blockIdx.x % kChunks, tid = threadIdx.x;
    if (j >= live(ncap, n_live)) return;
    const int nd = s.need[j];
    if (nd != 0 && nd != 3) return;
    const float tau = s.tau[j];
    const float cu = dec(s.cstat[size_t(j) * kChunks + c].y);
    if (cu < tau || (nd == 3 && cu == -INFINITY)) return;   // a bitmask row's chunk without an allowed id: -inf
    const float2 nm = s.norms[j];
    const uint32_t* bw = s.bits + size_t(j) * BL;
    for (int i = tid; i < kChunk; i += kStatThreads) {
        const int v = c * kChunk + i;
        if (nd == 3 && !allowed(bw, v)) continue;
        if ((approx ? a[size_t(j) * lda + v] : __fadd_ru(a[size_t(j) * lda + v], eps_of(table[v], nm))) >= tau) {
            const int slot = atomicAdd(&s.cnt[j], 1);
            if (slot < M) s.cand[size_t(j) * M + slot] = v;
        }
    }
}

// ---- approximate head, selection 1: the chunk maxima of the screen's y (both halves of cstat: no interval).
constexpr int kCmThreads = 128;
__global__ void __launch_bounds__(kCmThreads) chunkmax_kernel(const float* a, int lda, int ncap, const int* n_live, Scr s) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int c = blockIdx.x, j = blockIdx.y, tid = threadIdx.x;
    if (j >= live(ncap, n_live)) return;
    const float4 q = *reinterpret_cast<const float4*>(a + size_t(j) * lda + size_t(c) * kChunk + 4 * tid);
    float m = fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w));
#pragma unroll
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    __shared__ float w[kCmThreads / 32];
    if ((tid & 31) == 0) w[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) {
        const uint32_t e = enc(fmaxf(fmaxf(w[0], w[1]), fmaxf(w[2], w[3])));
        s.cstat[size_t(j) * kChunks + c] = make_uint2(e, e);
    }
}
static_assert(kChunk == 4 * kCmThreads);

// ---- the chunk maxima from the screen's maxima per 128 ids (lever 20h, head2_screen_rows' pmax): chunkmax_kernel's
// warp w takes ids 128 w .. 128 w + 127 of the chunk and combines the four warps as fmaxf(fmaxf(w0, w1), fmaxf(w2, w3));
// here the same four maxima (made in the screen's epilogue by fmaxf in another order: the same values up to the sign
// of a zero maximum, which compare the same; a NaN drops out of both) in the same combination.
constexpr int kPieces = kHead2Pieces;
static_assert(kChunk == 4 * 128 && kPieces * 128 == V && kPieces % 4 == 0);
__global__ void __launch_bounds__(256) pmax_kernel(const float* pmax, int ncap, const int* n_live, Scr s) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int j = blockIdx.x;
    if (j >= live(ncap, n_live)) return;
    for (int c = threadIdx.x; c < kChunks; c += 256) {
        const float4 q = *reinterpret_cast<const float4*>(pmax + size_t(j) * kPieces + 4 * c);
        const uint32_t e = enc(fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w)));
        s.cstat[size_t(j) * kChunks + c] = make_uint2(e, e);
    }
}

// ---- approximate head at 17..32 rows (lever 18): the screen as src/kern/prod/rows_core.cuh's staged product (prod()'s
// bits per row; the rows pass through shared memory once per CTA, where prod()'s loop read them from L2 once per tile)
// with chunkmax_kernel's work in its epilogue. The CTA's 8 tiles (128 ids) lie in one selection chunk; per row the
// maximum of their y (fmaxf, which drops a NaN as chunkmax_kernel's does) goes into the chunk's cstat by atomicMax of
// enc, from prep's enc(-inf). The same maxima as chunkmax_kernel's up to the sign of a zero maximum (and a chunk of
// nothing but NaN: -inf here), which compare the same: the maxima are only compared (tau's L and the qualifying
// chunks, collect's skip), so tau and the candidates are the same bits.
struct ScreenMax {
    uint2* cstat;
    template <int NT>
    __device__ __forceinline__ void operator()(const rowscore::Args& a, int tile, bool has, int g, int t, int n,
                                               const float (&d)[NT][4]) const {
        __shared__ float red[rowscore::kWarps][NT * 8];
        const int warp = threadIdx.x >> 5;
        float* yt = a.y + tile * 16 + g;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = 8 * nt + 2 * t + p;
                const float y0 = d[nt][p] * a.scale2, y8 = d[nt][p + 2] * a.scale2;
                if (has && col < n) {
                    yt[size_t(col) * a.ldy] = y0;
                    yt[size_t(col) * a.ldy + 8] = y8;
                }
                float m = has ? fmaxf(y0, y8) : -INFINITY;
#pragma unroll
                for (int s = 4; s < 32; s <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
                if (g == 0) red[warp][col] = m;
            }
        __syncthreads();
        const int col = threadIdx.x;
        if (col < n) {
            float m = red[0][col];
#pragma unroll
            for (int w = 1; w < rowscore::kWarps; ++w) m = fmaxf(m, red[w][col]);
            if (m == m) {   // tile >> 5: the chunk of the CTA's 32-tile-aligned ids (any warp's tile gives it)
                uint2* cs = cstat + size_t(col) * kChunks + (tile >> 5);
                atomicMax(&cs->x, enc(m));
                atomicMax(&cs->y, enc(m));
            }
        }
    }
};
static_assert(kChunk == 4 * 16 * rowscore::kWarps);   // a chunk = 4 CTAs of the staged product

// head2_screen_rows' staged form at 33..64 rows with the maxima per 128 ids (lever 20h): StoreY's stores, and per row
// the maximum of the CTA's 8 tiles (128 ids) into pmax (plain stores: every live row's every piece is written).
struct StoreYMax {
    float* pmax;
    template <int NT>
    __device__ __forceinline__ void operator()(const rowscore::Args& a, int tile, bool has, int g, int t, int n,
                                               const float (&d)[NT][4]) const {
        __shared__ float red[rowscore::kWarps][NT * 8];
        const int warp = threadIdx.x >> 5;
        float* yt = a.y + tile * 16 + g;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = 8 * nt + 2 * t + p;
                const float y0 = d[nt][p] * a.scale2, y8 = d[nt][p + 2] * a.scale2;
                if (has && col < n) {
                    yt[size_t(col) * a.ldy] = y0;
                    yt[size_t(col) * a.ldy + 8] = y8;
                }
                float m = has ? fmaxf(y0, y8) : -INFINITY;
#pragma unroll
                for (int s = 4; s < 32; s <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
                if (g == 0) red[warp][col] = m;
            }
        __syncthreads();
        const int col = threadIdx.x;
        if (col < n) {
            float m = red[0][col];
#pragma unroll
            for (int w = 1; w < rowscore::kWarps; ++w) m = fmaxf(m, red[w][col]);
            pmax[size_t(col) * kPieces + (tile >> 3)] = m;
        }
    }
};

// The same above 64 rows on src/kern/prod/tile_core.cuh's 128 x 128 tiles (lever 20h): a job is one piece of 128 ids
// against every row (BN 128 >= ncap); y = sum * scale2 as prod_rows' tiles store it (prod()'s bits per row, A1), the
// piece's maximum per row over its 4 m16 tiles in registers, the 8 lanes of a column by shuffles, the 2 warps of a
// column in shared memory.
struct ScreenTileMax {
    const uint8_t* w;
    const uint8_t* s;
    float scale2;
    const uint16_t* x;
    float* y;
    int ldy;
    const int* n_live;
    int n;   // ncap until jobs()
    float* pmax;
    static constexpr bool kTileOut = true;
    __device__ int jobs() {
        if (n_live) n = min(n, *n_live);
        return n > 0 ? kPieces : 0;
    }
    __device__ tilecore::Job job(int i) const { return {i * 8, 0, 0}; }
    __device__ bool m16_valid(const tilecore::Job&, int m16) const { return m16 * 16 < V; }
    __device__ prodcore::TileRef tile(const tilecore::Job&, int m16) const { return prodcore::tile_nvfp4(w, s, H, m16); }
    __device__ const uint16_t* xrow(const tilecore::Job&, int col) const { return col < n ? x + size_t(col) * H : nullptr; }
    __device__ int ncols(const tilecore::Job&) const { return n; }
    template <class G>
    __device__ __forceinline__ void tile_out(const tilecore::Job& jb, int wm, int wn, int g, int t,
                                             const float (&cur)[G::kMI][G::kNI][4]) const {
        static_assert(G::BM == 128 && G::BN == 128, "one piece of 128 ids against every row");
        constexpr int MI = G::kMI, NI = G::kNI, WM = G::kWM;
        __shared__ float red[WM][G::BN];
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = wn * NI * 8 + ni * 8 + 2 * t + p;
                float* yc = y + size_t(col) * ldy + (jb.m16_0 + wm * MI) * 16 + g;
                float m = -INFINITY;
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    const float y0 = cur[mi][ni][p] * scale2, y8 = cur[mi][ni][p + 2] * scale2;
                    if (col < n) yc[mi * 16] = y0, yc[mi * 16 + 8] = y8;
                    m = fmaxf(m, fmaxf(y0, y8));
                }
#pragma unroll
                for (int s2 = 4; s2 < 32; s2 <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s2));
                if (g == 0) red[wm][col] = m;
            }
        __syncthreads();
        for (int col = threadIdx.x; col < G::BN; col += G::NT) {
            if (col >= n) continue;
            float m = red[0][col];
#pragma unroll
            for (int w2 = 1; w2 < WM; ++w2) m = fmaxf(m, red[w2][col]);
            pmax[size_t(col) * kPieces + (jb.m16_0 >> 3)] = m;
        }
    }
};

// NIBBLER_SCREEN_EPI=0 (tests only): head2_screen_rows and head2 ignore pmax (the chunk maxima from y again), for
// lever 20h's A/B in the engine.
bool pmax_on() {
    static const bool on = [] {
        const char* e = std::getenv("NIBBLER_SCREEN_EPI");
        return !(e && e[0] == '0');
    }();
    return on;
}
constexpr int kScreenRowsMin = 17;                     // prod() up to 16 rows (kern_draft_tests rowspeed, screen line)
// head2_screen_rows above 32 rows (lever 20d): the staged kernel up to 64 rows, prod_rows' tensor-core tiles above.
// kern_draft_tests rowspeed, screen line (graph of 8, 2026-12-23), tiles / staged: 48 rows 1,950 / 1,293 us, 64 rows
// 2,012 / 1,378, 112 rows 2,199 / 2,431, 128 rows 2,419 / 2,805. The wide rounds' buckets are 64 and 128 rows.
constexpr int kScreenRowsMax = 64;

// ---- rescoring: exact two-plane values of listed ids (gathered 16-row tiles, column 0 = the row's f16 activations).
// ids: [ncap][ldi]; count per row = cnt ? cnt[j] : fixed. A row with need[j] == 1 (or a count above M) is skipped
// and marked need (CTA (j, 0)); masked rows (need 2) are rescored like screened ones.
constexpr int kRsWarps = 4, kRsY = 8;
__global__ void __launch_bounds__(32 * kRsWarps) rescore_kernel(const uint8_t* planes, const float2* table, int ncap,
                                                                const int* n_live, const uint16_t* x16, const int* ids, int ldi,
                                                                const int* cnt, int fixed, int* need, float* z, int ldz) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int j = blockIdx.x;
    if (j >= live(ncap, n_live)) return;
    const int c = cnt ? cnt[j] : fixed;
    if (need) {
        if (need[j] == 1) return;
        if (c > M) {
            if (blockIdx.y == 0 && threadIdx.x == 0) need[j] = 1;
            return;
        }
    }
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int* row_ids = ids + size_t(j) * ldi;
    const int q0 = blockIdx.y * kRsWarps + (threadIdx.x >> 5);
    // every row this warp will rescore into L2 first (2 KB per plane): the chains below then wait for L2, not DRAM
    for (int q = q0; 16 * q < c; q += kRsY * kRsWarps)
        if (lane < 16 && 16 * q + lane < c) {
            const uint8_t* r = planes + size_t(row_ids[16 * q + lane] >> 4) * kHead2TileBytes + (row_ids[16 * q + lane] & 15) * 2048;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], 2048;" ::"l"(r) : "memory");
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], 2048;" ::"l"(r + kLoOff) : "memory");
        }
    for (int q = q0; 16 * q < c; q += kRsY * kRsWarps) {
        const int ia = 16 * q + g, ib = ia + 8;
        const int va = ia < c ? row_ids[ia] : 0, vb = ib < c ? row_ids[ib] : 0;
        auto row_ptr = [&](int v) { return planes + size_t(v >> 4) * kHead2TileBytes + (v & 15) * 2048; };
        const uint16_t* xp[1];
        int ncol = 1;
        float dh[1][4], dl[1][4];
        tile_chain<2, 1, 4>(row_ptr(va), row_ptr(vb), t, xp, ncol, dh, dl,
                            [&] { xp[0] = g == 0 ? x16 + size_t(j) * H : nullptr; });
        // column 0 lives in lanes t = 0: d[0] = row g, d[2] = row g + 8
        if (t == 0) {
            if (ia < c) z[size_t(j) * ldz + ia] = value_z(table[va].x, dh[0][0], dl[0][0]);
            if (ib < c) z[size_t(j) * ldz + ib] = value_z(table[vb].x, dh[0][2], dl[0][2]);
        }
    }
}

// ---- rank: the screened rows' top-k among their candidates by (z desc, id asc), argmax and max_logit. Masked rows
// also get lse over their candidates (a fixed-order sum: the same bits every run) and top_logprob = z - lse.
constexpr int kRankThreads = 512;
__global__ void __launch_bounds__(kRankThreads) rank_kernel(int ncap, const int* n_live, int k, const int* k_row, Scr s,
                                                            HeadOut out, int* full_out) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int j = blockIdx.x, c = threadIdx.x;
    if (j >= live(ncap, n_live)) return;
    const int nd = s.need[j], full = nd == 1;
    if (full_out && c == 0) full_out[j] = full;
    if (full) return;
    __shared__ float zv[M];
    __shared__ int zi[M];
    const int cnt = min(s.cnt[j], M), K = krow(k_row, k, j);
    for (int i = c; i < cnt; i += kRankThreads) zv[i] = s.candz[size_t(j) * M + i], zi[i] = s.cand[size_t(j) * M + i];
    __syncthreads();
    float lse = __int_as_float(0x7fffffff);
    if (nd == 2) {   // uniform per block
        __shared__ float red[kRankThreads / 32];
        float mx = -INFINITY;
        for (int i = c; i < cnt; i += kRankThreads) mx = fmaxf(mx, zv[i]);
#pragma unroll
        for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
        if ((c & 31) == 0) red[c >> 5] = mx;
        __syncthreads();
        mx = red[0];
        for (int w = 1; w < kRankThreads / 32; ++w) mx = fmaxf(mx, red[w]);
        __syncthreads();
        float sum = 0.f;
        for (int i = c; i < cnt; i += kRankThreads) sum += expf(zv[i] - mx);
#pragma unroll
        for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
        if ((c & 31) == 0) red[c >> 5] = sum;
        __syncthreads();
        sum = 0.f;
        for (int w = 0; w < kRankThreads / 32; ++w) sum += red[w];
        lse = mx + logf(sum);
    }
    if (K == 1 && cnt > 0) {
        // Exact O(cnt) block argmax with identical (z desc, id asc) tie-break (0 diff vs all-pairs rank).
        __shared__ float rbest_v[kRankThreads / 32];
        __shared__ int rbest_i[kRankThreads / 32];
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = c; i < cnt; i += kRankThreads) {
            const float v = zv[i];
            const int id = zi[i];
            if (bi == 0x7fffffff || better(v, id, bv, bi)) bv = v, bi = id;
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, d);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, d);
            if (oi != 0x7fffffff && (bi == 0x7fffffff || better(ov, oi, bv, bi))) bv = ov, bi = oi;
        }
        if ((c & 31) == 0) rbest_v[c >> 5] = bv, rbest_i[c >> 5] = bi;
        __syncthreads();
        if (c == 0) {
            float gv = rbest_v[0];
            int gi = rbest_i[0];
            for (int w = 1; w < kRankThreads / 32; ++w) {
                if (rbest_i[w] != 0x7fffffff && (gi == 0x7fffffff || better(rbest_v[w], rbest_i[w], gv, gi)))
                    gv = rbest_v[w], gi = rbest_i[w];
            }
            const size_t o = size_t(j) * k;
            out.top_id[o] = gi, out.top_logit[o] = gv, out.top_logprob[o] = nd == 2 ? gv - lse : lse;
            out.argmax[j] = gi, out.max_logit[j] = gv, out.lse[j] = lse;
        }
    } else {
        for (int i = c; i < cnt; i += kRankThreads) {
            int rank = 0;
            for (int q = 0; q < cnt; ++q) rank += better(zv[q], zi[q], zv[i], zi[i]);
            if (rank < K) {
                const size_t o = size_t(j) * k + rank;
                out.top_id[o] = zi[i], out.top_logit[o] = zv[i], out.top_logprob[o] = nd == 2 ? zv[i] - lse : lse;
            }
            if (rank == 0) out.argmax[j] = zi[i], out.max_logit[j] = zv[i], out.lse[j] = lse;
        }
    }
    for (int r = min(cnt, K) + c; r < k; r += kRankThreads) {   // ranks past the row's K (cnt >= K, unless masked)
        const size_t o = size_t(j) * k + r;
        out.top_id[o] = -1, out.top_logit[o] = -INFINITY, out.top_logprob[o] = nd == 2 ? -INFINITY : __int_as_float(0x7fffffff);
    }
}

// ---- conversion: one CTA (16 warps) per tile, warp = row; reads the tile's 64 KB, then writes the two planes.
__global__ void __launch_bounds__(512) convert_kernel(uint8_t* head, float2* table) {
    const int T = blockIdx.x, r = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint8_t* tile = head + size_t(T) * kHead2TileBytes;
    const uint16_t* row = reinterpret_cast<const uint16_t*>(tile) + r * H;   // BF16 row r of the tile
    float w[64];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const uint4 u = *reinterpret_cast<const uint4*>(row + 256 * q + 8 * lane);
        const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
            w[8 * q + 2 * i] = __uint_as_float(ww[i] << 16), w[8 * q + 2 * i + 1] = __uint_as_float(ww[i] & 0xFFFF0000u);
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 64; ++i) amax = fmaxf(amax, fabsf(w[i]));
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    const float sc = amax > 0.f ? __fdiv_rn(amax, float(kHead2CodeMax)) : 1.f;
    uint32_t hw[16], lw[16];
    int ssq = 0;
#pragma unroll
    for (int i = 0; i < 64; i += 4) {
        uint32_t hb = 0, lb = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            int cde = __float2int_rn(__fdiv_rn(w[i + e], sc));
            cde = max(-kHead2CodeMax, min(kHead2CodeMax, cde));
            const int h = (cde + 128) >> 8, l = cde - 256 * h;
            ssq += l * l;
            hb |= uint32_t(h + 128) << (8 * e), lb |= uint32_t(l + 128) << (8 * e);
        }
        hw[i >> 2] = hb, lw[i >> 2] = lb;
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, d);
    __syncthreads();   // every row of the tile is in registers: the tile's bytes may be overwritten
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        *reinterpret_cast<uint2*>(tile + r * 2048 + 256 * q + 8 * lane) = make_uint2(hw[2 * q], hw[2 * q + 1]);
        *reinterpret_cast<uint2*>(tile + kLoOff + r * 2048 + 256 * q + 8 * lane) = make_uint2(lw[2 * q], lw[2 * q + 1]);
    }
    if (lane == 0) table[T * 16 + r] = make_float2(sc, __double2float_ru(__dsqrt_rn(double(ssq) + 1.0)));
}

template <class Kn, class... A>
cudaError_t go(Kn kernel, dim3 grid, int block, cudaStream_t st, bool pdl, A... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(block);
    cfg.stream = st;
    cfg.attrs = pdl ? attr : nullptr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

cudaError_t launch_prep(XFmt xf, const void* h, int ldh, int ncap, const int* n_live, const int* full_rows, int full_all,
                        const Scr& s, cudaStream_t st, bool pdl, const int* masks = nullptr, const uint32_t* bits = nullptr) {
    if (xf == XFmt::f32)
        return go(prep_kernel<float>, dim3(ncap), 256, st, pdl, static_cast<const float*>(h), ldh, ncap, n_live, full_rows, full_all,
                  masks, bits, s);
    return go(prep_kernel<uint16_t>, dim3(ncap), 256, st, pdl, static_cast<const uint16_t*>(h), ldh, ncap, n_live, full_rows,
              full_all, masks, bits, s);
}

template <bool STATS>
cudaError_t launch_pass1(const Head2& m, int ncap, const int* n_live, const Scr& s, float* out, int ldo, cudaStream_t st, bool pdl) {
    const uint8_t* p = static_cast<const uint8_t*>(m.planes);
    // Default (sweep in tests/kern/head, mode sweep): up to 8 rows one CTA of 4 warps per SM (fewer streams read the
    // high plane faster: 255-269 GB/s against 235-246 with one tile per warp); above, compute needs 2 CTAs per SM.
    const int ctas = g_head2_p1_ctas > 0 ? g_head2_p1_ctas : (ncap <= 8 ? 1 : 2);
    const int grid = 48 * ctas, th = 32 * g_head2_p1_warps;
    if (g_head2_p1_g == 16) {
        switch ((ncap + 7) / 8) {
        case 1: return go(pass1p_kernel<1, 16, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
        case 2: return go(pass1p_kernel<2, 16, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
        case 3: return go(pass1p_kernel<3, 16, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
        default: return go(pass1p_kernel<4, 16, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
        }
    }
    switch ((ncap + 7) / 8) {
    case 1: return go(pass1p_kernel<1, 8, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
    case 2: return go(pass1p_kernel<2, 8, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
    case 3: return go(pass1p_kernel<3, 8, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
    default: return go(pass1p_kernel<4, 8, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
    }
}

constexpr int kFullCtas = 48 * 8;   // persistent: 8 warps each, about 5 tiles per warp
cudaError_t launch_full(const Head2& m, int ncap, const int* n_live, const Scr& s, float* out, int ldo, const int* ex,
                        cudaStream_t st, bool pdl) {
    const uint8_t* p = static_cast<const uint8_t*>(m.planes);
    const int ap = m.approx;
    switch ((ncap + 7) / 8) {
    case 1: return go(full_kernel<1>, dim3(kFullCtas), 256, st, pdl, p, m.table, ncap, n_live, s, out, ldo, ap, ex);
    case 2: return go(full_kernel<2>, dim3(kFullCtas), 256, st, pdl, p, m.table, ncap, n_live, s, out, ldo, ap, ex);
    case 3: return go(full_kernel<3>, dim3(kFullCtas), 256, st, pdl, p, m.table, ncap, n_live, s, out, ldo, ap, ex);
    default: return go(full_kernel<4>, dim3(kFullCtas), 256, st, pdl, p, m.table, ncap, n_live, s, out, ldo, ap, ex);
    }
}

bool valid_approx(const Head2& m) {
    return m.approx == 0 || (m.approx >= 1 && m.approx <= kHead2ApproxMax && m.screen.fmt == WFmt::nvfp4 && m.screen.M == V &&
                             m.screen.K == H && m.screen.w && m.screen.s);
}

// The approximate head's screen and threshold (Head2::approx): y of every id into out (prod on the f16 rows of prep),
// the chunk maxima, tau = the approx-th largest y of each row (screened and full rows).
// screened: y is there already (head2_screen_rows).
cudaError_t launch_screen(const Head2& m, int ncap, const int* n_live, const Scr& s, float* out, int ldo, int k,
                          const int* k_row, const int* ex, cudaStream_t st, bool pdl, bool screened = false,
                          const float* pmax = nullptr) {
    cudaError_t e;
    // the staged screen writes the chunk maxima itself (one K-chain, as draft_screen_build makes the copy)
    const bool fused = !screened && ncap >= kScreenRowsMin && m.screen.chains == 1;
    if (fused) {
        const rowscore::Args a{static_cast<const uint8_t*>(m.screen.w), static_cast<const uint8_t*>(m.screen.s), m.screen.scale2,
                               V, H, 1, s.x16, H, out, ldo, ncap, n_live, nullptr, nullptr};
        if ((e = rowscore::chains(a, ScreenMax{s.cstat}, st, pdl)) != cudaSuccess) return e;
    } else if (!screened && (e = prod(m.screen, XFmt::x16, s.x16, H, out, ldo, ncap, n_live, st, pdl)) != cudaSuccess) {
        return e;
    }
    if (screened && pmax) {   // the screen's maxima per 128 ids (lever 20h): 1 MB at 128 rows instead of y's 32 MB per slice
        if ((e = go(pmax_kernel, dim3(ncap), 256, st, pdl, pmax, ncap, n_live, s)) != cudaSuccess) return e;
    } else if (!fused && (e = go(chunkmax_kernel, dim3(kChunks, ncap), kCmThreads, st, pdl, static_cast<const float*>(out), ldo,
                                 ncap, n_live, s)) != cudaSuccess) {
        return e;
    }
    return go(tau_kernel, dim3(ncap), kTauThreads, st, pdl, static_cast<const float*>(out), ldo, m.table, ncap, n_live, k, k_row, s,
              m.approx, ex);
}

bool valid_out(const HeadOut& o, int k) {
    return o.logits && o.ldl >= V && o.ldl % 4 == 0 && o.argmax && o.max_logit && o.lse &&
           (k == 0 || (o.top_id && o.top_logit && o.top_logprob));
}

}  // namespace

int g_head2_p1_ctas = -1, g_head2_p1_warps = 4, g_head2_p1_g = 8;

size_t head2_table_bytes() { return size_t(V) * sizeof(float2); }
size_t head2_scratch_bytes() { return kOffSel + head_scratch_bytes(); }
const int* head2_debug_counts(const void* scratch) { return split(const_cast<void*>(scratch)).cnt; }
const float* head2_debug_tau(const void* scratch) { return split(const_cast<void*>(scratch)).tau; }

void head2_convert_row_host(const uint16_t* w, uint8_t* hi, uint8_t* lo, float2* sv) {
    auto f = [](uint16_t b) {
        const uint32_t u = uint32_t(b) << 16;
        float x;
        std::memcpy(&x, &u, 4);
        return x;
    };
    float amax = 0.f;
    for (int i = 0; i < H; ++i) amax = std::fmax(amax, std::fabs(f(w[i])));
    const float sc = amax > 0.f ? amax / float(kHead2CodeMax) : 1.f;
    long long ssq = 0;
    for (int i = 0; i < H; ++i) {
        int c = static_cast<int>(std::nearbyint(f(w[i]) / sc));
        c = std::max(-kHead2CodeMax, std::min(kHead2CodeMax, c));
        const int h = (c + 128) >> 8, l = c - 256 * h;
        ssq += l * l;
        hi[i] = static_cast<uint8_t>(h + 128), lo[i] = static_cast<uint8_t>(l + 128);
    }
    const double r = std::sqrt(double(ssq) + 1.0);
    float e = static_cast<float>(r);
    if (double(e) < r) e = std::nextafter(e, INFINITY);
    *sv = make_float2(sc, e);
}

cudaError_t head2_convert(void* lm_head, float2* table, cudaStream_t st) {
    if (!lm_head || !table) return cudaErrorInvalidValue;
    convert_kernel<<<kHead2Tiles, 512, 0, st>>>(static_cast<uint8_t*>(lm_head), table);
    return cudaGetLastError();
}

cudaError_t head2(const Head2& m, XFmt xf, const void* h, int ldh, int ncap, const int* n_live, int k, const int* k_row,
                  const int* full_rows, const HeadOut& out, int* full_out, void* scratch, cudaStream_t st, bool pdl,
                  bool screened, const int* masks, const uint32_t* bits, const float* pmax) {
    if (!m.planes || !m.table || !h || ncap < 1 || ncap > R || k < 1 || k > kHeadMaxK || !valid_out(out, k) || !scratch ||
        ldh < H || ldh % 8 || !valid_approx(m) || (screened && !m.approx))
        return cudaErrorInvalidValue;
    const Scr s = split(scratch);
    const uint8_t* p = static_cast<const uint8_t*>(m.planes);
    cudaError_t e;
    const int* ex = m.exact_full ? full_rows : nullptr;   // full rows (logprobs) keep the exact head
    if ((e = launch_prep(xf, h, ldh, ncap, n_live, full_rows, 0, s, st, pdl, masks, bits)) != cudaSuccess) return e;
    if (m.approx) {
        if ((e = launch_screen(m, ncap, n_live, s, out.logits, out.ldl, k, k_row, ex, st, pdl, screened,
                               screened && pmax_on() ? pmax : nullptr)) != cudaSuccess)
            return e;
    } else {
        if ((e = launch_pass1<true>(m, ncap, n_live, s, out.logits, out.ldl, st, pdl)) != cudaSuccess) return e;
        if ((e = go(tau_kernel, dim3(ncap), kTauThreads, st, pdl, static_cast<const float*>(out.logits), out.ldl, m.table, ncap,
                    n_live, k, k_row, s, 0, nullptr)) != cudaSuccess)
            return e;
    }
    if ((e = go(collect_kernel, dim3(ncap * kChunks), kStatThreads, st, pdl, static_cast<const float*>(out.logits), out.ldl,
                m.table, ncap, n_live, s, m.approx)) != cudaSuccess)
        return e;
    if ((e = go(rescore_kernel, dim3(ncap, kRsY), 32 * kRsWarps, st, pdl, p, m.table, ncap, n_live,
                static_cast<const uint16_t*>(s.x16), static_cast<const int*>(s.cand), M, static_cast<const int*>(s.cnt), 0, s.need,
                s.candz, M)) != cudaSuccess)
        return e;
    if ((e = go(rank_kernel, dim3(ncap), kRankThreads, st, pdl, ncap, n_live, k, k_row, s, out, full_out)) != cudaSuccess) return e;
    if ((e = launch_full(m, ncap, n_live, s, out.logits, out.ldl, ex, st, pdl)) != cudaSuccess) return e;
    return head_select_rows(ncap, n_live, s.need, k, out, s.sel, st, pdl);
}

// prep's f16 rows are cvt.rn of the f32 values, the rounding prod_round_rows(WFmt::nvfp4) does inside prod_rows; and
// prod_rows gives every row prod's bits. So y equals launch_screen's product row by row.
cudaError_t head2_screen_rows(const Head2& m, const float* h, int ldh, int ncap, const int* n_live, float* y, int ldy,
                              uint16_t* x16, cudaStream_t st, bool pdl, float* pmax) {
    if (!m.approx || !valid_approx(m) || !h || !y || !x16 || ncap < 1 || ldh < H || ldh % 8 || ldy < V || ldy % 4 ||
        (pmax && (ncap <= 32 || ncap > kHead2PmaxRows || m.screen.chains != 1)))
        return cudaErrorInvalidValue;
    if (pmax && pmax_on()) {
        // with the maxima per 128 ids in the epilogue (lever 20h): the staged rows up to 64 rows, above the 128 x 128
        // tiles (kern_head2_tests approx, "many-row head"; README "Screen maxima in the epilogue")
        cudaError_t e = prod_round_rows(WFmt::nvfp4, h, ldh, x16, H, H, ncap, n_live, st, pdl);
        if (e != cudaSuccess) return e;
        const uint8_t* w = static_cast<const uint8_t*>(m.screen.w);
        const uint8_t* sc = static_cast<const uint8_t*>(m.screen.s);
        if (ncap <= kScreenRowsMax) {
            const rowscore::Args a{w, sc, m.screen.scale2, V, H, 1, x16, H, y, ldy, ncap, n_live, nullptr, nullptr};
            return rowscore::chains(a, StoreYMax{pmax}, st, pdl);
        }
        using G = tilecore::Cfg<prodcore::kNVFP4, 1, 2, 4, 4, 4, 3>;
        return tilecore::launch<G>(ScreenTileMax{w, sc, m.screen.scale2, x16, y, ldy, n_live, ncap, pmax}, H, 48, st, pdl);
    }
    if (ncap > 32 && ncap <= kScreenRowsMax && m.screen.chains == 1) {
        // the staged rows kernel (lever 20d): its bits per row are prod()'s, as prod_rows' tiles' are
        cudaError_t e = prod_round_rows(WFmt::nvfp4, h, ldh, x16, H, H, ncap, n_live, st, pdl);
        if (e != cudaSuccess) return e;
        const rowscore::Args a{static_cast<const uint8_t*>(m.screen.w), static_cast<const uint8_t*>(m.screen.s), m.screen.scale2,
                               V, H, 1, x16, H, y, ldy, ncap, n_live, nullptr, nullptr};
        return rowscore::chains(a, rowscore::StoreY{}, st, pdl);
    }
    return prod_rows(m.screen, XFmt::f32, h, ldh, y, ldy, ncap, n_live, st, pdl, x16);
}

cudaError_t head2_full(const Head2& m, XFmt xf, const void* h, int ldh, int ncap, const int* n_live, int k, const HeadOut& out,
                       void* scratch, cudaStream_t st, bool pdl, const int* full_rows) {
    if (!m.planes || !m.table || !h || ncap < 1 || ncap > R || k < 0 || k > kHeadMaxK || !valid_out(out, k) || !scratch ||
        ldh < H || ldh % 8 || !valid_approx(m))
        return cudaErrorInvalidValue;
    const Scr s = split(scratch);
    cudaError_t e;
    if ((e = launch_prep(xf, h, ldh, ncap, n_live, nullptr, 1, s, st, pdl)) != cudaSuccess) return e;
    const int* ex = m.exact_full ? full_rows : nullptr;
    if (m.approx && (e = launch_screen(m, ncap, n_live, s, out.logits, out.ldl, k, nullptr, ex, st, pdl)) != cudaSuccess) return e;
    if ((e = launch_full(m, ncap, n_live, s, out.logits, out.ldl, ex, st, pdl)) != cudaSuccess) return e;
    return head_select_rows(ncap, n_live, s.need, k, out, s.sel, st, pdl);
}

cudaError_t head2_scores(const Head2& m, XFmt xf, const void* h, int ldh, int ncap, const int* n_live, float* scores, int lds,
                         void* scratch, cudaStream_t st, bool pdl) {
    if (!m.planes || !m.table || !h || !scores || ncap < 1 || ncap > R || lds < V || !scratch || ldh < H || ldh % 8)
        return cudaErrorInvalidValue;
    const Scr s = split(scratch);
    cudaError_t e;
    if ((e = launch_prep(xf, h, ldh, ncap, n_live, nullptr, 0, s, st, pdl)) != cudaSuccess) return e;
    return launch_pass1<false>(m, ncap, n_live, s, scores, lds, st, pdl);
}

cudaError_t head2_rescore_ids(const Head2& m, XFmt xf, const void* h, int ldh, int ncap, const int* n_live, const int* ids,
                              int n_ids, float* z, void* scratch, cudaStream_t st, bool pdl, const int* row_n) {
    if (!m.planes || !m.table || !h || !ids || !z || ncap < 1 || ncap > R || n_ids < 1 || n_ids > M || !scratch || ldh < H ||
        ldh % 8)
        return cudaErrorInvalidValue;
    const Scr s = split(scratch);
    cudaError_t e;
    if ((e = launch_prep(xf, h, ldh, ncap, n_live, nullptr, 0, s, st, pdl)) != cudaSuccess) return e;
    return go(rescore_kernel, dim3(ncap, kRsY), 32 * kRsWarps, st, pdl, static_cast<const uint8_t*>(m.planes), m.table, ncap,
              n_live, static_cast<const uint16_t*>(s.x16), ids, n_ids, row_n, n_ids,
              static_cast<int*>(nullptr), z, n_ids);
}

}  // namespace fp4::kern

// Bound probes (src/gpu/probe.h): this file's weight loads (the two planes, and since lever 18 the staged screen of
// 17..32 rows, which left prod.cu's family "prod") as family "head" (probe builds only).
FP4_PROBE_FAMILY("head")
