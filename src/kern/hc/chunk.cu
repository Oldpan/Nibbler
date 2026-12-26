// chunk.cu - the hyper-connection read for prompt chunks (design A16): any number of rows, in sub-chunks of kSub rows
// (their R, xg and lo stay in L2), four kernels per sub-chunk: prep (one CTA per row: the fold in registers, xg, the
// scales, the injection weights; R is only read), down (tensor-core tiles over W_down, one K segment and chain parity,
// or quarter up to 64 rows, each: the z partials), lo (z and lo per value), up (W_up held in registers, tensor-core tiles over the rows: mixed; it folds
// R' = R + w y again for its d range and stores it). Down and up prefetch the next sub-chunk's R and y rows into L2,
// so prep's DRAM reads overlap their tensor work. Each row gets the bits of the M1 and window kernels: the same
// per-value functions (common.cuh) and the same reduction trees, walked in the order in which those kernels add.
// Read::R16 (prompt_r16) is the exception: BF16 streams in prep and up (template flag R16), other bits by design.
#include "src/kern/hc/common.cuh"

#include <cstdlib>
#include <cuda.h>   // CUtensorMap (the type only; the encoder comes through the runtime's driver entry points)

namespace fp4::hc::detail {
namespace {

constexpr int kSub = 256;   // rows per sub-chunk: R (8 MB), y (2 MB), xg (4 MB) and lo of one sub-chunk fit the 24 MiB L2

// Workspace (bytes): one sub-chunk at a time (the kernels of a call run in stream order).
constexpr size_t kCwXg = 0;                                       // [kSub][8192] bf16(R' gain)
constexpr size_t kCwLo = kCwXg + (size_t)kSub * kWidth * 2;       // [kSub][256] bf16 lo
constexpr size_t kCwScale = kCwLo + (size_t)kSub * kRank * 2;     // [kSub][4] f32 rsqrt(ms + eps)
constexpr size_t kCwW = kCwScale + (size_t)kSub * 16;             // [kSub][4] f32 w_in (fold: up folds R)
constexpr size_t kCwZ = kCwW + (size_t)kSub * 16;                 // [12 (segment, piece, parity)][kSub][256] f32 z partials
constexpr size_t kCwTimer = kCwZ + (size_t)12 * kSub * kRank * 4;   // HC_CHUNK_TIMER: [4 kernels][16] u64 phase sums
#ifdef HC_CHUNK_TIMER
constexpr size_t kCwBytes = kCwTimer + 4 * 16 * 8;
#else
constexpr size_t kCwBytes = kCwTimer;
#endif

// Phase timer (build with -DHC_CHUNK_TIMER, or define it above this line; README "Where the R16 chunk path's time
// goes"): thread 0 of every CTA adds the %globaltimer time since its last stamp to phase i; at the end of the CTA the
// sums go to the workspace ([kernel][16] u64: ns per phase, [15] = CTAs counted). The caller zeroes the area
// (chunk_timer_offset) and reads it (`HC_CTIME=1 kern_hc_tests chunkspeed ...`). Without the macro nothing is compiled.
#ifdef HC_CHUNK_TIMER
__device__ __forceinline__ uint64_t ct_now() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
    return t;
}
#define CT_DECL uint64_t ct_last = threadIdx.x == 0 ? ct_now() : 0, ct_acc[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CT(i)                                 \
    do {                                      \
        if (threadIdx.x == 0) {               \
            const uint64_t t_ = ct_now();     \
            ct_acc[i] += t_ - ct_last;        \
            ct_last = t_;                     \
        }                                     \
    } while (0)
#define CT_END(kern, work)                                                                                        \
    do {                                                                                                          \
        if (threadIdx.x == 0) {                                                                                   \
            unsigned long long* tp_ = reinterpret_cast<unsigned long long*>(static_cast<uint8_t*>(work) + kCwTimer) + 16 * (kern); \
            for (int i_ = 0; i_ < 12; ++i_) atomicAdd(tp_ + i_, (unsigned long long)ct_acc[i_]);                  \
            atomicAdd(tp_ + 15, 1ull);                                                                            \
        }                                                                                                         \
    } while (0)
#else
#define CT_DECL \
    do {        \
    } while (0)
#define CT(i) \
    do {      \
    } while (0)
#define CT_END(kern, work) \
    do {                   \
    } while (0)
#endif

__device__ __forceinline__ int live_rows(const Read& a, int ncap) {
    return min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
}

// Rows of the next sub-chunk that down prefetches into L2; up prefetches the rest, a share per tile (measured: 128
// beats 0, 64 and 192 by 2-5 %).
constexpr int kPfDown = 128;

// L2 prefetch of rows [r0, r1) of R (and of y when folding): prep's DRAM reads, issued while down and up compute
// and DRAM would otherwise idle. Thread `part` of `nparts` takes every nparts-th KB.
__device__ __forceinline__ void prefetch_rows(const Read& a, int r0, int r1, int part, int nparts) {
    if (r0 >= r1 || a.src == Source::kEmbed) return;
    const size_t es = a.R16 ? 2 : 4;   // prompt_r16: BF16 streams
    const size_t rb = (size_t)(r1 - r0) * kWidth * es, yb = a.src == Source::kFold ? (size_t)(r1 - r0) * kHidden * (a.y16 ? 2 : 4) : 0;
    const uint8_t* rp = a.R16 ? reinterpret_cast<const uint8_t*>(a.R16 + (size_t)r0 * kWidth)
                              : reinterpret_cast<const uint8_t*>(a.R + (size_t)r0 * kWidth);
    const uint8_t* yp = a.y16 ? reinterpret_cast<const uint8_t*>(a.y16 + (size_t)r0 * kHidden)
                              : reinterpret_cast<const uint8_t*>(a.y + (size_t)r0 * kHidden);
    constexpr size_t kPf = 1024;
    for (size_t o = (size_t)part * kPf; o < rb + yb; o += (size_t)nparts * kPf)
        if (o < rb) prefetch_l2(rp + o, (uint32_t)min(kPf, rb - o));
        else prefetch_l2(yp + (o - rb), (uint32_t)min(kPf, rb + yb - o));
}

// 32 bytes (8 f32) in one load, at L2 (data of earlier kernels). p must be 32-byte aligned.
__device__ __forceinline__ void ldcg8(const float* p, float (&v)[8]) {
    asm volatile("ld.global.cg.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
                 : "l"(p));
}

// 16 bytes (8 BF16 stream values, prompt_r16) in one load, at L2. p must be 16-byte aligned.
__device__ __forceinline__ uint4 ldcg16(const uint16_t* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void load_y(const Read& a, size_t off, float (&v)[8]) {
    if (!a.y16) return ldcg8(a.y + off, v);
    const uint4 u = ldcg16(a.y16 + off);
    const uint32_t b[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) v[2 * k] = bf_lo(b[k]), v[2 * k + 1] = bf_hi(b[k]);
}

// prompt_r16's fold of one value (hc.h Read::R16): R' = bf16(fma(w, bf16(y), R)), R already BF16. prep and up both
// take it, so they agree on every bit of R'.
__device__ __forceinline__ float fold16(float w, float y, float r) { return round_bf16(__fmaf_rn(w, round_bf16(y), r)); }

// The 8 stream values at flat index i (a multiple of 8) of row j: the values of source4(a, j, i) and source4(a, j, i + 4),
// with R and y read by 32-byte loads (two 16-byte loads 32 bytes apart per lane fetch every 32-byte sector twice).
// R16 (prompt_r16): R from the BF16 streams (one 16-byte load), the fold of fold16.
template <bool R16>
__device__ __forceinline__ void source8(const Read& a, int j, int i, float (&x)[8]) {
    if (a.src == Source::kEmbed) {
        const float4 xa = source4(a, j, i), xb = source4(a, j, i + 4);
        x[0] = xa.x, x[1] = xa.y, x[2] = xa.z, x[3] = xa.w, x[4] = xb.x, x[5] = xb.y, x[6] = xb.z, x[7] = xb.w;
        return;
    }
    if constexpr (R16) {
        const uint4 u = ldcg16(a.R16 + (size_t)j * kWidth + i);
        const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) x[2 * k] = bf_lo(uw[k]), x[2 * k + 1] = bf_hi(uw[k]);
    } else {
        ldcg8(a.R + (size_t)j * kWidth + i, x);
    }
    if (a.src == Source::kFold) {
        const float w = ldcg(a.w_in + j * 4 + i / kHidden);
        float y[8];
        if constexpr (R16) load_y(a, (size_t)j * kHidden + i % kHidden, y);
        else ldcg8(a.y + (size_t)j * kHidden + i % kHidden, y);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = R16 ? fold16(w, y[k], x[k]) : __fmaf_rn(w, y[k], x[k]);
    }
}

// ---- prep: one CTA per row, warp w takes norm slices w, w + 8, .. (each as one warp of the window kernel's phase 0).
constexpr int kPrepThreads = 256;

template <bool E4, bool R16>
__global__ void __launch_bounds__(kPrepThreads) prep_kernel(const Read a, const int base, const int ncap) {
    __shared__ float psq[kCtas], upart[kCtas][4], scale[4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tid = threadIdx.x;
    const int j = base + blockIdx.x, jl = blockIdx.x;
    uint8_t* ws = static_cast<uint8_t*>(a.work);
    pdl_trigger();
    CT_DECL;
    pdl_wait();   // every CTA, also those without a row: the next kernel's wait must cover the kernels before this
    if (j >= live_rows(a, ncap)) return;
    CT(0);
    const bool inj = a.m.inject != nullptr;
    uint16_t* xg = reinterpret_cast<uint16_t*>(ws + kCwXg) + (size_t)jl * kWidth;
    for (int b = warp; b < kCtas; b += kPrepThreads / 32) {
        const int o0 = slice_begin(b), o1 = slice_begin(b + 1), fi = 8 * (o0 + lane);
        float ss = 0.f, u[4] = {0.f, 0.f, 0.f, 0.f};
        if (lane < o1 - o0) {
            float x[8];
            source8<R16>(a, j, fi, x);
            CT(1);
            // each value is read and written by this lane only (fold: up stores R'; hc2: here, up reads it back)
            if (a.src == Source::kEmbed || (R16 && a.hc2 && a.src == Source::kFold)) {
                if constexpr (R16) {   // embedding values are BF16: exact; hc2: the bits of fold16
                    *reinterpret_cast<uint4*>(a.R16 + (size_t)j * kWidth + fi) =
                        make_uint4(pack_bf16(x[0], x[1]), pack_bf16(x[2], x[3]), pack_bf16(x[4], x[5]), pack_bf16(x[6], x[7]));
                } else {
                    float4* rp = reinterpret_cast<float4*>(a.R + (size_t)j * kWidth + fi);
                    rp[0] = make_float4(x[0], x[1], x[2], x[3]), rp[1] = make_float4(x[4], x[5], x[6], x[7]);
                }
            }
            const Octet o = octet<E4>(x, a.m.norm, a.m.inject, fi);
            *reinterpret_cast<uint4*>(xg + fi) = make_uint4(o.xg[0], o.xg[1], o.xg[2], o.xg[3]);
            ss = o.ss;
#pragma unroll
            for (int c = 0; c < 4; ++c) u[c] = o.u[c];
        }
        CT(2);
        ss = warp_sum(ss);
        if (lane == 0) psq[b] = ss;
        if (inj)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float v = warp_sum(u[c]);
                if (lane == 0) upart[b][c] = v;
            }
        CT(3);
    }
    __syncthreads();   // also: every lane has read w_in before w_out (which may alias it) is written below
    if (tid < 4) {
        float p[kStreamCtas];
#pragma unroll
        for (int i = 0; i < kStreamCtas; ++i) p[i] = psq[kStreamCtas * tid + i];
        scale[tid] = stream_scale(p);
        reinterpret_cast<float*>(ws + kCwScale)[jl * 4 + tid] = scale[tid];
        if (a.src == Source::kFold) reinterpret_cast<float*>(ws + kCwW)[jl * 4 + tid] = ldcg(a.w_in + j * 4 + tid);
    }
    __syncthreads();
    if (inj && tid < 4) {
        float part[4][kStreamCtas];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int i = 0; i < kStreamCtas; ++i) part[c][i] = upart[kStreamCtas * c + i][tid];
        a.w_out[j * 4 + tid] = inject_weight(part, scale);
    }
    CT(4);
    CT_END(0, a.work);
}

// ---- prep_s: prep for a sub-chunk of at most 64 rows (lever 20h: the engine's many-row decode windows), f32 streams.
// There the row's R comes from DRAM (the block between two reads streams its weights through L2) and prep's warps
// waited for it slice after slice, six times per row. Here R is prefetched into L2 before the PDL wait (it was
// written by the read before, kernels earlier; nrows is read early too: both are hints, the loads after the wait are
// what counts), the slices' norm gains and injection codes are loaded before the wait as well, and each of 16 warps
// issues its 3 slices' loads before it computes. Every slice is computed by the same operations (octet_pre is
// octet), its partials land in the same psq / upart slots, and the tail is prep's: the same bits.
constexpr int kPrepSThreads = 512, kPrepSPer = kCtas / (kPrepSThreads / 32);   // 3 slices per warp
static_assert(kPrepSPer * (kPrepSThreads / 32) == kCtas, "every slice once");

template <bool E4>
__global__ void __launch_bounds__(kPrepSThreads) prep_s_kernel(const Read a, const int base, const int ncap) {
    __shared__ float psq[kCtas], upart[kCtas][4], scale[4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tid = threadIdx.x;
    const int j = base + blockIdx.x, jl = blockIdx.x;
    uint8_t* ws = static_cast<uint8_t*>(a.work);
    pdl_trigger();
    CT_DECL;
    const bool inj = a.m.inject != nullptr;
    if (a.src != Source::kEmbed && warp < 2) {   // 32 KB per row, 1 KB per lane
        // CTA b also takes row b + 48: at more than 48 rows (116 registers, 512 threads: one CTA per SM) those rows'
        // CTAs start only when one of the first ends
        const int jp = j + (warp ? kCtas : 0);
        if (jp < base + ncap && jp < live_rows(a, ncap) && (warp == 0 || blockIdx.x < kCtas))
            prefetch_l2(reinterpret_cast<const uint8_t*>(a.R + (size_t)jp * kWidth) + 1024 * lane, 1024);
    }
    int fi[kPrepSPer];
    bool on[kPrepSPer];
    uint4 gv[kPrepSPer], ir[kPrepSPer][4];
#pragma unroll
    for (int i = 0; i < kPrepSPer; ++i) {
        const int b = warp + (kPrepSThreads / 32) * i, o0 = slice_begin(b);
        fi[i] = 8 * (o0 + lane), on[i] = lane < slice_begin(b + 1) - o0;
        gv[i] = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int c = 0; c < 4; ++c) ir[i][c] = make_uint4(0, 0, 0, 0);
        if (on[i]) {
            gv[i] = __ldg(reinterpret_cast<const uint4*>(a.m.norm + fi[i]));
            if (inj) inject_load<E4>(a.m.inject, fi[i], ir[i]);
        }
    }
    pdl_wait();   // every CTA, also those without a row: the next kernel's wait must cover the kernels before this
    if (j >= live_rows(a, ncap)) return;
    CT(0);
    // The values of source8<false>: every load first, then the folds.
    float x[kPrepSPer][8];
    if (a.src == Source::kEmbed) {
#pragma unroll
        for (int i = 0; i < kPrepSPer; ++i)
            if (on[i]) source8<false>(a, j, fi[i], x[i]);
    } else {
        const bool fold = a.src == Source::kFold;
        float y[kPrepSPer][8], w[kPrepSPer];
#pragma unroll
        for (int i = 0; i < kPrepSPer; ++i)
            if (on[i]) {
                ldcg8(a.R + (size_t)j * kWidth + fi[i], x[i]);
                if (fold) {
                    w[i] = ldcg(a.w_in + j * 4 + fi[i] / kHidden);
                    ldcg8(a.y + (size_t)j * kHidden + fi[i] % kHidden, y[i]);
                }
            }
        if (fold)
#pragma unroll
            for (int i = 0; i < kPrepSPer; ++i)
                if (on[i])
#pragma unroll
                    for (int k = 0; k < 8; ++k) x[i][k] = __fmaf_rn(w[i], y[i][k], x[i][k]);
    }
    CT(1);
    uint16_t* xg = reinterpret_cast<uint16_t*>(ws + kCwXg) + (size_t)jl * kWidth;
#pragma unroll
    for (int i = 0; i < kPrepSPer; ++i) {
        const int b = warp + (kPrepSThreads / 32) * i;
        float ss = 0.f, u[4] = {0.f, 0.f, 0.f, 0.f};
        if (on[i]) {
            if (a.src == Source::kEmbed) {   // each value is read and written by this lane only
                float4* rp = reinterpret_cast<float4*>(a.R + (size_t)j * kWidth + fi[i]);
                rp[0] = make_float4(x[i][0], x[i][1], x[i][2], x[i][3]), rp[1] = make_float4(x[i][4], x[i][5], x[i][6], x[i][7]);
            }
            const Octet o = octet_pre<E4>(x[i], gv[i], ir[i], inj);
            *reinterpret_cast<uint4*>(xg + fi[i]) = make_uint4(o.xg[0], o.xg[1], o.xg[2], o.xg[3]);
            ss = o.ss;
#pragma unroll
            for (int c = 0; c < 4; ++c) u[c] = o.u[c];
        }
        ss = warp_sum(ss);
        if (lane == 0) psq[b] = ss;
        if (inj)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float v = warp_sum(u[c]);
                if (lane == 0) upart[b][c] = v;
            }
    }
    CT(2);
    __syncthreads();   // also: every lane has read w_in before w_out (which may alias it) is written below
    if (tid < 4) {
        float p[kStreamCtas];
#pragma unroll
        for (int i = 0; i < kStreamCtas; ++i) p[i] = psq[kStreamCtas * tid + i];
        scale[tid] = stream_scale(p);
        reinterpret_cast<float*>(ws + kCwScale)[jl * 4 + tid] = scale[tid];
        if (a.src == Source::kFold) reinterpret_cast<float*>(ws + kCwW)[jl * 4 + tid] = ldcg(a.w_in + j * 4 + tid);
    }
    __syncthreads();
    if (inj && tid < 4) {
        float part[4][kStreamCtas];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int i = 0; i < kStreamCtas; ++i) part[c][i] = upart[kStreamCtas * c + i][tid];
        a.w_out[j * 4 + tid] = inject_weight(part, scale);
    }
    CT(4);
    CT_END(0, a.work);
}

// ---- prep2 (Read::hc2 = kHc2Level, BF16 streams): one thread per 8 d of all four streams (y is read once, not once
// per stream), CTA b takes rows b, b + G, ..: its threads keep the gains and the injection weights of their d in
// registers and load the next row while they compute this one. It folds, stores R' (up only reads it), xg and the
// scales, and gives the injection weights: prep's values in other summation orders (per thread 8 d, the warp's xor
// tree, the 8 warps in order). Every lane loads its row's w_in (one request per warp): lever 28 measured lane 0's
// load handed out by shuffles (level 2, removed 2026-12-22) holding the next row's loads behind this row's.
constexpr int kP2Threads = 256, kP2Ctas = 48;

template <bool E4>
__global__ void __launch_bounds__(kP2Threads, 1) prep2_kernel(const Read a, const int base, const int ncap) {
    __shared__ float psq[kP2Threads / 32][4], pu[kP2Threads / 32][4], sc[4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, d0 = 8 * tid;
    uint8_t* ws = static_cast<uint8_t*>(a.work);
    pdl_trigger();
    CT_DECL;
    const bool inj = a.m.inject != nullptr;
    // The thread's constants: the gains of its 8 d in the four streams, and (as 16-bit pairs in the product's format)
    // the injection weights [inject row][stream][pair].
    float gn[4][8];
    uint32_t iw[4][4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint4 gv = __ldg(reinterpret_cast<const uint4*>(a.m.norm + c * kHidden + d0));
        const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) gn[c][2 * k] = gain(gw[k] & 0xFFFFu), gn[c][2 * k + 1] = gain(gw[k] >> 16);
    }
    if (inj) {
#pragma unroll
        for (int ci = 0; ci < 4; ++ci)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const size_t e = (size_t)ci * kWidth + c * kHidden + d0;
                if constexpr (E4) {
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(a.m.inject);
                    const uint2 cv = __ldg(reinterpret_cast<const uint2*>(p + e));
                    const uint32_t sx = e4_scale2(__ldg(p + kE4Inj + e / 32));
                    iw[ci][c][0] = e4_pair(cv.x, sx), iw[ci][c][1] = e4_pair(cv.x >> 16, sx);
                    iw[ci][c][2] = e4_pair(cv.y, sx), iw[ci][c][3] = e4_pair(cv.y >> 16, sx);
                } else {
                    const uint4 iv = __ldg(reinterpret_cast<const uint4*>(a.m.inject + e));
                    iw[ci][c][0] = iv.x, iw[ci][c][1] = iv.y, iw[ci][c][2] = iv.z, iw[ci][c][3] = iv.w;
                }
            }
    }
    pdl_wait();   // every CTA, also those without a row: the next kernel's wait must cover the kernels before this
    CT(0);
    const int live = min(live_rows(a, ncap), base + kSub);   // this sub-chunk's rows: [base, live)
    const int step = gridDim.x;
    int j = base + blockIdx.x;
    if (j >= live) return;
    // One row's inputs: y (8 f32), the four streams' 8 values (BF16 words; embed: the embedding row's), w_in.
    struct In {
        float y[8];
        uint4 r[4];
        float w[4];
    };
    auto load = [&](int jr, In& in) {
        if (a.src == Source::kEmbed) {
            const uint4 e = *reinterpret_cast<const uint4*>(embed_row(a, a.ids[(size_t)jr * a.ids_stride]) + d0);
#pragma unroll
            for (int c = 0; c < 4; ++c) in.r[c] = e;
            return;
        }
        if (a.src == Source::kFold) {
            const float4 w4 = ldcg4(a.w_in + jr * 4);
            in.w[0] = w4.x, in.w[1] = w4.y, in.w[2] = w4.z, in.w[3] = w4.w;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) in.r[c] = ldcg16(a.R16 + (size_t)jr * kWidth + c * kHidden + d0);
        if (a.src == Source::kFold) load_y(a, (size_t)jr * kHidden + d0, in.y);
    };
    In cur{}, nxt{};
    load(j, cur);
    CT(1);
    for (; j < live; j += step) {
        const int jl = j - base;
        if (j + step < live) load(j + step, nxt);   // in flight while this row computes
        CT(2);
        float yb[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (a.src == Source::kFold)
#pragma unroll
            for (int k = 0; k < 8; ++k) yb[k] = round_bf16(cur.y[k]);
        float ss[4], up4[4][4];   // up4[inject row][stream]
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t rw[4] = {cur.r[c].x, cur.r[c].y, cur.r[c].z, cur.r[c].w};
            if (a.src == Source::kFold) {   // the bits of fold16: the pack rounds
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    rw[k] = pack_bf16(__fmaf_rn(cur.w[c], yb[2 * k], bf_lo(rw[k])), __fmaf_rn(cur.w[c], yb[2 * k + 1], bf_hi(rw[k])));
            }
            if (a.src != Source::kStreams)
                *reinterpret_cast<uint4*>(a.R16 + (size_t)j * kWidth + c * kHidden + d0) = make_uint4(rw[0], rw[1], rw[2], rw[3]);
            float x[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) x[2 * k] = bf_lo(rw[k]), x[2 * k + 1] = bf_hi(rw[k]);
            float q = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) q = __fmaf_rn(x[k], x[k], q);
            ss[c] = q;
            uint32_t xw[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) xw[k] = pack_x<E4>(__fmul_rn(x[2 * k], gn[c][2 * k]), __fmul_rn(x[2 * k + 1], gn[c][2 * k + 1]));
            *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(ws + kCwXg) + (size_t)jl * kWidth + c * kHidden + d0) =
                make_uint4(xw[0], xw[1], xw[2], xw[3]);
            if (inj) {
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    float u = 0.f;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        u = __fmaf_rn(x_lo<E4>(iw[ci][c][k]), x_lo<E4>(xw[k]), u);
                        u = __fmaf_rn(x_hi<E4>(iw[ci][c][k]), x_hi<E4>(xw[k]), u);
                    }
                    up4[ci][c] = u;
                }
            }
        }
        CT(3);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float v = warp_sum(ss[c]);
            if (lane == 0) psq[warp][c] = v;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = psq[0][tid];
#pragma unroll
            for (int i = 1; i < kP2Threads / 32; ++i) sum = __fadd_rn(sum, psq[i][tid]);
            const float v = __frsqrt_rn(__fadd_rn(__fmul_rn(sum, 1.0f / kHidden), 1e-6f));
            sc[tid] = v;
            reinterpret_cast<float*>(ws + kCwScale)[jl * 4 + tid] = v;
        }
        __syncthreads();
        if (inj) {
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                float u = 0.f;
#pragma unroll
                for (int c = 0; c < 4; ++c) u = __fmaf_rn(sc[c], up4[ci][c], u);
                u = warp_sum(u);
                if (lane == 0) pu[warp][ci] = u;
            }
            __syncthreads();
            if (tid < 4) {
                float u = pu[0][tid];
#pragma unroll
                for (int i = 1; i < kP2Threads / 32; ++i) u = __fadd_rn(u, pu[i][tid]);
                a.w_out[j * 4 + tid] = __fmul_rn(2.0f, sigmoid(__fmul_rn(u, 0.25f)));
            }
        }
        cur = nxt;
        CT(4);
    }
    CT_END(0, a.work);
}

// ---- down: CTA = 128 W_down rows x 64 sub-chunk rows x one K segment s x one chain parity h, 8 warps, warp tile
// 32 x 32 (2 m16 x 4 n8 tiles: 32 mma per chunk and barrier). For each piece p of the segment the window kernel's
// warp tree over the 16 chains is ((c0 + c8) + (c4 + c12)) + ((c2 + c10) + (c6 + c14)) + (the same over the odd
// chains): its two halves are the trees of the even and of the odd chains, so CTA (s, h) builds the half of parity
// h (walk step i takes chain h + 2 bitrev3(i), a binary counter merges each finished subtree into its left neighbour)
// and the lo kernel adds the two halves, the last add of the tree. A chain accumulates its chunks in m order with
// mma_chunk, as a warp of the window kernel does (an empty chain is +0, as there). 2 x 6 x 4 = 48 CTAs for 256 rows.
// Chain quarters (QC; lever 20e, for sub-chunks of at most 64 rows, which gave 12 CTAs): each half is itself
// ((cH + cH+8) + (cH+4 + cH+12)) + (the same for H + 2), so CTA (s, H) builds quarter H (walk step i takes chain
// H + 4 bitrev2(i)) over QC columns, and lo adds (Q0 + Q2) + (Q1 + Q3), the tree's last two levels in its order.
// QC 64: 2 x 12 x 1 = 24 CTAs for up to 64 rows; the z partials take 24 slots of 128 rows (the 12 slots' room).
constexpr int kDnRows = 128, kDnCols = 64, kDnWarps = 8, kDnThreads = kDnWarps * 32;
constexpr int kDnBStride = 144;   // bytes per staged xg row of 64 values (+16: no bank conflicts)
template <bool E4>
struct Dn {
    static constexpr int kAStride = E4 ? 64 : 144;   // E4: 64 codes per row; lanes (g, t) read 16 B at 64 g + 16 t
    static constexpr int kA = kDnRows * kAStride;
    static constexpr int kStage = kA + kDnCols * kDnBStride;
    static constexpr int kStages = E4 ? 4 : 3;
    static constexpr int kSmem = kStages * kStage;   // E4 69,632 B, BF16 82,944 B
};
// E4 exponent bytes per staged W_down row: 2 per chunk, the segment's [2 c0, 2 c1) widened to 8-byte bounds (at most
// 12 pieces of 8); row stride 104 = 26 words, so the 8 rows g of a load hit 8 different banks.
constexpr int kDnXPieces = 12, kDnXStride = 104;
static_assert(kDnXPieces * 8 <= kDnXStride, "row of exponent pieces");
constexpr int kHalfChunks = 22;  // chunks of one parity in the longest segment

__device__ __forceinline__ void cp_async8(void* smem, const void* gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"((uint32_t)__cvta_generic_to_shared(smem)), "l"(gmem) : "memory");
}

// Lever 28, down by tensor copies (T): one 2D TMA copy per operand and stage, issued by thread 0, completed on the
// stage's mbarrier: A = 128 W_down rows x 64 code bytes (dense 64-byte rows, as the cp.async form stages them), B = 64
// xg rows x 128 bytes with the 128-byte swizzle (16-byte piece p of row r at p ^ (r & 7): conflict-free reads without
// padding). Stage = 16 KB, 1,024-byte aligned (the swizzle's unit).
constexpr int kDnTStage = 16384, kDnTB = 8192, kDnTStages = 4, kDnTSmem = kDnTStages * kDnTStage + 1024;
// A TMA copy needs its tensor map 64-byte aligned. cuda.h's alignas(128) on CUtensorMap is compiled only where
// __cplusplus >= 201103L, which MSVC does not report (199711L without /Zc:__cplusplus): as a plain parameter after the
// Read the map landed at parameter offset 176, a misaligned address on the GPU. Hence this wrapper, as the first
// parameter: 64 under MSVC (it refuses parameters aligned to 128, C2719), cuda.h's 128 under GCC.
constexpr size_t kMapAlign = alignof(CUtensorMap) > 64 ? alignof(CUtensorMap) : 64;
struct alignas(kMapAlign) DnMaps {
    CUtensorMap a, b;   // W_down codes, xg
};
static_assert(alignof(DnMaps) >= 64 && sizeof(CUtensorMap) == 128, "tensor maps");
__device__ __forceinline__ void tma2d(void* smem, const CUtensorMap* map, int x, int y, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
                     smem_addr(smem)),
                 "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_addr(bar))
                 : "memory");
}
__device__ __forceinline__ void tma2d_hint(void* smem, const CUtensorMap* map, int x, int y, uint64_t* bar, uint64_t pol) {
#if FP4_HC_CP_ASYNC_HINT
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(
            smem_addr(smem)),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_addr(bar)), "l"(pol)
        : "memory");
#else
    (void)pol;
    tma2d(smem, map, x, y, bar);
#endif
}

__host__ __device__ constexpr int bitrev3(int i) { return ((i & 1) << 2) | (i & 2) | ((i & 4) >> 2); }
__host__ __device__ constexpr int bitrev2(int i) { return ((i & 1) << 1) | ((i & 2) >> 1); }
// QC: 0 = chain parities over 64 columns, 32 / 64 = chain quarters over that many columns (64 is used; 32 measured).
template <int QC>
struct DnQ {
    static constexpr bool kQ = QC != 0;
    static constexpr int kCols = kQ ? QC : kDnCols;   // sub-chunk rows per CTA
    static constexpr int kNN = kCols / 16;            // n8 tiles per warp (2 column warps)
    static constexpr int kCh = kQ ? 4 : 2;            // chain groups: CTA (s, h) takes chains h, h + kCh, ..
    static constexpr int kLv = kQ ? 2 : 3;            // tree levels inside the CTA
    static constexpr size_t kSlot = (size_t)(kSub * 2 / kCh) * kRank;   // floats per z slot (s, p, h)
    __host__ __device__ static constexpr int chain(int h, int i) { return h + kCh * (kQ ? bitrev2(i) : bitrev3(i)); }
};
__device__ __forceinline__ bool in_piece(int c, int c0, int p) { return ((c >> 5) == (c0 >> 5)) == (p == 0); }

// T (lever 28, hc2 level 3, E4M3 only): the operands by tensor copies (kDnT* above), 4 stages, no CTA barrier in the
// loop: each warp counts itself done with a stage (shared atomic), and the warp that completes the count refills the
// stage with chunk k + 4 at once. Same fragments, same mma order, same bits as the cp.async form.
template <bool E4, bool T = false, int QC = 0>
__global__ void __launch_bounds__(kDnThreads, 1)
    down_kernel(const __grid_constant__ DnMaps tm, const Read a, const int base, const int ncap) {
    static_assert(!T || E4, "tensor copies: E4M3 only");
    static_assert(!T || QC == 0, "chain quarters: the cp.async form");
    using G = DnQ<QC>;
    constexpr int NN = G::kNN;
    using D = Dn<E4>;
    constexpr int S = T ? kDnTStages : D::kStages;
    constexpr int kStg = T ? kDnTStage : D::kStage, kBOff = T ? kDnTB : D::kA;
    extern __shared__ __align__(16) uint8_t st_raw[];
    uint8_t* const st = T ? st_raw + ((1024u - (smem_addr(st_raw) & 1023u)) & 1023u) : st_raw;   // T: the swizzle's 1,024-byte unit
    __shared__ __align__(8) uint64_t full[T ? kDnTStages : 1];   // T: stage q's copies have landed (one phase per fill)
    __shared__ unsigned done[T ? kDnTStages : 1];                // T: warps done with stage q, counted up over its fills
    __shared__ uint8_t order[kHalfChunks];
    __shared__ __align__(16) uint8_t dexp[E4 ? kDnRows : 1][kDnXStride];   // E4: the segment's exponent bytes per W_down row
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int r0 = blockIdx.x * kDnRows, s = blockIdx.y / G::kCh, h = blockIdx.y % G::kCh, jl0 = blockIdx.z * G::kCols;
    const int c0 = seg_begin(s), c1 = seg_begin(s + 1);
    uint8_t* ws = static_cast<uint8_t*>(a.work);
    const uint8_t* down8 = reinterpret_cast<const uint8_t*>(a.m.down);
    pdl_trigger();
    CT_DECL;
    const int x0 = (2 * c0) & ~7;   // E4: dexp[row][x] = exponent byte x0 + x of the row (8-byte pieces from x0)
    if constexpr (E4) {   // static weights: before the wait (the first group of cp.async; the main loop waits for it)
        const int np = (2 * c1 - x0 + 7) / 8;   // 11 or 12
        for (int e = tid; e < kDnRows * np; e += kDnThreads) {
            const int row = e / np, x = 8 * (e % np);
            cp_async8(&dexp[row][x], down8 + kE4Mat + (size_t)(r0 + row) * (kWidth / 32) + x0 + x);
        }
        cp_async_commit();
    }
    // T: the chunk order and the weights of the first stages before the wait (static data); xg after it.
    if (T && tid == 0) {
        int k = 0;
        for (int p = 0; p < 2; ++p)
            for (int i = 0; i < 8; ++i)
                for (int m = 0; m < 3; ++m) {
                    const int c = c0 + G::chain(h, i) + 16 * m;
                    if (c < c1 && in_piece(c, c0, p)) order[k++] = (uint8_t)c;
                }
        const uint64_t el = l2_evict_last();
        for (int q = 0; q < S; ++q) {
            done[q] = 0;
            mbar_init(&full[q], 1);
            mbar_expect_tx(&full[q], kDnTStage);
            tma2d_hint(st + q * kStg, &tm.a, 64 * order[q], r0, &full[q], el);
        }
    }
    pdl_wait();
    CT(0);
    if (T && tid == 0)
        for (int q = 0; q < S; ++q) tma2d(st + q * kStg + kBOff, &tm.b, 64 * order[q], jl0, &full[q]);
    const int all = live_rows(a, ncap), live = min(all - base, kSub);
    if (warp == 0) {
        const int cta = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
        const int n = gridDim.x * gridDim.y * gridDim.z;
        prefetch_rows(a, base + kSub, min(base + kSub + kPfDown, all), cta * 32 + lane, n * 32);
    }
    if (jl0 >= live) {
        if constexpr (T) {   // the copies into this CTA's shared memory land before it ends
            cp_async_wait_all();
            if (tid == 0)
                for (int q = 0; q < S; ++q) mbar_wait(&full[q], 0);
        }
        return;
    }
    if (!T && tid == 0) {   // the chunks of chain group h in the order the walk below consumes them
        int k = 0;
        for (int p = 0; p < 2; ++p)
            for (int i = 0; i < (1 << G::kLv); ++i)
                for (int m = 0; m < 3; ++m) {
                    const int c = c0 + G::chain(h, i) + 16 * m;
                    if (c < c1 && in_piece(c, c0, p)) order[k++] = (uint8_t)c;
                }
    }
    if constexpr (T) cp_async_wait_all();   // the exponent bytes (the cp.async form waits for them with its first stages)
    __syncthreads();
    const int nk = (c1 - c0 + G::kCh - 1 - h) / G::kCh;
    const uint64_t el = l2_evict_last();
    const uint16_t* xg = reinterpret_cast<const uint16_t*>(ws + kCwXg);
    // Stage k: chunk order[k] of 128 W_down rows (A) and 64 xg rows (B), 16 bytes per cp.async.
    auto load = [&](int k) {
        if (k >= nk) return;
        uint8_t* sa = st + (k % S) * kStg;
        const int c = order[k];
        if constexpr (T) {   // one thread
            mbar_expect_tx(&full[k % S], kDnTStage);
            tma2d_hint(sa, &tm.a, 64 * c, r0, &full[k % S], el);
            tma2d(sa + kBOff, &tm.b, 64 * c, jl0, &full[k % S]);
            return;
        }
        if constexpr (E4) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {   // 128 rows x 4 pieces of 16 codes
                const int e = tid + kDnThreads * i, row = e >> 2, seg = e & 3;
                cp_async16_hint(sa + row * D::kAStride + 16 * seg, down8 + (size_t)(r0 + row) * kWidth + 64 * c + 16 * seg, el);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {   // 128 rows x 8 pieces of 8 values
                const int e = tid + kDnThreads * i, row = e >> 3, seg = e & 7;
                cp_async16_hint(sa + row * D::kAStride + 16 * seg, a.m.down + (size_t)(r0 + row) * kWidth + 64 * c + 8 * seg, el);
            }
        }
#pragma unroll
        for (int i = 0; i < G::kCols * 8 / kDnThreads; ++i) {   // kCols rows x 8 pieces
            const int e = tid + kDnThreads * i, row = e >> 3, seg = e & 7;
            const int jl = min(jl0 + row, live - 1);   // columns past the live rows: any row, their outputs are dropped
            cp_async16(sa + D::kA + row * kDnBStride + 16 * seg, xg + (size_t)jl * kWidth + 64 * c + 8 * seg);
        }
    };
    if constexpr (!T)
        for (int k = 0; k < (S == 4 ? 2 : S - 1); ++k) load(k), cp_async_commit();
    CT(1);

    const int wm = warp & 3, wn = warp >> 2;   // warp tile: W_down rows 32 wm .., columns 8 NN wn ..
    float* zp = reinterpret_cast<float*>(ws + kCwZ);
    int k = 0;
    for (int p = 0; p < 2; ++p) {
        float pend[G::kLv][2][NN][4];
        float node[2][NN][4];
#pragma unroll
        for (int i = 0; i < (1 << G::kLv); ++i) {
            float leaf[2][NN][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int n = 0; n < NN; ++n)
#pragma unroll
                    for (int v = 0; v < 4; ++v) leaf[mt][n][v] = 0.f;
            for (int m = 0; m < 3; ++m) {
                const int c = c0 + G::chain(h, i) + 16 * m;
                if (c < c1 && in_piece(c, c0, p)) {
                    if constexpr (T) {
                        mbar_wait(&full[k % S], (uint32_t)(k / S) & 1u);
                        CT(4);
                    } else if constexpr (S == 4) {   // E4: pairs of chunks per barrier
                        if ((k & 1) == 0) {
                            cp_async_wait_group<0>();
                            CT(2);
                            __syncthreads();   // stages k, k + 1 are in for every thread; k - 2, k - 1 are free
                            CT(3);
                            load(k + 2), cp_async_commit();
                            load(k + 3), cp_async_commit();
                            CT(4);
                        }
                    } else {   // BF16 (3 stages): one chunk per barrier
                        cp_async_wait_group<S - 2>();
                        CT(2);
                        __syncthreads();   // stage k is in for every thread; stage k - 1 is free for the next load
                        CT(3);
                        load(k + S - 1), cp_async_commit();
                        CT(4);
                    }
                    const uint8_t* sa = st + (k % S) * kStg;
                    uint4 a0[2], a1[2], b0[2], b1[2];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int rr = 32 * wm + 16 * mt + g;
                        if constexpr (E4) {
                            const uint8_t* ar = sa + rr * D::kAStride + 16 * t;
                            const int x = 2 * c - x0 + (t >> 1);
                            e4_dec16(*reinterpret_cast<const uint4*>(ar), dexp[rr][x], a0[mt], a1[mt]);
                            e4_dec16(*reinterpret_cast<const uint4*>(ar + 8 * D::kAStride), dexp[rr + 8][x], b0[mt], b1[mt]);
                        } else {
                            const uint8_t* ar = sa + rr * D::kAStride + 32 * t;
                            a0[mt] = *reinterpret_cast<const uint4*>(ar), a1[mt] = *reinterpret_cast<const uint4*>(ar + 16);
                            b0[mt] = *reinterpret_cast<const uint4*>(ar + 8 * D::kAStride);
                            b1[mt] = *reinterpret_cast<const uint4*>(ar + 8 * D::kAStride + 16);
                        }
                    }
                    uint32_t xw[NN][8];
#pragma unroll
                    for (int n = 0; n < NN; ++n) {
                        uint4 x0, x1;
                        if constexpr (T) {   // row 32 wn + 8 n + g: (row & 7) = g
                            const uint8_t* br = sa + kBOff + (32 * wn + 8 * n + g) * 128;
                            x0 = *reinterpret_cast<const uint4*>(br + 16 * ((2 * t) ^ g));
                            x1 = *reinterpret_cast<const uint4*>(br + 16 * ((2 * t + 1) ^ g));
                        } else {
                            const uint8_t* br = sa + D::kA + (8 * NN * wn + 8 * n + g) * kDnBStride + 32 * t;
                            x0 = *reinterpret_cast<const uint4*>(br), x1 = *reinterpret_cast<const uint4*>(br + 16);
                        }
                        xw[n][0] = x0.x, xw[n][1] = x0.y, xw[n][2] = x0.z, xw[n][3] = x0.w;
                        xw[n][4] = x1.x, xw[n][5] = x1.y, xw[n][6] = x1.z, xw[n][7] = x1.w;
                    }
                    // mma_chunk_x per tile, with the k16 step i outermost: each accumulator takes its four steps in
                    // the same order, and consecutive mma do not depend on each other.
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            const uint32_t wa[8] = {a0[mt].x, a0[mt].y, a0[mt].z, a0[mt].w, a1[mt].x, a1[mt].y, a1[mt].z, a1[mt].w};
                            const uint32_t wb[8] = {b0[mt].x, b0[mt].y, b0[mt].z, b0[mt].w, b1[mt].x, b1[mt].y, b1[mt].z, b1[mt].w};
                            const uint32_t A[4] = {wa[2 * i], wb[2 * i], wa[2 * i + 1], wb[2 * i + 1]};
#pragma unroll
                            for (int n = 0; n < NN; ++n) {
                                const uint32_t B[2] = {xw[n][2 * i], xw[n][2 * i + 1]};
                                mma_x<E4>(leaf[mt][n], A, B);
                            }
                        }
                    CT(5);
                    if constexpr (T) {   // the last warp done with this stage refills it (with chunk k + S)
                        __syncwarp();
                        if (lane == 0 && atomicAdd(&done[k % S], 1u) == 8u * (unsigned)(k / S) + 7u) load(k + S);
                    }
                    ++k;
                }
            }
            // Merge: subtrees of 1, 2, 4 chains wait in pend[0..kLv-1]; a set bit lv of i means pend[lv] is this
            // node's left neighbour.
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int n = 0; n < NN; ++n)
#pragma unroll
                    for (int v = 0; v < 4; ++v) node[mt][n][v] = leaf[mt][n][v];
#pragma unroll
            for (int lv = 0; lv < G::kLv; ++lv) {
                if (i & (1 << lv)) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                        for (int n = 0; n < NN; ++n)
#pragma unroll
                            for (int v = 0; v < 4; ++v) node[mt][n][v] = __fadd_rn(pend[lv][mt][n][v], node[mt][n][v]);
                } else {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                        for (int n = 0; n < NN; ++n)
#pragma unroll
                            for (int v = 0; v < 4; ++v) pend[lv][mt][n][v] = node[mt][n][v];
                    break;
                }
            }
            CT(6);
        }
        // node: the half (parity h) or quarter (QC: chain group h) of the z partial of (s, p). Lane value v: W_down
        // row g (v = 0, 1) or g + 8 (v = 2, 3) of its m16 tile, column 2 t + (v & 1) of its n8 tile.
        float* zq = zp + (size_t)(G::kCh * (2 * s + p) + h) * G::kSlot;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int n = 0; n < NN; ++n)
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int jl = jl0 + 8 * NN * wn + 8 * n + 2 * t + (v & 1), r = r0 + 32 * wm + 16 * mt + g + 8 * (v >> 1);
                    if (jl < live) zq[(size_t)jl * kRank + r] = node[mt][n][v];
                }
        CT(7);
    }
    cp_async_wait_all();
    CT_END(1, a.work);
}

// ---- lo: one thread per (row, k): z from the six partials in order (each the sum of its even and odd half, the last
// add of the window kernel's warp tree; Q: of its four quarters, (Q0 + Q2) + (Q1 + Q3)), lo = bf16(silu(z / 4))
// (lo_value).
template <bool E4, bool Q = false>
__global__ void __launch_bounds__(256) lo_kernel(const Read a, const int base, const int ncap) {
    using G = DnQ<Q ? 64 : 0>;
    const int e = blockIdx.x * 256 + threadIdx.x, jl = e / kRank;
    uint8_t* ws = static_cast<uint8_t*>(a.work);
    pdl_trigger();
    CT_DECL;
    pdl_wait();
    CT(0);
    const int live = min(live_rows(a, ncap) - base, kSub);
    // xg of this sub-chunk is consumed (down is done): drop it from L2 instead of writing it back.
    for (int l = e; l < live * (kWidth * 2 / 128); l += gridDim.x * 256) discard_l2(ws + kCwXg + (size_t)l * 128);
    if (jl >= live) return;
    const float* zp = reinterpret_cast<const float*>(ws + kCwZ);
    float zq[6];
#pragma unroll
    for (int q = 0; q < 6; ++q) {
        if constexpr (Q) {
            const float* z = zp + (size_t)(4 * q) * G::kSlot + e;
            zq[q] = __fadd_rn(__fadd_rn(z[0], z[2 * G::kSlot]), __fadd_rn(z[G::kSlot], z[3 * G::kSlot]));
        } else {
            zq[q] = __fadd_rn(zp[(size_t)(2 * q) * kSub * kRank + e], zp[(size_t)(2 * q + 1) * kSub * kRank + e]);
        }
    }
    reinterpret_cast<uint16_t*>(ws + kCwLo)[e] = lo_value<E4>(zq, reinterpret_cast<const float*>(ws + kCwScale) + jl * 4);
    // The row's z partials are consumed too: drop their 12 (Q: 24) x 8 lines (room for the rows up prefetches).
    __syncthreads();
    if (threadIdx.x < 6 * G::kCh * 8)
        discard_l2(ws + kCwZ + ((size_t)(threadIdx.x >> 3) * G::kSlot + (size_t)jl * kRank) * 4 + 128 * (threadIdx.x & 7));
    CT(1);
    CT_END(2, a.work);
}

// ---- up with W_up in registers: warp w of CTA b holds the A fragments of quad q = b kUpWarps + w (its 16 tile rows,
// tile row 4 c + e = W_up row c 2048 + 4 q + e, all of K = 256, as mma operands) and walks every row of the
// sub-chunk in tiles of 32. Column j of quad q takes the 16 mma_chunk steps of the window kernel's up in the same
// order from 0, so the sums and mixed have the same bits. One wave: 47 CTAs of 11 warps cover the 512 quads. Per
// tile, lo rows, the CTA's R' values (44 d of each stream) and the scales are staged by cp.async (2 stages), so the
// epilogue (four sigmoids per mixed value) reads shared memory only.
constexpr int kUpWarps = 11, kUpThreads = kUpWarps * 32, kUpCols = 32;
constexpr int kUpCtas = (kWidth / 16 + kUpWarps - 1) / kUpWarps;   // 47
constexpr int kUpD = 4 * kUpWarps;                                  // d values per CTA
constexpr int kUpLoStride = kRank * 2 + 16;                         // 528 bytes per staged lo row (no bank conflicts)
constexpr int kUpRStride = 4 * kUpD + 4;                            // words per staged row of R' (4 streams; 2 rows = 8 banks)
constexpr int kUpLo = kUpCols * kUpLoStride;
constexpr int kUpR = kUpCols * kUpRStride * 4;
constexpr int kUpS = kUpLo + kUpR;                                  // scales [32][4] f32
constexpr int kUpY = kUpS + kUpCols * 16;                           // fold: y [32][44] f32, then w_in [32][4]
constexpr int kUpW = kUpY + kUpCols * kUpD * 4;
constexpr int kUpStage = kUpW + kUpCols * 16;
constexpr int kUpSmem = 2 * kUpStage;                               // 93,184 B
// prompt_r16 (Read::R16): R' staged as BF16 in the same region, row stride kUpR16Stride words; stream c's 44 d at
// bytes 88 c .. 88 c + 87 of the row (8-byte aligned: the cp.async pieces are 8 bytes, 4 d); rows 2 apart lie 24
// banks apart. A warp's own 4 d are one 8-byte piece per stream: words 22 c + 2 warp + {0, 1}.
constexpr int kUpR16Stride = 2 * kUpD + 4;                          // 92 words
static_assert(kUpR16Stride <= kUpRStride, "the BF16 rows fit the f32 region");
// TU (lever 28, hc2 level 3): the tile's lo rows by four 2D tensor copies (64 values x 32 rows each, 128-byte swizzle:
// piece p of row r of copy s at 4,096 s + 128 r + 16 (p ^ (r & 7))) into the first 16 KB of the stage (the padded lo
// rows' place; the other regions keep their offsets) and its scales by one 512-byte bulk copy, issued by thread 0 and
// completed on the stage's mbarrier; R' stays on cp.async. Stages 1,024-byte aligned (the swizzle's unit).
constexpr int kUpTStage = (kUpStage + 1023) / 1024 * 1024, kUpTSmem = 2 * kUpTStage + 1024;
static_assert(4 * 4096 <= kUpLo, "the swizzled lo rows fit the padded ones' place");
struct alignas(kMapAlign) UpMap {
    CUtensorMap lo;   // the workspace's lo [kSub][256] BF16 (see DnMaps on the alignment)
};

// 16 bytes to global memory with an L2 eviction policy.
__device__ __forceinline__ void st16_hint(void* p, float4 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w),
                 "l"(pol)
                 : "memory");
}
// 8 bytes (4 BF16 stream values, prompt_r16) to global memory with an L2 eviction policy.
__device__ __forceinline__ void st8_hint(void* p, uint2 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v2.b32 [%0], {%1,%2}, %3;" ::"l"(p), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
}
// 8 bytes by cp.async (.ca: the only form below 16 bytes) with an L2 eviction policy.
// (Below CUDA 13.5 without the hint: FP4_HC_CP_ASYNC_HINT, device.cuh.)
__device__ __forceinline__ void cp_async8_hint(void* smem, const void* gmem, uint64_t pol) {
#if FP4_HC_CP_ASYNC_HINT
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2;" ::"r"((uint32_t)__cvta_generic_to_shared(smem)),
                 "l"(gmem), "l"(pol)
                 : "memory");
#else
    (void)pol;
    cp_async8(smem, gmem);
#endif
}

// S (lever 20h, a sub-chunk of at most 64 rows: two tiles at most): a tile stages, folds, multiplies and mixes only
// its n8 tiles that hold live rows (the second tile at 40 rows: one of four). The skipped columns were dropped anyway;
// the others take the same operations: the same bits. (Both tiles' loads issued at once measured no gain.)
template <bool E4, bool R16, int F = 0, bool TU = false, bool S = false>
__global__ void __launch_bounds__(kUpThreads, 1) up_kernel(const __grid_constant__ UpMap um, const Read a, const int base, const int ncap) {
    static_assert(!TU || (R16 && F), "tensor copies: the hc2 path only");
    static_assert(!S || (!R16 && !TU), "the decode-size form: f32 streams");
    extern __shared__ __align__(16) uint8_t su_raw[];
    uint8_t* const su = TU ? su_raw + ((1024u - (smem_addr(su_raw) & 1023u)) & 1023u) : su_raw;
    constexpr int kStg = TU ? kUpTStage : kUpStage;
    __shared__ __align__(8) uint64_t ufull[TU ? 2 : 1];   // TU: stage b's lo rows and scales have landed
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int q = blockIdx.x * kUpWarps + warp;   // quad; q >= 512: the warp only helps loading
    const bool act = q < kWidth / 16;
    const int d0 = blockIdx.x * kUpD, dn = min(kUpD, kHidden - d0);   // the CTA's d values
    const uint8_t* ws = static_cast<const uint8_t*>(a.work);
    pdl_trigger();
    CT_DECL;
    // A fragments of the quad (static weights: before the wait). Step s, k16 i: {row g, row g + 8} x {K 16 t + 4 i
    // .. + 1, + 2 .. + 3} of chunk s, as mma_chunk builds them.
    uint32_t af[4][4][4];
    const int mc = g >> 2, md = 4 * q + (g & 3);
    const uint64_t el = l2_evict_last(), ef = l2_evict_first();
    if (act) {
        const uint16_t* r0 = a.m.up + ((size_t)mc * kHidden + md) * kRank;
        const uint16_t* r8 = r0 + (size_t)2 * kHidden * kRank;   // stream mc + 2, the same d
        const uint8_t* u8 = reinterpret_cast<const uint8_t*>(a.m.up);
        const size_t row = (size_t)mc * kHidden + md, row8 = row + (size_t)2 * kHidden;
        uint2 eu[2] = {make_uint2(0, 0), make_uint2(0, 0)};
        if constexpr (E4) {
            eu[0] = __ldg(reinterpret_cast<const uint2*>(u8 + kE4Mat + row * (kRank / 32)));
            eu[1] = __ldg(reinterpret_cast<const uint2*>(u8 + kE4Mat + row8 * (kRank / 32)));
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 a0, a1, b0, b1;
            if constexpr (E4) {
                const int eb = 8 * (2 * s + (t >> 1));   // exponent byte 2 s + t / 2 of the row
                e4_dec16(ldw_hint(u8 + row * kRank + 64 * s + 16 * t, el), (uint32_t)(((uint64_t)eu[0].y << 32 | eu[0].x) >> eb) & 0xFFu,
                         a0, a1);
                e4_dec16(ldw_hint(u8 + row8 * kRank + 64 * s + 16 * t, el), (uint32_t)(((uint64_t)eu[1].y << 32 | eu[1].x) >> eb) & 0xFFu,
                         b0, b1);
            } else {
                a0 = ldw_hint(r0 + 64 * s + 16 * t, el), a1 = ldw_hint(r0 + 64 * s + 16 * t + 8, el);
                b0 = ldw_hint(r8 + 64 * s + 16 * t, el), b1 = ldw_hint(r8 + 64 * s + 16 * t + 8, el);
            }
            const uint32_t wa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const uint32_t wb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
                af[s][i][0] = wa[2 * i], af[s][i][1] = wb[2 * i], af[s][i][2] = wa[2 * i + 1], af[s][i][3] = wb[2 * i + 1];
        }
    }
    const float glo = act ? gain(__ldg(a.m.norm + mc * kHidden + md)) : 0.f;
    const float ghi = act ? gain(__ldg(a.m.norm + (mc + 2) * kHidden + md)) : 0.f;
    CT(0);
    pdl_wait();
    CT(1);
    const int all = live_rows(a, ncap), live = min(all - base, kSub);
    if (live <= 0) return;
    if constexpr (TU) {
        if (tid == 0) mbar_init(&ufull[0], 1), mbar_init(&ufull[1], 1);
        __syncthreads();
    }
    // The rest of the next sub-chunk's rows into L2 (down took the first kPfDown), a share per tile: the L2 holds
    // about as much as before, tile t's R' lines go, the next rows come.
    const int pf0 = base + kSub + kPfDown, pf1 = min(base + 2 * kSub, all), pfn = (kSub - kPfDown) / (kSub / kUpCols);
    auto prefetch_next = [&](int tile) {
        if (warp == kUpWarps - 1)
            prefetch_rows(a, pf0 + pfn * tile, min(pf0 + pfn * (tile + 1), pf1), blockIdx.x * 32 + lane, gridDim.x * 32);
    };
    const uint16_t* lo = reinterpret_cast<const uint16_t*>(ws + kCwLo);
    const float* scale = reinterpret_cast<const float*>(ws + kCwScale);
    const int ntile = (live + kUpCols - 1) / kUpCols;
    const int rch = dn / 4;   // 16-byte chunks of R' per (row, stream)
    // Fold: prep left R as it was; this CTA folds its d range (R' = fma(w_in, y, R), the bits of source4) in shared
    // memory and stores R'. y may alias mixed: a tile's y is staged before any of its mixed values are written.
    const bool fold = !F && a.src == Source::kFold;   // hc2 (F): prep stored R'
    // S: rows of a tile to stage, its live rows rounded up to whole n8 tiles (the others are never read)
    auto nstage = [&](int tile) { return S ? min(kUpCols, (live - kUpCols * tile + 7) & ~7) : kUpCols; };
    auto load = [&](int tile) {
        if (tile < ntile) {
            uint8_t* sb = su + (tile & 1) * kStg;
            const int nr = nstage(tile);
            if constexpr (TU) {   // rows past the live ones: any values, their outputs are dropped
                if (tid == 0) {
                    uint64_t* bar = &ufull[tile & 1];
                    mbar_expect_tx(bar, 4 * 4096 + kUpCols * 16);
#pragma unroll
                    for (int s4 = 0; s4 < 4; ++s4) tma2d(sb + 4096 * s4, &um.lo, 64 * s4, kUpCols * tile, bar);
                    tma_load(sb + kUpS, scale + 4 * kUpCols * tile, kUpCols * 16, bar);
                }
            } else {
                for (int e = tid; e < nr * 32; e += kUpThreads) {
                    const int row = e >> 5, seg = e & 31;
                    cp_async16(sb + row * kUpLoStride + 16 * seg, lo + (size_t)min(kUpCols * tile + row, live - 1) * kRank + 8 * seg);
                }
            }
            for (int e = tid; e < nr * 4 * rch; e += kUpThreads) {
                const int rc = e / rch, ch = e - rc * rch, row = rc >> 2, c = rc & 3;
                const int j = base + min(kUpCols * tile + row, live - 1);
                if constexpr (R16)   // 4 d of BF16 per piece: 8 bytes
                    cp_async8_hint(sb + kUpLo + row * kUpR16Stride * 4 + (c * kUpD + 4 * ch) * 2,
                                   a.R16 + (size_t)j * kWidth + c * kHidden + d0 + 4 * ch, ef);
                else
                    cp_async16_hint(sb + kUpLo + (row * kUpRStride + c * kUpD) * 4 + 16 * ch,
                                    a.R + (size_t)j * kWidth + c * kHidden + d0 + 4 * ch, ef);
            }
            if (!TU && tid < nr) cp_async16(sb + kUpS + 16 * tid, scale + 4 * min(kUpCols * tile + tid, live - 1));
            if (fold) {
                for (int e = tid; e < nr * rch; e += kUpThreads) {
                    const int row = e / rch, ch = e - row * rch;
                    const int j = base + min(kUpCols * tile + row, live - 1);
                    const size_t off = (size_t)j * kHidden + d0 + 4 * ch;
                    auto dst = sb + kUpY + (row * kUpD + 4 * ch) * 4;
                    if (R16 && a.y16) cp_async8_hint(dst, a.y16 + off, ef);
                    else cp_async16_hint(dst, a.y + off, ef);
                }
                if (tid < nr)
                    cp_async16(sb + kUpW + 16 * tid, reinterpret_cast<const float*>(ws + kCwW) + 4 * min(kUpCols * tile + tid, live - 1));
            }
        }
        cp_async_commit();
    };
    load(0);
    const int dl = 4 * warp + (g & 3);   // d inside the CTA's range
    for (int tile = 0; tile < ntile; ++tile) {
        cp_async_wait_group<0>();
        if constexpr (TU) mbar_wait(&ufull[tile & 1], (uint32_t)(tile >> 1) & 1u);
        CT(2);
        __syncthreads();   // tile's stage is in for every thread; the other stage (tile - 1) is free
        CT(3);
        load(tile + 1);
        prefetch_next(tile);
        CT(4);
        const int tl = S ? min(kUpCols, live - kUpCols * tile) : kUpCols;   // S: live rows of the tile (n8 tiles 8 n < tl)
        const uint8_t* sb = su + (tile & 1) * kStg;
        const float* ss = reinterpret_cast<const float*>(sb + kUpS);
        if (fold) {
            uint8_t* sbw = su + (tile & 1) * kStg;
            for (int e = tid; e < tl * 4 * rch; e += kUpThreads) {
                const int rc = e / rch, ch = e - rc * rch, row = rc >> 2, c = rc & 3, jl = kUpCols * tile + row;
                const auto yp = sbw + kUpY + (row * kUpD + 4 * ch) * 4;
                float4 y;
                if (R16 && a.y16) {
                    const uint2 u = *reinterpret_cast<const uint2*>(yp);
                    y = make_float4(bf_lo(u.x), bf_hi(u.x), bf_lo(u.y), bf_hi(u.y));
                } else y = *reinterpret_cast<const float4*>(yp);
                const float w = reinterpret_cast<const float*>(sbw + kUpW)[4 * row + c];
                if constexpr (R16) {   // fold16, the bits of prep's source8<true>; R' stays BF16 in place
                    uint2* rp = reinterpret_cast<uint2*>(sbw + kUpLo + row * kUpR16Stride * 4 + (c * kUpD + 4 * ch) * 2);
                    const uint2 u = *rp;
                    const uint2 r = make_uint2(pack_bf16(fold16(w, y.x, bf_lo(u.x)), fold16(w, y.y, bf_hi(u.x))),
                                               pack_bf16(fold16(w, y.z, bf_lo(u.y)), fold16(w, y.w, bf_hi(u.y))));
                    *rp = r;
                    if (jl < live) st8_hint(a.R16 + (size_t)(base + jl) * kWidth + c * kHidden + d0 + 4 * ch, r, ef);
                } else {
                    float4* rp = reinterpret_cast<float4*>(sbw + kUpLo + (row * kUpRStride + c * kUpD) * 4 + 16 * ch);
                    float4 r = *rp;
                    r = make_float4(__fmaf_rn(w, y.x, r.x), __fmaf_rn(w, y.y, r.y), __fmaf_rn(w, y.z, r.z), __fmaf_rn(w, y.w, r.w));
                    *rp = r;
                    if (jl < live) st16_hint(a.R + (size_t)(base + jl) * kWidth + c * kHidden + d0 + 4 * ch, r, ef);
                }
            }
        }
        CT(5);
        float d4[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int v = 0; v < 4; ++v) d4[n][v] = 0.f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 x0[4], x1[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                if (S && 8 * n >= tl) break;
                if constexpr (TU) {   // row 8 n + g: (row & 7) = g
                    const uint8_t* br = sb + 4096 * s + (8 * n + g) * 128;
                    x0[n] = *reinterpret_cast<const uint4*>(br + 16 * ((2 * t) ^ g));
                    x1[n] = *reinterpret_cast<const uint4*>(br + 16 * ((2 * t + 1) ^ g));
                } else {
                    const uint8_t* br = sb + (8 * n + g) * kUpLoStride + 128 * s + 32 * t;
                    x0[n] = *reinterpret_cast<const uint4*>(br), x1[n] = *reinterpret_cast<const uint4*>(br + 16);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    if (S && 8 * n >= tl) break;
                    const uint32_t xw[8] = {x0[n].x, x0[n].y, x0[n].z, x0[n].w, x1[n].x, x1[n].y, x1[n].z, x1[n].w};
                    const uint32_t B[2] = {xw[2 * i], xw[2 * i + 1]};
                    mma_x<E4>(d4[n], af[s][i], B);
                }
        }
        CT(6);
        if (fold) __syncthreads();   // every R' value of the tile is folded
        CT(7);
        uint32_t ev[4][2];   // the lane's output word of row 8 n + 2 t + h: f32 bits (g < 4) or a 16-bit pair (g >= 4)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (S && 8 * n >= tl) break;   // (warp-uniform: the shuffles below stay full-warp)
                const int r = 8 * n + 2 * t + h;
                float rlo, rhi;   // R' of streams mc and mc + 2 at this lane's d
                if constexpr (R16) {
                    const uint16_t* rr = reinterpret_cast<const uint16_t*>(sb + kUpLo) + r * kUpR16Stride * 2 + dl;
                    rlo = bf(rr[mc * kUpD]), rhi = bf(rr[(mc + 2) * kUpD]);
                } else {
                    const float* rr = reinterpret_cast<const float*>(sb + kUpLo) + r * kUpRStride + dl;
                    rlo = rr[mc * kUpD], rhi = rr[(mc + 2) * kUpD];
                }
                const float part = F ? mixed_half_fast(d4[n][h], d4[n][2 + h], rlo, rhi, ss[4 * r + mc], ss[4 * r + mc + 2], glo, ghi)
                                     : mixed_half(d4[n][h], d4[n][2 + h], rlo, rhi, ss[4 * r + mc], ss[4 * r + mc + 2], glo, ghi);
                const float other = __shfl_xor_sync(0xffffffffu, part, 16);
                // Lanes g and g + 4 both hold the value of d = md (fadd is commutative): g < 4 give it as f32, g >= 4
                // round it and give the 16-bit forms as pairs (d, d + 1) with the neighbour lane g ^ 1.
                const float v = mixed_join(part, other);
                const float nb = __shfl_xor_sync(0xffffffffu, v, 4);
                const bool even = (g & 1) == 0;   // even g: d = md is the pair's low half, bf16; odd g: f16
                const float lo = even ? v : nb, hi = even ? nb : v;
                ev[n][h] = g < 4 ? __float_as_uint(v) : even ? pack_x<false>(lo, hi) : pack_x<true>(lo, hi);
            }
        // The tile's mixed values leave through shared memory (2026-12-16): a warp holds only 4 adjacent d of a row, so
        // its own stores were 16 of the 32 bytes of an f32 sector and 8 of a 16-bit one, every sector asked for 2 or 4
        // times. Staged in the R' slots of this warp's own 4 d (read by no other warp; this warp's reads are behind the
        // __syncwarp): row r's f32 value of d at word r kUpRStride + dl (stream 0's slot), its bf16 pairs at r kUpRStride
        // + kUpD + 4 warp + {0, 1} and f16 pairs at + {2, 3} (stream 1's slot). Then thread (row, quad) = (tid / 11,
        // tid % 11) stores 16 bytes f32, 8 bf16 and 8 f16 of 4 adjacent d: whole sectors but at the CTA's edges. Same
        // values and words as before, only other stores.
        // R16: the warp's own 8-byte piece of each stream (kUpR16Stride): f32 of d 4 warp + 0, 1 in stream 0's piece,
        // + 2, 3 in stream 1's, the bf16 pairs in stream 2's, the f16 pairs in stream 3's.
        CT(8);
        __syncwarp();
        uint32_t* sw = reinterpret_cast<uint32_t*>(su + (tile & 1) * kStg + kUpLo);
        constexpr int kSw = R16 ? kUpR16Stride : kUpRStride;
        int ew;
        if constexpr (R16)
            ew = g < 4 ? 22 * (g >> 1) + 2 * warp + (g & 1) : 22 * (2 + (g & 1)) + 2 * warp + ((g >> 1) & 1);
        else
            ew = g < 4 ? dl : kUpD + 4 * warp + ((g >> 1) & 1) + 2 * (g & 1);
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int h = 0; h < 2; ++h)
                if (!S || 8 * n < tl) sw[(8 * n + 2 * t + h) * kSw + ew] = ev[n][h];
        __syncthreads();   // every warp's words are in; the stage is refilled only after the next tile's barrier
        CT(9);
        static_assert(kUpThreads == kUpCols * kUpWarps, "one (row, quad) per thread");
        {
            const int row = tid / kUpWarps, qd = tid - row * kUpWarps, jl = kUpCols * tile + row;
            if (qd < dn / 4 && jl < live) {   // quads of active warps only (the last CTA has 6)
                const uint32_t* srow = sw + row * kSw;
                const size_t o = (size_t)(base + jl) * kHidden + d0 + 4 * qd;
                if constexpr (R16) {
                    if (a.mixed) {
                        const uint2 f01 = *reinterpret_cast<const uint2*>(srow + 2 * qd);
                        const uint2 f23 = *reinterpret_cast<const uint2*>(srow + 22 + 2 * qd);
                        *reinterpret_cast<uint4*>(a.mixed + o) = make_uint4(f01.x, f01.y, f23.x, f23.y);
                    }
                    if (a.mixed_bf16) *reinterpret_cast<uint2*>(a.mixed_bf16 + o) = *reinterpret_cast<const uint2*>(srow + 44 + 2 * qd);
                    if (a.mixed_f16) *reinterpret_cast<uint2*>(a.mixed_f16 + o) = *reinterpret_cast<const uint2*>(srow + 66 + 2 * qd);
                } else {
                    if (a.mixed) *reinterpret_cast<float4*>(a.mixed + o) = *reinterpret_cast<const float4*>(srow + 4 * qd);
                    if (a.mixed_bf16)
                        *reinterpret_cast<uint2*>(a.mixed_bf16 + o) = *reinterpret_cast<const uint2*>(srow + kUpD + 4 * qd);
                    if (a.mixed_f16)
                        *reinterpret_cast<uint2*>(a.mixed_f16 + o) = *reinterpret_cast<const uint2*>(srow + kUpD + 4 * qd + 2);
                }
            }
        }
        CT(10);
    }
    CT_END(3, a.work);
}

}  // namespace

// The tensor maps of down's copies (T, encoded per read_chunk call): W_down's codes [256][8192] bytes (box 64 x 128
// rows) and the workspace's xg [kSub][8192] BF16 (box 64 values x 64 rows, 128-byte swizzle). cuTensorMapEncodeTiled
// is a host function of the driver, taken through the runtime's entry points (no link against the driver library).
using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeTiled g_encode = nullptr;

cudaError_t get_encoder() {
    if (!g_encode) {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) != cudaSuccess || !p)
            return cudaErrorNotSupported;
        g_encode = reinterpret_cast<EncodeTiled>(p);
    }
    return cudaSuccess;
}

// up's lo rows (TU): the workspace's lo [kSub][256] BF16, box 64 values x 32 rows, 128-byte swizzle.
cudaError_t lo_map(const Read& r, CUtensorMap* m) {
    if (const cudaError_t e = get_encoder(); e != cudaSuccess) return e;
    const cuuint64_t dim[2] = {kRank, kSub}, str[1] = {kRank * 2};
    const cuuint32_t box[2] = {64, kUpCols}, es[2] = {1, 1};
    return g_encode(m, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, static_cast<uint8_t*>(r.work) + kCwLo, dim, str, box, es,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS
               ? cudaSuccess
               : cudaErrorInvalidValue;
}

cudaError_t tensor_maps(const Read& r, CUtensorMap* ta, CUtensorMap* tb) {
    if (const cudaError_t e = get_encoder(); e != cudaSuccess) return e;
    const cuuint32_t es[2] = {1, 1};
    {
        const cuuint64_t dim[2] = {kWidth, kRank}, str[1] = {kWidth};
        const cuuint32_t box[2] = {64, kDnRows};
        if (g_encode(ta, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint16_t*>(r.m.down), dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
            return cudaErrorInvalidValue;
    }
    {
        const cuuint64_t dim[2] = {kWidth, kSub}, str[1] = {kWidth * 2};
        const cuuint32_t box[2] = {64, kDnCols};
        if (g_encode(tb, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, static_cast<uint8_t*>(r.work) + kCwXg, dim, str, box, es,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
            return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

// NIBBLER_HC_DNQ=0 (tests only): down's parity tiles at every row count, for lever 20e's A/B.
static bool dn_quarters() {
    static const bool on = [] {
        const char* e = std::getenv("NIBBLER_HC_DNQ");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

// NIBBLER_HC_SMALL=0 (tests only): prep and up as before lever 20h at up to 64 rows, for its A/B.
static bool small_forms() {
    static const bool on = [] {
        const char* e = std::getenv("NIBBLER_HC_SMALL");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

cudaError_t setup_chunk() {
    cudaError_t e;
    using UpK = void (*)(UpMap, Read, int, int);
    const UpK ups[] = {up_kernel<false, false>,   up_kernel<true, false>,   up_kernel<false, true>,
                       up_kernel<true, true>,     up_kernel<false, true, 1>, up_kernel<true, true, 1>,
                       up_kernel<false, false, 0, false, true>, up_kernel<true, false, 0, false, true>};
    for (UpK k : ups)
        if ((e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kUpSmem)) != cudaSuccess) return e;
    for (UpK k : {up_kernel<false, true, 1, true>, up_kernel<true, true, 1, true>})
        if ((e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kUpTSmem)) != cudaSuccess) return e;
    if ((e = cudaFuncSetAttribute(down_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kDnTSmem)) != cudaSuccess)
        return e;
    using DnK = void (*)(DnMaps, Read, int, int);
    for (DnK k : {down_kernel<false>, down_kernel<false, false, 64>})
        if ((e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, Dn<false>::kSmem)) != cudaSuccess) return e;
    for (DnK k : {down_kernel<true>, down_kernel<true, false, 64>})
        if ((e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, Dn<true>::kSmem)) != cudaSuccess) return e;
    return cudaSuccess;
}

}  // namespace fp4::hc::detail

namespace fp4::hc {

size_t chunk_workspace_bytes(int) { return detail::kCwBytes; }
namespace detail {
size_t chunk_timer_offset() { return kCwBytes > kCwTimer ? kCwTimer : 0; }
}  // namespace detail

cudaError_t read_chunk(const Read& r, int ncap, cudaStream_t stream, bool pdl) {
    using namespace detail;
    if (ncap < 1) return cudaErrorInvalidValue;
    if (r.y16 && !r.R16) return cudaErrorInvalidValue;
    if (r.hc2 != 0 && r.hc2 != 1 && r.hc2 != kHc2Level) return cudaErrorInvalidValue;   // hc.h Read::hc2 (no level 2)
    // prompt_r16 (Read::R16): BF16 streams in prep and up; down and lo never touch R (their prefetch takes R16's bytes)
    const bool e4 = r.m.fmt == WFmt::kE4m3;
    auto prep = r.R16 ? (e4 ? prep_kernel<true, true> : prep_kernel<false, true>)
                      : (e4 ? prep_kernel<true, false> : prep_kernel<false, false>);
    auto up = r.R16 ? (e4 ? up_kernel<true, true> : up_kernel<false, true>) : (e4 ? up_kernel<true, false> : up_kernel<false, false>);
    const int lv = r.R16 ? r.hc2 : 0;   // Read::hc2: 1 the fold in prep and the fast gates; 3 prep2, tensor copies in down and up
    if (lv >= 1) up = e4 ? up_kernel<true, true, 1> : up_kernel<false, true, 1>;
    if (lv >= 3) up = e4 ? up_kernel<true, true, 1, true> : up_kernel<false, true, 1, true>;
    // A read of at most 64 rows (the many-row decode windows) with f32 streams: prep_s, and up on the live n8 tiles (lever
    // 20h; README "prep and up at up to 64 rows"). NIBBLER_HC_SMALL=0, for tests, keeps prep and up.
    const bool small = !r.R16 && ncap <= 64 && small_forms();
    if (small) up = e4 ? up_kernel<true, false, 0, false, true> : up_kernel<false, false, 0, false, true>;
    cudaError_t e;
    // hc2 level 3 (lever 28): prep2, down by tensor copies (E4M3 modules; BF16 ones keep the cp.async form), up's lo
    // rows by tensor copies
    const bool tdown = e4 && lv >= 3;
    DnMaps tm{};
    UpMap um{};
    if (tdown && (e = tensor_maps(r, &tm.a, &tm.b)) != cudaSuccess) return e;
    if (lv >= 3 && (e = lo_map(r, &um.lo)) != cudaSuccess) return e;
    for (int base = 0; base < ncap; base += kSub) {
        const int n = ncap - base < kSub ? ncap - base : kSub;
        if (lv >= 3) {   // prep2: rows b, b + G, .. per CTA
            auto p2 = e4 ? prep2_kernel<true> : prep2_kernel<false>;
            if ((e = launch(p2, dim3(n < kP2Ctas ? n : kP2Ctas), kP2Threads, 0, stream, pdl, r, base, ncap)) != cudaSuccess) return e;
        } else if (small) {
            if ((e = launch(e4 ? prep_s_kernel<true> : prep_s_kernel<false>, dim3(n), kPrepSThreads, 0, stream, pdl, r, base, ncap)) !=
                cudaSuccess)
                return e;
        } else if ((e = launch(prep, dim3(n), kPrepThreads, 0, stream, pdl, r, base, ncap)) != cudaSuccess)
            return e;
        const int dsmem = tdown ? kDnTSmem : r.m.fmt == WFmt::kE4m3 ? Dn<true>::kSmem : Dn<false>::kSmem;
        // Up to 64 rows the parity tiles give 12 CTAs: chain quarters over 64 columns give 24 (lever 20e; README
        // "Chain quarters at up to 64 rows": 40 rows 48.8 -> 43.1 us per read alone; 32 columns, 48 CTAs, were faster
        // alone, 42.0, but slower in the round, where they keep up's CTAs off the SMs until down ends; at 128 rows
        // neither gained). NIBBLER_HC_DNQ=0, for tests, keeps the parity tiles.
        const int qc = tdown || n > 64 || !dn_quarters() ? 0 : 64;
        auto down = tdown ? down_kernel<true, true> : qc ? (e4 ? down_kernel<true, false, 64> : down_kernel<false, false, 64>)
                          : HC_FMT(r, down_kernel);
        const int cols = qc ? qc : kDnCols;
        if ((e = launch(down, dim3(kRank / kDnRows, (qc ? 4 : 2) * kSegs, (n + cols - 1) / cols), kDnThreads, dsmem, stream, pdl,
                        tm, r, base, ncap)) != cudaSuccess)
            return e;
        auto lo = qc ? (e4 ? lo_kernel<true, true> : lo_kernel<false, true>) : HC_FMT(r, lo_kernel);
        if ((e = launch(lo, dim3(n), 256, 0, stream, pdl, r, base, ncap)) != cudaSuccess) return e;
        if ((e = launch(up, dim3(kUpCtas), kUpThreads, lv >= 3 ? kUpTSmem : kUpSmem, stream, pdl, um, r, base, ncap)) != cudaSuccess)
            return e;
    }
    return cudaSuccess;
}

}  // namespace fp4::hc
