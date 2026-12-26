// Gated DeltaNet kernels: prep (conv + SiLU + q/k L2 norm + gates), window (serial step over a slot's rows with the
// state in registers, then the gated RMS norm), commit (replay of the kept rows), chunk (prep fused into an in-place
// window, for prompts). One step function for all, built with --fmad=false and explicit __fmaf_rn / __ffma2_rn, so a
// row's bits never depend on the window or chunk it runs in (A2).
#include "src/kern/gdn/gdn.h"

#include <cuda_fp8.h>

#include "src/kern/prod/q8g.cuh"

#include <algorithm>

namespace fp4::gdn {
namespace {

// Scan kernels (window, commit, chunk): 8 consumer warps hold the state of one value head and run the step; 4 producer
// warps fill a two-stage shared-memory pipeline of kTile rows with the step inputs and do the gated RMS norm of the
// finished rows. See README "Why the scan is built like this" for the measurements behind every number here.
constexpr int kTile = 8;                    // rows per pipeline stage
constexpr int kCons = 256;                  // consumer threads: 32 column quads x 8 row lanes
constexpr int kProd = 128;                  // producer threads
constexpr int kThreads = kCons + kProd;
constexpr int kBarFull = 1, kBarEmpty = 3, kBarProd = 5;   // named barriers (+ stage); 0 is __syncthreads
constexpr bool kEarly = true;               // load S before griddepcontrol.wait (README: measured)

enum Mode { kWindowMode, kCommitMode, kChunkMode };

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
// Two f32 to one bf16x2 word, round to nearest even (prod's pack_bf16); `lo` in the low half.
__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
__device__ __forceinline__ float gdn_astra8_away(float v) {
    return __uint_as_float(v == 0.0f ? 0u : (__float_as_uint(v) | 1u));
}

__device__ __forceinline__ unsigned gdn_e2m1_pair_away(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    unsigned x;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; cvt.u32.u8 %0, p; }"
        : "=r"(x)
        : "f"(gdn_astra8_away(a)), "f"(gdn_astra8_away(b)));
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

__device__ __forceinline__ void store_w17(const Layer& L, size_t rw, int h, int lane, const float (&rv)[4]) {
    const uint32_t b01 = bf16x2(rv[0], rv[1]), b23 = bf16x2(rv[2], rv[3]);
    const float f00 = __uint_as_float(b01 << 16), f01 = __uint_as_float(b01 & 0xFFFF0000u);
    const float f10 = __uint_as_float(b23 << 16), f11 = __uint_as_float(b23 & 0xFFFF0000u);
    float am = fmaxf(fmaxf(fabsf(f00), fabsf(f01)), fmaxf(fabsf(f10), fabsf(f11)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const float raw = fminf(fmaxf(__fmul_rn(am, 1.0f / 6.0f), 1e-12f), 448.0f);
    const __nv_fp8_e4m3 sc(raw);
    const uint8_t sb = sc.__x;
    const float sf = static_cast<float>(sc);
    const float inv = (sf > 0.0f) ? __fdiv_rn(1.0f, sf) : 0.0f;
    const uint16_t pk = static_cast<uint16_t>(gdn_e2m1_pair_away(__fmul_rn(f00, inv), __fmul_rn(f01, inv)) |
                                              (gdn_e2m1_pair_away(__fmul_rn(f10, inv), __fmul_rn(f11, inv)) << 8));
    const int k64 = h * 2 + (lane >> 4);
    reinterpret_cast<uint16_t*>(L.w17_q4)[(static_cast<int64_t>(k64) * L.w17_mpad + static_cast<int64_t>(rw)) * 16 +
                                          (lane & 15)] = pk;
    const uint32_t s0 = sb;
    const uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 4);
    const uint32_t s2 = __shfl_xor_sync(0xffffffffu, s0, 8);
    const uint32_t s3 = __shfl_xor_sync(0xffffffffu, s1, 8);
    if ((lane & 15) == 0) {
        reinterpret_cast<uint32_t*>(L.w17_s4)[static_cast<int64_t>(k64) * L.w17_mpad + static_cast<int64_t>(rw)] =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// The same pair as f16(bf16(v)) (dense_w4's NVFP4 out_proj input; prod.h prod_round_rows_bh), `lo` in the low half.
__device__ __forceinline__ uint32_t bh2(float lo, float hi) {
    const uint32_t b = bf16x2(lo, hi);
    uint32_t d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(__uint_as_float(b & 0xFFFF0000u)), "f"(__uint_as_float(b << 16)));
    return d;
}
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void st_release(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_relaxed(const unsigned* p) {
    unsigned v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void fence_acq_rel() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

// Row handoff (README "Wide prep"): the warp of channel group g has stored rows row .. row + n - 1 (n <= 16); raise
// the flags of their consumers (q, k: the two value heads of the key head; v: its value head). The warp barrier makes
// every lane's stores part of the releasing lane's release.
__device__ __forceinline__ void raise_rows(unsigned* ready, int g, int row, int n, int lane) {
    __syncwarp();
    if (g < 32) {
        const int i = lane >> 1, c = lane & 1;
        const int f = g < 16 ? kReadyQ + 2 * g : kReadyK + 2 * (g - 16);
        if (i < n) st_release(ready + (size_t)(row + i) * kReadyFlags + f + c, 1u);
    } else if (lane < n) {
        st_release(ready + (size_t)(row + lane) * kReadyFlags + kReadyV + (g - 32), 1u);
    }
}
constexpr unsigned kRowsDone = 0x40000000u;   // = kern::kRowsDone (prod.h)
constexpr int kPublishRows = 64;              // progress words move in steps of 64 rows (the gated tiles take 128)
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }

// DSMEM and mbarriers for the shared q / k of the chunk scan (README "q / k once per key head").
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
// The shared::cluster address of the same variable in CTA `rank` of the cluster.
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
    return r;
}
__device__ __forceinline__ void st_cluster4(uint32_t a, float4 v) {
    asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}
__device__ __forceinline__ void mbar_init(unsigned long long* b, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count) : "memory");
}
// Arrival on a barrier of the other CTA; release: this thread's stores before it (the waiter acquires).
__device__ __forceinline__ void mbar_arrive_rel_cl(uint32_t a) {
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(a) : "memory");
}
// Wait for the phase of the given parity of a barrier in this CTA, acquire at cluster scope.
__device__ __forceinline__ void mbar_wait_cl(unsigned long long* b, uint32_t parity) {
    const uint32_t a = smem_u32(b);
    uint32_t ok;
    do {
        asm volatile(
            "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
            " selp.u32 %0, 1, 0, p;\n}"
            : "=r"(ok)
            : "r"(a), "r"(parity)
            : "memory");
    } while (!ok);
}

// 1 / (1 + e^-x) with the accurate expf (no fast math anywhere in this file).
__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }

// 1 / d for d in [1, 2^126): the fast path of div.rn with a = 1 (MUFU.RCP, two Newton steps). Equal to
// __fdiv_rn(1, d) for every float of that range (checked exhaustively on this GPU, README "Sigmoids").
__device__ __forceinline__ float rcp_in_range(float d) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    float e = __fmaf_rn(-d, r, 1.f);
    r = __fmaf_rn(r, e, r);
    e = __fmaf_rn(-d, r, 1.f);
    return __fmaf_rn(r, e, r);
}
// sigm of N values, same bits. __fdiv_rn branches to a slow path per call, and every branch ends a block the
// scheduler cannot overlap: N sigmoids in a row ran as N serial latency chains. Here they run branch-free, and one
// branch per batch takes the exact division for the rare d >= 2^126 (x < -87) or NaN.
template <int N>
__device__ __forceinline__ void sigm_n(const float (&x)[N], float (&y)[N]) {
    float d[N];
    bool ok = true;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        d[i] = __fadd_rn(1.f, expf(-x[i]));
        ok &= d[i] < 0x1p126f;
        y[i] = rcp_in_range(d[i]);
    }
    if (!ok) {
#pragma unroll
        for (int i = 0; i < N; ++i) y[i] = __fdiv_rn(1.f, d[i]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Per-row input math (spec 02 steps 2-7), shared by prep and the chunk producers so both give the same bits.
// A warp owns one 128-channel group, lane l the channels c0 = 128 g + 4 l .. + 3.

__device__ __forceinline__ void load_conv(const uint16_t* conv, int c0, float (&cw)[4][kTaps]) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(conv + (size_t)c0 * kTaps);
    const uint4 w1 = *reinterpret_cast<const uint4*>(conv + (size_t)c0 * kTaps + 8);
    const uint32_t u[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int t = 0; t < kTaps; ++t) {
            const uint32_t word = u[(e * kTaps + t) >> 1];
            cw[e][t] = bf16f((uint16_t)(((e * kTaps + t) & 1) ? word >> 16 : word & 0xffffu));
        }
}

// Conv of N consecutive rows, taps oldest to newest, then SiLU: row r uses (x[r - 3], .., x[r]) with x[-3..-1] =
// h[0..2]. All N rows at once, so their sigmoids and shuffle trees overlap.
template <int N>
__device__ __forceinline__ void conv_silu_n(const float (&cw)[4][kTaps], const float4 (&h)[3], const float4 (&x)[N],
                                            float (&y)[N][4]) {
    float u[N * 4], sg[N * 4];
#pragma unroll
    for (int r = 0; r < N; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float xs[kTaps];
#pragma unroll
            for (int t = 0; t < kTaps; ++t) {
                const int i = r + t - (kTaps - 1);
                xs[t] = i < 0 ? (&h[i + 3].x)[e] : (&x[i].x)[e];
            }
            float a = __fmul_rn(cw[e][0], xs[0]);
            a = __fmaf_rn(cw[e][1], xs[1], a);
            a = __fmaf_rn(cw[e][2], xs[2], a);
            u[4 * r + e] = __fmaf_rn(cw[e][3], xs[3], a);
        }
    sigm_n(u, sg);
#pragma unroll
    for (int r = 0; r < N; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) y[r][e] = __fmul_rn(u[4 * r + e], sg[4 * r + e]);
}

// rsqrt(sum of squares + eps) of a 128-channel group per row (fixed shuffle tree over the warp), N rows interleaved.
template <int N>
__device__ __forceinline__ void l2_inv_n(const float (&y)[N][4], float (&inv)[N]) {
    float ss[N];
#pragma unroll
    for (int r = 0; r < N; ++r) {
        ss[r] = __fmul_rn(y[r][0], y[r][0]);
        ss[r] = __fmaf_rn(y[r][1], y[r][1], ss[r]);
        ss[r] = __fmaf_rn(y[r][2], y[r][2], ss[r]);
        ss[r] = __fmaf_rn(y[r][3], y[r][3], ss[r]);
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1)
#pragma unroll
        for (int r = 0; r < N; ++r) ss[r] = __fadd_rn(ss[r], __shfl_xor_sync(0xffffffffu, ss[r], o));
#pragma unroll
    for (int r = 0; r < N; ++r) inv[r] = rsqrtf(__fadd_rn(ss[r], 1e-6f));
}
__device__ __forceinline__ float4 q_scaled(const float (&y)[4], float inv) {
    const float sc = 0.08838834764831845f;   // 128^-0.5
    return make_float4(__fmul_rn(__fmul_rn(y[0], inv), sc), __fmul_rn(__fmul_rn(y[1], inv), sc),
                       __fmul_rn(__fmul_rn(y[2], inv), sc), __fmul_rn(__fmul_rn(y[3], inv), sc));
}
__device__ __forceinline__ float4 k_normed(const float (&y)[4], float inv) {
    return make_float4(__fmul_rn(y[0], inv), __fmul_rn(y[1], inv), __fmul_rn(y[2], inv), __fmul_rn(y[3], inv));
}
// Gates of one head (spec 02 step 5).
__device__ __forceinline__ void gates(float b, float a, float dt_bias, float a_log, float& dec, float& beta) {
    const float w = __fadd_rn(a, dt_bias);
    const float sp = w > 20.f ? w : log1pf(expf(w));                  // never log(1 + exp(w)) (trap 10)
    const float gg = __fmul_rn(-expf(a_log), sp);
    dec = expf(gg);                                                   // never divided by (trap 11)
    beta = sigm(b);
}

// ---------------------------------------------------------------------------------------------------------------
// THE step (spec 02 step 8). Consumer warp w, lane = 4 rg + cq holds columns j = 4 Q + c (Q = 4 w + cq, c = 0..3) of
// one value head for the rows i = 4 (cc * 8 + rg) + e (cc, e = 0..3): s[4 cc + e] = S[i][4Q .. 4Q + 3].
//   decay S' = dec * S; read p = S'^T kn; delta d = (v - p) * beta; write S = S' + kn d; output o = S^T qs (new S).
// Summation order (part of the arithmetic; the CPU twin in tests/kern/gdn copies it): per lane and column four
// accumulators, accumulator e over its rows in ascending cc, combined (a0 + a1) + (a2 + a3); then the 8 row lanes
// rg of a column by the tree ((x0 + x4) + (x2 + x6)) + ((x1 + x5) + (x3 + x7)), done as a reduce-scatter (each
// lane ends with one column, cs = 2 bit2(rg) + bit1(rg)); IEEE addition is commutative, so every lane that computes
// a node gets the same bits. Four columns per thread let one kn / qs register feed four FMAs in a row (the operand
// reuse cache: register reads, not FMA slots, limit this loop, README).
__device__ __forceinline__ int s_row(int n, int rg) { return 4 * ((n >> 2) * 8 + rg) + (n & 3); }

// Reduce-scatter of x[0..3] over the 8 row lanes (lane bits 2..4): returns the column cs = 2 bit2(rg) + bit1(rg).
__device__ __forceinline__ float col_reduce(const float (&x)[4], int rg) {
    const bool hi = (rg >> 2) & 1, mid = (rg >> 1) & 1;
    const float r0 = __shfl_xor_sync(0xffffffffu, hi ? x[0] : x[2], 16);
    const float r1 = __shfl_xor_sync(0xffffffffu, hi ? x[1] : x[3], 16);
    const float y0 = __fadd_rn(hi ? x[2] : x[0], r0), y1 = __fadd_rn(hi ? x[3] : x[1], r1);
    const float z = __fadd_rn(mid ? y1 : y0, __shfl_xor_sync(0xffffffffu, mid ? y0 : y1, 8));
    return __fadd_rn(z, __shfl_xor_sync(0xffffffffu, z, 4));
}
__device__ __forceinline__ float lane_sum(const float (&a)[4]) { return __fadd_rn(__fadd_rn(a[0], a[1]), __fadd_rn(a[2], a[3])); }
__device__ __forceinline__ float& comp(float4& v, int c) { return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w; }

// v: v[4Q .. 4Q + 3] of the row (smem). Returns o of column cs (OUT), valid on every lane.
template <bool OUT>
__device__ __forceinline__ float step(float4 (&s)[16], const float4* kn4, const float4* qs4, const float* v, float dec,
                                      float beta, int rg, int cq) {
    float4 k[4];
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) k[cc] = kn4[cc * 8 + rg];
    float acc[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[c][e] = 0.f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float kv = comp(k[cc], e);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float& x = comp(s[cc * 4 + e], c);
                x = __fmul_rn(x, dec);
                acc[c][e] = __fmaf_rn(x, kv, acc[c][e]);
            }
        }
    float part[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) part[c] = lane_sum(acc[c]);
    const int cs = 2 * ((rg >> 2) & 1) + ((rg >> 1) & 1);
    const float p = col_reduce(part, rg);
    const float d = __fmul_rn(__fsub_rn(v[cs], p), beta);
    float dc[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) dc[c] = __shfl_sync(0xffffffffu, d, ((c >> 1) * 4 + (c & 1) * 2) * 4 + cq);
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[c][e] = 0.f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        float4 qq = make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (OUT) qq = qs4[cc * 8 + rg];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float kv = comp(k[cc], e), qv = comp(qq, e);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float& x = comp(s[cc * 4 + e], c);
                x = __fmaf_rn(kv, dc[c], x);
                if constexpr (OUT) acc[c][e] = __fmaf_rn(x, qv, acc[c][e]);
            }
        }
    }
    if constexpr (OUT) {
#pragma unroll
        for (int c = 0; c < 4; ++c) part[c] = lane_sum(acc[c]);
        return col_reduce(part, rg);
    } else {
        return 0.f;
    }
}

// The step of a leaf (README "Leaves"): the same operations in the same order as step<true>, but the decayed and the
// written state are temporaries, so s keeps the state the leaf started from. Same bits as step<true> would give.
__device__ __forceinline__ float step_leaf(const float4 (&s)[16], const float4* kn4, const float4* qs4, const float* v,
                                           float dec, float beta, int rg, int cq) {
    float4 k[4];
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) k[cc] = kn4[cc * 8 + rg];
    float acc[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[c][e] = 0.f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float kv = comp(k[cc], e);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float4 sv = s[cc * 4 + e];
                acc[c][e] = __fmaf_rn(__fmul_rn(comp(sv, c), dec), kv, acc[c][e]);
            }
        }
    float part[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) part[c] = lane_sum(acc[c]);
    const int cs = 2 * ((rg >> 2) & 1) + ((rg >> 1) & 1);
    const float p = col_reduce(part, rg);
    const float d = __fmul_rn(__fsub_rn(v[cs], p), beta);
    float dc[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) dc[c] = __shfl_sync(0xffffffffu, d, ((c >> 1) * 4 + (c & 1) * 2) * 4 + cq);
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[c][e] = 0.f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        float4 qq = qs4[cc * 8 + rg];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float kv = comp(k[cc], e), qv = comp(qq, e);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float4 sv = s[cc * 4 + e];
                const float x = __fmaf_rn(kv, dc[c], __fmul_rn(comp(sv, c), dec));
                acc[c][e] = __fmaf_rn(x, qv, acc[c][e]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) part[c] = lane_sum(acc[c]);
    return col_reduce(part, rg);
}

__device__ __forceinline__ size_t hist_off(int s16) { return s16 ? kStateS / 2 : kStateS; }   // gdn.h hist_offset
// 16-bit state (Layer::s16): two values per word, `lo` in the low half.
__device__ __forceinline__ float h16f(uint16_t v, int s16) {
    if (s16 == kS16Bf16) return bf16f(v);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v));
    return f;
}
__device__ __forceinline__ uint32_t pack16(float lo, float hi, int s16) {
    if (s16 == kS16Bf16) return bf16x2(lo, hi);
    uint32_t d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
// S rounded to the 16-bit format in the registers after every row (after the row's output): the state is then the
// same function of the tokens however they are grouped into windows, commits, chunks and snapshots (a window replays
// rows the 1-row path committed and stored one by one), so drafted == undrafted and a resumed read == an unbroken one
// hold with gdn16 too (src/engine README "16-bit GDN state"). store_s then packs exact values.
__device__ __forceinline__ void round_s(float4 (&s)[16], int s16) {
    if (!s16) return;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        const uint32_t a = pack16(s[n].x, s[n].y, s16), b = pack16(s[n].z, s[n].w, s16);
        s[n] = make_float4(h16f((uint16_t)(a & 0xffffu), s16), h16f((uint16_t)(a >> 16), s16),
                           h16f((uint16_t)(b & 0xffffu), s16), h16f((uint16_t)(b >> 16), s16));
    }
}
// Head h's S inside a state block (or a snapshot block) in the format s16.
__device__ __forceinline__ float* head_s(float* S, int h, int s16) {
    return s16 ? reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(S) + (size_t)h * kDim * kDim) : S + (size_t)h * kDim * kDim;
}
__device__ __forceinline__ void load_s(float4 (&s)[16], const float* Sh, int Q, int rg, int s16) {
    if (s16) {
        const uint16_t* S16 = reinterpret_cast<const uint16_t*>(Sh);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            const uint2 w = *reinterpret_cast<const uint2*>(S16 + (size_t)s_row(n, rg) * kDim + 4 * Q);
            s[n] = make_float4(h16f((uint16_t)(w.x & 0xffffu), s16), h16f((uint16_t)(w.x >> 16), s16),
                               h16f((uint16_t)(w.y & 0xffffu), s16), h16f((uint16_t)(w.y >> 16), s16));
        }
        return;
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) s[n] = *reinterpret_cast<const float4*>(Sh + (size_t)s_row(n, rg) * kDim + 4 * Q);
}
__device__ __forceinline__ void store_s(const float4 (&s)[16], float* Sh, int Q, int rg, int s16) {
    if (s16) {
        uint16_t* S16 = reinterpret_cast<uint16_t*>(Sh);
#pragma unroll
        for (int n = 0; n < 16; ++n)
            *reinterpret_cast<uint2*>(S16 + (size_t)s_row(n, rg) * kDim + 4 * Q) =
                make_uint2(pack16(s[n].x, s[n].y, s16), pack16(s[n].z, s[n].w, s16));
        return;
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) *reinterpret_cast<float4*>(Sh + (size_t)s_row(n, rg) * kDim + 4 * Q) = s[n];
}

// hist <- the last three of (hist, m_0 .. m_{k-1}) for the channels c = c0 + tid, c0 + tid + nthreads, ... < c1.
// m_r is at m + (row0 + r) * ld: the staged copies (commit) or the product buffer itself (in-place window, chunk).
// The tree (README "Leaves"): the i-th row a scan steps through is slot row seq_row(i). Window: row 0, the leaves, then
// rows 1.. (a leaf needs the state after row 0); commit with take: row 0, then the taken leaf.
__device__ __forceinline__ int seq_row(int i, int nchain, int nleaf, int take) {
    if (take > 0) return i == 0 ? 0 : nchain + take - 1;
    return i == 0 || nleaf == 0 ? i : i <= nleaf ? nchain + i - 1 : i - nleaf;
}

// The lazy commit (README "Lazy commit"): staging buffer b of a layer, and the window row offset of a slot's i-th
// pending row (row 0, then row 1 or the taken leaf, then the chain).
__device__ __forceinline__ float* stage_of(const Layer& L, int b) { return b ? L.stage_b : L.stage; }
__device__ __forceinline__ int pend_off(int i, int palt) { return i == 1 ? palt : i; }

// hist <- the last three of (hist, p_0 .. p_{np-1}, o_0 .. o_{no-1}) for the channels of [c0, c1) this thread owns:
// p_i = the pending rows' staged m (pm + pend_off(i) * kRowFloats), o_i = the window's own rows in the product buffer
// (om + i * ld; in-place slots only).
__device__ __forceinline__ void hist_shift_lazy(float* hist, const float* pm, int palt, int np, const float* om, size_t ld,
                                                int no, int c0, int c1, int tid, int nthreads) {
    const int k = np + no;
    if (k <= 0) return;
    for (int c = c0 + tid; c < c1; c += nthreads) {
        const float h0 = hist[c], h1 = hist[kQkv + c], h2 = hist[2 * kQkv + c];
        float nw[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int x = k + i, j = x - 3;   // index into (hist0, hist1, hist2, p_0, .., o_0, ..)
            nw[i] = x == 0 ? h0 : x == 1 ? h1 : x == 2 ? h2
                    : j < np ? pm[(size_t)pend_off(j, palt) * kRowFloats + c] : om[(size_t)(j - np) * ld + c];
        }
        hist[c] = nw[0];
        hist[kQkv + c] = nw[1];
        hist[2 * kQkv + c] = nw[2];
    }
}

// dst <- the last three of (hist, m_0 .. m_{k-1}), k >= 1, for the channels of [c0, c1) this thread owns; hist itself
// is only read (a snapshot inside a chunk: the hist the chunk would leave had it ended after row k - 1).
__device__ __forceinline__ void hist_snap(const float* hist, float* dst, const float* m, size_t ld, int row0, int k, int c0,
                                          int c1, int tid, int nthreads) {
    for (int c = c0 + tid; c < c1; c += nthreads) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int x = k + i;   // index into (hist0, hist1, hist2, m_0, m_1, ...)
            dst[(size_t)i * kQkv + c] = x < 3 ? hist[(size_t)x * kQkv + c] : m[(size_t)(row0 + x - 3) * ld + c];
        }
    }
}

// m_i (i-th kept row) is at m + (row0 + seq_row(i, nchain, 0, take)) * ld.
__device__ __forceinline__ void hist_shift(float* hist, const float* m, size_t ld, int row0, int k, int c0, int c1,
                                           int tid, int nthreads, int nchain = 0, int take = 0) {
    if (k <= 0) return;
    for (int c = c0 + tid; c < c1; c += nthreads) {
        const float h0 = hist[c], h1 = hist[kQkv + c], h2 = hist[2 * kQkv + c];
        float nw[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int x = k + i;   // index into (hist0, hist1, hist2, m_0, m_1, ...)
            nw[i] = x == 0 ? h0 : x == 1 ? h1 : x == 2 ? h2 : m[(size_t)(row0 + seq_row(x - 3, nchain, 0, take)) * ld + c];
        }
        hist[c] = nw[0];
        hist[kQkv + c] = nw[1];
        hist[2 * kQkv + c] = nw[2];
    }
}

__device__ __forceinline__ void hist_snap16(const float* hist, float* dst, const uint16_t* m16, size_t ld, int row0, int k,
                                            int c0, int c1, int tid, int nthreads) {
    for (int c = c0 + tid; c < c1; c += nthreads) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int x = k + i;
            dst[(size_t)i * kQkv + c] = x < 3 ? hist[(size_t)x * kQkv + c] : bf16f(m16[(size_t)(row0 + x - 3) * ld + c]);
        }
    }
}

__device__ __forceinline__ void hist_shift16(float* hist, const uint16_t* m16, size_t ld, int row0, int k, int c0, int c1,
                                             int tid, int nthreads) {
    if (k <= 0) return;
    for (int c = c0 + tid; c < c1; c += nthreads) {
        const float h0 = hist[c], h1 = hist[kQkv + c], h2 = hist[2 * kQkv + c];
        float nw[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int x = k + i;
            nw[i] = x == 0 ? h0 : x == 1 ? h1 : x == 2 ? h2 : bf16f(m16[(size_t)(row0 + x - 3) * ld + c]);
        }
        hist[c] = nw[0];
        hist[kQkv + c] = nw[1];
        hist[2 * kQkv + c] = nw[2];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// prep: grid (8, rows_cap), 256 threads. Warp w of CTA x owns the 128-channel group g = 8x + w (0..15 q, 16..31 k,
// 32..63 v); lane l the channels 128 g + 4 l .. + 3. CTA x = 0, warp 0 also computes the 32 gates (lane = head).
// 6 CTAs per SM (<= 40 registers, no spills): at 32 window rows the 256 CTAs fit in one wave (48 regs: 5 per SM, 240
// slots, a second wave of 16 CTAs that held back the window's launch and its early S loads; README "U24").
__global__ void __launch_bounds__(256, 6) prep_kernel(Layer L) {
    pdl_trigger();
    const int row = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + warp, c0 = g * 128 + lane * 4;
    float cw[4][kTaps];   // weights first: they never change
    load_conv(L.w.conv, c0, cw);
    // Before the wait (README "What the engine must know"): the slot fields the host writes, and the conv taps that
    // lie before the slot's first row: hist and the pending rows' staged m come from earlier launches, and no kernel
    // of this launch writes them before this layer's window (the same contract as the window's S). Only the taps of
    // this window's own rows (L.m, the product's output) and flags wait.
    int row0 = 0, pos = -1, state = 0, buf = 0, pkeep = 0, prow0 = 0, palt = 1, ks = 0;
    for (int k = 0; k < L.max_slots; ++k) {
        const int r0 = L.slots[k].row0, nr = L.slots[k].nrows;
        if (row >= r0 && row < r0 + nr) {
            const Slot& sl = L.slots[k];
            row0 = r0;
            pos = row - r0;
            state = sl.state;
            buf = sl.buf, pkeep = sl.pkeep, prow0 = sl.prow0, palt = sl.palt;
            if (pos >= nr - sl.nleaf) pos = 1;   // a leaf: the conv sees row 0 and the history before it
            ks = k;
            break;
        }
    }
    float4 x[kTaps];       // x[t] = m of the token 3 - t before this one
    if (pos >= 0) {
        const float* hist = L.state_base + (size_t)state * L.state_stride + hist_off(L.s16);
        // The history before the slot's rows: the last three of (hist, the pending rows' m), as the window will shift it.
        const float* pm = pkeep > 0 ? stage_of(L, buf ^ 1) + (size_t)prow0 * kRowFloats + kRowM : nullptr;
#pragma unroll
        for (int t = 0; t < kTaps; ++t) {
            const int pr = pos - (kTaps - 1 - t);
            const int e = pkeep + 3 + pr;   // pr < 0: index into (hist0, hist1, hist2, p_0, ..)
            if (pr < 0)
                x[t] = e < 3 ? *reinterpret_cast<const float4*>(hist + (size_t)e * kQkv + c0)
                             : *reinterpret_cast<const float4*>(pm + (size_t)pend_off(e - 3, palt) * kRowFloats + c0);
        }
    }
    const bool gate_warp = blockIdx.x == 0 && warp == 0;
    float dt_bias = 0.f, a_log = 0.f;
    if (gate_warp) dt_bias = bf16f(L.w.dt_bias[lane]), a_log = bf16f(L.w.a_log[lane]);
    pdl_wait();
    if (pos < 0) return;   // padded row
    const int flags = L.slots[ks].flags;
#pragma unroll
    for (int t = 0; t < kTaps; ++t) {
        const int pr = pos - (kTaps - 1 - t);
        if (pr >= 0) x[t] = *reinterpret_cast<const float4*>(L.m + (size_t)(pr == pos ? row : row0 + pr) * L.ld_m + c0);
    }
    float* st = stage_of(L, buf) + (size_t)row * kRowFloats;
    // The commit needs the raw m for the history; an in-place slot shifts hist from L.m itself (no copy).
    if (!(flags & kInPlace)) *reinterpret_cast<float4*>(st + kRowM + c0) = x[kTaps - 1];
    float y[1][4], inv[1];
    conv_silu_n(cw, {x[0], x[1], x[2]}, {x[3]}, y);
    if (g < 32) l2_inv_n(y, inv);
    if (g < 16) {
        *reinterpret_cast<float4*>(L.qs + (size_t)row * (kKeyHeads * kDim) + c0) = q_scaled(y[0], inv[0]);
    } else if (g < 32) {
        *reinterpret_cast<float4*>(st + kRowKn + (c0 - 2048)) = k_normed(y[0], inv[0]);
    } else {
        *reinterpret_cast<float4*>(st + kRowV + (c0 - 4096)) = make_float4(y[0][0], y[0][1], y[0][2], y[0][3]);
    }
    if (gate_warp) {   // gates of head h = lane
        const int h = lane;
        gates(L.b[(size_t)row * L.ld_b + h], L.a[(size_t)row * L.ld_a + h], dt_bias, a_log, st[kRowDec + h],
              st[kRowBeta + h]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Wide prep (docs/LEVERS.md 13b, README "Wide prep"): the same job for windows of many rows. Warp item i = blockIdx.x *
// NW + warp: channel group g = i % 64 (as prep's warps) and the runs j = i / 64, j + W / 64, .. (W = the grid's warps),
// run j = window rows [RR j, RR j + RR), so the runs finish roughly in row order. A run is cut into pieces: up to P consecutive chain rows of one slot, or one leaf row. A piece loads its m rows and the three
// taps before its first row once and convolves all its rows with conv_silu_n<P> (the chunk producers' form); the next
// piece of the same slot takes its taps from the registers. Every row gets prep's taps and the same functions in the
// same order, so prep's bits. Slots: lane k holds slot k's fields (max_slots <= 32).
template <int P, int RR, int NW>
__global__ void __launch_bounds__(NW * 32) prep_wide_kernel(Layer L, int rows_cap) {
    static_assert(P >= kTaps - 1 && P <= 16 && RR % P == 0 && 64 % NW == 0);
    pdl_trigger();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int item = blockIdx.x * NW + warp, g = item & 63, c0 = g * 128 + lane * 4;
    const int run_step = gridDim.x * NW / 64;   // a grid smaller than the runs: each warp takes every run_step-th run
    float cw[4][kTaps];
    load_conv(L.w.conv, c0, cw);
    // Before the wait, as prep: the slot fields the host writes (flags waits: a cancel latch may write it).
    int s_row0 = 0, s_nrows = 0, s_nleaf = 0, s_state = 0, s_buf = 0, s_pkeep = 0, s_prow0 = 0, s_palt = 1;
    if (lane < L.max_slots) {
        const Slot& sl = L.slots[lane];
        s_row0 = sl.row0, s_nrows = sl.nrows, s_nleaf = sl.nleaf, s_state = sl.state;
        s_buf = sl.buf, s_pkeep = sl.pkeep, s_prow0 = sl.prow0, s_palt = sl.palt;
    }
    const bool gate_warp = g == 0;
    float dt_bias = 0.f, a_log = 0.f;
    if (gate_warp) dt_bias = bf16f(L.w.dt_bias[lane]), a_log = bf16f(L.w.a_log[lane]);
    pdl_wait();
    float4 x[P];
    int prev_k = -1, prev_end = -1;   // the last piece, when it had P chain rows: its slot and the row after it
    int fl_k = -1, flags = 0;
    // runs in row order over all warps of a group, so the window's first tiles are ready first (README "Wide prep")
    for (int run = item >> 6; run * RR < rows_cap; run += run_step)
    for (int r = run * RR, r_end = r + RR;;) {
        // the next row >= r that a slot owns (prep's rule: the first slot in table order whose rows hold it)
        const int cand = s_nrows > 0 && s_row0 + s_nrows > r ? max(r, s_row0) : 0x7fffffff;
        int rr = cand;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) rr = min(rr, __shfl_xor_sync(0xffffffffu, rr, o));
        if (rr >= r_end) break;
        const int k = __ffs(__ballot_sync(0xffffffffu, cand == rr)) - 1;
        const int row0 = __shfl_sync(0xffffffffu, s_row0, k), nrows = __shfl_sync(0xffffffffu, s_nrows, k);
        const int nchain = nrows - __shfl_sync(0xffffffffu, s_nleaf, k);
        const int state = __shfl_sync(0xffffffffu, s_state, k), buf = __shfl_sync(0xffffffffu, s_buf, k);
        const int pkeep = __shfl_sync(0xffffffffu, s_pkeep, k), prow0 = __shfl_sync(0xffffffffu, s_prow0, k);
        const int palt = __shfl_sync(0xffffffffu, s_palt, k);
        int pos = rr - row0, n;
        const bool leaf = pos >= nchain;
        if (leaf) pos = 1, n = 1;   // a leaf: the conv sees row 0 and the history before it
        else n = min(P, min(nchain - pos, r_end - rr));
        if (k != fl_k) fl_k = k, flags = L.slots[k].flags;
        float4 h[3];
        if (!leaf && k == prev_k && rr == prev_end) {   // taps slid from the last piece
#pragma unroll
            for (int t = 0; t < 3; ++t) h[t] = x[P - 3 + t];
        } else {
            const float* hist = L.state_base + (size_t)state * L.state_stride + hist_off(L.s16);
            const float* pm = pkeep > 0 ? stage_of(L, buf ^ 1) + (size_t)prow0 * kRowFloats + kRowM : nullptr;
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int pr = pos - (kTaps - 1 - t);
                const int e = pkeep + 3 + pr;   // pr < 0: index into (hist0, hist1, hist2, p_0, ..)
                h[t] = pr >= 0  ? *reinterpret_cast<const float4*>(L.m + (size_t)(row0 + pr) * L.ld_m + c0)
                       : e < 3 ? *reinterpret_cast<const float4*>(hist + (size_t)e * kQkv + c0)
                               : *reinterpret_cast<const float4*>(pm + (size_t)pend_off(e - 3, palt) * kRowFloats + c0);
            }
        }
#pragma unroll
        for (int i = 0; i < P; ++i)
            x[i] = i < n ? *reinterpret_cast<const float4*>(L.m + (size_t)(rr + i) * L.ld_m + c0)
                         : make_float4(0.f, 0.f, 0.f, 0.f);
        float* st0 = stage_of(L, buf) + (size_t)rr * kRowFloats;
        // The commit needs the raw m for the history; an in-place slot shifts hist from L.m itself (no copy).
        if (!(flags & kInPlace)) {
#pragma unroll
            for (int i = 0; i < P; ++i)
                if (i < n) *reinterpret_cast<float4*>(st0 + (size_t)i * kRowFloats + kRowM + c0) = x[i];
        }
        float y[P][4], inv[P];
        conv_silu_n(cw, h, x, y);
        if (g < 32) l2_inv_n(y, inv);
#pragma unroll
        for (int i = 0; i < P; ++i) {
            if (i >= n) break;
            float* st = st0 + (size_t)i * kRowFloats;
            if (g < 16)
                *reinterpret_cast<float4*>(L.qs + (size_t)(rr + i) * (kKeyHeads * kDim) + c0) = q_scaled(y[i], inv[i]);
            else if (g < 32)
                *reinterpret_cast<float4*>(st + kRowKn + (c0 - 2048)) = k_normed(y[i], inv[i]);
            else
                *reinterpret_cast<float4*>(st + kRowV + (c0 - 4096)) = make_float4(y[i][0], y[i][1], y[i][2], y[i][3]);
        }
        if (L.ready) raise_rows(L.ready, g, rr, n, lane);
        if (gate_warp) {   // gates of head h = lane
            for (int i = 0; i < n; ++i) {
                const size_t row = (size_t)(rr + i);
                float* st = st0 + (size_t)i * kRowFloats;
                gates(L.b[row * L.ld_b + lane], L.a[row * L.ld_a + lane], dt_bias, a_log, st[kRowDec + lane],
                      st[kRowBeta + lane]);
                if (L.ready) st_release(L.ready + row * kReadyFlags + kReadyGate + lane, 1u);   // this lane's stores
            }
        }
        prev_k = !leaf && n == P ? k : -1;
        prev_end = rr + n;
        r = rr + n;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Scan kernel: grid (32 heads, max_slots), kThreads. Threads 0..255 consume (step), 256..383 produce (inputs, norm).
// Stage b of the pipeline holds kTile rows; FULL[b] (producers arrive, consumers sync) and EMPTY[b] (the other way)
// hand it back and forth. Per tile t (stage b = t & 1):
//   producers: [t >= 2] sync EMPTY[b]; norm of tile t - 2 from o[b], z[b]; sync PROD; fill tile t; arrive FULL[b]
//   consumers: sync FULL[b]; step for the tile's rows, o -> o[b]; arrive EMPTY[b]
struct Smem {
    float kn[2][kTile][kDim];
    float qs[2][kTile][kDim];
    float v[2][kTile][kDim];
    float z[2][kTile][kDim];
    float o[2][kTile][kDim];
    float dec[2][kTile], beta[2][kTile];
    float nw[kDim];
};

// r's values j = 4 lane .. + 3 of head h in row rw as W8A8 group codes and scales (Layer::q8): the bf16 rows out16
// would hold, quantized as prod8g_quantize does it (q8g.cuh; a group of 32 is lanes 8 m .. 8 m + 7). Every lane of
// the warp must call it (the amax shuffles).
__device__ __forceinline__ void store_q8(const Layer& L, size_t rw, int h, int lane, const float (&rv)[4]) {
    const uint32_t w0 = bf16x2(rv[0], rv[1]), w1 = bf16x2(rv[2], rv[3]);
    float a = kern::q8g::amax4(w0, w1);
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
    const float p = kern::q8g::scale(a);
    if ((lane & 7) == 0) L.qs8[rw * (kValue / 32) + h * (kDim / 32) + (lane >> 3)] = p;
    const kern::q8g::Coder c(p);
    *reinterpret_cast<uint32_t*>(L.q8 + rw * L.ld_q8 + h * kDim + kern::q8g::byte_of(4 * lane)) = kern::q8g::codes4(c, w0, w1);
}

// Gated RMS norm (spec 02 step 9) of rows r0 and r0 + 4 of stage b by one warp (both at once, so their shuffle trees
// and sigmoids overlap; the second only if r0 + 4 < pn). Lane l owns j = 4l..4l+3; eps on the mean.
template <bool Q8>   // Q8: chunk mode, Layer::q8 may be set (the window and commit kernels never carry its code)
__device__ __forceinline__ void norm_rows(const float (&o)[kTile][kDim], const float (&z)[kTile][kDim], const float* nw,
                                          int r0, int pn, size_t row_a, size_t row_b, const Layer& L, int h, int lane) {
    constexpr int N = 2, kStep = 4;
    const int jb = lane * 4;
    float ov[N][4], zv[N * 4], sg[N * 4], ss[N];
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const float4 o4 = *reinterpret_cast<const float4*>(&o[r0 + k * kStep][jb]);
        const float4 z4 = *reinterpret_cast<const float4*>(&z[r0 + k * kStep][jb]);
        ov[k][0] = o4.x, ov[k][1] = o4.y, ov[k][2] = o4.z, ov[k][3] = o4.w;
        zv[4 * k] = z4.x, zv[4 * k + 1] = z4.y, zv[4 * k + 2] = z4.z, zv[4 * k + 3] = z4.w;
        ss[k] = __fmul_rn(o4.x, o4.x);
        ss[k] = __fmaf_rn(o4.y, o4.y, ss[k]);
        ss[k] = __fmaf_rn(o4.z, o4.z, ss[k]);
        ss[k] = __fmaf_rn(o4.w, o4.w, ss[k]);
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1)
#pragma unroll
        for (int k = 0; k < N; ++k) ss[k] = __fadd_rn(ss[k], __shfl_xor_sync(0xffffffffu, ss[k], m));
    sigm_n(zv, sg);
#pragma unroll
    for (int k = 0; k < N; ++k) {
        if (r0 + k * kStep >= pn) break;
        const size_t rw = k ? row_b : row_a;
        if (L.o_debug)
            *reinterpret_cast<float4*>(L.o_debug + rw * kValue + h * kDim + jb) =
                make_float4(ov[k][0], ov[k][1], ov[k][2], ov[k][3]);
        const float inv = rsqrtf(__fadd_rn(__fmul_rn(ss[k], 1.f / 128.f), 1e-6f));
        float rv[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) rv[e] = __fmul_rn(__fmul_rn(__fmul_rn(ov[k][e], inv), nw[jb + e]), sg[4 * k + e]);
        if (Q8 && L.q8)
            store_q8(L, rw, h, lane, rv);
        else if (L.out16 && L.out16_h)   // NVFP4 out_proj: f16(bf16(r)), as prod_round_rows_bh makes it
            *reinterpret_cast<uint2*>(L.out16 + rw * L.ld_out16 + h * kDim + jb) = make_uint2(bh2(rv[0], rv[1]), bh2(rv[2], rv[3]));
        else if (L.out16)   // the out_proj input as prod_round_rows makes it: RN to bf16 once, lo half = lower index
            *reinterpret_cast<uint2*>(L.out16 + rw * L.ld_out16 + h * kDim + jb) = make_uint2(bf16x2(rv[0], rv[1]), bf16x2(rv[2], rv[3]));
        else
            *reinterpret_cast<float4*>(L.out + rw * L.ld_out + h * kDim + jb) = make_float4(rv[0], rv[1], rv[2], rv[3]);
    }
}

// SHARE (chunk mode, README "q / k once per key head"): the two CTAs of a cluster (value heads 2 kh, 2 kh + 1)
// need the same q and k of key head kh. Producer warp 0 of cluster rank 0 computes q, warp 1 of rank 1 computes k,
// and each stores its rows into both CTAs' stage (DSMEM); the other CTA's warp of the same index (the receiver) waits
// for them instead of computing. Per stage b two mbarriers in each CTA: in[b] (32 arrivals of the sibling's sender
// lanes, release after their stores; the receiver acquires, then arrives on FULL[b]) and back[b] (1 arrival of the
// sibling's receiver once its consumers freed stage b; the sender waits before it overwrites the sibling's stage b).
// Same functions on the same values as both CTAs computing them: same bits.
template <int MODE>
__global__ void __launch_bounds__(kThreads) scan_kernel(Layer L) {
    __shared__ __align__(16) Smem sm;
    constexpr bool kShare = MODE == kChunkMode;
    __shared__ __align__(8) unsigned long long mb_in[2], mb_back[2];
    pdl_trigger();
    const int h = blockIdx.x, kh = h >> 1, tid = threadIdx.x;
    uint32_t rank = 0;
    if constexpr (kShare) {
        rank = cluster_rank();
        if (tid == 0) {
            for (int b = 0; b < 2; ++b) mbar_init(&mb_in[b], 32), mbar_init(&mb_back[b], 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        cluster_arrive();   // both CTAs' barriers are initialised and visible before any remote arrival
        cluster_wait();
    }
    const Slot* sp = L.slots + blockIdx.y;
    const int nrows = sp->nrows, row0 = sp->row0;   // host-written: legal before the wait
    const int nleaf = MODE == kChunkMode ? 0 : sp->nleaf, nchain = nrows - nleaf;
    // The lazy commit (window, README "Lazy commit"; host-written): the slot's pending rows, in the other buffer.
    const int pk = MODE == kWindowMode ? sp->pkeep : 0, buf = MODE == kChunkMode ? 0 : sp->buf;
    // The log (window, README "Log"; host-written): nlog rows replayed before the pending ones (replay row i < nlog is
    // log row i, the others pending row i - nlog); lput: the pending rows go to the log (as log rows nlog..), S is not
    // stored. rp: the rows replayed before the own rows.
    const int nlog = MODE == kWindowMode && L.log ? sp->nlog : 0;
    const bool lput = MODE == kWindowMode && L.log && sp->lput;
    const int rp = nlog + pk;
    float* S = L.state_base + (size_t)sp->state * L.state_stride;
    const int s16 = L.s16;
    float* Sh = head_s(S, h, s16);
    // A snapshot inside the chunk (host-written): S after row snap - 1 and the hist at that row go to L.snap.
    [[maybe_unused]] const int snap = MODE == kChunkMode && L.snap ? sp->snap : 0;
    const bool consumer = tid < kCons;
    const int warp = tid >> 5, lane = tid & 31;
    const int rg = lane >> 2, cq = lane & 3, Q = warp * 4 + cq;   // consumers
    const int pw = warp - kCons / 32;                        // producer warp 0..3
    // SHARE: rank 0 sends q (warp 0) and receives k (warp 1), rank 1 the other way (consumers have pw < 0).
    const uint32_t peer = rank ^ 1u;
    const bool recv = kShare && pw == (int)peer, send = kShare && pw == (int)rank;
    float4 s[16];
    // A 1-row commit is normally committed in place by the window: do not read 64 KB for nothing.
    const bool early = kEarly && (nrows > 0 || rp > 0) && (MODE != kCommitMode || nrows > 1);
    if (consumer && early) load_s(s, Sh, Q, rg, s16);
    // Producer constants (chunk: conv weights of the warp's channel group).
    float cw[4][kTaps] = {};
    int c0 = 0;
    if constexpr (MODE == kChunkMode) {
        if (!consumer && pw < 3 && !recv) {
            c0 = (pw == 0 ? kh * kDim : pw == 1 ? 2048 + kh * kDim : 4096 + h * kDim) + lane * 4;
            load_conv(L.w.conv, c0, cw);
        }
    }
    if constexpr (MODE != kCommitMode) {
        if (!consumer)
            for (int i = tid - kCons; i < kDim; i += kProd) sm.nw[i] = bf16f(L.w.norm[i]);
    }
    // Pending rows are replayed before the wait: their inputs and S come from earlier launches, and no kernel of this
    // launch touches this layer's S (window contract). The wait comes before the first own row. Log rows likewise (and
    // the log rows this launch appends are read by none of its kernels).
    const bool pre = rp > 0;
    // Row handoff (window, README "Wide prep"): the own rows wait for their prep flags, not for all of prep; the
    // wait comes before the end (the hist shift and every exit).
    const bool rdy = MODE == kWindowMode && L.ready != nullptr;
    if (!pre && !rdy) pdl_wait();
    unsigned* done = MODE == kChunkMode && L.done ? L.done + blockIdx.y * kHeads + h : nullptr;
    if (nrows <= 0 && !pre) {
        if (rdy) pdl_wait();
        if (done && tid == 0) st_release(done, kRowsDone);
        return;
    }
    int n = nrows, take = 0;
    bool write_state = true;
    if constexpr (MODE == kCommitMode) {
        n = min(sp->keep, nrows);
        if ((sp->flags & kInPlace) || n <= 0) return;
        if (nleaf > 0) take = sp->take;   // the accept chose a leaf: row 0, then that leaf
    } else if constexpr (MODE == kWindowMode) {
        write_state = (sp->flags & kInPlace) != 0;   // host-written (read before the wait when rows are pending)
    }
    if (consumer && !early) load_s(s, Sh, Q, rg, s16);
    float* hist = S + hist_off(s16);
    const int pt = (rp + kTile - 1) / kTile;            // log and pending tiles, first (window)
    const int ntiles = pt + (n + kTile - 1) / kTile;    // then the own rows' tiles (none in a flush)

    if (consumer) {
        if constexpr (MODE == kChunkMode) cluster_arrive();
        if constexpr (MODE == kWindowMode) {
            for (int t = 0; t < pt; ++t) {
                const int b = t & 1, nt = min(kTile, rp - t * kTile);
                bar_sync(kBarFull + b, kThreads);
#pragma unroll
                for (int r = 0; r < kTile; ++r)
                    if (r < nt) {
                        step<false>(s, reinterpret_cast<const float4*>(sm.kn[b][r]), nullptr, &sm.v[b][r][4 * Q],
                                    sm.dec[b][r], sm.beta[b][r], rg, cq);
                        round_s(s, s16);
                    }
                bar_arrive(kBarEmpty + b, kThreads);
            }
            if (pre) {
                // the committed state (an in-place slot stores at the end; with lput the state block keeps S from
                // before the log, which now also holds the pending rows)
                if (!write_state && !lput) store_s(s, Sh, Q, rg, s16);
                if (!rdy) pdl_wait();
            }
        }
        for (int t = pt; t < ntiles; ++t) {
            const int b = t & 1, tr = (t - pt) * kTile, nt = min(kTile, n - tr);
            bar_sync(kBarFull + b, kThreads);
            // Unrolled over the tile: the state stays in the same registers from row to row (a rolled loop costs
            // ~48 register moves per row, measured in the SASS).
#pragma unroll
            for (int r = 0; r < kTile; ++r) {
                if (r < nt) {
                    const float* v = &sm.v[b][r][4 * Q];
                    const float4* kn4 = reinterpret_cast<const float4*>(sm.kn[b][r]);
                    if constexpr (MODE == kCommitMode) {
                        step<false>(s, kn4, nullptr, v, sm.dec[b][r], sm.beta[b][r], rg, cq);
                        round_s(s, s16);
                    } else {
                        const float4* qs4 = reinterpret_cast<const float4*>(sm.qs[b][r]);
                        const int i = tr + r;   // a leaf (window rows 1..nleaf of the order): state unchanged
                        const bool leaf = MODE == kWindowMode && i >= 1 && i <= nleaf;
                        const float o = leaf ? step_leaf(s, kn4, qs4, v, sm.dec[b][r], sm.beta[b][r], rg, cq)
                                             : step<true>(s, kn4, qs4, v, sm.dec[b][r], sm.beta[b][r], rg, cq);
                        if (!leaf) round_s(s, s16);
                        if (!(rg & 1)) sm.o[b][r][4 * Q + 2 * ((rg >> 2) & 1) + ((rg >> 1) & 1)] = o;
                    }
                }
                // chunk: the snapshot follows row snap - 1. Warp-uniform and taken at most once per chunk: the
                // registers already hold S after this row
                if constexpr (MODE == kChunkMode)
                    if (tr + r + 1 == snap) store_s(s, head_s(L.snap, h, s16), Q, rg, s16);
            }
            bar_arrive(kBarEmpty + b, kThreads);
        }
        if (write_state) store_s(s, Sh, Q, rg, s16);
    } else {
        // Each producer warp streams one 128-float row segment per row (src, ld -> dst) and/or the two gate values of
        // the tile's rows (lane = row). Chunk warps 0..2 instead compute q, k, v from m (conv history in registers,
        // hh[0] oldest; read before the cluster arrive, so the sibling CTA shifts hist only after this CTA read it).
        const float* src = nullptr;
        size_t ld = 0;
        float* dst = nullptr;   // stage 0 row 0; stage b row r at dst + (b * kTile + r) * kDim
        const float *g0src = nullptr, *g1src = nullptr;   // gate inputs of row 0: b, a (chunk) or dec, beta
        float4 hh[3] = {};
        float dtb = 0.f, alog = 0.f;
        const float* st0 = stage_of(L, buf) + (size_t)row0 * kRowFloats;
        // replayed rows (window): kn, v, dec and beta, first of the log rows (the slot's log, kLogFloats apart), then of
        // the pending rows (the other buffer, kRowFloats apart); no q, no z (nothing is output). poff: the warp's place
        // in a row (its kn / v segment, or dec with beta 32 floats on); lgw: lput, the warp appends the pending rows
        float *lg = nullptr, *lgw = nullptr;
        const float* pst = nullptr;
        int poff = -1;
        float* pdst = nullptr;
        const int palt = pk > 0 ? sp->palt : 1;
        static_assert(kRowBeta == kRowDec + kHeads && kLogFloats >= kRowBeta + kHeads);
        auto rrow = [&](int i) -> const float* {   // replay row i
            return i < nlog ? lg + (size_t)i * kLogFloats : pst + (size_t)pend_off(i - nlog, palt) * kRowFloats;
        };
        uint32_t rdst = 0;   // SHARE, sender: the sibling's copy of dst (shared::cluster address)
        if constexpr (MODE == kChunkMode) {
            if (pw < 3) {
                if (!recv) {   // a receiver's rows arrive from the sibling: nothing to load, no conv history
                    src = L.m + (size_t)row0 * L.ld_m + c0 - lane * 4, ld = L.ld_m;
                    dst = pw == 0 ? &sm.qs[0][0][0] : pw == 1 ? &sm.kn[0][0][0] : &sm.v[0][0][0];
                    if (send) rdst = mapa(smem_u32(dst), peer);
#pragma unroll
                    for (int i = 0; i < 3; ++i) hh[i] = *reinterpret_cast<const float4*>(hist + i * kQkv + c0);
                }
            } else {
                src = L.z + (size_t)row0 * L.ld_z + h * kDim, ld = L.ld_z, dst = &sm.z[0][0][0];
                g0src = L.b + (size_t)row0 * L.ld_b + h, g1src = L.a + (size_t)row0 * L.ld_a + h;
                dtb = bf16f(L.w.dt_bias[h]);
                alog = bf16f(L.w.a_log[h]);
            }
            cluster_arrive();
        } else if constexpr (MODE == kWindowMode) {
            if (pw == 0) src = st0 + kRowKn + kh * kDim, ld = kRowFloats, dst = &sm.kn[0][0][0];
            else if (pw == 1)
                src = L.qs + (size_t)row0 * (kKeyHeads * kDim) + kh * kDim, ld = kKeyHeads * kDim, dst = &sm.qs[0][0][0];
            else if (pw == 2) src = st0 + kRowV + h * kDim, ld = kRowFloats, dst = &sm.v[0][0][0];
            else src = L.z + (size_t)row0 * L.ld_z + h * kDim, ld = L.ld_z, dst = &sm.z[0][0][0];
            if (rp > 0) {
                if (pk > 0) pst = stage_of(L, buf ^ 1) + (size_t)sp->prow0 * kRowFloats;
                if (nlog > 0 || lput) lg = L.log + (size_t)sp->state * L.log_stride;
                if (pw == 0) poff = kRowKn + kh * kDim, pdst = &sm.kn[0][0][0];
                else if (pw == 2) poff = kRowV + h * kDim, pdst = &sm.v[0][0][0];
                else if (pw == 3) poff = kRowDec + h;
                // kn of key head kh is appended by its even value head's CTA only (the odd one has the same bits)
                if (lput && poff >= 0 && !(pw == 0 && (h & 1))) lgw = lg;
            }
        } else {
            if (pw == 0) src = st0 + kRowKn + kh * kDim, ld = kRowFloats, dst = &sm.kn[0][0][0];
            else if (pw == 1) src = st0 + kRowV + h * kDim, ld = kRowFloats, dst = &sm.v[0][0][0];
        }
        if constexpr (MODE != kChunkMode) {
            if (pw == (MODE == kWindowMode ? 3 : 2)) g0src = st0 + kRowDec + h, g1src = st0 + kRowBeta + h;
        }
        // slot row of the i-th row of the order (identity without leaves)
        auto srow = [&](int i) { return MODE == kChunkMode ? i : seq_row(i, nchain, MODE == kWindowMode ? nleaf : 0, take); };
        const size_t gld0 = MODE == kChunkMode ? (size_t)L.ld_b : kRowFloats;
        const size_t gld1 = MODE == kChunkMode ? (size_t)L.ld_a : kRowFloats;
        for (int t = 0; t < ntiles + 2; ++t) {
            if (pre && t == pt && !rdy) pdl_wait();   // own rows: written by prep and the products of this launch
            const bool pend = t < pt;
            const int b = t & 1, tr = pend ? t * kTile : (t - pt) * kTile, nt = min(kTile, (pend ? rp : n) - tr);
            if (rdy && !pend && t < ntiles) {
                // the tile's rows from prep: lane r waits for row r's flag of this warp's input, acquires, lowers it
                // (its only reader; the next writer is the next launch's prep). z: prep raised the gate flag after
                // its own wait for the products, so z is complete too.
                if (lane < nt) {
                    unsigned* f = L.ready + (size_t)(row0 + srow(tr + lane)) * kReadyFlags +
                                  (pw == 0 ? kReadyK : pw == 1 ? kReadyQ : pw == 2 ? kReadyV : kReadyGate) + h;
                    // a flag that never comes (a window launched without its prep) traps within ~0.5 s instead
                    // of hanging the GPU until the driver resets it
                    for (int spin = 0; ld_relaxed(f) == 0; ++spin)
                        if (spin == (1 << 19)) __trap();
                    fence_acq_rel();
                    *f = 0u;
                }
                __syncwarp();
            }
            // Loads of tile t first: their latency overlaps the wait for the consumers and the norm of tile t - 2.
            float4 x[kTile];
            float g0 = 0.f, g1 = 0.f;
            if (t < ntiles) {
                if (pend) {
                    if (pdst) {
#pragma unroll
                        for (int r = 0; r < kTile; ++r)
                            if (r < nt) x[r] = *reinterpret_cast<const float4*>(rrow(tr + r) + poff + lane * 4);
                    }
                    if (pw == 3 && lane < nt) {
                        const float* rw = rrow(tr + lane);
                        g0 = rw[poff], g1 = rw[poff + kHeads];
                    }
                    // lput: the tile's pending rows become log rows (replay row i is log row i), copied as loaded
                    if (lgw) {
                        if (pdst) {
#pragma unroll
                            for (int r = 0; r < kTile; ++r)
                                if (r < nt && tr + r >= nlog)
                                    *reinterpret_cast<float4*>(lgw + (size_t)(tr + r) * kLogFloats + poff + lane * 4) = x[r];
                        } else if (lane < nt && tr + lane >= nlog) {
                            float* w = lgw + (size_t)(tr + lane) * kLogFloats + poff;
                            w[0] = g0, w[kHeads] = g1;
                        }
                    }
                } else {
                    if (src) {
#pragma unroll
                        for (int r = 0; r < kTile; ++r)
                            if (r < nt) x[r] = *reinterpret_cast<const float4*>(src + (size_t)srow(tr + r) * ld + lane * 4);
                    }
                    if (g0src && lane < nt) g0 = g0src[(size_t)srow(tr + lane) * gld0], g1 = g1src[(size_t)srow(tr + lane) * gld1];
                }
            }
            if (t >= 2) {
                bar_sync(kBarEmpty + b, kThreads);
                // SHARE: this CTA's consumers are done with stage b; the sibling's sender may refill it (only when it
                // will, so that no arrival reaches a CTA that has already left)
                if (recv && t < ntiles && lane == 0) mbar_arrive_rel_cl(mapa(smem_u32(&mb_back[b]), peer));
                if constexpr (MODE != kCommitMode) {
                    if (t - 2 >= pt) {   // pending tiles have no output
                        const int pr = (t - 2 - pt) * kTile, pn = min(kTile, n - pr);
                        static_assert(kProd / 32 == 4 && kTile == 8, "norm_rows: warp pw takes rows pw and pw + 4");
                        if (pw < pn)
                            norm_rows<MODE == kChunkMode>(sm.o[b], sm.z[b], sm.nw, pw, pn, (size_t)(row0 + srow(pr + pw)),
                                      (size_t)(row0 + srow(min(pr + pw + 4, n - 1))), L, h, lane);
                        bar_sync(kBarProd, kProd);   // o[b], z[b] read by every producer warp before the refill
                        // rows up to pr + pn have their r (every producer warp's stores are before the barrier):
                        // published every kPublishRows rows and at the end, by the gate warp (the lightest one)
                        if (MODE == kChunkMode && done && tid == kCons + 96 &&
                            ((pr + pn) % kPublishRows == 0 || t - 1 == ntiles))
                            st_release(done, t - 1 == ntiles ? kRowsDone : (unsigned)(row0 + pr + pn));
                    }
                }
            }
            if (t >= ntiles) continue;
            if (pend) {
                if (pdst) {
                    float* d = pdst + (size_t)b * kTile * kDim + lane * 4;
#pragma unroll
                    for (int r = 0; r < kTile; ++r)
                        if (r < nt) *reinterpret_cast<float4*>(d + r * kDim) = x[r];
                }
                if (pw == 3 && lane < nt) sm.dec[b][lane] = g0, sm.beta[b][lane] = g1;
                bar_arrive(kBarFull + b, kThreads);
                continue;
            }
            float* d = dst ? dst + (size_t)b * kTile * kDim + lane * 4 : nullptr;
            if (MODE == kChunkMode && pw < 3 && recv) {
                mbar_wait_cl(&mb_in[b], (uint32_t)(t >> 1) & 1u);   // the sibling's rows of tile t are in stage b
            } else if (MODE == kChunkMode && pw < 3) {
                // All rows of the tile at once (rows >= nt compute garbage that is never stored; only the last tile
                // has them, and no history is needed after it).
                float y[kTile][4], inv[kTile];
                conv_silu_n(cw, hh, x, y);
                if (pw < 2) l2_inv_n(y, inv);
                // SHARE: the sibling has freed its stage b (tile t - 2 consumed) before this overwrites it
                if (send && t >= 2) mbar_wait_cl(&mb_back[b], (uint32_t)((t >> 1) - 1) & 1u);
#pragma unroll
                for (int r = 0; r < kTile; ++r) {
                    if (r < nt) {
                        const float4 o4 = pw == 0   ? q_scaled(y[r], inv[r])
                                          : pw == 1 ? k_normed(y[r], inv[r])
                                                    : make_float4(y[r][0], y[r][1], y[r][2], y[r][3]);
                        *reinterpret_cast<float4*>(d + r * kDim) = o4;
                        if (send) st_cluster4(rdst + 4u * (uint32_t)((b * kTile + r) * kDim + lane * 4), o4);
                    }
                }
                if (send) mbar_arrive_rel_cl(mapa(smem_u32(&mb_in[b]), peer));   // every lane, after its own stores
                hh[0] = x[kTile - 3], hh[1] = x[kTile - 2], hh[2] = x[kTile - 1];
            } else if (dst) {
#pragma unroll
                for (int r = 0; r < kTile; ++r)
                    if (r < nt) *reinterpret_cast<float4*>(d + r * kDim) = x[r];
            }
            if (g0src && lane < nt) {
                if constexpr (MODE == kChunkMode) gates(g0, g1, dtb, alog, sm.dec[b][lane], sm.beta[b][lane]);
                else sm.dec[b][lane] = g0, sm.beta[b][lane] = g1;
            }
            bar_arrive(kBarFull + b, kThreads);
        }
    }
    if constexpr (MODE == kWindowMode) {
        if (rdy) pdl_wait();
        // hist <- (hist, pending rows' m, and for an in-place slot its own rows' m from the product buffer). After the
        // wait: prep of this launch has read hist and the pending m.
        if (pk > 0 || write_state) {
            const float* pm = pk > 0 ? stage_of(L, buf ^ 1) + (size_t)sp->prow0 * kRowFloats + kRowM : nullptr;
            hist_shift_lazy(hist, pm, pk > 0 ? sp->palt : 1, pk, L.m + (size_t)row0 * L.ld_m, L.ld_m, write_state ? n : 0,
                            h * (kQkv / kHeads), (h + 1) * (kQkv / kHeads), tid, kThreads);
        }
        return;
    }
    if (!write_state) return;
    if constexpr (MODE == kChunkMode) {
        // Both CTAs of the cluster (the two value heads of key head kh) have read their hist: shift the channels only
        // this CTA owns, v of head h and q (h even) or k (h odd) of key head kh.
        cluster_wait();
        const int cq = (h & 1) ? 2048 + kh * kDim : kh * kDim;
        if (snap > 0 && snap <= n) {   // before the shift below: the same thread reads each channel's old hist first
            float* sh = L.snap + hist_off(L.s16);
            hist_snap(hist, sh, L.m, L.ld_m, row0, snap, 4096 + h * kDim, 4096 + (h + 1) * kDim, tid, kThreads);
            hist_snap(hist, sh, L.m, L.ld_m, row0, snap, cq, cq + kDim, tid, kThreads);
        }
        hist_shift(hist, L.m, L.ld_m, row0, n, 4096 + h * kDim, 4096 + (h + 1) * kDim, tid, kThreads);
        hist_shift(hist, L.m, L.ld_m, row0, n, cq, cq + kDim, tid, kThreads);
    } else {
        hist_shift(hist, stage_of(L, buf) + kRowM, kRowFloats, row0, n, h * (kQkv / kHeads), (h + 1) * (kQkv / kHeads),
                   tid, kThreads, nchain, take);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// chunk_wy: the prompt scan in chunked (WY) form on tensor cores (README "Chunked form on tensor cores", spec 02 4.4).
// Runs of kRun rows; per run and value head, from the state S0 at the run's start (G_t = dec_0 .. dec_t, P[t][s] =
// dec_{s+1} .. dec_t for s <= t, else 0; K, Q, V the run's kn, qs, v rows):
//   X_Q = Q S0, X_K = K S0                     (S0 rounded to f16 as the operand)
//   R = V - diag(G) X_K                         (f32)
//   D = T R,  T = (I + A)^-1 diag(beta),  A[t][s] = beta_t P[t][s] (k_t . k_s) for s < t   (solve in f32)
//   O = diag(G) X_Q + M D,  M[t][s] = P[t][s] (q_t . k_s) for s <= t
//   S = G_15 S0 + K^T diag(P[15][.]) D          (accumulated into the f32 state by the mma itself)
// The state is held transposed, S^T[j][i] (j value, i key), as the f32 accumulators of m16n8 tiles: consumer warp w
// owns j = 16 w .. 16 w + 15, 16 n-tiles of 8 i each (64 floats per thread, as the serial scan). An accumulator pair of
// tiles is exactly the A fragment of an m16k16 product, so S^T [Q; K]^T needs no shuffles. Padded rows of the last run
// get q = k = v = 0, beta = 0, dec = 1: they change nothing. Same Layer, Slot and launch contract as chunk().
namespace wy {
constexpr int kRun = 16;               // rows per run (the m16 / k16 of the products)
constexpr int kNR = 3;                 // cp.async ring of m rows: stages of kTile rows (two in flight)
constexpr int kLdH = kDim + 8;         // f16 row stride of q, k (272 B: 8 ldmatrix rows on distinct banks)
constexpr int kLdV = kDim + 4;         // f32 row stride of v, o (the [t][j] accesses of a warp on distinct banks)
constexpr int kLdS = kRun + 8;         // f16 row stride of the 16 x 16 matrices T, M (48 B)
struct Smem {
    float raw[kNR][3][kTile][kDim];    // producer warp p's m rows (q, k or v channels)
    uint16_t qh[2][kRun][kLdH];        // run stage b: qs as f16
    uint16_t kh[2][kRun][kLdH];        // kn as f16
    float v[2][kRun][kLdV];            // v (f32)
    float o[2][kRun][kLdV];            // the run's outputs o, for the norm
    float p[2][kRun][kRun];            // P[t][s] (0 above the diagonal); row 15 = the state update's column scales
    float g[2][kRun];                  // G_t
    float beta[2][kRun];
    uint16_t th[2][kRun][kLdS];        // T as f16
    uint16_t mh[2][kRun][kLdS];        // M as f16
    float am[kRun][kRun + 1];          // A (producer warp 1's scratch for the solve)
    float nw[kDim];
};
static_assert(sizeof(Smem) <= 99 * 1024, "one CTA per SM, dynamic shared memory");
}   // namespace wy

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
// Two f32 to f16x2, RN, `lo` in the low half (the lower k index of a fragment pair)
__device__ __forceinline__ uint32_t h2(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
__device__ __forceinline__ uint16_t h1(float x) {
    unsigned short r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void mma16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The state in accumulator form (S^T tiles, see above) from / to S[h] in spec order [i][j]
__device__ __forceinline__ void wy_load_s(float (&acc)[16][4], const float* Sh, int j0, int q, int s16) {
    if (s16) {
        const uint16_t* S16 = reinterpret_cast<const uint16_t*>(Sh);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int i0 = 8 * nt + 2 * q;
            acc[nt][0] = h16f(S16[(size_t)i0 * kDim + j0], s16);
            acc[nt][1] = h16f(S16[(size_t)(i0 + 1) * kDim + j0], s16);
            acc[nt][2] = h16f(S16[(size_t)i0 * kDim + j0 + 8], s16);
            acc[nt][3] = h16f(S16[(size_t)(i0 + 1) * kDim + j0 + 8], s16);
        }
        return;
    }
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int i0 = 8 * nt + 2 * q;
        acc[nt][0] = Sh[(size_t)i0 * kDim + j0];
        acc[nt][1] = Sh[(size_t)(i0 + 1) * kDim + j0];
        acc[nt][2] = Sh[(size_t)i0 * kDim + j0 + 8];
        acc[nt][3] = Sh[(size_t)(i0 + 1) * kDim + j0 + 8];
    }
}
__device__ __forceinline__ void wy_store_tile(const float (&c)[4], float* Sh, int nt, int j0, int q, int s16) {
    const int i0 = 8 * nt + 2 * q;
    if (s16) {
        uint16_t* S16 = reinterpret_cast<uint16_t*>(Sh);
        const uint32_t a = pack16(c[0], c[2], s16), b = pack16(c[1], c[3], s16);
        S16[(size_t)i0 * kDim + j0] = (uint16_t)(a & 0xffffu);
        S16[(size_t)(i0 + 1) * kDim + j0] = (uint16_t)(b & 0xffffu);
        S16[(size_t)i0 * kDim + j0 + 8] = (uint16_t)(a >> 16);
        S16[(size_t)(i0 + 1) * kDim + j0 + 8] = (uint16_t)(b >> 16);
        return;
    }
    Sh[(size_t)i0 * kDim + j0] = c[0];
    Sh[(size_t)(i0 + 1) * kDim + j0] = c[1];
    Sh[(size_t)i0 * kDim + j0 + 8] = c[2];
    Sh[(size_t)(i0 + 1) * kDim + j0 + 8] = c[3];
}

// c[u] = rows t of `a` times rows s = 8 u .. 8 u + 7 of `bm` over the 128 channels (both f16 [16][kLdH]); C layout:
// c[u][0..3] = (t = g, s = 8u + 2q), (g, s + 1), (g + 8, s), (g + 8, s + 1) with g = lane / 4, q = lane % 4.
__device__ __forceinline__ void wy_dots(const uint16_t (&a)[wy::kRun][wy::kLdH], const uint16_t (&bm)[wy::kRun][wy::kLdH],
                                        int lane, float (&c)[2][4]) {
    // ldmatrix matrix m = lane / 8: A rows 8 (m & 1) + lane % 8, channels + 8 (m >> 1); B rows 8 (m >> 1) + lane % 8,
    // channels + 8 (m & 1)
    const uint32_t aa = smem_u32(&a[(lane & 7) + ((lane >> 3) & 1) * 8][(lane >> 4) * 8]);
    const uint32_t ba = smem_u32(&bm[(lane & 7) + ((lane >> 4) << 3)][((lane >> 3) & 1) * 8]);
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int e = 0; e < 4; ++e) c[u][e] = 0.f;
#pragma unroll
    for (int ks = 0; ks < kDim / 16; ++ks) {
        uint32_t af[4], bf[4];
        ldsm4(af, aa + 32u * ks);
        ldsm4(bf, ba + 32u * ks);
        mma16(c[0], af, bf[0], bf[1]);
        mma16(c[1], af, bf[2], bf[3]);
    }
}

// Producer warp 0: M[t][s] = P[t][s] (q_t . k_s) (P is 0 above the diagonal), as f16.
__device__ __forceinline__ void wy_make_m(wy::Smem& sm, int b, int lane) {
    float c[2][4];
    wy_dots(sm.qh[b], sm.kh[b], lane, c);
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int s = 8 * u + 2 * q;
        *reinterpret_cast<uint32_t*>(&sm.mh[b][g][s]) =
            h2(__fmul_rn(sm.p[b][g][s], c[u][0]), __fmul_rn(sm.p[b][g][s + 1], c[u][1]));
        *reinterpret_cast<uint32_t*>(&sm.mh[b][g + 8][s]) =
            h2(__fmul_rn(sm.p[b][g + 8][s], c[u][2]), __fmul_rn(sm.p[b][g + 8][s + 1], c[u][3]));
    }
}

// Producer warp 1: T = (I + A)^-1 diag(beta) by forward substitution in f32 (lane c < 16 holds column c of the
// inverse, which is lower triangular with a unit diagonal), stored as f16.
__device__ __forceinline__ void wy_make_t(wy::Smem& sm, int b, int lane) {
    float c[2][4];
    wy_dots(sm.kh[b], sm.kh[b], lane, c);
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int t = g + 8 * (e >> 1), s = 8 * u + 2 * q + (e & 1);
            sm.am[t][s] = s < t ? __fmul_rn(__fmul_rn(sm.beta[b][t], sm.p[b][t][s]), c[u][e]) : 0.f;
        }
    __syncwarp();
    if (lane < wy::kRun) {
        float x[wy::kRun];
#pragma unroll
        for (int t = 0; t < wy::kRun; ++t) {
            float a = t == lane ? 1.f : 0.f;
#pragma unroll
            for (int s = 0; s < t; ++s) a = __fmaf_rn(-sm.am[t][s], x[s], a);
            x[t] = a;
        }
        const float bc = sm.beta[b][lane];
#pragma unroll
        for (int t = 0; t < wy::kRun; ++t) sm.th[b][t][lane] = h1(__fmul_rn(x[t], bc));
    }
}

// One run of a consumer warp (see above). ks_snap >= 0: also store the state after the run's row ks_snap to snapS.
__device__ __forceinline__ void wy_consume(float (&acc)[16][4], wy::Smem& sm, int b, int warp, int lane, int ks_snap,
                                           float* snapS, int s16) {
    const int g = lane >> 2, q = lane & 3, j0 = 16 * warp + g;
    // B fragments from rows t of a [16][ld] f16 matrix (n = t, k = column): ldmatrix matrix m = lane / 8 -> rows
    // 8 (m >> 1) + lane % 8, columns + 8 (m & 1); registers 0, 1 = n-tile 0 (k lo, hi), 2, 3 = n-tile 1
    const int bt = (lane & 7) + ((lane >> 4) << 3), bc = ((lane >> 3) & 1) * 8;
    // 1. X_Q^T, X_K^T = S0^T [Q; K]^T: m = j, n = t, k = i (8 steps of 16 keys)
    float xq[2][4] = {}, xk[2][4] = {};
    {
        const uint32_t qa = smem_u32(&sm.qh[b][bt][bc]), ka = smem_u32(&sm.kh[b][bt][bc]);
#pragma unroll
        for (int ks = 0; ks < kDim / 16; ++ks) {
            uint32_t a[4];
            a[0] = h2(acc[2 * ks][0], acc[2 * ks][1]);
            a[1] = h2(acc[2 * ks][2], acc[2 * ks][3]);
            a[2] = h2(acc[2 * ks + 1][0], acc[2 * ks + 1][1]);
            a[3] = h2(acc[2 * ks + 1][2], acc[2 * ks + 1][3]);
            uint32_t bq[4], bk[4];
            ldsm4(bq, qa + 32u * ks);
            ldsm4(bk, ka + 32u * ks);
            mma16(xq[0], a, bq[0], bq[1]);
            mma16(xq[1], a, bq[2], bq[3]);
            mma16(xk[0], a, bk[0], bk[1]);
            mma16(xk[1], a, bk[2], bk[3]);
        }
    }
    // 2. R^T = V^T - X_K^T diag(G), columns s = 8 u + 2 q (+1), rows j0, j0 + 8
    uint32_t ar[4];
    {
        float rr[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int s = 8 * u + 2 * q;
            const float G0 = sm.g[b][s], G1 = sm.g[b][s + 1];
            rr[u][0] = __fmaf_rn(-G0, xk[u][0], sm.v[b][s][j0]);
            rr[u][1] = __fmaf_rn(-G1, xk[u][1], sm.v[b][s + 1][j0]);
            rr[u][2] = __fmaf_rn(-G0, xk[u][2], sm.v[b][s][j0 + 8]);
            rr[u][3] = __fmaf_rn(-G1, xk[u][3], sm.v[b][s + 1][j0 + 8]);
        }
        ar[0] = h2(rr[0][0], rr[0][1]);
        ar[1] = h2(rr[0][2], rr[0][3]);
        ar[2] = h2(rr[1][0], rr[1][1]);
        ar[3] = h2(rr[1][2], rr[1][3]);
    }
    // 3. D^T = R^T T^T (k = s, n = t)
    float dd[2][4] = {};
    {
        uint32_t bt4[4];
        ldsm4(bt4, smem_u32(&sm.th[b][bt][bc]));
        mma16(dd[0], ar, bt4[0], bt4[1]);
        mma16(dd[1], ar, bt4[2], bt4[3]);
    }
    // 4. O^T = diag(G) X_Q^T + D^T M^T, into o[b][t][j] for the norm
    {
        float oo[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int t = 8 * u + 2 * q;
            const float G0 = sm.g[b][t], G1 = sm.g[b][t + 1];
            oo[u][0] = __fmul_rn(G0, xq[u][0]);
            oo[u][1] = __fmul_rn(G1, xq[u][1]);
            oo[u][2] = __fmul_rn(G0, xq[u][2]);
            oo[u][3] = __fmul_rn(G1, xq[u][3]);
        }
        const uint32_t ad[4] = {h2(dd[0][0], dd[0][1]), h2(dd[0][2], dd[0][3]), h2(dd[1][0], dd[1][1]),
                                h2(dd[1][2], dd[1][3])};
        uint32_t bm4[4];
        ldsm4(bm4, smem_u32(&sm.mh[b][bt][bc]));
        mma16(oo[0], ad, bm4[0], bm4[1]);
        mma16(oo[1], ad, bm4[2], bm4[3]);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int t = 8 * u + 2 * q;
            sm.o[b][t][j0] = oo[u][0];
            sm.o[b][t + 1][j0] = oo[u][1];
            sm.o[b][t][j0 + 8] = oo[u][2];
            sm.o[b][t + 1][j0 + 8] = oo[u][3];
        }
    }
    // 5. S^T = G_e S0^T + (D^T diag(P[e][.])) K, e = 15 (the update) or ks_snap (the snapshot, into temporaries). K as
    // B (k = s, n = i) transposed by ldmatrix: matrix m = lane / 8 -> rows s = 8 (m & 1) + lane % 8, keys + 8 (m >> 1)
    const uint32_t kt = smem_u32(&sm.kh[b][(lane & 7) + ((lane >> 3) & 1) * 8][(lane >> 4) * 8]);
    auto scaled = [&](const float* e, uint32_t (&a)[4]) {
        const int s = 2 * q;
        a[0] = h2(__fmul_rn(dd[0][0], e[s]), __fmul_rn(dd[0][1], e[s + 1]));
        a[1] = h2(__fmul_rn(dd[0][2], e[s]), __fmul_rn(dd[0][3], e[s + 1]));
        a[2] = h2(__fmul_rn(dd[1][0], e[s + 8]), __fmul_rn(dd[1][1], e[s + 9]));
        a[3] = h2(__fmul_rn(dd[1][2], e[s + 8]), __fmul_rn(dd[1][3], e[s + 9]));
    };
    if (ks_snap >= 0) {   // once per chunk at most
        uint32_t ae[4];
        scaled(sm.p[b][ks_snap], ae);
        const float Gk = sm.g[b][ks_snap];
#pragma unroll
        for (int np = 0; np < 8; ++np) {
            uint32_t bk[4];
            ldsm4t(bk, kt + 32u * np);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int nt = 2 * np + e;
                float c[4] = {__fmul_rn(acc[nt][0], Gk), __fmul_rn(acc[nt][1], Gk), __fmul_rn(acc[nt][2], Gk),
                              __fmul_rn(acc[nt][3], Gk)};
                mma16(c, ae, bk[2 * e], bk[2 * e + 1]);
                wy_store_tile(c, snapS, nt, j0, q, s16);
            }
        }
    }
    uint32_t ae[4];
    scaled(sm.p[b][wy::kRun - 1], ae);
    const float Gl = sm.g[b][wy::kRun - 1];
#pragma unroll
    for (int np = 0; np < 8; ++np) {
        uint32_t bk[4];
        ldsm4t(bk, kt + 32u * np);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int nt = 2 * np + e;
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[nt][k] = __fmul_rn(acc[nt][k], Gl);
            mma16(acc[nt], ae, bk[2 * e], bk[2 * e + 1]);
        }
    }
}

// Gated RMS norm of the rows pw + 4 k (k = 0..3, those < pn) of a run by producer warp pw: norm_rows' arithmetic, with
// z from registers. Lane l owns j = 4l .. 4l + 3.
__device__ __forceinline__ void wy_norm(const float (&o)[wy::kRun][wy::kLdV], const float4 (&z)[4], const float* nw,
                                        int pw, int pn, size_t row_base, const Layer& L, int h, int lane) {
    constexpr int N = 4;
    const int jb = lane * 4;
    float ov[N][4], zv[N * 4], sg[N * 4], ss[N];
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const float4 o4 = *reinterpret_cast<const float4*>(&o[pw + 4 * k][jb]);
        ov[k][0] = o4.x, ov[k][1] = o4.y, ov[k][2] = o4.z, ov[k][3] = o4.w;
        zv[4 * k] = z[k].x, zv[4 * k + 1] = z[k].y, zv[4 * k + 2] = z[k].z, zv[4 * k + 3] = z[k].w;
        ss[k] = __fmul_rn(o4.x, o4.x);
        ss[k] = __fmaf_rn(o4.y, o4.y, ss[k]);
        ss[k] = __fmaf_rn(o4.z, o4.z, ss[k]);
        ss[k] = __fmaf_rn(o4.w, o4.w, ss[k]);
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1)
#pragma unroll
        for (int k = 0; k < N; ++k) ss[k] = __fadd_rn(ss[k], __shfl_xor_sync(0xffffffffu, ss[k], m));
    sigm_n(zv, sg);
#pragma unroll
    for (int k = 0; k < N; ++k) {
        if (pw + 4 * k >= pn) break;
        const size_t rw = row_base + pw + 4 * k;
        if (L.o_debug)
            *reinterpret_cast<float4*>(L.o_debug + rw * kValue + h * kDim + jb) = make_float4(ov[k][0], ov[k][1], ov[k][2], ov[k][3]);
        const float inv = rsqrtf(__fadd_rn(__fmul_rn(ss[k], 1.f / 128.f), 1e-6f));
        float rv[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) rv[e] = __fmul_rn(__fmul_rn(__fmul_rn(ov[k][e], inv), nw[jb + e]), sg[4 * k + e]);
        if (L.w17_q4)
            store_w17(L, rw, h, lane, rv);
        else if (L.q8)
            store_q8(L, rw, h, lane, rv);
        else if (L.out16 && L.out16_h)
            *reinterpret_cast<uint2*>(L.out16 + rw * L.ld_out16 + h * kDim + jb) = make_uint2(bh2(rv[0], rv[1]), bh2(rv[2], rv[3]));
        else if (L.out16)
            *reinterpret_cast<uint2*>(L.out16 + rw * L.ld_out16 + h * kDim + jb) = make_uint2(bf16x2(rv[0], rv[1]), bf16x2(rv[2], rv[3]));
        else
            *reinterpret_cast<float4*>(L.out + rw * L.ld_out + h * kDim + jb) = make_float4(rv[0], rv[1], rv[2], rv[3]);
    }
}

// grid (32 heads, max_slots) in clusters of 2, kThreads, dynamic shared memory wy::Smem. Threads 0..255 consume (the
// run's products, state in registers), 256..383 produce. Per run r (stage b = r & 1), as the serial scan's pipeline:
//   producers: [r >= 2] sync EMPTY[b], norm of run r - 2 from o[b]; warps 0..2 conv + SiLU (+ L2) of q, k, v from the
//              cp.async ring, warp 3 gates, P, G; sync PROD; warp 0 M, warp 1 T; arrive FULL[b]
//   consumers: sync FULL[b]; the run; arrive EMPTY[b]
template <bool IN16>
__global__ void __launch_bounds__(kThreads, 1) wy_kernel(Layer L) {
    extern __shared__ __align__(16) unsigned char wy_smem[];
    wy::Smem& sm = *reinterpret_cast<wy::Smem*>(wy_smem);
    using wy::kRun;
    pdl_trigger();
    const int h = blockIdx.x, kh = h >> 1, tid = threadIdx.x;
    const Slot* sp = L.slots + blockIdx.y;
    const int n = sp->nrows, row0 = sp->row0;   // host-written: legal before the wait
    float* S = L.state_base + (size_t)sp->state * L.state_stride;
    const int s16 = L.s16;
    float* Sh = head_s(S, h, s16);
    float* hist = S + hist_off(s16);
    const int snap = L.snap ? sp->snap : 0;
    const bool consumer = tid < kCons;
    const int warp = tid >> 5, lane = tid & 31;
    const int pw = warp - kCons / 32;   // producer warp 0..3
    const int j0 = 16 * warp + (lane >> 2), q = lane & 3;   // consumers
    float acc[16][4];
    if (consumer && n > 0) wy_load_s(acc, Sh, j0, q, s16);   // S before the wait (chunk() contract)
    float cw[4][kTaps] = {};
    int c0 = 0;
    if (!consumer && pw < 3) {
        c0 = (pw == 0 ? kh * kDim : pw == 1 ? 2048 + kh * kDim : 4096 + h * kDim) + lane * 4;
        load_conv(L.w.conv, c0, cw);
    }
    if (!consumer)
        for (int i = tid - kCons; i < kDim; i += kProd) sm.nw[i] = bf16f(L.w.norm[i]);
    pdl_wait();
    unsigned* done = L.done ? L.done + blockIdx.y * kHeads + h : nullptr;
    if (n <= 0) {
        if (done && tid == 0) st_release(done, kRowsDone);
        return;
    }
    const int nruns = (n + kRun - 1) / kRun;

    if (consumer) {
        cluster_arrive();
        float* snapS = L.snap ? head_s(L.snap, h, s16) : nullptr;
        const int rsnap = snap > 0 && snap <= n ? (snap - 1) / kRun : -1;
        for (int r = 0; r < nruns; ++r) {
            const int b = r & 1;
            bar_sync(kBarFull + b, kThreads);
            wy_consume(acc, sm, b, warp, lane, r == rsnap ? (snap - 1) % kRun : -1, snapS, s16);
            bar_arrive(kBarEmpty + b, kThreads);
            // gdn16: S rounded at every run end, so a read split at a run boundary (a cached prefix, a snapshot
            // point) gives what the unbroken read gives, as in f32 (the chunked form cannot round per row)
            if (s16) {
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    const uint32_t a = pack16(acc[nt][0], acc[nt][1], s16), c = pack16(acc[nt][2], acc[nt][3], s16);
                    acc[nt][0] = h16f((uint16_t)(a & 0xffffu), s16), acc[nt][1] = h16f((uint16_t)(a >> 16), s16);
                    acc[nt][2] = h16f((uint16_t)(c & 0xffffu), s16), acc[nt][3] = h16f((uint16_t)(c >> 16), s16);
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) wy_store_tile(acc[nt], Sh, nt, j0, q, s16);
    } else {
        // conv history in registers (warps 0..2), read before the cluster arrive: the sibling CTA shifts hist only
        // after both have read it
        float4 hh[3] = {};
        if (pw < 3) {
#pragma unroll
            for (int i = 0; i < 3; ++i) hh[i] = *reinterpret_cast<const float4*>(hist + i * kQkv + c0);
        }
        cluster_arrive();
        const float dtb = bf16f(L.w.dt_bias[h]), alog = bf16f(L.w.a_log[h]);
        const int ntiles = 2 * nruns;
        // cp.async of tile u (rows 8u .. 8u + 7) of this lane's 4 channels into ring stage u % kNR; one group per tile,
        // empty past the end, so wait_group counts tiles
        auto issue = [&](int u) {
            if (u < ntiles) {
#pragma unroll
                for (int r = 0; r < kTile; ++r) {
                    const int row = kTile * u + r;
                    if (row < n) {
                        const uint32_t d = smem_u32(&sm.raw[u % wy::kNR][pw][r][0]);
                        if constexpr (IN16)
                            cp_async8(d + 8u * lane, L.m16 + (size_t)(row0 + row) * L.ld_m16 + c0);
                        else
                            cp_async16(d + 16u * lane, L.m + (size_t)(row0 + row) * L.ld_m + c0);
                    }
                }
            }
            cp_commit();
        };
        if (pw < 3) {
            issue(0);
            issue(1);
        }
        float gb = 0.f, ga = 0.f;   // warp 3: b, a of row `lane` of the next run (loaded one run ahead)
        if (pw == 3 && lane < kRun && lane < n)
            gb = L.b[(size_t)(row0 + lane) * L.ld_b + h], ga = L.a[(size_t)(row0 + lane) * L.ld_a + h];
        for (int r = 0; r < nruns + 2; ++r) {
            const int b = r & 1;
            if (r >= 2) {
                const int rb = (r - 2) * kRun, pn = min(kRun, n - rb);
                float4 zr[4];   // z of this warp's rows, loaded before the wait
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int t = pw + 4 * k;
                    zr[k] = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (t < pn) {
                        if constexpr (IN16) {
                            const uint2 u2 = *reinterpret_cast<const uint2*>(L.z16 + (size_t)(row0 + rb + t) * L.ld_z16 + h * kDim + lane * 4);
                            zr[k] = make_float4(__uint_as_float(u2.x << 16), __uint_as_float(u2.x & 0xFFFF0000u),
                                                __uint_as_float(u2.y << 16), __uint_as_float(u2.y & 0xFFFF0000u));
                        } else {
                            zr[k] = *reinterpret_cast<const float4*>(L.z + (size_t)(row0 + rb + t) * L.ld_z + h * kDim + lane * 4);
                        }
                    }
                }
                bar_sync(kBarEmpty + b, kThreads);
                wy_norm(sm.o[b], zr, sm.nw, pw, pn, (size_t)(row0 + rb), L, h, lane);
                if (r - 1 == nruns && L.w17_q4) {
                    const int pad_end = min(row0 + ((n + 127) & ~127), L.w17_mpad);
                    const int k64 = h * 2 + (lane >> 4);
                    for (int rw = row0 + n + pw; rw < pad_end; rw += 4) {
                        reinterpret_cast<uint16_t*>(L.w17_q4)[(static_cast<int64_t>(k64) * L.w17_mpad + rw) * 16 +
                                                              (lane & 15)] = 0u;
                        if ((lane & 15) == 0)
                            reinterpret_cast<uint32_t*>(L.w17_s4)[static_cast<int64_t>(k64) * L.w17_mpad + rw] = 0u;
                    }
                }
                if (done) {   // every producer's r stores are before the barrier; published every kPublishRows rows
                    bar_sync(kBarProd, kProd);
                    if (tid == kCons + 96 && ((rb + pn) % kPublishRows == 0 || r - 1 == nruns))
                        st_release(done, r - 1 == nruns ? kRowsDone : (unsigned)(row0 + rb + pn));
                }
            }
            if (r >= nruns) continue;
            const int rs = r * kRun;
            if (pw < 3) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int u = 2 * r + half;
                    issue(u + 2);
                    cp_wait<2>();   // tile u has landed (this lane reads only what it copied itself)
                    float4 x[kTile];
#pragma unroll
                    for (int k = 0; k < kTile; ++k) {
                        if constexpr (IN16) {
                            const uint2 u2 = *reinterpret_cast<const uint2*>(
                                reinterpret_cast<const uint16_t*>(&sm.raw[u % wy::kNR][pw][k][0]) + lane * 4);
                            x[k] = make_float4(__uint_as_float(u2.x << 16), __uint_as_float(u2.x & 0xFFFF0000u),
                                               __uint_as_float(u2.y << 16), __uint_as_float(u2.y & 0xFFFF0000u));
                        } else {
                            x[k] = *reinterpret_cast<const float4*>(&sm.raw[u % wy::kNR][pw][k][lane * 4]);
                        }
                    }
                    // rows past the end compute garbage that is never stored (zeros are); only the last run has them
                    float y[kTile][4], inv[kTile];
                    conv_silu_n(cw, hh, x, y);
                    if (pw < 2) l2_inv_n(y, inv);
#pragma unroll
                    for (int k = 0; k < kTile; ++k) {
                        const int t = kTile * half + k;
                        const bool ok = rs + t < n;
                        float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f);
                        if (ok) o4 = pw == 0 ? q_scaled(y[k], inv[k]) : pw == 1 ? k_normed(y[k], inv[k]) : make_float4(y[k][0], y[k][1], y[k][2], y[k][3]);
                        if (pw == 2) *reinterpret_cast<float4*>(&sm.v[b][t][lane * 4]) = o4;
                        else *reinterpret_cast<uint2*>(pw == 0 ? &sm.qh[b][t][lane * 4] : &sm.kh[b][t][lane * 4]) =
                                 make_uint2(h2(o4.x, o4.y), h2(o4.z, o4.w));
                    }
                    hh[0] = x[kTile - 3], hh[1] = x[kTile - 2], hh[2] = x[kTile - 1];
                }
            } else {
                // gates of row `lane`; padded rows dec = 1, beta = 0
                float dec = 1.f, beta = 0.f;
                if (lane < kRun && rs + lane < n) gates(gb, ga, dtb, alog, dec, beta);
                const int nx = rs + kRun + lane;
                gb = ga = 0.f;
                if (lane < kRun && nx < n) gb = L.b[(size_t)(row0 + nx) * L.ld_b + h], ga = L.a[(size_t)(row0 + nx) * L.ld_a + h];
                // lane t: P[t][s] = dec_{s+1} .. dec_t, built from s = t down (products, never quotients: spec 02 4.4)
                float pr[kRun];
                pr[kRun - 1] = lane < kRun - 1 ? 0.f : 1.f;
#pragma unroll
                for (int s = kRun - 2; s >= 0; --s) {
                    const float dn = __shfl_sync(0xffffffffu, dec, s + 1);
                    pr[s] = s > lane ? 0.f : s == lane ? 1.f : __fmul_rn(pr[s + 1], dn);
                }
                const float G = __fmul_rn(pr[0], __shfl_sync(0xffffffffu, dec, 0));
                if (lane < kRun) {
#pragma unroll
                    for (int s = 0; s < kRun; s += 4)
                        *reinterpret_cast<float4*>(&sm.p[b][lane][s]) = make_float4(pr[s], pr[s + 1], pr[s + 2], pr[s + 3]);
                    sm.g[b][lane] = G;
                    sm.beta[b][lane] = beta;
                }
            }
            bar_sync(kBarProd, kProd);   // q, k, P, beta of run r are in stage b
            if (pw == 0) wy_make_m(sm, b, lane);
            else if (pw == 1) wy_make_t(sm, b, lane);
            bar_arrive(kBarFull + b, kThreads);
        }
    }
    // hist as chunk(): both CTAs of the cluster have read theirs; shift the channels this CTA owns (v of head h, q or k
    // of key head kh), the snapshot's hist first
    cluster_wait();
    const int cqk = (h & 1) ? 2048 + kh * kDim : kh * kDim;
    if (snap > 0 && snap <= n) {
        float* sh = L.snap + hist_off(L.s16);
        if constexpr (IN16) {
            hist_snap16(hist, sh, L.m16, L.ld_m16, row0, snap, 4096 + h * kDim, 4096 + (h + 1) * kDim, tid, kThreads);
            hist_snap16(hist, sh, L.m16, L.ld_m16, row0, snap, cqk, cqk + kDim, tid, kThreads);
        } else {
            hist_snap(hist, sh, L.m, L.ld_m, row0, snap, 4096 + h * kDim, 4096 + (h + 1) * kDim, tid, kThreads);
            hist_snap(hist, sh, L.m, L.ld_m, row0, snap, cqk, cqk + kDim, tid, kThreads);
        }
    }
    if constexpr (IN16) {
        hist_shift16(hist, L.m16, L.ld_m16, row0, n, 4096 + h * kDim, 4096 + (h + 1) * kDim, tid, kThreads);
        hist_shift16(hist, L.m16, L.ld_m16, row0, n, cqk, cqk + kDim, tid, kThreads);
    } else {
        hist_shift(hist, L.m, L.ld_m, row0, n, 4096 + h * kDim, 4096 + (h + 1) * kDim, tid, kThreads);
        hist_shift(hist, L.m, L.ld_m, row0, n, cqk, cqk + kDim, tid, kThreads);
    }
}

cudaError_t launch(const void* f, dim3 grid, dim3 block, const Layer& L, cudaStream_t s, bool pdl, int cluster = 1,
                   size_t smem = 0) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = s;
    cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute at[2];
    int na = 0;
    if (pdl) {
        at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[na].val.programmaticStreamSerializationAllowed = 1;
        ++na;
    }
    if (cluster > 1) {
        at[na].id = cudaLaunchAttributeClusterDimension;
        at[na].val.clusterDim.x = cluster;
        at[na].val.clusterDim.y = 1;
        at[na].val.clusterDim.z = 1;
        ++na;
    }
    cfg.attrs = na ? at : nullptr;
    cfg.numAttrs = na;
    Layer copy = L;
    void* args[] = {&copy};
    return cudaLaunchKernelExC(&cfg, f, args);
}

}   // namespace

cudaError_t prep(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    if (rows_cap <= 0) return cudaSuccess;
    if (L.ready) return cudaErrorInvalidValue;   // only prep_wide raises the handoff flags (the window would wait)
    return launch((const void*)prep_kernel, dim3(8, rows_cap), dim3(256), L, s, pdl);
}

// 32 CTAs of 4 warps (128 warps: two runs of 4 rows at a time per channel group, each warp every second run). Measured
// against the other shapes (README "Wide prep"): CTAs of 4 warps beat 8 warps on the same 128 warps by ~25 us per
// layer at 128 rows with 128 replayed; 32 CTAs leave the window the rest of the SMs.
cudaError_t prep_wide(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    constexpr int P = 4, RR = 4, NW = 4, kCtas = 32;
    static_assert(kCtas * NW % 64 == 0);   // whole runs: every warp of a group steps by the same run count
    if (rows_cap <= 0) return cudaSuccess;
    if (L.max_slots > 32) return cudaErrorInvalidValue;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(std::min((rows_cap + RR - 1) / RR * (64 / NW), kCtas));
    cfg.blockDim = dim3(NW * 32);
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = pdl ? at : nullptr;
    cfg.numAttrs = pdl ? 1 : 0;
    Layer copy = L;
    int rows = rows_cap;
    void* args[] = {&copy, &rows};
    return cudaLaunchKernelExC(&cfg, (const void*)prep_wide_kernel<P, RR, NW>, args);
}

cudaError_t window(const Layer& L, cudaStream_t s, bool pdl) {
    return launch((const void*)scan_kernel<kWindowMode>, dim3(kHeads, L.max_slots), dim3(kThreads), L, s, pdl);
}

cudaError_t commit(const Layer& L, cudaStream_t s, bool pdl) {
    return launch((const void*)scan_kernel<kCommitMode>, dim3(kHeads, L.max_slots), dim3(kThreads), L, s, pdl);
}

cudaError_t chunk(const Layer& L, cudaStream_t s, bool pdl) {
    return launch((const void*)scan_kernel<kChunkMode>, dim3(kHeads, L.max_slots), dim3(kThreads), L, s, pdl, 2);
}

cudaError_t chunk_wy(const Layer& L, cudaStream_t s, bool pdl) {
    const void* kernels[] = {(const void*)wy_kernel<false>, (const void*)wy_kernel<true>};
    static const cudaError_t set = [&] {
        for (const void* f : kernels) {
            const cudaError_t e = cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(wy::Smem));
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }();
    if (set != cudaSuccess) return set;
    if (!!L.m16 != !!L.z16) return cudaErrorInvalidValue;
    return launch(kernels[L.m16 != nullptr], dim3(kHeads, L.max_slots), dim3(kThreads), L, s, pdl, 2, sizeof(wy::Smem));
}

int threads_per_column() { return 8; }

}   // namespace fp4::gdn
