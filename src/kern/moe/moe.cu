// moe.cu - the MoE block as six PDL kernels on prod_core.cuh: router (+ shared gate), top-8 and grouping, shared
// gate+up, routed gate+up, routed down, shared down + combine. Per-row arithmetic is fixed (design A4): every
// product is canonical (A1), the activations are rounded once at the mma input, the combine is in rank order.
#include "src/kern/moe/moe.h"
#include "src/kern/prod/k8.h"
#include "src/kern/prod/k8_core.cuh"
#include "src/kern/prod/prod.h"
#include "src/kern/prod/prod_core.cuh"
#include "src/kern/prod/tile_core.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace fp4::kern {
namespace {

using namespace prodcore;

constexpr int kRouterRows = kMoeExperts + 1;   // 256 router rows, then the shared gate vector as row 256

__device__ __forceinline__ float silu(float z) { return z / (1.0f + expf(-z)); }
__device__ __forceinline__ float sigmoid(float z) { return 1.0f / (1.0f + expf(-z)); }
__device__ __forceinline__ uint16_t to_f16(float v) { return __half_as_ushort(__float2half_rn(v)); }
__device__ __forceinline__ uint16_t to_bf16(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }

// Live row count: ncap, or min(ncap, *n_live) after the wait. sl: the call's 32-row slices (moe() of up to
// kMoeMidRows rows; the products take 32 rows): a dense stage's item i is tile i % T of slice i / T (T tiles), so the
// CTA that reads a tile for slice 0 reads it again for slice 1 from L2 (README "33-64 rows").
struct Rows {
    const int* n_live;
    int n;
    int sl = 1;
    __device__ void ready() {
        if (n_live) n = min(n, *n_live);
    }
    __device__ int srows(int q) const { return min(n - kMoeMaxRows * q, kMoeMaxRows); }   // <= 0: an empty slice
    // row of column c of an item of slice q, or -1 when the slice has no such row
    __device__ int row_of(int q, int c) const { return c < srows(q) ? kMoeMaxRows * q + c : -1; }
};

// The routed experts' y (MoeLayer::yfmt): f32, or (stage 2 moe_y) rounded once, RN, to f16 when stored and read back
// exactly. Element i of the buffer y.
__device__ __forceinline__ void y_store(void* y, size_t i, int yf, float v) {
    if (yf == kMoeYf16) static_cast<uint16_t*>(y)[i] = to_f16(v);
    else static_cast<float*>(y)[i] = v;
}
__device__ __forceinline__ float y_val(const float* y, size_t i) { return y[i]; }
__device__ __forceinline__ float y_val(const __half* y, size_t i) { return __half2float(y[i]); }

// Step 7 for row c, output `row`: out = sum_r w_r y_r in rank order (FMA chain) + sigmoid(z) s. y is per (row, rank)
// pair: y[(8 c + r) * 2048 + row]. Shared by the decode and the prompt kernels.
template <class T>
__device__ __forceinline__ float combine_t(const float* lg, const float* wts, const T* y, int c, int row, float s) {
    const float* wr = wts + static_cast<size_t>(c) * kMoeTopK;
    const T* yr = y + static_cast<size_t>(c) * kMoeTopK * kMoeHidden + row;
    float acc = wr[0] * y_val(yr, 0);
#pragma unroll
    for (int k = 1; k < kMoeTopK; ++k) acc = __fmaf_rn(wr[k], y_val(yr, static_cast<size_t>(k) * kMoeHidden), acc);
    return __fmaf_rn(sigmoid(lg[static_cast<size_t>(c) * kMoeLogitsLd + kMoeExperts]), s, acc);
}
__device__ __forceinline__ float combine_out(const float* lg, const float* wts, const void* y, int yf, int c, int row,
                                             float s) {
    if (yf == kMoeYf16) return combine_t(lg, wts, static_cast<const __half*>(y), c, row, s);
    return combine_t(lg, wts, static_cast<const float*>(y), c, row, s);
}

// An expert tile's weights: K3 scales, or (SC5, MoeLayer::sc5) its sc5 codes and the matrix's escape table.
template <bool SC5>
__device__ __forceinline__ TileRef expert_tile(const uint8_t* codes, const uint8_t* scales, const uint8_t* ovf, size_t e,
                                               size_t code_bytes, size_t scale_bytes, size_t sc5_bytes, int K, int tile) {
    if constexpr (SC5)
        return {codes + e * code_bytes + static_cast<size_t>(tile) * (K >> 6) * 512,
                scales + e * sc5_bytes + static_cast<size_t>(tile) * sc5::tile_bytes(K), 16, ovf};
    else
        return tile_nvfp4(codes + e * code_bytes, scales + e * scale_bytes, K, tile);
}

#include "src/kern/moe/moe_a8.cuh"

// The routed experts' input: x rounded once to f16 (RN, as ldx8 rounds f32 rows at the mma input, so the products'
// bits do not change), written by the shared gate+up kernel after its PDL wait (thread i of the grid: 8 values per
// step), read by the routed gate+up kernel, which waits for that kernel. Half the bytes of the f32 rows per pass.
// Stage 2 moe_a8: xq set = also x as MXFP8 rows (moe_a8.cuh quant_x8, from the f16 values; whole warps run the loop).
struct XHalf {
    uint16_t* xh;   // [n][kMoeHidden]
    uint8_t* xq = nullptr;   // [n][2048] lane order, then xs = [n][64] UE8M0
    uint8_t* xs = nullptr;
    int vblock = -1, vgrid = -1;   // this CTA's place among the CTAs of the stage (start_kernel), default the grid's
    __device__ void write(const float* x, int ldx, int n) const {
        const int per = kMoeHidden / 8;
        const int b = vblock < 0 ? static_cast<int>(blockIdx.x) : vblock, g = vgrid < 0 ? static_cast<int>(gridDim.x) : vgrid;
        for (int i = b * blockDim.x + threadIdx.x; i < n * per; i += g * blockDim.x) {
            const int r = i / per, c = (i - r * per) * 8;
            uint32_t w[4];
            ldx8<kNVFP4>(x + static_cast<size_t>(r) * ldx + c, w);
            *reinterpret_cast<uint4*>(xh + static_cast<size_t>(r) * kMoeHidden + c) = make_uint4(w[0], w[1], w[2], w[3]);
            if (xq) a8::quant_x8(w, static_cast<size_t>(r), c >> 3, xq, xs);
        }
    }
};

// 1. Router: l = Wr x for the 256 experts and z = wsg . x as a 17th tile of one row (both BF16, canonical).
struct RouterP : Rows {
    static constexpr bool kStaticWeights = true;
    static constexpr bool kOwnSm = true;
    const uint8_t* wr;
    const uint8_t* wg;
    const float* x;
    int ldx;
    float* lg;
    static constexpr int T = 17;
    __device__ int items() const { return T * sl; }
    __device__ int ncols(int i) const { return srows(i / T); }
    __device__ TileRef tile(int i) const {
        i %= T;
        return i < 16 ? tile_bf16(wr, kMoeExperts, kMoeHidden, i) : TileRef{wg, nullptr, 1};
    }
    __device__ const float* xrow(int i, int c) const {
        const int rw = row_of(i / T, c);
        return rw >= 0 ? x + static_cast<size_t>(rw) * ldx : nullptr;
    }
    __device__ void store(int i, int c, int r, float a, float b) const {
        const int rw = row_of(i / T, c);
        if (rw < 0) return;
        float* o = lg + rw * kMoeLogitsLd;
        const int row = 16 * (i % T) + r;
        if (row < kRouterRows) o[row] = a;
        if (row + 8 < kRouterRows) o[row + 8] = b;
    }
};

// 3. Shared expert gate+up (rows interleaved in groups of 8): hs = bf16(silu(g) * u), the mma input of its down.
// (Items, columns and rows as RouterP: 64 tiles per slice.)
struct SharedGuP : Rows, XHalf {
    static constexpr bool kStaticWeights = true;
    static constexpr bool kOwnSm = true;
    const uint8_t* w;
    const float* x;
    int ldx;
    uint16_t* hs;
    __device__ void ready() {
        Rows::ready();
        write(x, ldx, n);
    }
    __device__ int items() const { return 64 * sl; }
    __device__ int ncols(int i) const { return srows(i >> 6); }
    __device__ TileRef tile(int i) const { return tile_bf16(w, 1024, kMoeHidden, i & 63); }
    __device__ const float* xrow(int i, int c) const {
        const int rw = row_of(i >> 6, c);
        return rw >= 0 ? x + static_cast<size_t>(rw) * ldx : nullptr;
    }
    __device__ void store(int i, int c, int r, float gv, float uv) const {
        const int rw = row_of(i >> 6, c);
        if (rw >= 0) hs[rw * kMoeInner + 8 * (i & 63) + r] = to_bf16(silu(gv) * uv);
    }
};

// Routed experts: the jobs come from the previous kernels, so nothing is read before the wait.
struct Jobs {
    const MoeJob* jobs;
    const int* njobs;
    int nj;
    __device__ void ready() { nj = *njobs; }
};

// 4. Routed gate+up: h = f16(silu(c g) * (c u)), c = weight_scale_2 of gate (== up).
template <bool SC5>
struct ExpertGuPT : Jobs {
    static constexpr bool kStaticWeights = false;
    static constexpr bool kSc5 = SC5;
    const uint8_t* codes;
    const uint8_t* scales;
    const uint8_t* ovf;
    const float* scale2;
    const uint16_t* xh;   // XHalf::xh
    uint16_t* h;
    __device__ int items() const { return nj * 64; }
    __device__ int ncols(int i) const { return jobs[i >> 6].n; }
    __device__ TileRef tile(int i) const {
        return expert_tile<SC5>(codes, scales, ovf, static_cast<size_t>(jobs[i >> 6].expert), kMoeGuCodeBytes,
                                kMoeGuScaleBytes, kMoeGuSc5Bytes, kMoeHidden, i & 63);
    }
    __device__ const uint16_t* xrow(int i, int c) const {
        const MoeJob& j = jobs[i >> 6];
        return c < j.n ? xh + static_cast<size_t>(j.pair[c] >> 3) * kMoeHidden : nullptr;
    }
    __device__ void store(int i, int c, int r, float gv, float uv) const {
        const MoeJob& j = jobs[i >> 6];
        if (c >= j.n) return;
        const float s = scale2[j.expert];
        h[static_cast<size_t>(j.pair[c]) * kMoeInner + 8 * (i & 63) + r] = to_f16(silu(s * gv) * (s * uv));
    }
};

// 5. Routed down: y = c_d * (Wd h), one output row per (row, rank) pair.
template <bool SC5>
struct ExpertDnPT : Jobs {
    static constexpr bool kStaticWeights = false;
    static constexpr bool kSc5 = SC5;
    const uint8_t* codes;
    const uint8_t* scales;
    const uint8_t* ovf;
    const float* scale2;
    const uint16_t* h;
    void* y;
    int yf;
    __device__ int items() const { return nj * 128; }
    __device__ int ncols(int i) const { return jobs[i >> 7].n; }
    __device__ TileRef tile(int i) const {
        return expert_tile<SC5>(codes, scales, ovf, static_cast<size_t>(jobs[i >> 7].expert), kMoeDnCodeBytes,
                                kMoeDnScaleBytes, kMoeDnSc5Bytes, kMoeInner, i & 127);
    }
    __device__ const uint16_t* xrow(int i, int c) const {
        const MoeJob& j = jobs[i >> 7];
        return c < j.n ? h + static_cast<size_t>(j.pair[c]) * kMoeInner : nullptr;
    }
    __device__ void store(int i, int c, int r, float a, float b) const {
        const MoeJob& j = jobs[i >> 7];
        if (c >= j.n) return;
        const float s = scale2[j.expert];
        const size_t o = static_cast<size_t>(j.pair[c]) * kMoeHidden + 16 * (i & 127) + r;
        y_store(y, o, yf, s * a);
        y_store(y, o + 8, yf, s * b);
    }
};

// 6. Shared down + combine: out = sum_r w_r y_r (rank order, FMA) + sigmoid(z) s.
struct SharedDnP : Rows {
    static constexpr bool kStaticWeights = true;
    const uint8_t* w;
    const uint16_t* hs;
    const float* lg;
    const float* wts;
    const void* y;
    int yf;
    float* out;
    int ldo;
    __device__ int items() const { return 128 * sl; }
    __device__ int ncols(int i) const { return srows(i >> 7); }
    __device__ TileRef tile(int i) const { return tile_bf16(w, kMoeHidden, kMoeInner, i & 127); }
    __device__ const uint16_t* xrow(int i, int c) const {
        const int rw = row_of(i >> 7, c);
        return rw >= 0 ? hs + rw * kMoeInner : nullptr;
    }
    __device__ float combine(int c, int row, float s) const { return combine_out(lg, wts, y, yf, c, row, s); }
    __device__ void store(int i, int c, int r, float a, float b) const {
        const int rw = row_of(i >> 7, c);
        if (rw < 0) return;
        const int row = 16 * (i & 127) + r;
        out[static_cast<size_t>(rw) * ldo + row] = combine(rw, row, a);
        out[static_cast<size_t>(rw) * ldo + row + 8] = combine(rw, row + 8, b);
    }
};

// 3 and 6 with the shared expert as K8 (stage 2, MoeLayer::sh_gu8 / sh_dn8): k8_core.cuh's loop gives the raw sums
// of K0 on the exactly decoded int8 weights (same K-plan); the row scale multiplies each finished sum once.
struct SharedGu8P : Rows, XHalf {
    static constexpr bool kStaticWeights = true;
    static constexpr bool kOwnSm = true;
    const uint8_t* w;
    const float* scale;
    const float* x;
    int ldx;
    uint16_t* hs;
    __device__ void ready() {
        Rows::ready();
        write(x, ldx, n);
    }
    __device__ int items() const { return 64 * sl; }
    __device__ int ncols(int i) const { return srows(i >> 6); }
    __device__ const uint8_t* tile(int i) const { return w + static_cast<size_t>(i & 63) * (kMoeHidden / 64) * 1024; }
    __device__ const float* xrow(int i, int c) const {
        const int rw = row_of(i >> 6, c);
        return rw >= 0 ? x + static_cast<size_t>(rw) * ldx : nullptr;
    }
    __device__ void store(int i, int c, int r, float gv, float uv) const {
        const int rw = row_of(i >> 6, c), t = i & 63;
        if (rw >= 0) hs[rw * kMoeInner + 8 * t + r] = to_bf16(silu(scale[16 * t + r] * gv) * (scale[16 * t + r + 8] * uv));
    }
};

struct SharedDn8P : Rows {
    static constexpr bool kStaticWeights = true;
    const uint8_t* w;
    const float* scale;
    const uint16_t* hs;
    const float* lg;
    const float* wts;
    const void* y;
    int yf;
    float* out;
    int ldo;
    __device__ int items() const { return 128 * sl; }
    __device__ int ncols(int i) const { return srows(i >> 7); }
    __device__ const uint8_t* tile(int i) const { return w + static_cast<size_t>(i & 127) * (kMoeInner / 64) * 1024; }
    __device__ const uint16_t* xrow(int i, int c) const {
        const int rw = row_of(i >> 7, c);
        return rw >= 0 ? hs + rw * kMoeInner : nullptr;
    }
    __device__ void store(int i, int c, int r, float a, float b) const {
        const int rw = row_of(i >> 7, c);
        if (rw < 0) return;
        const int row = 16 * (i & 127) + r;
        out[static_cast<size_t>(rw) * ldo + row] = combine_out(lg, wts, y, yf, rw, row, scale[row] * a);
        out[static_cast<size_t>(rw) * ldo + row + 8] = combine_out(lg, wts, y, yf, rw, row + 8, scale[row + 8] * b);
    }
};

// 3 and 6 with the shared expert as NVFP4 (stage 2 dense_w4, MoeLayer::sh_gu4 / sh_dn4): prod_core's K3 loop (x rounded
// to f16 at the mma input, the rows XHalf writes; hs f16), weight_scale_2 in the stores as the routed experts' h and y.
__device__ __forceinline__ uint16_t shared_h4(float gv, float uv, float s2) { return to_f16(silu(s2 * gv) * (s2 * uv)); }
struct SharedGu4P : Rows, XHalf {
    static constexpr bool kStaticWeights = true;
    static constexpr bool kOwnSm = true;
    const uint8_t* w;
    const uint8_t* s;
    float scale2;
    const float* x;
    int ldx;
    uint16_t* hs;
    __device__ void ready() {
        Rows::ready();
        write(x, ldx, n);
    }
    __device__ int items() const { return 64 * sl; }
    __device__ int ncols(int i) const { return srows(i >> 6); }
    __device__ TileRef tile(int i) const { return tile_nvfp4(w, s, kMoeHidden, i & 63); }
    __device__ const float* xrow(int i, int c) const {
        const int rw = row_of(i >> 6, c);
        return rw >= 0 ? x + static_cast<size_t>(rw) * ldx : nullptr;
    }
    __device__ void store(int i, int c, int r, float gv, float uv) const {
        const int rw = row_of(i >> 6, c);
        if (rw >= 0) hs[rw * kMoeInner + 8 * (i & 63) + r] = shared_h4(gv, uv, scale2);
    }
};

struct SharedDn4P : Rows {
    static constexpr bool kStaticWeights = true;
    const uint8_t* w;
    const uint8_t* s;
    float scale2;
    const uint16_t* hs;
    const float* lg;
    const float* wts;
    const void* y;
    int yf;
    float* out;
    int ldo;
    __device__ int items() const { return 128 * sl; }
    __device__ int ncols(int i) const { return srows(i >> 7); }
    __device__ TileRef tile(int i) const { return tile_nvfp4(w, s, kMoeInner, i & 127); }
    __device__ const uint16_t* xrow(int i, int c) const {
        const int rw = row_of(i >> 7, c);
        return rw >= 0 ? hs + rw * kMoeInner : nullptr;
    }
    __device__ void store(int i, int c, int r, float a, float b) const {
        const int rw = row_of(i >> 7, c);
        if (rw < 0) return;
        const int row = 16 * (i & 127) + r;
        out[static_cast<size_t>(rw) * ldo + row] = combine_out(lg, wts, y, yf, rw, row, scale2 * a);
        out[static_cast<size_t>(rw) * ldo + row + 8] = combine_out(lg, wts, y, yf, rw, row + 8, scale2 * b);
    }
};

// RB = groups per CTA (8 warps / chains): constant barrier ids, so several CTAs fit on an SM (prodcore::group_bar).
template <int FMT, int NT, int G, class XT, int RB, class P>
__global__ void __launch_bounds__(256) prod_kernel(P p, int K, int chains) {
    extern __shared__ float sm[];
    run<FMT, NT, G, XT, RB>(p, K, chains, sm);
}

template <int NT, int G, int RB, class P>
__global__ void __launch_bounds__(256) k8_kernel(P p, int K, int chains) {
    extern __shared__ float sm[];
    k8core::run<NT, G, uint16_t, RB>(p, K, chains, sm);
}

// Policies with kOwnSm keep the register barrier id (all 16 barriers reserved), so one CTA per SM. The router and the
// shared gate+up run side by side at the start of a call: with several CTAs per SM the router's x loads wait behind
// the shared expert's weight prefetch, and its 17 CTAs are on the critical path (nsys, interleaved runs).
template <class P>
constexpr bool own_sm() {
    if constexpr (requires { P::kOwnSm; }) return P::kOwnSm;
    else return false;
}

// f(integral_constant<int, groups>) for the group counts of 8-warp CTAs: 8 / chains.
template <class F>
cudaError_t by_groups(int groups, F&& f) {
    switch (groups) {
    case 1: return f(std::integral_constant<int, 1>{});
    case 2: return f(std::integral_constant<int, 2>{});
    case 4: return f(std::integral_constant<int, 4>{});
    case 8: return f(std::integral_constant<int, 8>{});
    default: return cudaErrorInvalidValue;
    }
}

// Steps 2-4 of the README for one row, by one warp: softmax over the 256 router logits l (f32, fixed sum tree), the
// 8 largest probabilities (ties to the lower expert) or the forced experts (MoeLayer::force), weights v_r / (v_0 +
// ... + v_7) summed in rank order. Lane r < 8 gets expert e and weight w of rank r. Shared by the decode top-k
// kernel and the prompt path, so a row routes the same in both.
// CG: the logits come from other CTAs of the same launch (start_kernel): read them from L2 (ld.global.cg).
template <bool CG = false, bool Restricted = false>
__device__ __forceinline__ void route_row(const float* l, int lane, const int* frow, int& e_out, float& w_out,
                                          const int* keep = nullptr) {
    float p[8];
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + 32 * i;
        p[i] = CG ? __ldcg(l + e) : l[e];
        if constexpr (Restricted)
            if (!keep[e]) p[i] = -INFINITY;
        m = fmaxf(m, p[i]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = expf(p[i] - m), s += p[i];
    // butterfly: every lane ends with the same bits ((a + b) == (b + a) at each level)
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = p[i] / s;
    unsigned taken = 0;
    float v[kMoeTopK];
    int e[kMoeTopK];
    const bool forced = frow && frow[0] >= 0;   // debug input (MoeLayer::force)
    for (int k = 0; forced && k < kMoeTopK; ++k) {
        const int fe = frow[k] & (kMoeExperts - 1);
        float pv = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i == (fe >> 5)) pv = p[i];
        v[k] = __shfl_sync(0xffffffffu, pv, fe & 31), e[k] = fe;
    }
    for (int k = 0; !forced && k < kMoeTopK; ++k) {
        float bv = -1.f;
        int be = 1 << 30;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (!(taken >> i & 1) && p[i] > bv && (!Restricted || keep[lane + 32 * i]))
                bv = p[i], be = lane + 32 * i;   // ascending e within a lane
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ov > bv || (ov == bv && oe < be)) bv = ov, be = oe;
        }
        if ((be & 31) == lane) taken |= 1u << (be >> 5);
        v[k] = bv, e[k] = be;
    }
    float sum = v[0];
#pragma unroll
    for (int k = 1; k < kMoeTopK; ++k) sum += v[k];
    float vk = v[0];
    int ek = e[0];
#pragma unroll
    for (int k = 1; k < kMoeTopK; ++k)
        if (lane == k) vk = v[k], ek = e[k];
    e_out = ek;
    w_out = vk / sum;
    if constexpr (Restricted) {
        // Close the rank-ordered FP32 sum exactly, including underflow ties.
        float prefix = 0.f;
#pragma unroll
        for (int k = 0; k < kMoeTopK - 1; ++k) {
            const float part = fminf(v[k] / sum, 1.f - prefix);
            if (lane == k) w_out = part;
            prefix += part;
        }
        if (lane == kMoeTopK - 1) w_out = 1.f - prefix;
    }
}

// One warp owns one row at a time. Its eight distinct experts can update
// independent counters without atomics. Reduce the eight banks in warp order
// so equal votes break by expert ID even on replay of a captured graph.
struct CapScratch {
    float partial[8][kMoeExperts];
    float score[kMoeExperts];
    int keep[kMoeExperts];
};
__device__ __noinline__ void cap_rows(const float* lg, int n, int* ids, float* wts, int* local, uint8_t* route,
                                      int ld, const MoeAnchors* slots, int budget, CapScratch& tmp) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = 0; i < 8; ++i) tmp.partial[i][t] = -1.f;
    __syncthreads();
    auto anchor = [&](int r) { return (slots->bits[r >> 5] >> (r & 31)) & 1u; };
    for (int r = warp; r < n; r += 8) {
        if (lane < 8) {
            const int p = 8 * r + lane;
            float& v = tmp.partial[warp][ids[p]];
            // Use the actual Top-8 mixture probabilities. One slot has at most
            // one unit of draft vote, irrespective of its speculative width.
            v = fmaxf(v, 0.f) + (anchor(r) ? 1.e6f : wts[p] / slots->width[r]);
        }
        __syncwarp();
    }
    __syncthreads();
    // Zero is a valid vote if a softmax tail underflows. Distinguish a
    // zero-weight selection from an expert outside the original union.
    float score = -1.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = tmp.partial[i][t];
        if (v >= 0.f) score = fmaxf(score, 0.f) + v;
    }
    tmp.score[t] = score;
    if (__syncthreads_count(score >= 0.f) <= budget) return;
    // All anchor experts survive, including when there are more than budget.
    int rank = 0;
#pragma unroll 8
    for (int e = 0; e < kMoeExperts; ++e)
        rank += tmp.score[e] > score || (tmp.score[e] == score && e < t);
    tmp.keep[t] = score >= 1.e6f || rank < budget;
    __syncthreads();
    for (int r = warp; r < n; r += 8) {
        if (anchor(r)) continue;   // never rewrite an anchor's original bits
        const int p = r * kMoeTopK + lane;
        int e;
        float w;
        route_row<true, true>(lg + r * kMoeLogitsLd, lane, nullptr, e, w, tmp.keep);
        if (lane < kMoeTopK) {
            ids[p] = e;
            wts[p] = w;
            if (local) local[p] = e;
            if (route) route[r * ld + lane] = static_cast<uint8_t>(e);
        }
    }
}

// 2. Top-8 and grouping, one CTA. Warp r < n: softmax over the 256 logits (f32, fixed sum tree), the 8 largest
// probabilities (ties to the lower expert), weights v_r / (v_0 + ... + v_7) summed in rank order. Then the (row, rank)
// pairs are grouped by expert into jobs of at most kMoeJobRows pairs: experts ascending, an expert's pairs ascending
// and cut into consecutive jobs. The thread of pair q (q < 256: thread q; R = 64: threads q and q - 256) finds its
// place among the pairs of its expert with __match_any_sync in its warp plus the counts of the pair warps before it
// (cw); thread e (expert) sums its count and takes its job slots by a scan over the experts.
// The body for a CTA of exactly 256 threads (warp w routes rows w, w + 8, ..; expert e = thread e), for calls of up to
// R rows (32 or kMoeMidRows): the last router CTA of start_kernel (logits read from L2, route_row CG).
template <int R, bool Cap>
__device__ __forceinline__ void topk_body(const float* lg, int n, int* idx, float* wts, MoeJob* jobs, int* njobs,
                                          int* nexp, const int* force, uint8_t* route, int route_ld,
                                          const MoeAnchors* anchors, int budget, float* scratch) {
    constexpr int kPairs = R * kMoeTopK, kPairWarps = kPairs / 32, kPer = kPairs / 256;   // pairs per thread: 1 or 2
    constexpr int kExpWarps = kMoeExperts / 32;
    static_assert(kPer >= 1 && kPairs % 256 == 0);
    __shared__ int sidx[kPairs];
    __shared__ alignas(16) uint8_t cw[kPairWarps][kMoeExperts];   // pairs of expert e in pair warp w (at most 32)
    __shared__ int sbase[kMoeExperts];            // first job of expert e
    __shared__ int wsum[kExpWarps], wexp[kExpWarps];
    const int t = threadIdx.x, lane = t & 31, r = t >> 5;
    for (int i = t; i < kPairWarps * kMoeExperts / 4; i += blockDim.x) reinterpret_cast<int*>(&cw[0][0])[i] = 0;
    const bool frozen = FP4_PROBE(::fp4::gpu::probe::kFreeze);
    for (int row = r; row < n; row += blockDim.x >> 5) {
        int ek;
        float wk;
        route_row<true>(lg + row * kMoeLogitsLd, lane, force ? force + row * kMoeTopK : nullptr, ek, wk);
        // bound probe "freeze" (src/gpu/probe.h; constant false outside probe builds): the experts of the last round
        // without a probe, so broken numbers upstream cannot change how many experts a round reads
        if (frozen && lane < kMoeTopK) {
            ek = route ? route[static_cast<size_t>(row) * route_ld + lane] : idx[row * kMoeTopK + lane];
            wk = 0.125f;
        }
        if (lane < kMoeTopK) {
            idx[row * kMoeTopK + lane] = ek;
            wts[row * kMoeTopK + lane] = wk;
            sidx[row * kMoeTopK + lane] = ek;
            // the route copy (MoeLayer::route): one byte more per (row, rank), nothing waits on it
            if (route && !frozen) route[static_cast<size_t>(row) * route_ld + lane] = static_cast<uint8_t>(ek);
        }
    }
    __syncthreads();
    if constexpr (Cap) {
        if (n * kMoeTopK > budget && anchors->bits[0] && !frozen && !force) {
            cap_rows(lg, n, idx, wts, sidx, route, route_ld, anchors, budget, *reinterpret_cast<CapScratch*>(scratch));
            __syncthreads();
        }
    }
    // pair q = t + 256 h (pair warp q / 32): its expert, the lanes of its warp with the same expert, their count
    bool live[kPer];
    int pe[kPer];
    unsigned same[kPer];
#pragma unroll
    for (int h = 0; h < kPer; ++h) {
        const int q = t + 256 * h;
        live[h] = t < 256 && q < n * kMoeTopK;
        pe[h] = live[h] ? sidx[q] : kMoeExperts + lane;   // dead lanes match nobody
        same[h] = 0;
        if (t < 256) {
            same[h] = __match_any_sync(0xffffffffu, pe[h]);
            if (live[h] && lane == __ffs(same[h]) - 1) cw[q >> 5][pe[h]] = static_cast<uint8_t>(__popc(same[h]));
        }
    }
    __syncthreads();
    // expert e = t: its pairs, its jobs, their first slot (exclusive scan over the experts)
    int cnt = 0, nj = 0;
    if (t < kMoeExperts) {
#pragma unroll
        for (int w = 0; w < kPairWarps; ++w) cnt += cw[w][t];
        nj = (cnt + kMoeJobRows - 1) / kMoeJobRows;
    }
    int inc = nj;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    const unsigned used = __ballot_sync(0xffffffffu, cnt > 0);
    if (t < kMoeExperts && lane == 31) wsum[r] = inc, wexp[r] = __popc(used);
    __syncthreads();
    if (t < kMoeExperts) {
        int base = inc - nj;
        for (int w = 0; w < r; ++w) base += wsum[w];
        sbase[t] = base;
        for (int k = 0; k < nj; ++k) {
            jobs[base + k].expert = t;
            jobs[base + k].n = min(kMoeJobRows, cnt - k * kMoeJobRows);
        }
        if (t == kMoeExperts - 1) {
            *njobs = base + nj;
            int ne = 0;
            for (int w = 0; w < kExpWarps; ++w) ne += wexp[w];
            *nexp = ne;
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < kPer; ++h) {
        if (!live[h]) continue;
        const int q = t + 256 * h, e = pe[h];
        int pos = __popc(same[h] & ((1u << lane) - 1));
        for (int w = 0; w < (q >> 5); ++w) pos += cw[w][e];
        jobs[sbase[e] + pos / kMoeJobRows].pair[pos % kMoeJobRows] = static_cast<uint16_t>(q);
    }
}

// The start of a decode MoE call in one launch: CTAs 0 .. rctas - 1 run the router's tiles (RouterP, as its own
// stage), the others the shared expert's gate+up tiles (SP: K8 or BF16, as its own stage), side by side instead of
// router -> top-k -> shared gate+up one after the other. The last router CTA to finish (counter cnt, back to 0 after
// it) routes every row with topk_body. Every tile keeps its stage's chains and tree, routing its route_row: same bits.
struct StartTopk {
    const int* n_live;
    int ncap;
    int* idx;
    float* wts;
    MoeJob* jobs;
    int* njobs;
    int* nexp;
    const int* force;
    unsigned* cnt;
    uint8_t* route;
    int route_ld;
    const MoeAnchors* anchors;
    int budget;
};
// SF: the shared stage's format (kSfBf16, kSfK8, kSfNvfp4: MoeLayer::sh_gu4, 4 steps per load). R: the call's most
// rows (32, or kMoeMidRows with two 32-row slices per tile: pr.sl = ps.sl = 2).
constexpr int kSfBf16 = 0, kSfK8 = 1, kSfNvfp4 = 2;
template <int NT, int GR, int GS, int SF, class SP, int R, bool Cap>
__global__ void __launch_bounds__(256) start_kernel(RouterP pr, SP ps, int K, int cr, int cs, int rctas, StartTopk tk) {
    extern __shared__ float sm[];
    if (static_cast<int>(blockIdx.x) >= rctas) {
        ps.vblock = blockIdx.x - rctas, ps.vgrid = gridDim.x - rctas;   // XHalf's share of x
        if constexpr (SF == kSfK8) k8core::run<NT, 2, float, kMaxWarps>(ps, K, cs, sm, ps.vblock, ps.vgrid);
        else if constexpr (SF == kSfNvfp4) run<kNVFP4, NT, 4, float, kMaxWarps>(ps, K, cs, sm, ps.vblock, ps.vgrid);
        else run<kBF16, NT, GS, float, kMaxWarps>(ps, K, cs, sm, ps.vblock, ps.vgrid);
        return;
    }
    run<kBF16, NT, GR, float, kMaxWarps>(pr, K, cr, sm, blockIdx.x, rctas);
    __shared__ bool last;
    __threadfence();   // this thread's logits before the count
    __syncthreads();
    if (threadIdx.x == 0) last = atomicInc(tk.cnt, rctas - 1) == static_cast<unsigned>(rctas - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    ptx::pdl_wait();   // (returned already in run: n_live is the previous kernels')
    topk_body<R, Cap>(pr.lg, tk.n_live ? min(tk.ncap, *tk.n_live) : tk.ncap, tk.idx, tk.wts, tk.jobs, tk.njobs, tk.nexp,
                      tk.force, tk.route, tk.route_ld, tk.anchors, tk.budget, sm);
}

struct Shape {
    int groups, G;
};
// Launch shape for a product stage: `chains` warps per tile; 4 warps per CTA up to 8 rows, 8 above (prod.cu).
// 8 warps per CTA for every n: with 4 (prod()'s choice up to 8 rows) the routed experts' CTAs are too short to keep
// the memory busy (kern_moe_tests speed, median of 3 runs: N=1 86.4 -> 82.2 us/layer, N=4 227 -> 211, N=8 376 -> 355).
// NVFP4 loads G = 4 steps per pass (not 8): fewer registers, two routed CTAs per SM with the constant barrier ids;
// 1.5-3 % faster up to 8 rows, within 2 % at 16-32 (kern_moe_tests speed, interleaved). Bits do not depend on G.
Shape shape(int chains, int K, bool nvfp4, int) {
    const int S = K / 64 / chains, warps = 8;
    return {chains >= warps ? 1 : warps / chains, nvfp4 ? 4 : (S % 2 == 0 ? 2 : 1)};
}

template <int FMT, class XT, class P>
cudaError_t stage(const P& p, int K, int chains, int items_max, int ncap, cudaStream_t st, bool pdl) {
    const Shape sh = shape(chains, K, FMT == kNVFP4, ncap);
    const int warps = chains * sh.groups;
    int grid = (items_max + sh.groups - 1) / sh.groups;
    if (grid > 768) grid = 768;   // dynamic item counts: a persistent grid loops instead of exiting CTAs
    const size_t smem = smem_bytes((ncap + 7) / 8, chains, warps);
    auto go = [&](auto nt_c, auto g_c) {
        constexpr int NT = decltype(nt_c)::value, G = decltype(g_c)::value;
        return by_groups(own_sm<P>() ? 8 : sh.groups, [&](auto r_c) {
            return launch(prod_kernel<FMT, NT, G, XT, decltype(r_c)::value, P>, grid, 32 * warps, smem, st, pdl, p, K, chains);
        });
    };
    auto by_g = [&](auto nt_c) {
        if constexpr (FMT == kNVFP4)
            return sh.G == 8 ? go(nt_c, std::integral_constant<int, 8>{}) : go(nt_c, std::integral_constant<int, 4>{});
        else
            return sh.G == 2 ? go(nt_c, std::integral_constant<int, 2>{}) : go(nt_c, std::integral_constant<int, 1>{});
    };
    switch ((ncap + 7) / 8) {
    case 1: return by_g(std::integral_constant<int, 1>{});
    case 2: return by_g(std::integral_constant<int, 2>{});
    case 3: return by_g(std::integral_constant<int, 3>{});
    default: return by_g(std::integral_constant<int, 4>{});
    }
}

// A K8 stage on bf16 rows: 8 warps per CTA and 2 steps per load (k8.cu's measured default shape).
template <class P>
cudaError_t stage8(const P& p, int K, int chains, int items, int ncap, cudaStream_t st, bool pdl) {
    const int groups = chains >= 8 ? 1 : 8 / chains, warps = chains * groups;
    if ((K / 64 / chains) % 2) return cudaErrorInvalidValue;
    const int grid = (items + groups - 1) / groups;
    const size_t smem = smem_bytes((ncap + 7) / 8, chains, warps);
    auto go = [&](auto nt_c) {
        constexpr int NT = decltype(nt_c)::value;
        return by_groups(own_sm<P>() ? 8 : groups, [&](auto r_c) {
            return launch(k8_kernel<NT, 2, decltype(r_c)::value, P>, grid, 32 * warps, smem, st, pdl, p, K, chains);
        });
    };
    switch ((ncap + 7) / 8) {
    case 1: return go(std::integral_constant<int, 1>{});
    case 2: return go(std::integral_constant<int, 2>{});
    case 3: return go(std::integral_constant<int, 3>{});
    default: return go(std::integral_constant<int, 4>{});
    }
}


// Router, top-k and the shared gate+up in one launch (start_kernel): the grids of the router stage and the shared
// stage side by side, each CTA with the launch shape of its own stage (8 warps, one CTA per SM).
template <int SF, class SP>
cudaError_t start(const RouterP& pr, const SP& ps, int cr, int cs, int ncap, const StartTopk& tk, cudaStream_t st,
                  bool pdl) {
    // RB = kMaxWarps (one CTA per SM), as their own stages; a constant barrier id (CTAs sharing SMs) was slower
    static_assert(own_sm<RouterP>() && own_sm<SP>());
    constexpr int K = kMoeHidden;
    const Shape shr = shape(cr, K, false, ncap);
    const int sg = cs >= 8 ? 1 : 8 / cs;
    const Shape shs = SF == kSfK8 ? Shape{sg, 2} : SF == kSfNvfp4 ? Shape{sg, 4} : shape(cs, K, false, ncap);
    if (cr * shr.groups != 8 || cs * shs.groups != 8 || (SF == kSfK8 && (K / 64 / cs) % 2) ||
        (SF == kSfNvfp4 && (K / 64 / cs) % 4))
        return cudaErrorInvalidValue;
    // (a call of up to kMoeMidRows rows: the same CTAs, each running its tile for both 32-row slices, pr.sl = ps.sl = 2)
    const int rctas = (17 + shr.groups - 1) / shr.groups, sctas = (64 + shs.groups - 1) / shs.groups;
    const int nt = (std::min(ncap, kMoeMaxRows) + 7) / 8;
    size_t smem = std::max(smem_bytes(nt, cr, 8), smem_bytes(nt, cs, 8));
    if (tk.anchors) smem = std::max(smem, sizeof(CapScratch));
    auto go = [&](auto nt_c, auto gr_c, auto gs_c) {
        constexpr int NT = decltype(nt_c)::value, GR = decltype(gr_c)::value, GS = decltype(gs_c)::value;
        // A runtime guard inside the kernel makes even uncapped routing spill to local memory.
        auto rows = [&]<int R>() {
            auto kernel = tk.anchors ? start_kernel<NT, GR, GS, SF, SP, R, true>
                                     : start_kernel<NT, GR, GS, SF, SP, R, false>;
            return launch(kernel, rctas + sctas, 256, smem, st, pdl, pr, ps, K, cr, cs, rctas, tk);
        };
        if constexpr (NT == 4)
            if (ncap > kMoeMaxRows) return rows.template operator()<kMoeMidRows>();
        return rows.template operator()<kMoeMaxRows>();
    };
    using I1 = std::integral_constant<int, 1>;
    using I2 = std::integral_constant<int, 2>;
    auto by_g = [&](auto nt_c) {
        if (shr.G == 2) return shs.G == 2 ? go(nt_c, I2{}, I2{}) : go(nt_c, I2{}, I1{});
        return shs.G == 2 ? go(nt_c, I1{}, I2{}) : go(nt_c, I1{}, I1{});
    };
    switch (nt) {
    case 1: return by_g(std::integral_constant<int, 1>{});
    case 2: return by_g(std::integral_constant<int, 2>{});
    case 3: return by_g(std::integral_constant<int, 3>{});
    default: return by_g(std::integral_constant<int, 4>{});
    }
}

// ------------------------------------------------------------------------------------------ prompt chunks (tiles)
// The same block for many rows: the products run as tensor-core tiles (src/kern/prod/tile_core.cuh) whose every
// value has the bits of the decode product; routing, h, y and the combine use the same device functions as above.

using tilecore::Job;
constexpr int kTileBN = 128;   // activation columns per dense tile job (2 x 4 warps of 32 x 32: 64 x 128)
template <int FMT, int C>
using TileCfg = tilecore::Cfg<FMT, C, 2, 4, 2, 4, 4>;
// Experts: about 8 n / 256 rows each (128 at n = 4,096, fewer and uneven below). Tiles of 8 x 1 warps (128 weight
// rows x 32 rows), 2 CTAs per SM, n8 tiles without rows skipped: at n = 4,096 the expert kernels went 3.0 -> 2.45 ms
// (gate+up) and 2.3 -> 2.15 ms (down) against 64 x 128 tiles. An expert's weights are re-read per 32 rows, from L2.
// One kernel runs gate+up (4 chains) and down (C2 = 2 chains, the alt jobs). M7, in one process at n = 4,096:
// separate kernels 6.81 ms per layer, fused 6.57; fused 128 x 64 tiles (1 CTA per SM) 6.96, separate 7.39.
// 2 K steps per barrier (U = 2; every chain has 8 or 4 steps): ncu 8.72 M cycles at n = 4,096 against 8.9 with one
// step per barrier (5 stages: 8.8-8.9 either way).
using ExpCfg = tilecore::Cfg<kNVFP4, 4, 8, 1, 1, 4, 4, 2, 2, 2>;
constexpr int kExpBN = ExpCfg::BN;
constexpr int kSMs = 48;

// Dense jobs: groups of gm m-tiles, m-tile fastest inside a group (as prod.cu).
struct DenseJobs {
    const int* n_live;
    int n, mt, gm, bm16;
    int ntn = 0;
    __device__ int jobs() {
        if (n_live) n = min(n, *n_live);
        ntn = (n + kTileBN - 1) / kTileBN;
        return mt * ntn;
    }
    __device__ Job job(int i) const {
        const int grp = i / (gm * ntn), m0 = grp * gm, gs = min(gm, mt - m0), l = i - grp * gm * ntn;
        return {(m0 + l % gs) * bm16, (l / gs) * kTileBN, 0};
    }
};

struct RouterT : DenseJobs {
    const uint8_t* wr;
    const uint8_t* wg;
    const uint16_t* xb;
    int ldx;
    float* lg;
    __device__ bool m16_valid(const Job&, int m16) const { return m16 < 17; }
    __device__ TileRef tile(const Job&, int m16) const {
        return m16 < 16 ? tile_bf16(wr, kMoeExperts, kMoeHidden, m16) : TileRef{wg, nullptr, 1};
    }
    __device__ const uint16_t* xrow(const Job&, int c) const { return c < n ? xb + static_cast<size_t>(c) * ldx : nullptr; }
    __device__ void store(const Job&, int m16, int c, int r, float a, float b) const {
        if (c >= n) return;
        float* o = lg + static_cast<size_t>(c) * kMoeLogitsLd;
        const int row = 16 * m16 + r;
        if (row < kRouterRows) o[row] = a;
        if (row + 8 < kRouterRows) o[row + 8] = b;
    }
};

// Shared expert gate+up and down. FMT kBF16: w = BF16 rows as shipped (scale null), or a K8 shared expert expanded to
// bf16 (q exactly; the M9 path, now only the tests' reference via MoePromptScratch::w16) with its row scales. kInt8: w
// = the K8 codes in fragment order (tile_core's int8 tiles decode them to q as bf16 in shared memory: the same mma
// operands, so the same raw sums) and scale = the K8 row scales, applied to each finished sum as before.
// kNVFP4 (dense_w4, MoeLayer::sh_gu4 / sh_dn4): w, s = codes and scales in fragment order, x / hs f16 rows, scale2 in
// the stores (shared_h4, as the decode stages).
template <int FMT>
__device__ __forceinline__ TileRef shared_tile(const uint8_t* w, const uint8_t* s, int M, int K, int m16) {
    if constexpr (FMT == kInt8) return {w + static_cast<size_t>(m16) * (K >> 6) * 1024, nullptr, 16};
    else if constexpr (FMT == kNVFP4) return tile_nvfp4(w, s, K, m16);
    else return tile_bf16(w, M, K, m16);
}

template <int FMT>
struct SharedGuT : DenseJobs {
    const uint8_t* w;
    const float* scale;
    const uint16_t* xb;   // x as bf16 (BF16, K8) or as f16 (NVFP4)
    int ldx;
    uint16_t* hs;
    const uint8_t* s = nullptr;   // NVFP4
    float scale2 = 1.f;
    __device__ bool m16_valid(const Job&, int m16) const { return m16 < 64; }
    __device__ TileRef tile(const Job&, int m16) const { return shared_tile<FMT>(w, s, 1024, kMoeHidden, m16); }
    __device__ const uint16_t* xrow(const Job&, int c) const { return c < n ? xb + static_cast<size_t>(c) * ldx : nullptr; }
    __device__ void store(const Job&, int m16, int c, int r, float gv, float uv) const {
        if (c >= n) return;
        if constexpr (FMT == kNVFP4) {
            hs[static_cast<size_t>(c) * kMoeInner + 8 * m16 + r] = shared_h4(gv, uv, scale2);
        } else {
            if (scale) gv *= scale[16 * m16 + r], uv *= scale[16 * m16 + r + 8];
            hs[static_cast<size_t>(c) * kMoeInner + 8 * m16 + r] = to_bf16(silu(gv) * uv);
        }
    }
};

template <int FMT, bool Separate = false>
struct SharedDnT : DenseJobs {
    const uint8_t* w;
    const float* scale;   // as SharedGuT
    const uint16_t* hs;
    const float* lg;
    const float* wts;
    const void* y;
    int yf;
    float* out;
    int ldo;
    uint16_t* out_bf16;
    const uint8_t* s = nullptr;   // NVFP4
    float scale2 = 1.f;
    __device__ bool m16_valid(const Job&, int m16) const { return m16 < 128; }
    __device__ TileRef tile(const Job&, int m16) const { return shared_tile<FMT>(w, s, kMoeHidden, kMoeInner, m16); }
    __device__ const uint16_t* xrow(const Job&, int c) const { return c < n ? hs + static_cast<size_t>(c) * kMoeInner : nullptr; }
    __device__ void store(const Job&, int m16, int c, int r, float a, float b) const {
        if (c >= n) return;
        const int row = 16 * m16 + r;
        if constexpr (FMT == kNVFP4) a = scale2 * a, b = scale2 * b;
        else if (scale) a *= scale[row], b *= scale[row + 8];
        const size_t off = static_cast<size_t>(c) * ldo + row;
        if constexpr (Separate) {
            out[off] = a;
            out[off + 8] = b;
            return;
        }
        const float lo = combine_out(lg, wts, y, yf, c, row, a);
        const float hi = combine_out(lg, wts, y, yf, c, row + 8, b);
        if (out_bf16) out_bf16[off] = to_bf16(lo), out_bf16[off + 8] = to_bf16(hi);
        else out[off] = lo, out[off + 8] = hi;
    }
};

// SharedDnT visits the two halves of each 16-channel tile separately. For large
// prompts, one vector per lane instead reads an entire 256-byte warp span per rank.
// Preserve combine_t's initial multiply, seven ordered FMAs and final gate FMA.
__global__ void combine4_kernel(const __half* __restrict__ y, const float* __restrict__ wt, const float* __restrict__ lg,
                                const float* __restrict__ s, uint16_t* __restrict__ out, int n, const int* live) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    constexpr int V = 4;
    static_assert(kMoeTopK == 8 && kMoeHidden % (256 * V) == 0);
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * V, row = i / kMoeHidden;
    if (row >= (live ? min(n, *live) : n)) return;
    const float z = sigmoid(lg[row * kMoeLogitsLd + kMoeExperts]);
    const auto* r = y + static_cast<size_t>(row) * kMoeTopK * kMoeHidden + i % kMoeHidden;
    const float4 a = reinterpret_cast<const float4*>(wt)[2 * row];
    const float4 b = reinterpret_cast<const float4*>(wt)[2 * row + 1];
    const float w[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float v[V];
#pragma unroll
    for (int j = 0; j < kMoeTopK; ++j) {
        const uint2 h = *reinterpret_cast<const uint2*>(r + j * kMoeHidden);
#pragma unroll
        for (int d = 0; d < V; ++d) {
            const uint32_t bits = (d < 2 ? h.x : h.y) >> (16 * (d & 1));
            const float x = __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
            v[d] = j ? __fmaf_rn(w[j], x, v[d]) : w[j] * x;
        }
    }
    const float4 raw = reinterpret_cast<const float4*>(s)[i / V];
    auto pair = [&](int d, float x, float y) {
        return (uint32_t)to_bf16(__fmaf_rn(z, x, v[d])) | ((uint32_t)to_bf16(__fmaf_rn(z, y, v[d + 1])) << 16);
    };
    reinterpret_cast<uint2*>(out)[i / V] = make_uint2(pair(0, raw.x, raw.y), pair(2, raw.z, raw.w));
}

// One column tile of one expert: columns n0 .. n0 + kExpBN - 1 of its pairs, which sit at slots base .. base + nend - 1.
struct ExpertTile {
    int e, n0, nend, base;
};

// Routed gate+up and down in ONE persistent kernel, so that the down jobs' y stores (32 KB per row) overlap the
// gate+up jobs' tensor work instead of following it. Job list (L = lag in column tiles):
//   prefix  k = 0 .. L-1:          gate+up of tile k (8 jobs; empty jobs where k >= Q)
//   middle  k = L .. Q-1:          gate+up of tile k (8), down of tile k - L (16)
//   suffix  the remaining tiles:   down (16 each)
// A down job waits (spins) until the 8 gate+up jobs of its tile have published h. In round r, CTA b (of G, all
// resident) runs list position r G + (b + 7 r) mod G, so that every CTA meets gate+up and down jobs alike (a fixed
// position would give some CTAs only the long gate+up jobs). A CTA loads its round-r job while it still runs its
// round r - 1 job, so it may wait there. If every dependency lies at least two rounds earlier, the owner of a
// dependency never waits for a job that a waiting CTA holds, and every wait ends: a distance of 3 G - 1 positions
// suffices, and the layout gives at least 8 L + 1, so L = 3 G / 8 + 2. The list is padded to whole rounds.
// K-plans: gate+up 4 chains (K = 2,048), down 2 chains (K = 512), as decode's moe() (A4).
// YF = MoeLayer::yfmt at compile time (a runtime choice in the epilogue made the kernel spill 168 bytes).
// SC5 = MoeLayer::sc5: gs / ds hold the scale codes, gov / dov the escape tables (tile_core expands them).
template <int YF, bool SC5 = false>
struct ExpertFusedT {
    static constexpr bool kSc5 = SC5;
    const ExpertTile* qt;
    const int* nq;
    int* qdone;
    int L;
    const uint8_t* gc;
    const uint8_t* gs;
    const float* g2;
    const uint8_t* dc;
    const uint8_t* ds;
    const float* d2;
    const uint8_t* gov = nullptr;
    const uint8_t* dov = nullptr;
    const uint16_t* xh;
    int ldx;
    const int* spair;
    uint16_t* h;
    void* y;
    int Q = 0;
    static constexpr int kGu = 8, kDn = 16;   // m-tiles of 128 rows: gate+up 1024 rows, down 2048
    // aux = 2 tile + (1 for down), -1 for an empty job
    static __device__ bool empty(const Job& j) { return j.aux < 0; }
    static __device__ bool down(const Job& j) { return j.aux >= 0 && (j.aux & 1); }
    int J = 0;   // list length before padding
    __device__ int jobs() {
        Q = *nq;
        J = kGu * L + (kGu + kDn) * max(Q - L, 0) + kDn * min(Q, L);
        const int G = static_cast<int>(gridDim.x);
        return (J + G - 1) / G * G;
    }
    __device__ Job job(int i) const {
        const int G = static_cast<int>(gridDim.x), r = i / G;
        i = r * G + (i - r * G + 7 * r) % G;
        if (i >= J) return Job{0, 0, -1};
        auto gu = [&](int q, int m) { return q < Q ? Job{m * 8, qt[q].n0, 2 * q} : Job{0, 0, -1}; };
        auto dn = [&](int q, int m) { return Job{m * 8, qt[q].n0, 2 * q + 1}; };
        if (i < kGu * L) return gu(i / kGu, i % kGu);
        i -= kGu * L;
        constexpr int B = kGu + kDn;
        const int mid = max(Q - L, 0);
        if (i < B * mid) {
            const int b = i / B, r = i - b * B;
            return r < kGu ? gu(L + b, r) : dn(b, r - kGu);
        }
        i -= B * mid;
        return dn(mid + i / kDn, i % kDn);
    }
    __device__ bool alt(const Job& j) const { return down(j); }
    // Empty jobs (padding) load nothing and skip their mma; 8 steps as a down job (tile_core: a job has at least ST).
    __device__ int ksteps(const Job& j) const { return empty(j) || (j.aux & 1) ? kMoeInner / 64 : kMoeHidden / 64; }
    __device__ int ncols(const Job& j) const { return empty(j) ? 0 : qt[j.aux >> 1].nend - j.n0; }
    __device__ bool m16_valid(const Job& j, int m16) const { return !empty(j) && m16 < (j.aux & 1 ? 128 : 64); }
    __device__ TileRef tile(const Job& j, int m16) const {
        const size_t e = static_cast<size_t>(qt[j.aux >> 1].e);
        if (j.aux & 1) return expert_tile<SC5>(dc, ds, dov, e, kMoeDnCodeBytes, kMoeDnScaleBytes, kMoeDnSc5Bytes, kMoeInner, m16);
        return expert_tile<SC5>(gc, gs, gov, e, kMoeGuCodeBytes, kMoeGuScaleBytes, kMoeGuSc5Bytes, kMoeHidden, m16);
    }
    __device__ const uint16_t* xrow(const Job& j, int c) const {
        if (empty(j)) return nullptr;
        const ExpertTile q = qt[j.aux >> 1];
        if (c >= q.nend) return nullptr;
        if (j.aux & 1) return h + static_cast<size_t>(q.base + c) * kMoeInner;
        return xh + static_cast<size_t>(spair[q.base + c] >> 3) * ldx;
    }
    // Epilogue: the tile's scale and range once per job, the pair (down) of each column once.
    struct Ep {
        float s;
        int base, nend;
        bool dn;
    };
    __device__ Ep epilogue(const Job& j) const {
        if (empty(j)) return {0.f, 0, 0, false};
        const ExpertTile q = qt[j.aux >> 1];
        return {(j.aux & 1) ? d2[q.e] : g2[q.e], q.base, q.nend, (j.aux & 1) != 0};
    }
    __device__ int column(const Ep& e, int c) const { return e.dn && c < e.nend ? spair[e.base + c] : 0; }
    __device__ void store(const Ep& e, int pair, int m16, int c, int r, float a, float b) const {
        if (c >= e.nend) return;
        if (e.dn) {
            const size_t o = static_cast<size_t>(pair) * kMoeHidden + 16 * m16 + r;
            y_store(y, o, YF, e.s * a);
            y_store(y, o + 8, YF, e.s * b);
        } else {
            h[static_cast<size_t>(e.base + c) * kMoeInner + 8 * m16 + r] = to_f16(silu(e.s * a) * (e.s * b));
        }
    }
    // One thread spins (acquire), the barrier passes the order on to the CTA's loads of h (as cooperative groups'
    // grid sync does); every thread spinning cost 5 % of the kernel's instructions.
    __device__ void wait(const Job& j) const {
        if (!down(j)) return;
        if (threadIdx.x == 0) {
            const int* p = qdone + (j.aux >> 1);
            int v;
            for (;;) {
                asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
                if (v >= kGu) break;
                __nanosleep(200);
            }
        }
        __syncthreads();
    }
    // After the barrier behind the job's stores (tile_core): the release orders them before the count.
    __device__ void finish(const Job& j) const {
        if (!empty(j) && !(j.aux & 1)) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(qdone + (j.aux >> 1)) : "memory");
    }
};

#include "src/kern/moe/moe_a8_prompt.cuh"

// Rounds x once to bf16 (router, shared expert) and f16 (routed experts) and clears the expert counters.
__global__ void __launch_bounds__(256) p_round_kernel(const float* x, int ldx, int ncap, const int* n_live, uint16_t* xb,
                                                      uint16_t* xh, int* cnt) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const size_t tid = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x, stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    if (tid < kMoeExperts) cnt[tid] = 0;
    constexpr int per = kMoeHidden / 8;
    for (size_t i = tid; i < static_cast<size_t>(n) * per; i += stride) {
        const size_t r = i / per, c = (i - r * per) * 8;
        uint32_t wb[4], wh[4];
        ldx8<kBF16>(x + r * ldx + c, wb);
        ldx8<kNVFP4>(x + r * ldx + c, wh);
        *reinterpret_cast<uint4*>(xb + r * kMoeHidden + c) = make_uint4(wb[0], wb[1], wb[2], wb[3]);
        *reinterpret_cast<uint4*>(xh + r * kMoeHidden + c) = make_uint4(wh[0], wh[1], wh[2], wh[3]);
    }
}

// Routing of every row (one warp per row, route_row as in decode) and the expert counts.
__global__ void __launch_bounds__(256) p_route_kernel(const float* lg, int ncap, const int* n_live, const int* force,
                                                      int* idx, float* wts, int* cnt) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= n) return;
    int e;
    float w;
    route_row(lg + static_cast<size_t>(r) * kMoeLogitsLd, lane, force ? force + r * kMoeTopK : nullptr, e, w);
    if (lane < kMoeTopK) {
        idx[r * kMoeTopK + lane] = e;
        wts[r * kMoeTopK + lane] = w;
        atomicAdd(cnt + e, 1);
    }
}

// A wide decode graph uses the grouped product. Finish all its routes
// in a single CTA before p_plan_kernel reads the expert counts.
__global__ void __launch_bounds__(256) wide_cap_kernel(const float* lg, int ncap, const int* n_live, int* ids,
                                                       float* wts, int* cnt, const MoeAnchors* anchors, int budget) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    __shared__ CapScratch tmp;
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int lane = threadIdx.x & 31;
    for (int r = threadIdx.x >> 5; r < n; r += 8) {
        int e;
        float w;
        route_row(lg + r * kMoeLogitsLd, lane, nullptr, e, w);
        if (lane < kMoeTopK) ids[r * 8 + lane] = e, wts[r * 8 + lane] = w;
    }
    __syncthreads();
    if (anchors->bits[0] && n * kMoeTopK > budget)
        cap_rows(lg, n, ids, wts, nullptr, nullptr, 0, anchors, budget, tmp);
    __syncthreads();
    for (int i = threadIdx.x; i < n * kMoeTopK; i += blockDim.x) atomicAdd(cnt + ids[i], 1);
}

// One CTA, thread e = expert: slot ranges (experts ascending), the column tiles of every expert, the scatter cursors.
__global__ void __launch_bounds__(256) p_plan_kernel(const int* cnt, int* cursor, ExpertTile* qt, int* nq, int* qdone,
                                                     int bn) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    __shared__ int sc[256], st[256];
    const int e = threadIdx.x, c = cnt[e], tiles = (c + bn - 1) / bn;
    sc[e] = c, st[e] = tiles;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {   // inclusive scans (Hillis-Steele)
        const int a = e >= o ? sc[e - o] : 0, b = e >= o ? st[e - o] : 0;
        __syncthreads();
        sc[e] += a, st[e] += b;
        __syncthreads();
    }
    const int base = sc[e] - c, q0 = st[e] - tiles;
    cursor[e] = base;
    for (int k = 0; k < tiles; ++k) qt[q0 + k] = {e, k * bn, c, base}, qdone[q0 + k] = 0;
    if (e == 255) *nq = st[255];
}

// Every (row, rank) pair gets a slot inside its expert's range. The order inside a range does not matter: columns
// of a product are independent (A1), and y is stored by pair. The plan kernel has read the expert counters: they are
// cleared here for the next call (the x16 form has no rounding kernel that could clear them first).
__global__ void __launch_bounds__(256) p_scatter_kernel(const int* idx, int ncap, const int* n_live, int* cursor, int* spair,
                                                        int* cnt) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < kMoeExperts) cnt[p] = 0;
    if (p < n * kMoeTopK) spair[atomicAdd(cursor + idx[p], 1)] = p;
}

size_t align256(size_t v) { return (v + 255) & ~static_cast<size_t>(255); }

// A K8 shared expert must have the shapes and the K-plans of the BF16 one (the prompt tiles are built for them).
// The NVFP4 shared expert (dense_w4) with the K-plans its stages are built for: gate+up 8, down 2.
bool shared4_ok(const MoeLayer& L) {
    if (!L.sh_gu4.w) return true;
    return !L.sh_gu8.w && L.sh_gu4.fmt == WFmt::nvfp4 && L.sh_gu4.s && L.sh_gu4.M == 1024 && L.sh_gu4.K == kMoeHidden &&
           L.sh_gu4.chains == 8 && L.sh_dn4.w && L.sh_dn4.s && L.sh_dn4.fmt == WFmt::nvfp4 && L.sh_dn4.M == kMoeHidden &&
           L.sh_dn4.K == kMoeInner && L.sh_dn4.chains == 2;
}

bool shared8_ok(const MoeLayer& L) {
    if (!shared4_ok(L)) return false;
    if (!L.sh_gu8.w) return true;
    const MoePlans pl = moe_plans();
    return L.sh_gu8.scale && L.sh_dn8.w && L.sh_dn8.scale && L.sh_gu8.M == 1024 && L.sh_gu8.K == kMoeHidden &&
           L.sh_dn8.M == kMoeHidden && L.sh_dn8.K == kMoeInner && L.sh_gu8.chains == pl.sh_gu && L.sh_dn8.chains == pl.sh_down;
}

}  // namespace

MoePlans moe_plans() {
    return {prod_chains(WFmt::bf16, kMoeExperts + 1, kMoeHidden), prod_chains(WFmt::bf16, 1024, kMoeHidden),
            prod_chains(WFmt::bf16, kMoeHidden, kMoeInner), prod_chains(WFmt::nvfp4, 1024, kMoeHidden, kMoeTopK),
            prod_chains(WFmt::nvfp4, kMoeHidden, kMoeInner, kMoeTopK)};
}

// Jobs of a call of up to R rows: one per used expert, a second for each expert with more than kMoeJobRows pairs.
size_t moe_jobs_cap(size_t R) { return kMoeExperts + R * kMoeTopK / kMoeJobRows; }

size_t moe_scratch_bytes(int rows) {
    const size_t R = static_cast<size_t>(std::clamp(rows, 1, kMoeMidRows)), P = R * kMoeTopK;
    return align256(R * kMoeLogitsLd * 4) + align256(P * 4) + align256(P * 4) + align256(moe_jobs_cap(R) * sizeof(MoeJob)) +
           align256(4) * 2 + align256(P * kMoeInner * 2) + align256(P * kMoeHidden * 4) + align256(R * kMoeInner * 2) +
           align256(R * kMoeHidden * 2) + align256(R * (a8::kXRow + a8::kXScale)) + align256(4);
}

MoeScratch moe_scratch(void* base, int rows) {
    const size_t R = static_cast<size_t>(std::clamp(rows, 1, kMoeMidRows)), P = R * kMoeTopK;
    uint8_t* b = static_cast<uint8_t*>(base);
    MoeScratch s{};
    auto take = [&](size_t bytes) {
        uint8_t* p = b;
        b += align256(bytes);
        return p;
    };
    s.rows = static_cast<int>(R);
    s.logits = reinterpret_cast<float*>(take(R * kMoeLogitsLd * 4));
    s.idx = reinterpret_cast<int*>(take(P * 4));
    s.w = reinterpret_cast<float*>(take(P * 4));
    s.jobs = reinterpret_cast<MoeJob*>(take(moe_jobs_cap(R) * sizeof(MoeJob)));
    s.njobs = reinterpret_cast<int*>(take(4));
    s.nexp = reinterpret_cast<int*>(take(4));
    s.h = reinterpret_cast<uint16_t*>(take(P * kMoeInner * 2));
    s.y = reinterpret_cast<float*>(take(P * kMoeHidden * 4));
    s.hs = reinterpret_cast<uint16_t*>(take(R * kMoeInner * 2));
    s.xh = reinterpret_cast<uint16_t*>(take(R * kMoeHidden * 2));
    s.xq = take(R * (a8::kXRow + a8::kXScale));
    // start_kernel's arrival counter: 0 between calls (its last router CTA puts it back), so zero it once here
    s.start_cnt = reinterpret_cast<unsigned*>(take(4));
    (void)cudaMemset(s.start_cnt, 0, 4);
    return s;
}

cudaError_t moe(const MoeLayer& L, const float* x, int ldx, float* out, int ldo, int ncap, const int* n_live,
                const MoeScratch& s, cudaStream_t st, bool pdl) {
    if (ncap < 1 || ncap > s.rows || s.rows > kMoeMidRows || !x || !out || ldx < kMoeHidden || ldo < kMoeHidden || ldx % 4 ||
        !shared8_ok(L))
        return cudaErrorInvalidValue;
    const MoePlans pl = moe_plans();
    // 33..64 rows: the dense stages' tiles once per 32-row slice (Rows::sl), the routed experts on jobs of up to 32
    // pairs as at 32 rows; the products' columns are independent (A1), so every row keeps the bits of the row alone
    const int sl = (ncap + kMoeMaxRows - 1) / kMoeMaxRows, nc = std::min(ncap, kMoeMaxRows);
    const size_t R = static_cast<size_t>(s.rows);
    const auto u8 = [](const void* p) { return static_cast<const uint8_t*>(p); };
    cudaError_t e;
    const bool k8 = L.sh_gu8.w != nullptr, w4 = L.sh_gu4.w != nullptr;
    RouterP rp{};
    rp.n_live = n_live, rp.n = ncap, rp.sl = sl, rp.wr = u8(L.router), rp.wg = u8(L.gate_vec), rp.x = x, rp.ldx = ldx,
    rp.lg = s.logits;
    const StartTopk tk{n_live, ncap, s.idx, s.w, s.jobs, s.njobs, s.nexp, L.force, s.start_cnt, L.route, L.route_ld,
                       L.batch_ecap > 0 ? L.anchors : nullptr, L.batch_ecap};
    if (k8) {   // router, top-k and shared gate+up side by side in one launch (start_kernel)
        SharedGu8P p{};
        p.n_live = n_live, p.n = ncap, p.sl = sl, p.w = L.sh_gu8.w, p.scale = L.sh_gu8.scale, p.x = x, p.ldx = ldx, p.hs = s.hs,
        p.xh = s.xh;
        if (L.a8) p.xq = s.xq, p.xs = s.xq + R * a8::kXRow;
        if ((e = start<kSfK8>(rp, p, pl.router, L.sh_gu8.chains, ncap, tk, st, pdl)) != cudaSuccess) return e;
    } else if (w4) {   // the same with the NVFP4 shared expert (dense_w4)
        SharedGu4P p{};
        p.n_live = n_live, p.n = ncap, p.sl = sl, p.w = u8(L.sh_gu4.w), p.s = u8(L.sh_gu4.s), p.scale2 = L.sh_gu4.scale2,
        p.x = x, p.ldx = ldx, p.hs = s.hs, p.xh = s.xh;
        if (L.a8) p.xq = s.xq, p.xs = s.xq + R * a8::kXRow;
        if ((e = start<kSfNvfp4>(rp, p, pl.router, L.sh_gu4.chains, ncap, tk, st, pdl)) != cudaSuccess) return e;
    } else {
        SharedGuP p{};
        p.n_live = n_live, p.n = ncap, p.sl = sl, p.w = u8(L.sh_gu), p.x = x, p.ldx = ldx, p.hs = s.hs, p.xh = s.xh;
        if (L.a8) p.xq = s.xq, p.xs = s.xq + R * a8::kXRow;
        if ((e = start<kSfBf16>(rp, p, pl.router, pl.sh_gu, ncap, tk, st, pdl)) != cudaSuccess) return e;
    }
    const int jobs_max = std::min(ncap * kMoeTopK, static_cast<int>(moe_jobs_cap(static_cast<size_t>(ncap))));
    // The routed experts' scales: K3 bytes, or (MoeLayer::sc5) their sc5 codes; one kernel instance per form.
    const uint8_t* gov = u8(L.gu_ovf);
    const uint8_t* dov = u8(L.dn_ovf);
    auto dn16 = [&](auto c5) {   // the A16 down
        ExpertDnPT<decltype(c5)::value> p{};
        p.jobs = s.jobs, p.njobs = s.njobs, p.nj = 0, p.codes = u8(L.dn_codes), p.scales = u8(L.dn_scales), p.ovf = dov,
        p.scale2 = L.dn_scale2, p.h = s.h, p.y = s.y, p.yf = L.yfmt;
        return stage<kNVFP4, uint16_t>(p, kMoeInner, pl.dn, jobs_max * 128, std::min(ncap, kMoeJobRows), st, pdl);
    };
    auto routed = [&](auto c5) -> cudaError_t {
        constexpr bool C5 = decltype(c5)::value;
        if (L.a8) {   // stage 2 moe_a8: the W4A8 routed experts (moe_a8.cuh), the arithmetic of moe_prompt's
            uint8_t* hq = reinterpret_cast<uint8_t*>(s.h);
            uint8_t* hsc = hq + R * kMoeTopK * a8::kHRow;
            const uint8_t* xs = s.xq + R * a8::kXRow;
            auto go = [&](auto ni) {
                constexpr int NI = decltype(ni)::value;
                const int gg = std::min(jobs_max * 16, 1536);
                const auto* jb = static_cast<const MoeJob*>(s.jobs);
                const auto* nj = static_cast<const int*>(s.njobs);
                const auto* xq = static_cast<const uint8_t*>(s.xq);
                // W4A8 gate+up (h int8), then the int8 down (H4)
                cudaError_t r = launch(a8::dec_kernel<NI, false, C5>, gg, 128, 0, st, pdl, jb, nj, u8(L.gu_codes),
                                       u8(L.gu_scales), gov, L.gu_scale2, xq, xs, hq, hsc, s.y, L.yfmt);
                if (r != cudaSuccess) return r;
                // one item per CTA up to 1,536 CTAs: resident-sized (persistent) grids were no faster, -0.2 to
                // +3.8 % (README "Routed grids at decode sizes"); the H4 down at 9..32 rows runs 3 CTAs per SM.
                // [&]: GCC 14 refuses the enclosing lambdas' constexpr NI / C5 in a lambda without captures
                auto* kd = [&] {
                    if constexpr (NI >= 2) return a8::dec_dn3_kernel<NI, C5>;
                    else return a8::dec_kernel<NI, true, C5>;
                }();
                return launch(kd, std::min(jobs_max * 32, 1536), 128, 0, st, pdl, jb, nj, u8(L.dn_codes),
                              u8(L.dn_scales), dov, L.dn_scale2, static_cast<const uint8_t*>(hq),
                              static_cast<const uint8_t*>(hsc), hq, hsc, s.y, L.yfmt);
            };
            const int nt = (std::min(ncap, kMoeJobRows) + 7) / 8;
            return nt == 1 ? go(std::integral_constant<int, 1>{}) : nt == 2 ? go(std::integral_constant<int, 2>{})
                 : nt == 3 ? go(std::integral_constant<int, 3>{}) : go(std::integral_constant<int, 4>{});
        }
        ExpertGuPT<C5> p{};
        p.jobs = s.jobs, p.njobs = s.njobs, p.nj = 0, p.codes = u8(L.gu_codes), p.scales = u8(L.gu_scales), p.ovf = gov,
        p.scale2 = L.gu_scale2, p.xh = s.xh, p.h = s.h;
        cudaError_t r = stage<kNVFP4, uint16_t>(p, kMoeHidden, pl.gu, jobs_max * 64, std::min(ncap, kMoeJobRows), st, pdl);
        if (r != cudaSuccess) return r;
        return dn16(c5);
    };
    if ((e = L.sc5 ? routed(std::true_type{}) : routed(std::false_type{})) != cudaSuccess) return e;
    if (w4) {
        SharedDn4P p{};
        p.n_live = n_live, p.n = ncap, p.sl = sl, p.w = u8(L.sh_dn4.w), p.s = u8(L.sh_dn4.s), p.scale2 = L.sh_dn4.scale2,
        p.hs = s.hs,
        p.lg = s.logits, p.wts = s.w, p.y = s.y, p.yf = L.yfmt, p.out = out, p.ldo = ldo;
        if ((e = stage<kNVFP4, uint16_t>(p, kMoeInner, L.sh_dn4.chains, 128 * sl, nc, st, pdl)) != cudaSuccess) return e;
    } else if (k8) {
        SharedDn8P p{};
        p.n_live = n_live, p.n = ncap, p.sl = sl, p.w = L.sh_dn8.w, p.scale = L.sh_dn8.scale, p.hs = s.hs, p.lg = s.logits,
        p.wts = s.w, p.y = s.y, p.yf = L.yfmt, p.out = out, p.ldo = ldo;
        if ((e = stage8(p, kMoeInner, L.sh_dn8.chains, 128 * sl, nc, st, pdl)) != cudaSuccess) return e;
    } else {
        SharedDnP p{};
        p.n_live = n_live, p.n = ncap, p.sl = sl, p.w = u8(L.sh_down), p.hs = s.hs, p.lg = s.logits, p.wts = s.w, p.y = s.y,
        p.yf = L.yfmt, p.out = out, p.ldo = ldo;
        if ((e = stage<kBF16, uint16_t>(p, kMoeInner, pl.sh_down, 128 * sl, nc, st, pdl)) != cudaSuccess) return e;
    }
    return cudaSuccess;
}

// x for the routed experts: the W4A8 rows (codes, then the scales of every row) or the k4x2 rows, whichever is larger.
constexpr size_t kXqRow = std::max(a8::kXRow + a8::kXScale, a8::kA4X);

size_t moe_prompt_scratch_bytes(int nmax, int yfmt) {
    const size_t R = static_cast<size_t>(nmax), P = R * kMoeTopK, Q = P / kExpBN + kMoeExperts;
    const size_t yb = yfmt == kMoeYf16 ? 2 : 4;
    return align256(R * kMoeHidden * 2) * 2 + align256(R * kMoeLogitsLd * 4) + align256(P * 4) * 2 +
           align256(kMoeExperts * 4) * 2 + align256(4) + align256(Q * sizeof(ExpertTile)) + align256(Q * 4) + align256(P * 4) +
           align256(P * kMoeInner * 2) + align256(P * kMoeHidden * yb) + align256(R * kMoeInner * 2) +
           align256(R * kXqRow);
}

MoePromptScratch moe_prompt_scratch(void* base, int nmax, int yfmt) {
    const size_t R = static_cast<size_t>(nmax), P = R * kMoeTopK, Q = P / kExpBN + kMoeExperts;
    const size_t yb = yfmt == kMoeYf16 ? 2 : 4;
    uint8_t* b = static_cast<uint8_t*>(base);
    auto take = [&](size_t bytes) {
        uint8_t* p = b;
        b += align256(bytes);
        return p;
    };
    MoePromptScratch s{};
    s.nmax = nmax;
    s.yfmt = yfmt == kMoeYf16 ? kMoeYf16 : kMoeYf32;
    s.xb = reinterpret_cast<uint16_t*>(take(R * kMoeHidden * 2));
    s.xh = reinterpret_cast<uint16_t*>(take(R * kMoeHidden * 2));
    s.logits = reinterpret_cast<float*>(take(R * kMoeLogitsLd * 4));
    s.idx = reinterpret_cast<int*>(take(P * 4));
    s.w = reinterpret_cast<float*>(take(P * 4));
    s.cnt = reinterpret_cast<int*>(take(kMoeExperts * 4));
    s.cursor = reinterpret_cast<int*>(take(kMoeExperts * 4));
    s.nq = reinterpret_cast<int*>(take(4));
    s.qt = take(Q * sizeof(ExpertTile));
    s.qdone = reinterpret_cast<int*>(take(Q * 4));
    s.spair = reinterpret_cast<int*>(take(P * 4));
    s.h = reinterpret_cast<uint16_t*>(take(P * kMoeInner * 2));
    s.y = reinterpret_cast<float*>(take(P * kMoeHidden * yb));
    s.hs = reinterpret_cast<uint16_t*>(take(R * kMoeInner * 2));
    s.xq = take(R * kXqRow);   // (the k4x2 rows of h fit in h: 576 of its 1,024 bytes per slot)
    s.w16 = nullptr;   // not part of the scratch: only the tests' reference path (moe.h)
    return s;
}

namespace {
// Stage 2 moe_a8: x (f16 rows) to MXFP8 rows in s.xq, then the W4A8 routed kernel (moe_a8_prompt.cuh, form H4) on the
// plan of a8::kBN-column tiles: one kernel, h as int8 rows in s.h (512 code bytes per slot, then 16 scale bytes per
// slot), the down product on int8 as well.
cudaError_t routed_a8(const MoeLayer& L, const uint16_t* xh, int ld16, int ncap, const int* n_live,
                      const MoePromptScratch& s, cudaStream_t st, bool pdl) {
    const auto u8 = [](const void* p) { return static_cast<const uint8_t*>(p); };
    uint8_t* xs = s.xq + static_cast<size_t>(s.nmax) * a8::kXRow;
    cudaError_t e = launch(a8::xq_kernel, (ncap * 256 + 255) / 256, 256, 0, st, pdl, xh, ld16, ncap, n_live, s.xq, xs);
    if (e != cudaSuccess) return e;
    const size_t P = static_cast<size_t>(s.nmax) * kMoeTopK;
    a8::Params p{};
    p.qt = static_cast<const ExpertTile*>(s.qt), p.nq = s.nq, p.qdone = s.qdone;
    p.gc = u8(L.gu_codes), p.gs = u8(L.gu_scales), p.g2 = L.gu_scale2;
    p.dc = u8(L.dn_codes), p.ds = u8(L.dn_scales), p.d2 = L.dn_scale2;
    p.gov = u8(L.gu_ovf), p.dov = u8(L.dn_ovf);
    p.xq = s.xq, p.xs = xs, p.spair = s.spair;
    p.hq = reinterpret_cast<uint8_t*>(s.h), p.hs = p.hq + P * a8::kHRow, p.y = s.y;
    auto go1 = [&](auto yf, auto wc, auto mc, auto sim, auto c5) {
        constexpr int YF = decltype(yf)::value, W = decltype(wc)::value, MI = decltype(mc)::value;
        auto* k = a8::expert_kernel<YF, W, MI, 2, a8::kH4, decltype(sim)::value, decltype(c5)::value>;
        static int grid = 0;
        if (grid == 0) {
            cudaError_t r = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, a8::kSmem);
            int per = 0;
            if (r == cudaSuccess) r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k, 32 * W, a8::kSmem);
            if (r != cudaSuccess) return r;
            if (per < 1) return cudaErrorInvalidConfiguration;
            grid = kSMs * std::min(per, 2);
        }
        p.L = 3 * grid / 8 + 2;
        return launch(k, grid, 32 * W, a8::kSmem, st, pdl, p);
    };
    auto go = [&](auto yf, auto wc, auto mc, auto sim) {   // sc5 only in the served shapes (no SIM)
        if constexpr (decltype(sim)::value == 0)
            if (L.sc5) return go1(yf, wc, mc, sim, std::true_type{});
        return go1(yf, wc, mc, sim, std::false_type{});
    };
    using S0 = std::integral_constant<int, 0>;
    auto by_shape = [&](auto yf) {
        using I = std::integral_constant<int, 1>;
        if (L.a8 == 2) return go(yf, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, S0{});
        if (L.a8 == 3) return go(yf, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, S0{});
        return go(yf, std::integral_constant<int, 8>{}, I{}, S0{});
    };
    if (L.a8sim) {   // tests only (expert_kernel SIM): 4 x 2 warps, y f16
        if (L.a8 != 2 || L.yfmt != kMoeYf16 || L.a8sim > 3) return cudaErrorInvalidValue;
        using Y = std::integral_constant<int, kMoeYf16>;
        using W4 = std::integral_constant<int, 4>;
        using M2 = std::integral_constant<int, 2>;
        return L.a8sim == 1 ? go(Y{}, W4{}, M2{}, std::integral_constant<int, 1>{})
             : L.a8sim == 2 ? go(Y{}, W4{}, M2{}, std::integral_constant<int, 2>{})
                            : go(Y{}, W4{}, M2{}, std::integral_constant<int, 3>{});
    }
    return L.yfmt == kMoeYf16 ? by_shape(std::integral_constant<int, kMoeYf16>{}) : by_shape(std::integral_constant<int, kMoeYf32>{});
}

// prompt_k4x2 / prompt_k4x1 (MoeLayer::a4 == 1: k4x2, a4 == 2: opt-in 1-term k4x1): x (f16 rows) to k4 rows in s.xq,
// then the routed kernel of moe_a8_prompt.cuh in form kK4 or kK4x1 (4 warps x 32 rows) on the plan of a8::kBN-column tiles.
cudaError_t routed_a4(const MoeLayer& L, const uint16_t* xh, int ld16, int ncap, const int* n_live,
                      const MoePromptScratch& s, cudaStream_t st, bool pdl) {
    if (!(L.sx > 0.f) || !(L.sh > 0.f)) return cudaErrorInvalidValue;
    const auto u8 = [](const void* p) { return static_cast<const uint8_t*>(p); };
    const float r6x = 1.0f / (6.0f * L.sx), r6h = 1.0f / (6.0f * L.sh);   // RN f32 on the host (tests mirror it)
    const bool one_term = L.a4 == 2;
    cudaError_t e = one_term
                        ? launch(a8::xq4x1_kernel, ncap, 256, 0, st, pdl, xh, ld16, ncap, n_live, L.sx, r6x, s.xq)
                        : launch(a8::xq4_kernel, ncap, 256, 0, st, pdl, xh, ld16, ncap, n_live, L.sx, r6x, s.xq);
    if (e != cudaSuccess) return e;
    a8::Params p{};
    p.qt = static_cast<const ExpertTile*>(s.qt), p.nq = s.nq, p.qdone = s.qdone;
    p.gc = u8(L.gu_codes), p.gs = u8(L.gu_scales), p.g2 = L.gu_scale2;
    p.dc = u8(L.dn_codes), p.ds = u8(L.dn_scales), p.d2 = L.dn_scale2;
    p.gov = u8(L.gu_ovf), p.dov = u8(L.dn_ovf);
    p.xq = s.xq, p.spair = s.spair, p.hq = reinterpret_cast<uint8_t*>(s.h), p.y = s.y;
    p.sx = L.sx, p.sh = L.sh, p.r6h = r6h;
    auto go1 = [&](auto yf, auto fm, auto c5) {
        constexpr int bytes = a8::PromptLayout<decltype(fm)::value>::bytes;
        auto* k = a8::expert_kernel<decltype(yf)::value, 4, 2, 2, decltype(fm)::value, 0, decltype(c5)::value>;
        static int grid = 0;
        if (grid == 0) {
            cudaError_t r = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
            int per = 0;
            if (r == cudaSuccess) r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k, 128, bytes);
            if (r != cudaSuccess) return r;
            if (per < 1) return cudaErrorInvalidConfiguration;
            grid = kSMs * std::min(per, 2);
        }
        p.L = 3 * grid / 8 + 2;
        return launch(k, grid, 128, bytes, st, pdl, p);
    };
    auto go2 = [&](auto yf, auto fm) { return L.sc5 ? go1(yf, fm, std::true_type{}) : go1(yf, fm, std::false_type{}); };
    auto go = [&](auto yf) {
        return one_term ? go2(yf, std::integral_constant<int, a8::kK4x1>{})
                        : go2(yf, std::integral_constant<int, a8::kK4>{});
    };
    return L.yfmt == kMoeYf16 ? go(std::integral_constant<int, kMoeYf16>{}) : go(std::integral_constant<int, kMoeYf32>{});
}

cudaError_t routed_a16(const MoeLayer& L, const uint16_t* xh, int ld16, const MoePromptScratch& s, cudaStream_t st, bool pdl) {
    const auto u8 = [](const void* p) { return static_cast<const uint8_t*>(p); };
    auto go = [&](auto yf, auto pol) {
        decltype(pol) p{};
        p.qt = static_cast<const ExpertTile*>(s.qt), p.nq = s.nq, p.qdone = s.qdone;
        p.gc = u8(L.gu_codes), p.gs = u8(L.gu_scales), p.g2 = L.gu_scale2;
        p.dc = u8(L.dn_codes), p.ds = u8(L.dn_scales), p.d2 = L.dn_scale2;
        p.gov = u8(L.gu_ovf), p.dov = u8(L.dn_ovf);
        p.xh = xh, p.ldx = ld16, p.spair = s.spair, p.h = s.h, p.y = s.y;
        // Every CTA must be resident at once (the waits rely on it): the grid is what the occupancy allows.
        static int grid = 0;
        if (grid == 0) {
            int per = 0;
            if (const cudaError_t r = tilecore::resident_per_sm<ExpCfg, decltype(p)>(per); r != cudaSuccess) return r;
            if (per < 1) return cudaErrorInvalidConfiguration;
            grid = kSMs * std::min(per, ExpCfg::kMinB);
        }
        p.L = 3 * grid / 8 + 2;
        return tilecore::launch<ExpCfg>(p, kMoeHidden, grid, st, pdl);
    };
    using Y16 = std::integral_constant<int, kMoeYf16>;
    using Y32 = std::integral_constant<int, kMoeYf32>;
    if (L.sc5)
        return L.yfmt == kMoeYf16 ? go(Y16{}, ExpertFusedT<kMoeYf16, true>{}) : go(Y32{}, ExpertFusedT<kMoeYf32, true>{});
    return L.yfmt == kMoeYf16 ? go(Y16{}, ExpertFusedT<kMoeYf16>{}) : go(Y32{}, ExpertFusedT<kMoeYf32>{});
}

// Both forms: x (f32) is rounded into s.xb / s.xh first; without x the 16-bit rows xb / xh (row stride ld16) are read
// as they are and s.cnt must be zero (every call leaves it zero).
cudaError_t moe_prompt_impl(const MoeLayer& L, const float* x, int ldx, const uint16_t* xb, const uint16_t* xh, int ld16,
                            float* out, int ldo, int ncap, const int* n_live, const MoePromptScratch& s, cudaStream_t st,
                            bool pdl) {
    const MoePlans pl = moe_plans();
    // The tile kernels are instantiated for the block's fixed K-plans.
    if (pl.router != 8 || pl.sh_gu != 8 || pl.sh_down != 4 || pl.gu != 4 || pl.dn != 2 || !shared8_ok(L))
        return cudaErrorInvalidValue;
    if (L.yfmt != kMoeYf16 && s.yfmt == kMoeYf16) return cudaErrorInvalidValue;   // f32 y does not fit the scratch
    const auto u8 = [](const void* p) { return static_cast<const uint8_t*>(p); };
    const int ntn = (ncap + kTileBN - 1) / kTileBN;
    const int P = ncap * kMoeTopK;
    ExpertTile* qt = static_cast<ExpertTile*>(s.qt);
    cudaError_t e;
    if (x) {
        const long long work = static_cast<long long>(ncap) * (kMoeHidden / 8);
        const int grid = static_cast<int>(std::min<long long>((work + 255) / 256, kSMs * 16));
        if ((e = launch(p_round_kernel, grid, 256, 0, st, pdl, x, ldx, ncap, n_live, s.xb, s.xh, s.cnt)) != cudaSuccess)
            return e;
        xb = s.xb, xh = s.xh, ld16 = kMoeHidden;
    }
    // K8 shared expert: int8 tiles on the codes (kInt8), the row scales in the stores. With s.w16 set (tests only) the
    // M9 reference instead: both matrices expanded to bf16 (exact) for the BF16 tiles, with the same stores; the
    // expansion waits for the previous kernel (the last call's shared down may still read w16). Same bits.
    const bool k8 = L.sh_gu8.w != nullptr, k8x = k8 && s.w16, w4 = L.sh_gu4.w != nullptr;
    uint16_t* const gu16 = s.w16;
    uint16_t* const dn16 = k8x ? s.w16 + 1024ull * kMoeHidden : nullptr;
    if (k8x) {
        if ((e = prod8_expand(L.sh_gu8, gu16, st, pdl)) != cudaSuccess) return e;
        if ((e = prod8_expand(L.sh_dn8, dn16, st, pdl)) != cudaSuccess) return e;
    }
    auto dense = [&](auto& p, int m16s) {
        p.n_live = n_live, p.n = ncap, p.bm16 = 4, p.mt = (m16s + 3) / 4, p.gm = p.mt;
        return std::min(p.mt * ntn, kSMs);
    };
    // The shared expert's gate+up reads only xb / xh and writes only s.hs, which nothing reads before the shared down:
    // with a side stream it runs on a branch beside the router, the routing and the routed experts (forked after the
    // rounding, without a PDL edge, joined before the shared down; src/engine README "Shared expert beside the routed
    // ones").
    const bool side = s.side && s.fork && s.join;
    auto shared_gu = [&](cudaStream_t gst, bool gpdl) {
        auto go = [&](auto fmt) {
            constexpr int FMT = decltype(fmt)::value;
            SharedGuT<FMT> p{};
            const int grid = dense(p, 64);
            p.w = FMT == kInt8 ? L.sh_gu8.w : k8x ? u8(gu16) : u8(L.sh_gu), p.scale = k8 ? L.sh_gu8.scale : nullptr;
            p.xb = xb, p.ldx = ld16, p.hs = s.hs;
            if constexpr (FMT == kNVFP4)   // dense_w4: f16 rows (xh, the routed experts' input) and hs as f16
                p.w = u8(L.sh_gu4.w), p.s = u8(L.sh_gu4.s), p.scale2 = L.sh_gu4.scale2, p.xb = xh;
            return tilecore::launch<TileCfg<FMT, 8>>(p, kMoeHidden, grid, gst, gpdl);
        };
        return w4 ? go(std::integral_constant<int, kNVFP4>{})
                  : k8 && !k8x ? go(std::integral_constant<int, kInt8>{}) : go(std::integral_constant<int, kBF16>{});
    };
    if (side) {
        if ((e = cudaEventRecord(s.fork, st)) != cudaSuccess) return e;
        if ((e = cudaStreamWaitEvent(s.side, s.fork, 0)) != cudaSuccess) return e;
        if ((e = shared_gu(s.side, false)) != cudaSuccess) return e;
        if ((e = cudaEventRecord(s.join, s.side)) != cudaSuccess) return e;
    }
    {
        RouterT p{};
        const int grid = dense(p, 17);
        p.wr = u8(L.router), p.wg = u8(L.gate_vec), p.xb = xb, p.ldx = ld16, p.lg = s.logits;
        if ((e = tilecore::launch<TileCfg<kBF16, 8>>(p, kMoeHidden, grid, st, pdl)) != cudaSuccess) return e;
    }
    if (L.batch_ecap > 0 && L.anchors && !L.force && ncap <= 128) {
        e = launch(wide_cap_kernel, 1, 256, 0, st, pdl, static_cast<const float*>(s.logits), ncap, n_live,
                   s.idx, s.w, s.cnt, L.anchors, L.batch_ecap);
        if (e != cudaSuccess) return e;
    } else if ((e = launch(p_route_kernel, (ncap + 7) / 8, 256, 0, st, pdl, static_cast<const float*>(s.logits), ncap, n_live,
                    L.force, s.idx, s.w, s.cnt)) != cudaSuccess)
        return e;
    if ((e = launch(p_plan_kernel, 1, 256, 0, st, pdl, static_cast<const int*>(s.cnt), s.cursor, qt, s.nq, s.qdone,
                    L.a8 || L.a4 ? a8::kBN : kExpBN)) != cudaSuccess)
        return e;
    if ((e = launch(p_scatter_kernel, (P + 255) / 256, 256, 0, st, pdl, static_cast<const int*>(s.idx), ncap, n_live,
                    s.cursor, s.spair, s.cnt)) != cudaSuccess)
        return e;
    if (!side && (e = shared_gu(st, pdl)) != cudaSuccess) return e;
    if ((e = L.a4   ? routed_a4(L, xh, ld16, ncap, n_live, s, st, pdl)
              : L.a8 ? routed_a8(L, xh, ld16, ncap, n_live, s, st, pdl)
                     : routed_a16(L, xh, ld16, s, st, pdl)) != cudaSuccess)
        return e;
    // the shared down after both parents (a PDL edge from the routed experts; its tiles wait for every parent grid
    // before they read hs, y or the weights of the rows)
    if (side && (e = cudaStreamWaitEvent(st, s.join, 0)) != cudaSuccess) return e;
    {
        auto go = [&](auto fmt) {
            constexpr int FMT = decltype(fmt)::value;
            auto down = [&](auto separate) {
                SharedDnT<FMT, decltype(separate)::value> p{};
                const int grid = dense(p, 128);
                p.w = FMT == kInt8 ? L.sh_dn8.w : k8x ? u8(dn16) : u8(L.sh_down), p.scale = k8 ? L.sh_dn8.scale : nullptr;
                p.hs = s.hs, p.lg = s.logits, p.wts = s.w, p.y = s.y, p.yf = L.yfmt, p.ldo = ldo;
                p.out = separate ? reinterpret_cast<float*>(s.h) : out;
                p.out_bf16 = s.out_bf16;
                if constexpr (FMT == kNVFP4) p.w = u8(L.sh_dn4.w), p.s = u8(L.sh_dn4.s), p.scale2 = L.sh_dn4.scale2;
                return tilecore::launch<TileCfg<FMT, FMT == kNVFP4 ? 2 : 4>>(p, kMoeInner, grid, st, pdl);
            };
            // The routed hidden rows are dead after the expert grid. Their storage
            // holds exactly one unrounded shared result per output channel.
            static_assert(kMoeTopK * kMoeInner * sizeof(uint16_t) == kMoeHidden * sizeof(float));
            if (ncap >= 1024 && L.yfmt == kMoeYf16 && s.out_bf16 && ldo == kMoeHidden &&
                reinterpret_cast<uintptr_t>(s.out_bf16) % alignof(uint2) == 0) {
                const auto err = down(std::true_type{});
                if (err != cudaSuccess) return err;
                return launch(combine4_kernel, ncap * (kMoeHidden / 4 / 256), 256, 0, st, pdl,
                              reinterpret_cast<const __half*>(s.y), s.w, s.logits, reinterpret_cast<const float*>(s.h),
                              s.out_bf16, ncap, n_live);
            }
            return down(std::false_type{});
        };
        e = w4 ? go(std::integral_constant<int, kNVFP4>{})
               : k8 && !k8x ? go(std::integral_constant<int, kInt8>{}) : go(std::integral_constant<int, kBF16>{});
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}
}  // namespace

cudaError_t moe_prompt(const MoeLayer& L, const float* x, int ldx, float* out, int ldo, int ncap, const int* n_live,
                       const MoePromptScratch& s, cudaStream_t st, bool pdl) {
    if (ncap < 1 || ncap > s.nmax || !x || (!out && !s.out_bf16) ||
        ldx < kMoeHidden || ldo < kMoeHidden || ldx % 4) return cudaErrorInvalidValue;
    return moe_prompt_impl(L, x, ldx, nullptr, nullptr, 0, out, ldo, ncap, n_live, s, st, pdl);
}

cudaError_t moe_prompt(const MoeLayer& L, const uint16_t* xb, const uint16_t* xh, int ldx, float* out, int ldo, int ncap,
                       const int* n_live, const MoePromptScratch& s, cudaStream_t st, bool pdl) {
    if (ncap < 1 || ncap > s.nmax || !xb || !xh || (!out && !s.out_bf16) ||
        ldx < kMoeHidden || ldo < kMoeHidden || ldx % 8) return cudaErrorInvalidValue;
    return moe_prompt_impl(L, nullptr, 0, xb, xh, ldx, out, ldo, ncap, n_live, s, st, pdl);
}

cudaError_t moe_prompt_routed(const MoeLayer& L, int ncap, const MoePromptScratch& s, cudaStream_t st) {
    const size_t Q = static_cast<size_t>(s.nmax) * kMoeTopK / kExpBN + kMoeExperts;
    cudaError_t e = cudaMemsetAsync(s.qdone, 0, Q * 4, st);
    if (e != cudaSuccess) return e;
    return L.a4   ? routed_a4(L, s.xh, kMoeHidden, ncap, nullptr, s, st, true)
         : L.a8 ? routed_a8(L, s.xh, kMoeHidden, ncap, nullptr, s, st, true)
                : routed_a16(L, s.xh, kMoeHidden, s, st, true);
}

void moe_interleave_gate_up(const uint8_t* gate, const uint8_t* up, size_t row_bytes, uint8_t* fused) {
    for (int i = 0; i < 64; ++i)
        for (int j = 0; j < 8; ++j) {
            std::memcpy(fused + (16 * i + j) * row_bytes, gate + (8 * i + j) * row_bytes, row_bytes);
            std::memcpy(fused + (16 * i + 8 + j) * row_bytes, up + (8 * i + j) * row_bytes, row_bytes);
        }
}

}  // namespace fp4::kern

// Bound probes (src/gpu/probe.h): this file's weight loads and product loops as family "moe" (probe builds only).
FP4_PROBE_FAMILY("moe")
