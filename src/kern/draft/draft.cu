// draft.cu - the DFlash 2 drafter's kernels (spec 08 section 4): commit, block of 8 rows through 5 layers, the
// candidates (through src/kern/head) and the selector's walk. Every product goes through src/kern/prod (canonical
// K-plan, design A1); the kernels here are the small per-row steps between them. Every sum has a fixed order that
// depends only on the row (or the slot's own positions), never on how many slots share the pass. README.md lists the
// rounding points; tools/ref/drafter_ref.py --engine computes the same steps in float64.
#include "src/kern/draft/draft.h"

#include "src/kern/prod/prod_core.cuh"
#include "src/kern/prod/ptx.cuh"
#include "src/gpu/philox.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <utility>
#include <vector>

namespace fp4::kern {
namespace {

using prodcore::launch;
using ptx::pdl_trigger;
using ptx::pdl_wait;

constexpr int N = kDraftHidden, B = kDraftBlock, D = kDraftHeadDim, RC = kDraftRingCells;
constexpr int kProdRows = 32;                                    // prod()'s row limit: more rows run as prod_rows tiles
constexpr int kGroups = (kDraftMaxSlots * kDraftDrafts + kProdRows - 1) / kProdRows;   // 32-row groups of rows 1..7
constexpr int kKeyChunk = 64;                                    // context keys per attention CTA
constexpr int kChunks = (kDraftWindow - 1 + kKeyChunk - 1) / kKeyChunk + 1;   // 33: 2047 keys at any alignment
constexpr int kPartStride = 132;                                 // m, l, o[128], 2 pad
constexpr int kVocab = kHeadVocab;
constexpr float kEps = 1e-6f;
constexpr int kCellElems = 2 * kDraftKvHeads * D;                // 512 bf16 per layer and position
constexpr int kQkv = N + 512;                                    // row of the fused q | k | v product (NVFP4)
constexpr int kRowsCounters = 256;                               // draft_prod_rows: one per 8 tiles (gate|up: 96)
constexpr int kPickBound = kDraftMaxSlots * kDraftDrafts * 32;   // hot screen from 9 rows: 32 running chunk maxima per row

// ---------------------------------------------------------------------------------------------- scratch layout
struct Layout {
    size_t cnt, r, a, dA, a1, q, kraw, vraw, Q, kvb, part, att, o, m, dM, m1, gt, up, sg, f, h, h7, g, logits, argmax,
        mx, lse, tid, tlogit, tlogprob, sid, sval, slp, qkv, head, lattice, path, ce, cc, ckv, a16, a1_16, att16, m16, m1_16, sg16, h7_16, c16,
        h7h, xid, xn, xz, rope, ck, total;
    int slots, rows;          // capacity: slots of a pass and their 8 rows each
};
constexpr size_t al(size_t x) { return (x + 255) & ~size_t(255); }
// Scratch for passes of up to `slots` slots (the layout is a function of the capacity only, never of ncap).
Layout layout(int slots) {
    Layout L{};
    L.m1 = L.sg = 0;
    L.slots = slots, L.rows = slots * B;
    const int kMaxRows = L.rows, kMaxRows7 = slots * kDraftDrafts;
    size_t o = 0;
    auto put = [&](size_t& f, size_t bytes) { f = o; o = al(o + bytes); };
    const size_t row = size_t(kMaxRows) * N * 4;
    put(L.cnt, 64 + 4 * kRowsCounters + 4 * kPickBound);   // the counts, draft_prod_rows' counters (cnt + 16), the
                                                           // hot screen's running maxima (cnt + 16 + kRowsCounters)
    put(L.r, row);
    put(L.a, row);
    put(L.dA, size_t(kMaxRows) * 512 * 4);
    put(L.a1, row * kDraftLayers);
    put(L.q, row);
    put(L.kraw, size_t(kMaxRows) * 256 * 4);
    put(L.vraw, size_t(kMaxRows) * 256 * 4);
    put(L.Q, row * kDraftLayers);
    put(L.kvb, size_t(kMaxRows) * 512 * 2);
    put(L.part, size_t(slots) * kDraftKvHeads * kChunks * 64 * kPartStride * 4);
    put(L.att, row * kDraftLayers);
    put(L.o, row);
    put(L.m, row);
    put(L.dM, size_t(kMaxRows) * 512 * 4);
    put(L.gt, size_t(kMaxRows) * kDraftFF * 4);
    put(L.up, size_t(kMaxRows) * kDraftFF * 4);
    put(L.f, row);
    put(L.h, row);
    put(L.h7, size_t(kMaxRows7) * N * 4);
    put(L.g, size_t(kMaxRows7) * kDraftRank * 4);
    put(L.logits, size_t(kMaxRows7) * kVocab * 4);
    put(L.argmax, kMaxRows * 4);
    put(L.mx, kMaxRows * 4);
    put(L.lse, kMaxRows * 4);
    put(L.tid, size_t(kMaxRows) * kDraftCand * 4);
    put(L.tlogit, size_t(kMaxRows) * kDraftCand * 4);
    put(L.tlogprob, size_t(kMaxRows) * kDraftCand * 4);
    put(L.qkv, size_t(kMaxRows) * kQkv * 4);
    put(L.sid, size_t(kMaxRows) * kDraftScreenK * 4);
    put(L.sval, size_t(kMaxRows) * kDraftScreenK * 4);
    put(L.slp, size_t(kMaxRows) * kDraftScreenK * 4);
    put(L.head, head_scratch_bytes() > head2_scratch_bytes() ? head_scratch_bytes() : head2_scratch_bytes());
    put(L.lattice, size_t(kMaxRows7) * kDraftCand * kDraftCand * 4);
    put(L.path, size_t(kMaxRows7) * kDraftCand * 4);
    put(L.ce, size_t(kDraftMaxCommit) * N * 4);
    put(L.cc, size_t(kDraftMaxCommit) * N * 4);
    put(L.ckv, size_t(kDraftMaxCommit) * 10 * 256 * 4);
    const size_t row16 = size_t(kMaxRows) * N * 2;   // BF16 copies of every product input (XFmt::x16)
    put(L.a16, row16);
    put(L.a1_16, row16);
    put(L.att16, row16);
    put(L.m16, row16);
    put(L.m1_16, row16);
    put(L.sg16, size_t(kMaxRows) * kDraftFF * 2);
    put(L.h7_16, size_t(kMaxRows7) * N * 2);
    put(L.c16, size_t(kDraftMaxCommit) * N * 2);
    put(L.h7h, size_t(kMaxRows7) * N * 2);           // f16 copy of h7: the NVFP4 screen's input (prod_rows tiles)
    put(L.xid, size_t(kMaxRows7) * kDraftExtra * 4);  // per row of rows 1..7: its ring's extra ids, count, exact scores
    put(L.xn, size_t(kMaxRows7) * 4);
    put(L.xz, size_t(kMaxRows7) * kDraftExtra * 4);
    put(L.rope, size_t(kMaxRows) * 128 * 4);         // RoPE (cos | sin) of each block row's position: embed_norm_kernel
    put(L.ck, size_t(kMaxRows7) * 2048 * 4);         // hot screen from 9 rows: the largest key of each 128 ids (draft_hot_pick)
    L.total = o;
    return L;
}

template <class T>
T* at(void* s, size_t off) { return reinterpret_cast<T*>(static_cast<uint8_t*>(s) + off); }

// cnt[0] = rows of the pass (8 n), cnt[1] = rows 1..7 (7 n), cnt[2] = slots n, cnt[4 + g] = live rows of group g of
// rows 1..7 (rows 32 g .. 32 g + 31; the head selection and rescoring take 32 rows per call), cnt[8 + g] = live rows of
// group g of the pass's rows (the block's 512-row products per 32 rows). Written by the pass's first kernel, which
// also zeroes cnt[16 ..] (kRowsCounters, draft_prod_rows' tile-group counters; every product leaves them zero, so this
// only matters for a fresh scratch) and the hot screen's running maxima after them (kPickBound; draft_screen_rows).

// ---------------------------------------------------------------------------------------------- device helpers
__device__ __forceinline__ float bf(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }
__device__ __forceinline__ uint16_t to_bf(float x) {   // RN-even
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
__device__ __forceinline__ float warp_sum(float v) {
    // xor butterfly: every lane ends with the same bits (a + b == b + a)
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// Sum over the 256 threads of a CTA: warp butterflies, then ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7)).
__device__ __forceinline__ float block_sum256(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    const float t = __fadd_rn(__fadd_rn(__fadd_rn(red[0], red[1]), __fadd_rn(red[2], red[3])),
                              __fadd_rn(__fadd_rn(red[4], red[5]), __fadd_rn(red[6], red[7])));
    __syncthreads();
    return t;
}
__device__ __forceinline__ float inv_rms(float sumsq, float n) {
    return __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(sumsq, n), kEps)));
}
// 8 consecutive f32 values
__device__ __forceinline__ void ld8(const float* p, float (&x)[8]) {
    const float4 a = __ldcg(reinterpret_cast<const float4*>(p)), b = __ldcg(reinterpret_cast<const float4*>(p) + 1);
    x[0] = a.x, x[1] = a.y, x[2] = a.z, x[3] = a.w, x[4] = b.x, x[5] = b.y, x[6] = b.z, x[7] = b.w;
}
__device__ __forceinline__ void st8(float* p, const float (&x)[8]) {
    reinterpret_cast<float4*>(p)[0] = make_float4(x[0], x[1], x[2], x[3]);
    reinterpret_cast<float4*>(p)[1] = make_float4(x[4], x[5], x[6], x[7]);
}
__device__ __forceinline__ void ld8bf(const uint16_t* p, float (&x)[8]) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) x[2 * i] = __uint_as_float(w[i] << 16), x[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
}
__device__ __forceinline__ void st8bf(uint16_t* p, const float (&x)[8]) {
    uint4 v;
    v.x = uint32_t(to_bf(x[0])) | uint32_t(to_bf(x[1])) << 16;
    v.y = uint32_t(to_bf(x[2])) | uint32_t(to_bf(x[3])) << 16;
    v.z = uint32_t(to_bf(x[4])) | uint32_t(to_bf(x[5])) << 16;
    v.w = uint32_t(to_bf(x[6])) | uint32_t(to_bf(x[7])) << 16;
    *reinterpret_cast<uint4*>(p) = v;
}
__device__ __forceinline__ uint16_t to_h(float x) { return __half_as_ushort(__float2half_rn(x)); }   // RN-even
__device__ __forceinline__ uint16_t to_x16(float x, bool f16) { return f16 ? to_h(x) : to_bf(x); }
// A product input row: BF16 for the BF16 matrices, f16 for the NVFP4 ones (draft_compress).
__device__ __forceinline__ void st8x(uint16_t* p, const float (&x)[8], bool f16) {
    if (!f16) return st8bf(p, x);
    uint4 v;
    v.x = uint32_t(to_h(x[0])) | uint32_t(to_h(x[1])) << 16;
    v.y = uint32_t(to_h(x[2])) | uint32_t(to_h(x[3])) << 16;
    v.z = uint32_t(to_h(x[4])) | uint32_t(to_h(x[5])) << 16;
    v.w = uint32_t(to_h(x[6])) | uint32_t(to_h(x[7])) << 16;
    *reinterpret_cast<uint4*>(p) = v;
}
// Row of 2048 held 8 per thread (thread t: channels 8t .. 8t + 7): y = (x * inv_rms) * w, sums in a fixed order.
// out16 (may be null): the same row rounded to BF16, the input of the next product.
// wv: this thread's 8 norm weights (loaded early: they do not depend on the previous kernel).
__device__ __forceinline__ void rms_row(const float (&x)[8], const float (&wv)[8], float* out, float* red,
                                        uint16_t* out16 = nullptr, bool f16 = false) {
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss = __fmaf_rn(x[j], x[j], ss);
    const float inv = inv_rms(block_sum256(ss, red), float(N));
    float y[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = __fmul_rn(__fmul_rn(x[j], inv), wv[j]);
    st8(out + threadIdx.x * 8, y);
    if (out16) st8x(out16 + threadIdx.x * 8, y, f16);
}
__device__ __forceinline__ int live(const int* n_live, int ncap) { return n_live ? min(ncap, *n_live) : ncap; }

// RoPE table of one position into shared memory: cs[d] = cos, cs[64 + d] = sin of f32(f32(P) * theta[d]) (in double,
// rounded once). Called by threads 0..63; the caller syncs.
struct Theta {
    float t[64];
};
__device__ __forceinline__ void rope_entry(int pos, const Theta& th, float* cs, int d) {
    const float ang = __fmul_rn(float(pos), th.t[d]);
    cs[d] = float(cos(double(ang)));
    cs[64 + d] = float(sin(double(ang)));
}

// ---------------------------------------------------------------------------------------------- commit kernels
__global__ void __launch_bounds__(256) commit_norm_kernel(const float* e, float* c, uint16_t* c16, const uint16_t* w,
                                                          int ncap, const int* n_live, bool f16) {
    __shared__ float red[8];
    pdl_trigger();
    float wv[8];
    ld8bf(w + threadIdx.x * 8, wv);
    pdl_wait();
    const int row = blockIdx.x;
    if (row >= live(n_live, ncap)) return;
    float x[8];
    ld8(e + size_t(row) * N + threadIdx.x * 8, x);
    rms_row(x, wv, c + size_t(row) * N, red, c16 + size_t(row) * N, f16);
}

struct CommitStore {
    const float* kv;          // [row][10][256]: layer l: k at 2l, v at 2l + 1
    const DraftCommitRow* rows;
    const int* n_live;
    const int* ring_end;
    uint16_t* ring_kv;
    int* ring_tag;
    const uint16_t* k_norm[kDraftLayers];
    int ncap;
    Theta th;
};
// One CTA per row, 10 warps: warp w = (layer w / 2, kv head w % 2) norms and rotates a key; all threads round the
// values. The tag is written last, after every cell of the position.
__global__ void __launch_bounds__(320) commit_store_kernel(const CommitStore a) {
    __shared__ float cs[128];
    pdl_trigger();
    pdl_wait();
    const int row = blockIdx.x;
    if (row >= live(a.n_live, a.ncap)) return;
    const DraftCommitRow cr = a.rows[row];
    if (a.ring_end && cr.pos >= a.ring_end[cr.ring]) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < 64) rope_entry(cr.pos, a.th, cs, tid);
    __syncthreads();
    const int cell = cr.pos % RC;
    const float* kvr = a.kv + size_t(row) * 2560;
    {
        const int l = warp >> 1, g = warp & 1;
        const float* k = kvr + 2 * l * 256 + g * 128;
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = __ldcg(k + lane + 32 * j);
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) ss = __fmaf_rn(x[j], x[j], ss);
        const float inv = inv_rms(warp_sum(ss), float(D));
        float xn[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) xn[j] = __fmul_rn(__fmul_rn(x[j], inv), bf(a.k_norm[l][lane + 32 * j]));
        uint16_t* dst = a.ring_kv + (size_t(cr.ring * kDraftLayers + l) * RC + cell) * kCellElems + g * 128;
#pragma unroll
        for (int j = 0; j < 2; ++j) {   // pairs (d, d + 64), d = lane + 32 j
            const int d = lane + 32 * j;
            const float c = cs[d], s = cs[64 + d];
            const float y1 = __fsub_rn(__fmul_rn(xn[j], c), __fmul_rn(xn[j + 2], s));
            const float y2 = __fadd_rn(__fmul_rn(xn[j + 2], c), __fmul_rn(xn[j], s));
            dst[d] = to_bf(y1);
            dst[d + 64] = to_bf(y2);
        }
    }
    for (int i = tid; i < kDraftLayers * 256; i += 320) {
        const int l = i >> 8, j = i & 255;
        a.ring_kv[(size_t(cr.ring * kDraftLayers + l) * RC + cell) * kCellElems + 256 + j] =
            to_bf(__ldcg(kvr + (2 * l + 1) * 256 + j));
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        a.ring_tag[size_t(cr.ring) * RC + cell] = cr.pos;
    }
}

// ---------------------------------------------------------------------------------------------- block kernels
// B0 + B1 of layer 0: the anchor's and the mask's embedding rows (unscaled), r = x, a = rms(x). Also the pass's
// live counts, and the RoPE table of the row's position for all 5 layers (rope[row][cos 64 | sin 64]). One CTA per row.
__global__ void __launch_bounds__(256) embed_norm_kernel(const DraftSlot* slots, int ncap, const int* n_live,
                                                         const uint16_t* embed, const uint16_t* w, float* r, float* a,
                                                         uint16_t* a16, int* cnt, bool f16, float* rope, const Theta th) {
    __shared__ float red[8];
    pdl_trigger();
    float wv[8];
    ld8bf(w + threadIdx.x * 8, wv);
    pdl_wait();
    const int n = live(n_live, ncap);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        cnt[0] = B * n, cnt[1] = kDraftDrafts * n, cnt[2] = n;
        for (int g = 0; g < kGroups; ++g) cnt[4 + g] = min(kProdRows, max(0, kDraftDrafts * n - kProdRows * g));
        for (int g = 0; g < 4; ++g) cnt[8 + g] = min(kProdRows, max(0, B * n - kProdRows * g));
    }
    if (blockIdx.x == 0)
        for (int i = threadIdx.x; i < kRowsCounters + kPickBound; i += blockDim.x) cnt[16 + i] = 0;
    const int row = blockIdx.x, s = row / B, i = row % B;
    if (s >= n) return;
    const DraftSlot sl = slots[s];
    const int tok = i == 0 ? sl.anchor : kDraftMask;
    float x[8];
    ld8bf(embed + size_t(tok) * N + threadIdx.x * 8, x);
    if (threadIdx.x < 64) rope_entry(sl.pos + i, th, rope + size_t(row) * 128, threadIdx.x);
    st8(r + size_t(row) * N + threadIdx.x * 8, x);
    rms_row(x, wv, a + size_t(row) * N, red, a16 + size_t(row) * N, f16);
}

struct ConvNorm {
    const float* x;           // conv input rows [R][2048]
    const float* d;           // kernel deltas [R][512] (side * 256 + tap * 128 + group)
    const uint16_t* base;     // base_kernel [2][2][2048]
    int side;
    float* r;                 // residual, in and out
    const uint16_t* w;        // norm weight
    float* out;               // f32 result rows [R][2048] (conv_kernel: may be null)
    uint16_t* out16;          // the same rows in BF16 (product input)
    float* h7;                // final layer: rows 1..7 also go here, compact [n * 7][2048]; else nullptr
    uint16_t* h7_16;
    const int* cnt;
    bool f16 = false;         // out16 in f16 (the next product is NVFP4), else BF16
    uint16_t* h7h = nullptr;  // final layer: rows 1..7 also in f16 (the NVFP4 screen's input)
};
// The conv's base kernel taps of this thread's 8 channels (weights: loaded before the wait on the previous kernel).
__device__ __forceinline__ void conv_base(const ConvNorm& a, float (&b0)[8], float (&b1)[8]) {
    const int c0 = threadIdx.x * 8;
    ld8bf(a.base + a.side * 2 * N + c0, b0);
    ld8bf(a.base + a.side * 2 * N + N + c0, b1);
}
__device__ __forceinline__ void conv8(const ConvNorm& a, int row, const float (&b0)[8], const float (&b1)[8],
                                      float (&y)[8]) {
    const int i = row % B, c0 = threadIdx.x * 8, grp = c0 >> 4;
    const float d0 = __ldcg(a.d + size_t(row) * 512 + a.side * 256 + grp);
    const float d1 = __ldcg(a.d + size_t(row) * 512 + a.side * 256 + 128 + grp);
    float x[8], xp[8];
    ld8(a.x + size_t(row) * N + c0, x);
    if (i > 0) ld8(a.x + size_t(row - 1) * N + c0, xp);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float k0 = __fadd_rn(b0[j], d0), k1 = __fadd_rn(b1[j], d1);
        y[j] = i > 0 ? __fadd_rn(__fmul_rn(k0, x[j]), __fmul_rn(k1, xp[j])) : __fmul_rn(k0, x[j]);
    }
}
// conv (B9 / B14) + residual add + norm (B10 / next layer's B1 / B15). One CTA per row.
__global__ void __launch_bounds__(256) conv_addnorm_kernel(const ConvNorm a) {
    __shared__ float red[8];
    pdl_trigger();
    float b0[8], b1[8], wv[8];
    conv_base(a, b0, b1);
    ld8bf(a.w + threadIdx.x * 8, wv);
    pdl_wait();
    const int row = blockIdx.x;
    if (row >= a.cnt[0]) return;
    float y[8], r[8];
    float* rp = a.r + size_t(row) * N + threadIdx.x * 8;
    ld8(rp, r);
    conv8(a, row, b0, b1, y);
#pragma unroll
    for (int j = 0; j < 8; ++j) r[j] = __fadd_rn(r[j], y[j]);
    st8(rp, r);
    rms_row(r, wv, a.out + size_t(row) * N, red, a.out16 ? a.out16 + size_t(row) * N : nullptr, a.f16);
    if (a.h7 && row % B > 0) {
        float h[8];
        ld8(a.out + size_t(row) * N + threadIdx.x * 8, h);   // this thread's own values
        const size_t r7 = size_t(row / B * kDraftDrafts + row % B - 1) * N + threadIdx.x * 8;
        st8(a.h7 + r7, h);
        st8bf(a.h7_16 + r7, h);
        if (a.h7h) st8x(a.h7h + r7, h, true);
    }
}
// conv on the input side (B3, B12). One CTA per row.
__global__ void __launch_bounds__(256) conv_kernel(const ConvNorm a) {
    pdl_trigger();
    float b0[8], b1[8];
    conv_base(a, b0, b1);
    pdl_wait();
    const int row = blockIdx.x;
    if (row >= a.cnt[0]) return;
    float y[8];
    conv8(a, row, b0, b1, y);
    if (a.out) st8(a.out + size_t(row) * N + threadIdx.x * 8, y);
    st8x(a.out16 + size_t(row) * N + threadIdx.x * 8, y, a.f16);
}

struct QkPrep {
    const float* q;           // [R][ldq], 2048 used
    const float* k;           // [R][ldkv], 256 used
    const float* v;           // [R][ldkv], 256 used
    const uint16_t* q_norm;
    const uint16_t* k_norm;
    const DraftSlot* slots;
    const int* cnt;
    float* Q;                 // [R][2048] f32
    uint16_t* kvb;            // [R][K 256 | V 256] bf16
    const float* rope;        // [R][cos 64 | sin 64] (embed_norm_kernel)
    int ldq = N, ldkv = 256;
};
// One head of 128 (one warp, lane holds dims lane + 32 j): per-head norm (weights wn of the same dims), then RoPE with
// the position's table cs (pairs d, d + 64). y[j] = the result at dim lane + 32 j.
__device__ __forceinline__ void head_prep(const float (&x)[4], const float (&wn)[4], const float* cs, float (&y)[4]) {
    const int lane = threadIdx.x & 31;
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) ss = __fmaf_rn(x[j], x[j], ss);
    const float inv = inv_rms(warp_sum(ss), float(D));
    float xn[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) xn[j] = __fmul_rn(__fmul_rn(x[j], inv), wn[j]);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int d = lane + 32 * j;
        const float c = cs[d], s = cs[64 + d];
        y[j] = __fsub_rn(__fmul_rn(xn[j], c), __fmul_rn(xn[j + 2], s));
        y[j + 2] = __fadd_rn(__fmul_rn(xn[j + 2], c), __fmul_rn(xn[j], s));
    }
}
// B5 + B6: per-head norm and RoPE at the row's position. Warps 0..15: query heads, 16..17: key heads; all threads
// round the values to BF16. (The tensor-core attention does this itself: attn_tc_kernel.)
__global__ void __launch_bounds__(576) qk_prep_kernel(const QkPrep a) {
    __shared__ float cs[128];
    pdl_trigger();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool isq = warp < kDraftHeads;
    const uint16_t* w = isq ? a.q_norm : a.k_norm;
    float wn[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wn[j] = bf(w[lane + 32 * j]);
    pdl_wait();
    const int row = blockIdx.x;
    if (row >= a.cnt[0]) return;
    if (tid < 128) cs[tid] = __ldcg(a.rope + size_t(row) * 128 + tid);
    const float* src = isq ? a.q + size_t(row) * a.ldq + warp * D : a.k + size_t(row) * a.ldkv + (warp - 16) * D;
    float x[4], y[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = __ldcg(src + lane + 32 * j);
    __syncthreads();
    head_prep(x, wn, cs, y);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (isq) a.Q[size_t(row) * N + warp * D + lane + 32 * j] = y[j];
        else a.kvb[size_t(row) * 512 + (warp - 16) * D + lane + 32 * j] = to_bf(y[j]);
    }
    if (tid < 256) a.kvb[size_t(row) * 512 + 256 + tid] = to_bf(__ldcg(a.v + size_t(row) * a.ldkv + tid));
}

// The context keys a slot's block reads: positions j0 .. p - 1, cut into chunks at multiples of kKeyChunk.
struct Ctx {
    int j0, c0, nch;
};
template <int CH = kKeyChunk>
__device__ __forceinline__ Ctx context(const DraftSlot& s) {
    Ctx c;
    c.j0 = max(max(s.lo, s.pos - (kDraftWindow - 1)), 0);
    c.c0 = c.j0 / CH;
    c.nch = s.pos > c.j0 ? (s.pos - 1) / CH - c.c0 + 1 : 0;
    return c;
}
__device__ const float kScale = 0.08838834764831845f;   // f32(1 / sqrt(128))

struct Attn {
    const float* Q;           // [R][2048]
    const uint16_t* kvb;      // [R][512]
    const uint16_t* ring_kv;  // ring of layer l: + (ring * 5 + l) * RC * 512
    const int* ring_tag;
    int layer;
    const DraftSlot* slots;
    const int* cnt;
    float* part;              // [slot][g][chunk][64 queries][kPartStride]
    float* att;               // [R][2048]
    uint16_t* att16;          // [R][2048] the same, BF16 (o_proj's input, design A1 rounding); f16 if f16
    bool f16 = false;
};
// B7, context part: one CTA per (slot, kv head g, chunk of 64 positions). Its 64 queries are (row i, head 8 g + hh),
// query index i * 8 + hh. Partial softmax per query over the chunk's valid keys: max m, l = sum of exp(s - m) in
// position order, o = sum of exp(s - m) v in position order. Each score is one f32 FMA chain over d = 0..127.
// Shared rows are padded (Q 132 floats, K/V 136 bf16, P 68 floats) so the threads of a warp hit distinct banks.
// P reuses the keys' space (68.6 KB in all: 3 CTAs per SM). 32 keys per CTA was measured slower: 2,211 against
// 2,105 us per 1-slot block, 3,264 against 2,892 us for 4 slots.
constexpr int kQS = 132, kKS = 136, kPS = kKeyChunk + 4, kKK = kKeyChunk / 8;
static_assert(64 * kPS * 4 == kKeyChunk * kKS * 2, "P must fit the keys' space");
constexpr size_t kAttnSmem = size_t(64) * kQS * 4 + 2 * size_t(kKeyChunk) * kKS * 2;
__global__ void __launch_bounds__(256) attn_chunk_kernel(const Attn a) {
    extern __shared__ __align__(16) uint8_t sm[];
    float* Qs = reinterpret_cast<float*>(sm);                       // [64][kQS]
    uint16_t* Ks = reinterpret_cast<uint16_t*>(sm + 64 * kQS * 4);  // [kKeyChunk][kKS]; later P [64 q][kPS] f32
    uint16_t* Vs = Ks + kKeyChunk * kKS;                            // [kKeyChunk][kKS]
    float* P = reinterpret_cast<float*>(Ks);
    __shared__ int ok[kKeyChunk];
    pdl_trigger();
    pdl_wait();
    const int s = blockIdx.x, g = blockIdx.y, z = blockIdx.z;
    if (s >= a.cnt[2]) return;
    const DraftSlot sl = a.slots[s];
    const Ctx cx = context(sl);
    if (z >= cx.nch) return;
    const int kb = max(cx.j0, (cx.c0 + z) * kKeyChunk), ke = min(sl.pos, (cx.c0 + z + 1) * kKeyChunk);
    const int tid = threadIdx.x;
    for (int i = tid; i < 64 * 32; i += 256) {
        const int qi = i >> 5, d4 = (i & 31) * 4;
        const int row = s * B + (qi >> 3), h = g * 8 + (qi & 7);
        *reinterpret_cast<float4*>(Qs + qi * kQS + d4) =
            __ldcg(reinterpret_cast<const float4*>(a.Q + size_t(row) * N + h * D + d4));
    }
    // keys and values of positions kb + k, k < ke - kb; cells whose tag is not their position are invalid
    const uint16_t* base = a.ring_kv + size_t(sl.ring * kDraftLayers + a.layer) * RC * kCellElems;
    for (int i = tid; i < kKeyChunk * 16 * 2; i += 256) {
        const int k = i >> 5, part = (i >> 4) & 1, c8 = (i & 15) * 8;
        const int j = kb + k;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (j < ke) v = *reinterpret_cast<const uint4*>(base + size_t(j % RC) * kCellElems + part * 256 + g * D + c8);
        *reinterpret_cast<uint4*>((part ? Vs : Ks) + k * kKS + c8) = v;
    }
    if (tid < kKeyChunk) {
        const int j = kb + tid;
        ok[tid] = j < ke && a.ring_tag[size_t(sl.ring) * RC + j % RC] == j;
    }
    __syncthreads();
    // scores: thread -> queries 2 qp, 2 qp + 1 (same row), keys kg + 8 kk
    const int qp = tid >> 3, kg = tid & 7, q0 = 2 * qp, i = qp >> 2;
    const int lowi = max(sl.lo, sl.pos + i - (kDraftWindow - 1));   // row i's own lower bound
    float s0[kKK], s1[kKK];
#pragma unroll
    for (int kk = 0; kk < kKK; ++kk) s0[kk] = 0.f, s1[kk] = 0.f;
#pragma unroll 4
    for (int d = 0; d < D; d += 2) {
        const float2 qa = *reinterpret_cast<const float2*>(Qs + q0 * kQS + d);
        const float2 qb = *reinterpret_cast<const float2*>(Qs + (q0 + 1) * kQS + d);
#pragma unroll
        for (int kk = 0; kk < kKK; ++kk) {
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(Ks + (kg + 8 * kk) * kKS + d);
            const float k0 = __uint_as_float(kw << 16), k1 = __uint_as_float(kw & 0xFFFF0000u);
            s0[kk] = __fmaf_rn(qa.y, k1, __fmaf_rn(qa.x, k0, s0[kk]));
            s1[kk] = __fmaf_rn(qb.y, k1, __fmaf_rn(qb.x, k0, s1[kk]));
        }
    }
    float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
    for (int kk = 0; kk < kKK; ++kk) {
        const int k = kg + 8 * kk;
        const bool valid = ok[k] && kb + k >= lowi;
        s0[kk] = valid ? __fmul_rn(s0[kk], kScale) : -INFINITY;
        s1[kk] = valid ? __fmul_rn(s1[kk], kScale) : -INFINITY;
        m0 = fmaxf(m0, s0[kk]);
        m1 = fmaxf(m1, s1[kk]);
    }
#pragma unroll
    for (int o = 1; o <= 4; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    __syncthreads();   // the keys' space becomes P
#pragma unroll
    for (int kk = 0; kk < kKK; ++kk) {
        const int k = kg + 8 * kk;
        P[q0 * kPS + k] = s0[kk] == -INFINITY ? 0.f : expf(__fsub_rn(s0[kk], m0));
        P[(q0 + 1) * kPS + k] = s1[kk] == -INFINITY ? 0.f : expf(__fsub_rn(s1[kk], m1));
    }
    __syncthreads();
    float* outb = a.part + (size_t(s * kDraftKvHeads + g) * kChunks + z) * 64 * kPartStride;
    if (kg < 2) {
        const int q = q0 + kg;
        float l = 0.f;
        for (int k = 0; k < kKeyChunk; ++k) l = __fadd_rn(l, P[q * kPS + k]);
        outb[q * kPartStride] = kg ? m1 : m0;
        outb[q * kPartStride + 1] = l;
    }
    // o: thread -> query qi, dims 32 kq .. 32 kq + 31, keys in order
    const int qi = tid >> 2, kq = tid & 3;
    float o[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) o[j] = 0.f;
    for (int k = 0; k < kKeyChunk; ++k) {
        const float p = P[qi * kPS + k];
        const uint16_t* vr = Vs + k * kKS + kq * 32;
#pragma unroll
        for (int j = 0; j < 32; j += 2) {
            const uint32_t vw = *reinterpret_cast<const uint32_t*>(vr + j);
            o[j] = __fmaf_rn(p, __uint_as_float(vw << 16), o[j]);
            o[j + 1] = __fmaf_rn(p, __uint_as_float(vw & 0xFFFF0000u), o[j + 1]);
        }
    }
    float* out = outb + qi * kPartStride;
#pragma unroll
    for (int j = 0; j < 32; j += 4) *reinterpret_cast<float4*>(out + 4 + kq * 32 + j) = make_float4(o[j], o[j + 1], o[j + 2], o[j + 3]);
}
// out[2], out[3] are padding; o starts at out[4] so it is 16-byte aligned.

// B7, context part on tensor cores (DraftModel::tc_attn): one CTA per (slot, kv head g, chunk of 128 key positions),
// 4 warps, warp w = queries 16 w .. 16 w + 15 (rows 2 w, 2 w + 1); partial results in attn_chunk_kernel's layout,
// merged by attn_merge_kernel<kTcChunk>. Q, K, V and P in f16 (K and V converted from the BF16 cells), f32 accumulate
// (mma.m16n8k16): S = Q K^T over the 128 keys at once, the chunk's softmax in registers, O = P V with P straight from
// the S fragments and V's fragments by ldmatrix.trans. Fixed orders: a slot's results depend only on its own rows and
// cells. Measured: 1 slot 20 us per layer with 64-key chunks and a transposed V store, merge 13 us (33 chunks).
// B5 + B6 (qk_prep_kernel's work) are folded in: warp w norms and rotates its own 16 queries from the q | k | v
// product (the same arithmetic as qk_prep_kernel, head_prep) into shared memory as f16 (the bits pack_f16 gave of
// the f32 Q); the CTAs of chunk 0 also write the f32 Q and the block's BF16 keys and values for attn_merge_kernel
// (they run even when the slot has no context). The chunk's tags and the first half of its cells are loaded before
// that work, the second half after it, so their latency overlaps it.
constexpr int kTcChunk = 128, kTcS = 136;   // keys per CTA; f16 row stride of K, V and Q in shared memory
constexpr size_t kTcSmem = size_t(2) * kTcChunk * kTcS * 2 + size_t(64) * kTcS * 2;
__device__ __forceinline__ void ldsm_x4_trans(uint32_t (&r)[4], const void* p) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
// 16 of a thread's 32 pieces of the chunk's cells (piece i = tid + 128 u: key i / 32, K or V, 8 dims): raw BF16
template <int U0>
__device__ __forceinline__ void tc_cells_load(const uint16_t* base, int kb, int ke, int g, uint4 (&raw)[16]) {
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        const int i = threadIdx.x + 128 * (U0 + u), k = i >> 5, part = (i >> 4) & 1, c8 = (i & 15) * 8, j = kb + k;
        raw[u] = make_uint4(0, 0, 0, 0);
        if (j < ke) raw[u] = *reinterpret_cast<const uint4*>(base + size_t(j % RC) * kCellElems + part * 256 + g * D + c8);
    }
}
// ... as f16 into Ks / Vs, zero where the cell's tag is not its position
template <int U0>
__device__ __forceinline__ void tc_cells_store(const uint4 (&raw)[16], const int* ok, uint16_t* Ks, uint16_t* Vs) {
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        const int i = threadIdx.x + 128 * (U0 + u), k = i >> 5, part = (i >> 4) & 1, c8 = (i & 15) * 8;
        const uint4 v = ok[k] ? raw[u] : make_uint4(0, 0, 0, 0);
        const uint32_t wv[4] = {v.x, v.y, v.z, v.w};
        uint32_t h[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) h[e] = ptx::pack_f16(__uint_as_float(wv[e] << 16), __uint_as_float(wv[e] & 0xFFFF0000u));
        *reinterpret_cast<uint4*>((part ? Vs : Ks) + k * kTcS + c8) = make_uint4(h[0], h[1], h[2], h[3]);
    }
}
// The parts both tensor-core attention kernels share (attn_tc_kernel, attn_tc2_kernel): the same arithmetic in the
// same order, so both give the same bits.
// B5 + B6 for warp w's queries qi = 16 w + u (block row qi / 8, head g * 8 + qi % 8), 8 at a time, into Qh as f16;
// chunk 0 also writes the f32 Q and the block's own BF16 keys and values (kv head g) for the merge.
__device__ __forceinline__ void tc_qprep(const QkPrep& p, int s, int g, int z, const float (&qn)[4], const float (&kn)[4],
                                         const float* cs, uint16_t* Qh) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2) {
        float x[8][4];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float* src = p.q + size_t(s * B + 2 * w + h2) * p.ldq + (g * 8 + u) * D;
#pragma unroll
            for (int j = 0; j < 4; ++j) x[u][j] = __ldcg(src + lane + 32 * j);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = 2 * w + h2, qi = 8 * i + u;
            float y[4];
            head_prep(x[u], qn, cs + i * 128, y);
#pragma unroll
            for (int j = 0; j < 4; ++j) Qh[qi * kTcS + lane + 32 * j] = to_h(y[j]);
            if (z == 0) {
                float* Qr = p.Q + size_t(s * B + i) * N + (g * 8 + u) * D;
#pragma unroll
                for (int j = 0; j < 4; ++j) Qr[lane + 32 * j] = y[j];
            }
        }
    }
    if (z == 0) {   // the block's own keys (kv head g, rows 2 w, 2 w + 1) and values, BF16, for the merge
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int i = 2 * w + u;
            const float* src = p.k + size_t(s * B + i) * p.ldkv + g * D;
            float x[4], y[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) x[j] = __ldcg(src + lane + 32 * j);
            head_prep(x, kn, cs + i * 128, y);
#pragma unroll
            for (int j = 0; j < 4; ++j) p.kvb[size_t(s * B + i) * 512 + g * D + lane + 32 * j] = to_bf(y[j]);
        }
        for (int e = tid; e < B * 128; e += 128) {
            const int i = e >> 7, d = e & 127;
            p.kvb[size_t(s * B + i) * 512 + 256 + g * D + d] = to_bf(__ldcg(p.v + size_t(s * B + i) * p.ldkv + g * D + d));
        }
    }
}
// Q fragments of the warp's rows r0 = 16 w + gq and r1 = r0 + 8
__device__ __forceinline__ void tc_qfrag(const uint16_t* Qh, int r0, int r1, int t, uint32_t (&qa)[8][4]) {
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        qa[ks][0] = *reinterpret_cast<const uint32_t*>(Qh + r0 * kTcS + 16 * ks + 2 * t);
        qa[ks][1] = *reinterpret_cast<const uint32_t*>(Qh + r1 * kTcS + 16 * ks + 2 * t);
        qa[ks][2] = *reinterpret_cast<const uint32_t*>(Qh + r0 * kTcS + 16 * ks + 8 + 2 * t);
        qa[ks][3] = *reinterpret_cast<const uint32_t*>(Qh + r1 * kTcS + 16 * ks + 8 + 2 * t);
    }
}
constexpr int kTcNT = kTcChunk / 8;
// S = Q K^T over the chunk's 128 keys (Ks: [key][kTcS] f16)
__device__ __forceinline__ void tc_scores(const uint32_t (&qa)[8][4], const uint16_t* Ks, int gq, int t, float (&sc)[kTcNT][4]) {
#pragma unroll
    for (int nt = 0; nt < kTcNT; ++nt) {
        sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
        const uint16_t* kr = Ks + (8 * nt + gq) * kTcS + 2 * t;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(kr + 16 * ks),
                                   *reinterpret_cast<const uint32_t*>(kr + 16 * ks + 8)};
            ptx::mma_f16(sc[nt], qa[ks], b);
        }
    }
}
// The chunk's softmax in registers: masking (tags, window, lo), scale, row max m, exp, row sum l
__device__ __forceinline__ void tc_softmax(float (&sc)[kTcNT][4], const int* ok, const DraftSlot& sl, int kb, int r0, int r1,
                                           int t, float& m0, float& m1, float& l0, float& l1) {
    const int low0 = max(sl.lo, sl.pos + (r0 >> 3) - (kDraftWindow - 1));
    const int low1 = max(sl.lo, sl.pos + (r1 >> 3) - (kDraftWindow - 1));
    m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < kTcNT; ++nt)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int k = 8 * nt + 2 * t + c;
            const bool v = ok[k];
            sc[nt][c] = v && kb + k >= low0 ? __fmul_rn(sc[nt][c], kScale) : -INFINITY;
            sc[nt][2 + c] = v && kb + k >= low1 ? __fmul_rn(sc[nt][2 + c], kScale) : -INFINITY;
            m0 = fmaxf(m0, sc[nt][c]);
            m1 = fmaxf(m1, sc[nt][2 + c]);
        }
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    l0 = 0.f, l1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < kTcNT; ++nt)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            sc[nt][c] = sc[nt][c] == -INFINITY ? 0.f : expf(__fsub_rn(sc[nt][c], m0));
            sc[nt][2 + c] = sc[nt][2 + c] == -INFINITY ? 0.f : expf(__fsub_rn(sc[nt][2 + c], m1));
            l0 = __fadd_rn(l0, sc[nt][c]);
            l1 = __fadd_rn(l1, sc[nt][2 + c]);
        }
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
        l0 = __fadd_rn(l0, __shfl_xor_sync(0xffffffffu, l0, o));
        l1 = __fadd_rn(l1, __shfl_xor_sync(0xffffffffu, l1, o));
    }
}
// O = P V (Vs: [key][kTcS] f16) and the chunk's partial result (m, l, o) of rows r0, r1 into part
__device__ __forceinline__ void tc_pv_store(const float (&sc)[kTcNT][4], const uint16_t* Vs, const Attn& a, int s, int g,
                                            int z, int r0, int r1, int t, float m0, float m1, float l0, float l1) {
    const int lane = threadIdx.x & 31;
    float oc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) oc[nt][0] = oc[nt][1] = oc[nt][2] = oc[nt][3] = 0.f;
    // ldmatrix lanes: matrix mi = lane / 8 -> keys 16 kk + 8 (mi & 1) + lane % 8, dims 8 nt + 8 (mi >> 1)
    const int lk = 8 * ((lane >> 3) & 1) + (lane & 7), ld = 8 * (lane >> 4);
#pragma unroll
    for (int kk = 0; kk < kTcNT / 2; ++kk) {
        const uint32_t pa[4] = {ptx::pack_f16(sc[2 * kk][0], sc[2 * kk][1]), ptx::pack_f16(sc[2 * kk][2], sc[2 * kk][3]),
                                ptx::pack_f16(sc[2 * kk + 1][0], sc[2 * kk + 1][1]),
                                ptx::pack_f16(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
#pragma unroll
        for (int nt = 0; nt < 16; nt += 2) {
            uint32_t r[4];
            ldsm_x4_trans(r, Vs + (16 * kk + lk) * kTcS + 8 * nt + ld);
            const uint32_t b0[2] = {r[0], r[1]}, b1[2] = {r[2], r[3]};
            ptx::mma_f16(oc[nt], pa, b0);
            ptx::mma_f16(oc[nt + 1], pa, b1);
        }
    }
    float* outb = a.part + (size_t(s * kDraftKvHeads + g) * kChunks + z) * 64 * kPartStride;
    float* o0 = outb + r0 * kPartStride;
    float* o1 = outb + r1 * kPartStride;
    if (t == 0) o0[0] = m0, o0[1] = l0, o1[0] = m1, o1[1] = l1;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        *reinterpret_cast<float2*>(o0 + 4 + 8 * nt + 2 * t) = make_float2(oc[nt][0], oc[nt][1]);
        *reinterpret_cast<float2*>(o1 + 4 + 8 * nt + 2 * t) = make_float2(oc[nt][2], oc[nt][3]);
    }
}

__global__ void __launch_bounds__(128) attn_tc_kernel(const Attn a, const QkPrep p) {
    extern __shared__ __align__(16) uint8_t smt[];
    uint16_t* Ks = reinterpret_cast<uint16_t*>(smt);   // [128 keys][kTcS] f16
    uint16_t* Vs = Ks + kTcChunk * kTcS;                // [128 keys][kTcS] f16
    uint16_t* Qh = Vs + kTcChunk * kTcS;                // [64 queries][kTcS] f16
    __shared__ int ok[kTcChunk];
    __shared__ float cs[B * 128];                       // RoPE of the slot's 8 rows
    pdl_trigger();
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gq = lane >> 2, t = lane & 3;
    float qn[4], kn[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qn[j] = bf(p.q_norm[lane + 32 * j]), kn[j] = bf(p.k_norm[lane + 32 * j]);
    pdl_wait();
    const int s = blockIdx.x, g = blockIdx.y, z = blockIdx.z;
    if (s >= a.cnt[2]) return;
    const DraftSlot sl = a.slots[s];
    const Ctx cx = context<kTcChunk>(sl);
    const bool has_ctx = z < cx.nch;
    if (!has_ctx && z > 0) return;
    const int kb = max(cx.j0, (cx.c0 + z) * kTcChunk), ke = has_ctx ? min(sl.pos, (cx.c0 + z + 1) * kTcChunk) : kb;
    const uint16_t* base = a.ring_kv + size_t(sl.ring * kDraftLayers + a.layer) * RC * kCellElems;
    const int* tags = a.ring_tag + size_t(sl.ring) * RC;
    uint4 raw[16];
    {
        const int j = kb + tid;
        ok[tid] = j < ke && tags[j % RC] == j;
    }
    tc_cells_load<0>(base, kb, ke, g, raw);
    for (int i = tid; i < B * 128; i += 128) cs[i] = __ldcg(p.rope + size_t(s * B) * 128 + i);
    __syncthreads();
    tc_qprep(p, s, g, z, qn, kn, cs, Qh);
    if (!has_ctx) return;   // the whole CTA
    tc_cells_store<0>(raw, ok, Ks, Vs);
    tc_cells_load<16>(base, kb, ke, g, raw);
    tc_cells_store<16>(raw, ok, Ks, Vs);
    __syncwarp();
    const int r0 = 16 * w + gq, r1 = r0 + 8;
    uint32_t qa[8][4];
    tc_qfrag(Qh, r0, r1, t, qa);
    __syncthreads();
    float sc[kTcNT][4], m0, m1, l0, l1;
    tc_scores(qa, Ks, gq, t, sc);
    tc_softmax(sc, ok, sl, kb, r0, r1, t, m0, m1, l0, l1);
    tc_pv_store(sc, Vs, a, s, g, z, r0, r1, t, m0, m1, l0, l1);
}

// attn_tc_kernel with one key/value buffer instead of two, Q's staging inside it: 40 KB of shared memory instead of
// 91.6, so two CTAs fit on an SM. The chunk's keys go to the buffer for S = Q K^T, then its values replace them for
// O = P V; Q's f16 rows pass through the buffer before the keys. The same arithmetic in the same order: the same bits.
// The values' loads are issued right after the keys are stored, so S and the softmax overlap their latency. Used from
// 2 slots on (68+ CTAs, README "Attention with one key/value buffer"); for one slot (34 CTAs) attn_tc_kernel's
// shorter chain is faster.
constexpr size_t kTc2Smem = size_t(kTcChunk) * kTcS * 2;
// 16 of a thread's pieces of one part (PART 0 keys, 1 values; piece i = tid + 128 u: key i / 16, 8 dims): raw BF16
template <int PART>
__device__ __forceinline__ void tc2_load(const uint16_t* base, int kb, int ke, int g, uint4 (&raw)[16]) {
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        const int i = threadIdx.x + 128 * u, k = i >> 4, c8 = (i & 15) * 8, j = kb + k;
        raw[u] = make_uint4(0, 0, 0, 0);
        if (j < ke) raw[u] = *reinterpret_cast<const uint4*>(base + size_t(j % RC) * kCellElems + PART * 256 + g * D + c8);
    }
}
// ... as f16 into buf, zero where the cell's tag is not its position
__device__ __forceinline__ void tc2_store(const uint4 (&raw)[16], const int* ok, uint16_t* buf) {
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        const int i = threadIdx.x + 128 * u, k = i >> 4, c8 = (i & 15) * 8;
        const uint4 v = ok[k] ? raw[u] : make_uint4(0, 0, 0, 0);
        const uint32_t wv[4] = {v.x, v.y, v.z, v.w};
        uint32_t h[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) h[e] = ptx::pack_f16(__uint_as_float(wv[e] << 16), __uint_as_float(wv[e] & 0xFFFF0000u));
        *reinterpret_cast<uint4*>(buf + k * kTcS + c8) = make_uint4(h[0], h[1], h[2], h[3]);
    }
}
__global__ void __launch_bounds__(128) attn_tc2_kernel(const Attn a, const QkPrep p) {
    extern __shared__ __align__(16) uint8_t smt[];
    uint16_t* KV = reinterpret_cast<uint16_t*>(smt);   // [128 keys][kTcS] f16: Q's rows, then the keys, then the values
    __shared__ int ok[kTcChunk];
    __shared__ float cs[B * 128];                      // RoPE of the slot's 8 rows
    pdl_trigger();
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gq = lane >> 2, t = lane & 3;
    float qn[4], kn[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qn[j] = bf(p.q_norm[lane + 32 * j]), kn[j] = bf(p.k_norm[lane + 32 * j]);
    pdl_wait();
    const int s = blockIdx.x, g = blockIdx.y, z = blockIdx.z;
    if (s >= a.cnt[2]) return;
    const DraftSlot sl = a.slots[s];
    const Ctx cx = context<kTcChunk>(sl);
    const bool has_ctx = z < cx.nch;
    if (!has_ctx && z > 0) return;
    const int kb = max(cx.j0, (cx.c0 + z) * kTcChunk), ke = has_ctx ? min(sl.pos, (cx.c0 + z + 1) * kTcChunk) : kb;
    const uint16_t* base = a.ring_kv + size_t(sl.ring * kDraftLayers + a.layer) * RC * kCellElems;
    const int* tags = a.ring_tag + size_t(sl.ring) * RC;
    uint4 raw[16];
    {
        const int j = kb + tid;
        ok[tid] = j < ke && tags[j % RC] == j;
    }
    tc2_load<0>(base, kb, ke, g, raw);
    for (int i = tid; i < B * 128; i += 128) cs[i] = __ldcg(p.rope + size_t(s * B) * 128 + i);
    __syncthreads();
    tc_qprep(p, s, g, z, qn, kn, cs, KV);
    if (!has_ctx) return;   // the whole CTA
    __syncwarp();           // a warp reads only the Q rows it wrote
    const int r0 = 16 * w + gq, r1 = r0 + 8;
    uint32_t qa[8][4];
    tc_qfrag(KV, r0, r1, t, qa);
    __syncthreads();        // every warp has its Q fragments: the keys may overwrite the rows
    tc2_store(raw, ok, KV);
    tc2_load<1>(base, kb, ke, g, raw);
    __syncthreads();
    float sc[kTcNT][4], m0, m1, l0, l1;
    tc_scores(qa, KV, gq, t, sc);
    tc_softmax(sc, ok, sl, kb, r0, r1, t, m0, m1, l0, l1);
    __syncthreads();        // every warp has read the keys: the values replace them
    tc2_store(raw, ok, KV);
    __syncthreads();
    tc_pv_store(sc, KV, a, s, g, z, r0, r1, t, m0, m1, l0, l1);
}

// B7, merge: one CTA per (slot, row i), warp h = head. Block keys 0..i, then the chunks in ascending order. Lane z
// (and z + 32, z + 64) reads chunk z's max and sum, so the loads of all chunks are in flight at once; the sums still go in
// chunk order.
template <int CH>
__global__ void __launch_bounds__(512) attn_merge_kernel(const Attn a) {
    pdl_trigger();
    pdl_wait();
    const int s = blockIdx.x, i = blockIdx.y;
    if (s >= a.cnt[2]) return;
    const int lane = threadIdx.x & 31, h = threadIdx.x >> 5, g = h >> 3, qi = i * 8 + (h & 7);
    const int row = s * B + i;
    const DraftSlot sl = a.slots[s];
    const Ctx cx = context<CH>(sl);
    const float* pb = a.part + (size_t(s * kDraftKvHeads + g) * kChunks * 64 + qi) * kPartStride;
    constexpr int U = ((kDraftWindow - 1 + CH - 1) / CH + 1 + 31) / 32;
    float mz[U], lz[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        mz[u] = -INFINITY, lz[u] = 0.f;
        const int z = lane + 32 * u;
        if (z < cx.nch) {
            mz[u] = __ldcg(pb + size_t(z) * 64 * kPartStride);
            lz[u] = __ldcg(pb + size_t(z) * 64 * kPartStride + 1);
        }
    }
    float q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) q[j] = __ldcg(a.Q + size_t(row) * N + h * D + lane + 32 * j);
    float sb[B];
    float M = -INFINITY;
    for (int ib = 0; ib <= i; ++ib) {
        const uint16_t* kr = a.kvb + size_t(s * B + ib) * 512 + g * D;
        float p = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) p = __fmaf_rn(q[j], bf(kr[lane + 32 * j]), p);
        sb[ib] = __fmul_rn(warp_sum(p), kScale);
        M = fmaxf(M, sb[ib]);
    }
    float mm = mz[0];
#pragma unroll
    for (int u = 1; u < U; ++u) mm = fmaxf(mm, mz[u]);
    M = fmaxf(M, warp_max(mm));
    float ez[U], wz[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        ez[u] = mz[u] == -INFINITY ? 0.f : expf(__fsub_rn(mz[u], M));
        wz[u] = __fmul_rn(lz[u], ez[u]);
    }
    float L = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int z = 0; z < cx.nch; ++z) {
        float e0 = ez[0], w0 = wz[0], m0 = mz[0];
#pragma unroll
        for (int u = 1; u < U; ++u)
            if ((z >> 5) == u) e0 = ez[u], w0 = wz[u], m0 = mz[u];
        const float e = __shfl_sync(0xffffffffu, e0, z & 31);
        const float w = __shfl_sync(0xffffffffu, w0, z & 31);
        const float mzz = __shfl_sync(0xffffffffu, m0, z & 31);
        if (mzz == -INFINITY) continue;
        const float* pz = pb + size_t(z) * 64 * kPartStride;
        L = __fadd_rn(L, w);
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = __fadd_rn(o[j], __fmul_rn(__ldcg(pz + 4 + lane + 32 * j), e));
    }
    for (int ib = 0; ib <= i; ++ib) {
        const float e = expf(__fsub_rn(sb[ib], M));
        L = __fadd_rn(L, e);
        const uint16_t* vr = a.kvb + size_t(s * B + ib) * 512 + 256 + g * D;
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = __fadd_rn(o[j], __fmul_rn(e, bf(vr[lane + 32 * j])));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v = __fdiv_rn(o[j], L);
        a.att[size_t(row) * N + h * D + lane + 32 * j] = v;
        a.att16[size_t(row) * N + h * D + lane + 32 * j] = to_x16(v, a.f16);
    }
}

// B13 between the products: sg = silu(gate) * up, f32.
// gt, up: rows of stride ld (kDraftFF, or 2 kDraftFF when both come from the fused gate|up product).
__global__ void __launch_bounds__(256) silu_mul_kernel(const float* gt, const float* up, int ld, uint16_t* sg,
                                                       const int* cnt, bool f16) {
    pdl_trigger();
    pdl_wait();
    const int row = blockIdx.y;
    if (row >= cnt[0]) return;
    const int c = blockIdx.x * 256 + threadIdx.x;
    const size_t i = size_t(row) * ld + c;
    const float x = __ldcg(gt + i);
    sg[size_t(row) * kDraftFF + c] = to_x16(__fmul_rn(__fdiv_rn(x, __fadd_rn(1.f, expf(-x))), __ldcg(up + i)), f16);
}

// ---------------------------------------------------------------------------------------------- selector
struct Lattice {
    const DraftSlot* slots;
    const int* cand;          // [n * 7][16] head top-k ids
    const float* un;          // [n * 7][16] head top-k values
    const float* g;           // [n * 7][256]
    const uint16_t* A;        // predecessor codebook
    const uint16_t* Bc;       // successor codebook
    const int* cnt;
    float* lattice;           // [n * 7][16 pp][16 c]
    float* path;              // [n * 7][16]
    DraftOut out;
};
// S5, the full lattice of one slot e: one CTA per (slot, e), 16 warps; warp c scores candidate c against the 16
// predecessors pp. t = A[pred] * g (f32), dot with Bc[cand] in lane order (lane holds r = 8 lane .. 8 lane + 7),
// butterfly, + un.
__global__ void __launch_bounds__(512) lattice_kernel(const Lattice a) {
    __shared__ float t[kDraftCand][kDraftRank];
    pdl_trigger();
    pdl_wait();
    const int s = blockIdx.x, e = blockIdx.y;
    if (s >= a.cnt[2]) return;
    const int row7 = s * kDraftDrafts + e, tid = threadIdx.x, lane = tid & 31, c = tid >> 5;
    for (int i = tid; i < kDraftCand * kDraftRank; i += 512) {
        const int pp = i >> 8, r = i & 255;
        const int pred = e == 0 ? a.slots[s].anchor : a.cand[(row7 - 1) * kDraftCand + pp];
        t[pp][r] = __fmul_rn(bf(a.A[size_t(pred) * kDraftRank + r]), __ldcg(a.g + size_t(row7) * kDraftRank + r));
    }
    const int cid = a.cand[row7 * kDraftCand + c];
    float bv[8];
    ld8bf(a.Bc + size_t(cid) * kDraftRank + lane * 8, bv);
    const float u = a.un[row7 * kDraftCand + c];
    __syncthreads();
    for (int pp = 0; pp < kDraftCand; ++pp) {
        float p = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) p = __fmaf_rn(t[pp][lane * 8 + j], bv[j], p);
        p = warp_sum(p);
        if (lane == 0) a.lattice[(size_t(row7) * kDraftCand + pp) * kDraftCand + c] = __fadd_rn(u, p);
    }
}
// Speculative sampling (DraftSample on, README "Sampled drafts"): the walk draws d_{e+1} from q_e = the request's
// sampler on row e's 16 scores (the lattice row of the drawn predecessor). Every lane computes the same sums in rank
// order (value desc, candidate index asc), so q is one exact set of f32 numbers, written to the ring's DraftQ for the
// accept of the next round. The draw: the first rank r with u * sum < cum_r
// over the kept ranks; u from Philox keyed by the seed, counter (position of the draft, kDraftStream, anchor
// position, 0). All loops over ranks are unrolled (no local memory).
__device__ void walk_sampled(const Lattice& a, int s, int lane) {
    const DraftSample sp = a.out.sample[s];
    const DraftSlot slot = a.slots[s];
    DraftQ* qt = a.out.qtab + slot.ring;
    const float T = __fmul_rn(sp.temperature, kDraftQTemp);
    const int kk = sp.top_k <= 0 || sp.top_k > kDraftCand ? kDraftCand : sp.top_k;
    const int c = lane & (kDraftCand - 1);
    const bool live = lane < kDraftCand;
    int prev = 0;
    for (int e = 0; e < kDraftDrafts; ++e) {
        const int row7 = s * kDraftDrafts + e;
        const float v = __ldcg(a.lattice + (size_t(row7) * kDraftCand + prev) * kDraftCand + c);
        int rank = 0;
        for (int o = 0; o < kDraftCand; ++o) {
            const float w = __shfl_sync(0xffffffffu, v, o);
            rank += w > v || (w == v && o < c);
        }
        const float vmax = __shfl_sync(0xffffffffu, v, __ffs(__ballot_sync(0xffffffffu, live && rank == 0)) - 1);
        const float ex = expf(__fdiv_rn(__fsub_rn(v, vmax), T));
        float exr[kDraftCand];   // ex of rank r
#pragma unroll
        for (int r = 0; r < kDraftCand; ++r)
            exr[r] = __shfl_sync(0xffffffffu, ex, __ffs(__ballot_sync(0xffffffffu, live && rank == r)) - 1);
        float total = 0.f;
#pragma unroll
        for (int r = 0; r < kDraftCand; ++r)
            if (r < kk) total = __fadd_rn(total, exr[r]);
        int keep = kk;
        if (sp.top_p < 1.f) {   // the smallest prefix whose sum reaches top_p of the top-k mass
            float cum = 0.f;
            bool cut = false;
#pragma unroll
            for (int r = 0; r < kDraftCand; ++r)
                if (r < kk && !cut) {
                    cum = __fadd_rn(cum, exr[r]);
                    if (cum >= __fmul_rn(sp.top_p, total)) keep = r + 1, cut = true;
                }
        }
        if (sp.min_p > 0.f) {   // the first rank below min_p of the best ends the list
            int k2 = keep;
#pragma unroll
            for (int r = kDraftCand - 1; r >= 1; --r)
                if (r < keep && exr[r] < __fmul_rn(sp.min_p, exr[0])) k2 = r;
            keep = k2;
        }
        float sum = 0.f;
#pragma unroll
        for (int r = 0; r < kDraftCand; ++r)
            if (r < keep) sum = __fadd_rn(sum, exr[r]);
        const uint32_t P = static_cast<uint32_t>(slot.pos + 1 + e);
        const float u = __fmul_rn(gpu::philox_uniform(P, kDraftStream, static_cast<uint32_t>(slot.pos), sp.seed_lo,
                                                      sp.seed_hi), sum);
        int pick = keep - 1;
        {
            float cum = 0.f;
            bool found = false;
#pragma unroll
            for (int r = 0; r < kDraftCand; ++r)
                if (r < keep && !found) {
                    cum = __fadd_rn(cum, exr[r]);
                    if (u < cum) pick = r, found = true;
                }
        }
        const int chosen = __ffs(__ballot_sync(0xffffffffu, live && rank == pick)) - 1;
        const int did = a.cand[row7 * kDraftCand + chosen];
        if (live) {
            qt->id[e][c] = a.cand[row7 * kDraftCand + c];
            qt->q[e][c] = rank < keep ? __fdiv_rn(ex, sum) : 0.f;
            qt->v[e][c] = v;
            a.path[size_t(row7) * kDraftCand + c] = v;
        }
        if (lane == 0) {
            a.out.drafts[s * kDraftDrafts + e] = did;
            a.out.q[s * kDraftDrafts + e] = __fdiv_rn(exr[0], sum);   // the row's largest share
            qt->draft[e] = did;
        }
        if (e == 0 && a.out.alt) {
            // the tree's leaves: the two best ranks other than the draw, with their q (0 when the sampler cut them).
            // They may depend on d_1: a leaf only gives a row to the token the rule draws anyway (engine README).
            const int ra = pick == 0 ? 1 : 0, rb = pick <= 1 ? 2 : 1;
            const float qc = live && rank < keep ? __fdiv_rn(ex, sum) : 0.f;
            const int la = __ffs(__ballot_sync(0xffffffffu, live && rank == ra)) - 1;
            const int lb = __ffs(__ballot_sync(0xffffffffu, live && rank == rb)) - 1;
            const float qa = __shfl_sync(0xffffffffu, qc, la), qb = __shfl_sync(0xffffffffu, qc, lb);
            if (lane == 0) {
                a.out.alt[s * kDraftAlt] = a.cand[row7 * kDraftCand + la];
                a.out.alt_q[s * kDraftAlt] = qa;
                a.out.alt[s * kDraftAlt + 1] = a.cand[row7 * kDraftCand + lb];
                a.out.alt_q[s * kDraftAlt + 1] = qb;
                for (int k = 2; k < kDraftAlt; ++k) a.out.alt[s * kDraftAlt + k] = -1, a.out.alt_q[s * kDraftAlt + k] = 0.f;
            }
        }
        prev = chosen;
    }
    if (lane == 0) qt->pos = slot.pos, qt->on = 1;
}

// 4.6, the greedy walk: one warp per slot, lane c = candidate c. First of equal scores; q = the chosen candidate's
// share of softmax(row), summed in candidate order.
__global__ void __launch_bounds__(32) walk_kernel(const Lattice a) {
    pdl_trigger();
    pdl_wait();
    const int s = blockIdx.x, lane = threadIdx.x;
    if (s >= a.cnt[2]) return;
    if (a.out.sample && a.out.sample[s].on) {
        walk_sampled(a, s, lane);
        return;
    }
    int prev = 0;
    for (int e = 0; e < kDraftDrafts; ++e) {
        const int row7 = s * kDraftDrafts + e;
        const float v = __ldcg(a.lattice + (size_t(row7) * kDraftCand + prev) * kDraftCand + (lane & 15));
        const float mx = warp_max(v);
        const unsigned eq = __ballot_sync(0xffffffffu, v == mx && lane < kDraftCand);
        const int best = __ffs(eq) - 1;
        float ex = lane < kDraftCand ? expf(__fsub_rn(v, mx)) : 0.f;
        // candidate-order sum by lane 0
        float sum = 0.f;
        for (int c = 0; c < kDraftCand; ++c) sum = __fadd_rn(sum, __shfl_sync(0xffffffffu, ex, c));
        if (lane < kDraftCand) a.path[size_t(row7) * kDraftCand + lane] = v;
        if (lane == 0) {
            a.out.drafts[s * kDraftDrafts + e] = a.cand[row7 * kDraftCand + best];
            a.out.q[s * kDraftDrafts + e] = __fdiv_rn(1.f, sum);
        }
        if (e == 0 && a.out.alt) {
            // the first position's runners-up (score desc, first of equal ones) with their shares, then the walk that
            // starts from the second one (the tree's alternative branch, README "Alternatives")
            int alt[2];
            float altq[2];
            unsigned taken = 1u << best;
            for (int k = 0; k < 2; ++k) {
                const bool live = lane < kDraftCand && !((taken >> lane) & 1u);
                const float m2 = warp_max(live ? v : -INFINITY);
                const unsigned eq2 = __ballot_sync(0xffffffffu, live && v == m2);
                const int c2 = __ffs(eq2) - 1;
                taken |= 1u << c2;
                alt[k] = c2;
                altq[k] = __fdiv_rn(__shfl_sync(0xffffffffu, ex, c2), sum);
            }
            if (lane == 0)
                for (int k = 0; k < 2; ++k) {
                    a.out.alt[s * kDraftAlt + k] = a.cand[row7 * kDraftCand + alt[k]];
                    a.out.alt_q[s * kDraftAlt + k] = altq[k];
                }
            int aprev = alt[0];
            for (int e2 = 1; e2 < kDraftDrafts; ++e2) {
                const int r2 = s * kDraftDrafts + e2;
                const float v2 = __ldcg(a.lattice + (size_t(r2) * kDraftCand + aprev) * kDraftCand + (lane & 15));
                const float mx2 = warp_max(v2);
                const unsigned b2 = __ballot_sync(0xffffffffu, v2 == mx2 && lane < kDraftCand);
                const int best2 = __ffs(b2) - 1;
                const float ex2 = lane < kDraftCand ? expf(__fsub_rn(v2, mx2)) : 0.f;
                float sum2 = 0.f;
                for (int c = 0; c < kDraftCand; ++c) sum2 = __fadd_rn(sum2, __shfl_sync(0xffffffffu, ex2, c));
                if (lane == 0) {
                    a.out.alt[s * kDraftAlt + 1 + e2] = a.cand[r2 * kDraftCand + best2];
                    a.out.alt_q[s * kDraftAlt + 1 + e2] = __fdiv_rn(1.f, sum2);
                }
                aprev = best2;
            }
        }
        prev = best;
    }
}

// ---------------------------------------------------------------------------------------------- candidate screen
// The hot vocabulary's order (draft_screen_build): ids by their count in the model's own replies, then in local text.
constexpr int kHotOrder[] = {
#include "src/kern/draft/hot_vocab.inc"
};

// NVFP4 copy of lm_head (draft_screen_build): per 16 values one E4M3 scale s = e4m3(amax / 6 / scale2), codes
// e2m1(w / (s scale2)) to the nearest of 0, .5, 1, 1.5, 2, 3, 4, 6 (larger magnitude on a tie), in the fragment order
// of src/kern/prod (layout.cpp). The code and the scale kernels compute a block's scale with the same function.
constexpr size_t kScreenCodeBytes = size_t(kVocab) * kDraftHidden / 2, kScreenScaleBytes = size_t(kVocab) * kDraftHidden / 16;

__global__ void screen_amax_kernel(const uint16_t* w, size_t n, unsigned* out) {
    unsigned m = 0;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        m = max(m, unsigned(w[i] & 0x7FFFu));   // bf16 magnitude bits order like the magnitudes (no NaN in weights)
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(out, m);
}
__device__ __forceinline__ float e4m3_value(uint8_t b) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(__half(h));
}
__device__ __forceinline__ uint32_t e2m1_code(float x) {
    const float a = fabsf(x);
    const uint32_t m = (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.f);
    return (x < 0.f && m ? 8u : 0u) | m;
}
__device__ __forceinline__ float e2m1_value(uint32_t code) {
    const uint32_t m = code & 7u;
    const float v = m < 4u ? 0.5f * float(m) : float(2u << ((m - 4u) >> 1)) * ((m & 1u) ? 1.5f : 1.f);
    return code & 8u ? -v : v;
}
// Scale byte of the 16 values at p (16-byte aligned): of e4m3(amax / 6 / scale2) and its two neighbouring E4M3 values
// the one with the smallest squared error of the 16 decoded values (the lower byte on a tie). The code and the scale
// kernels both call this, so they agree.
// search = false (dense_w4's plain recipe): e4m3(amax / 6 / scale2) as it is.
__device__ __forceinline__ uint8_t screen_scale(const uint16_t* p, float scale2, bool search = true) {
    float x[16];
    {
        float lo[8], hi[8];
        ld8bf(p, lo);
        ld8bf(p + 8, hi);
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = lo[j], x[8 + j] = hi[j];
    }
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) a = fmaxf(a, fabsf(x[j]));
    const int b0 = __nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(a, 6.f), scale2), __NV_SATFINITE, __NV_E4M3);
    if (b0 == 0 || !search) return uint8_t(b0);
    int best = b0;
    float best_err = INFINITY;
    for (int b = max(b0 - 1, 1); b <= min(b0 + 1, 0x7E); ++b) {
        const float sv = __fmul_rn(e4m3_value(uint8_t(b)), scale2);
        float err = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float d = __fsub_rn(x[j], __fmul_rn(e2m1_value(e2m1_code(__fdiv_rn(x[j], sv))), sv));
            err = __fmaf_rn(d, d, err);
        }
        if (err < best_err) best_err = err, best = b;
    }
    return uint8_t(best);
}
// Thread = (tile, step, lane): its 16 code bytes {row g, row g + 8} x {bytes 32 s + 4 t, 32 s + 16 + 4 t} (4 each).
// rowmap (hot screen): row r of the output is row rowmap[r] of W; nullptr: row r.
__global__ void __launch_bounds__(256) nvfp4_codes_kernel(const uint16_t* W, int M, int K, float scale2, uint8_t* codes,
                                                          const int* rowmap, bool search = true) {
    const int steps = K / 64;
    const size_t id = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (id >= size_t(M / 16) * steps * 32) return;
    const int l = int(id & 31), s = int((id >> 5) % steps);
    const size_t tile = (id >> 5) / steps;
    const int g = l >> 2, t = l & 3;
    uint32_t out[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const size_t r = tile * 16 + g + (p & 1) * 8, row = rowmap ? size_t(rowmap[r]) : r;
        const int c0 = 64 * s + (p >> 1) * 32 + 8 * t;
        const uint16_t* wr = W + row * K;
        const float sv = __fmul_rn(e4m3_value(screen_scale(wr + (c0 & ~15), scale2, search)), scale2);
        float x[8];
        ld8bf(wr + c0, x);
        uint32_t v = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) v |= (sv > 0.f ? e2m1_code(__fdiv_rn(x[j], sv)) : 0u) << (4 * j);
        out[p] = v;
    }
    *reinterpret_cast<uint4*>(codes + id * 16) = make_uint4(out[0], out[1], out[2], out[3]);
}
// Thread = (tile, group q of 4 steps, entry e = 2 g + lo): for steps s = 4 q + j the word {row g block 4s+lo,
// row g block 4s+lo+2, row g+8 block 4s+lo, row g+8 block 4s+lo+2}.
__global__ void __launch_bounds__(256) nvfp4_scales_kernel(const uint16_t* W, int M, int K, float scale2, uint8_t* scales,
                                                           const int* rowmap, bool search = true) {
    const int quads = K / 256;
    const size_t id = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (id >= size_t(M / 16) * quads * 16) return;
    const int e = int(id & 15), q = int((id >> 4) % quads);
    const size_t tile = (id >> 4) / quads;
    const int g = e >> 1, lo = e & 1;
    const size_t r = tile * 16 + g;
    const uint16_t* ra = W + (rowmap ? size_t(rowmap[r]) : r) * K;
    const uint16_t* rb = W + (rowmap ? size_t(rowmap[r + 8]) : r + 8) * K;
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int s = 4 * q + j;
        w[j] = uint32_t(screen_scale(ra + 16 * (4 * s + lo), scale2, search)) |
               uint32_t(screen_scale(ra + 16 * (4 * s + lo + 2), scale2, search)) << 8 |
               uint32_t(screen_scale(rb + 16 * (4 * s + lo), scale2, search)) << 16 |
               uint32_t(screen_scale(rb + 16 * (4 * s + lo + 2), scale2, search)) << 24;
    }
    *reinterpret_cast<uint4*>(scales + id * 16) = make_uint4(w[0], w[1], w[2], w[3]);
}

// The exact scores of a row's kDraftScreenK screened ids from the BF16 head (h rounded to BF16, f32 FMA chain per
// lane over its 64 values in order, then the butterfly), and the 16 best of them by (value desc, id asc) -> the
// candidate lists. One CTA per row, warp j = screened id j.
__global__ void __launch_bounds__(32 * kDraftScreenK) rescore_kernel(const uint16_t* lm, const uint16_t* h16,
                                                                     const int* sid, const int* cnt, int* tid,
                                                                     float* tval) {
    __shared__ float v[kDraftScreenK];
    __shared__ int ids[kDraftScreenK];
    pdl_trigger();
    pdl_wait();
    const int row = blockIdx.x, lane = threadIdx.x & 31, j = threadIdx.x >> 5;
    if (row >= cnt[1]) return;
    const int id = sid[row * kDraftScreenK + j];
    const uint16_t* wr = lm + size_t(id) * N;
    const uint16_t* hr = h16 + size_t(row) * N;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < N / 256; ++i) {
        float w8[8], h8[8];
        ld8bf(wr + 256 * i + 8 * lane, w8);
        ld8bf(hr + 256 * i + 8 * lane, h8);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc = __fmaf_rn(w8[k], h8[k], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) v[j] = acc, ids[j] = id;
    __syncthreads();
    if (j == 0) {
        const float vj = v[lane];
        const int idj = ids[lane];
        int rank = 0;
#pragma unroll
        for (int k = 0; k < kDraftScreenK; ++k) {
            const float vk = __shfl_sync(0xffffffffu, vj, k);
            const int ik = __shfl_sync(0xffffffffu, idj, k);
            rank += vk > vj || (vk == vj && ik < idj);
        }
        if (rank < kDraftCand) tid[row * kDraftCand + rank] = idj, tval[row * kDraftCand + rank] = vj;
    }
}

// The stage-2 head's form of the rescore: z = head2_rescore_ids' exact values of the screened ids, then the same
// ranking as rescore_kernel (value desc, id asc) -> the kDraftCand candidates. One warp per row.
__global__ void __launch_bounds__(kDraftScreenK) rank_kernel(const int* sid, const float* z, const int* cnt, int* tid,
                                                             float* tval) {
    pdl_trigger();
    pdl_wait();
    const int row = blockIdx.x, j = threadIdx.x;
    if (row >= cnt[1]) return;
    const int id = sid[row * kDraftScreenK + j];
    const float acc = z[row * kDraftScreenK + j];
    int rank = 0;
#pragma unroll
    for (int k = 0; k < kDraftScreenK; ++k) {
        const float vk = __shfl_sync(0xffffffffu, acc, k);
        const int ik = __shfl_sync(0xffffffffu, id, k);
        rank += vk > acc || (vk == acc && ik < id);
    }
    if (rank < kDraftCand) tid[row * kDraftCand + rank] = id, tval[row * kDraftCand + rank] = acc;
}

// The hot screen's selection (DraftModel::hot): per row the kDraftScreenK largest of the T screen values (value desc,
// row asc on a tie: the ids ascend with the rows), as ids -> sid[row][32], best first (rescore and rank_kernel sort
// again). No head_select: that one is fixed to 248,320 columns.
// A cluster of kHotCluster CTAs per row, CTA c takes rows c S .. c S + S - 1 (S = T / 8), its keys in registers (E per
// thread, one read of the row). Each CTA finds its own 32 best by (key desc, row asc): a radix select of the 32nd
// largest key over 4 bytes (warp-aggregated shared histogram, warp 0 finds the digit by a suffix scan), and when that
// key has more ties than it needs, a second radix select over ~row among the ties (the lowest rows). Under that strict
// order the row's 32 best lie among the 8 x 32 local ones; CTA 0 gathers them through distributed shared memory and
// ranks them (count of better ones), so the result is exact for any values and any number of ties.
constexpr int kHotThreads = 512, kHotCluster = 8;
__device__ __forceinline__ uint32_t hot_key(float f) {   // ascending keys for ascending floats
    const uint32_t b = __float_as_uint(f);
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}
struct HotShared {
    unsigned hist[256];
    uint32_t prefix, eq;
    int need, n;
    uint32_t lk[kDraftScreenK];               // this CTA's best keys and rows (any order)
    int li[kDraftScreenK];
    uint32_t mk[kHotCluster * kDraftScreenK + kDraftExtra];   // CTA 0: all of them, then the row's extras
    int mi[kHotCluster * kDraftScreenK + kDraftExtra];
};
// The n-th largest key (n >= 1) among this CTA's valid elements (MODE 0: key[k]; MODE 1: ~row among those whose key
// is p1), a byte at a time from the top. Returns the key's leading bytes (prefix, under mask), how many of the
// elements equal to it there are (eq) and how many of them are needed (need); it stops early once every element of
// the chosen digit is needed (eq == need), so mask may cover fewer than 4 bytes.
template <int E, int MODE>
__device__ __forceinline__ void hot_nth(const uint32_t (&key)[E], int S, int b0, uint32_t p1, int n, HotShared& sh,
                                        uint32_t& prefix, uint32_t& mask, int& need, uint32_t& eq) {
    const int t = threadIdx.x, lane = t & 31;
    mask = 0, prefix = 0, need = n;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256) sh.hist[t] = 0;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < E; ++k) {
            const int j = t + kHotThreads * k;
            const uint32_t kk = MODE == 0 ? key[k] : ~uint32_t(b0 + j);
            const bool m = j < S && (MODE == 0 || key[k] == p1) && (kk & mask) == prefix;
            const unsigned act = __ballot_sync(0xffffffffu, m);
            if (act) {   // the first active lane's digit takes one atomic for all lanes that share it
                const unsigned bin = (kk >> shift) & 255u;
                const int ref = __ffs(act) - 1;
                const unsigned rb = __shfl_sync(0xffffffffu, bin, ref);
                const unsigned same = __ballot_sync(0xffffffffu, m && bin == rb);
                if (lane == ref) atomicAdd(&sh.hist[rb], unsigned(__popc(same)));
                else if (m && bin != rb) atomicAdd(&sh.hist[bin], 1u);
            }
        }
        __syncthreads();
        if (t < 32) {   // lane l: digits 255 - 8 l .. 248 - 8 l; the digit d with #(> d) < need <= #(>= d)
            unsigned c[8], s = 0;
#pragma unroll
            for (int u = 0; u < 8; ++u) c[u] = sh.hist[255 - 8 * lane - u], s += c[u];
            unsigned inc = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += v;
            }
            const unsigned exc = inc - s;
            if (exc < unsigned(need) && unsigned(need) <= inc) {
                unsigned cc = exc, cu = 0;
                int du = 7;
                bool found = false;
#pragma unroll
                for (int u = 0; u < 8; ++u) {   // unrolled: c stays in registers
                    if (!found && (u == 7 || cc + c[u] >= unsigned(need))) found = true, du = u, cu = c[u];
                    else if (!found) cc += c[u];
                }
                sh.prefix = prefix | uint32_t(255 - 8 * lane - du) << shift;
                sh.need = need - int(cc);
                sh.eq = cu;
            }
        }
        __syncthreads();
        prefix = sh.prefix, need = sh.need, eq = sh.eq, mask |= 255u << shift;
        if (eq == uint32_t(need)) break;   // the same in every thread
    }
}
__device__ __forceinline__ void cluster_sync_all() {   // release / acquire over the cluster
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
// The 32-bit word at the same shared-memory place as `local`, in CTA `rank` of the cluster.
__device__ __forceinline__ uint32_t ld_cluster_u32(const void* local, int rank) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(local));
    unsigned r;
    uint32_t v;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
    asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(v) : "r"(r) : "memory");
    return v;
}
// Extras (DraftModel::extra, may be null): the row's xn[row] ids xid with exact scores xz join CTA 0's final ranking
// as columns T .. T + xn - 1 (so a tie goes to the screen's id, as with the old single-CTA kernel).
template <int E>
__global__ void __launch_bounds__(kHotThreads) hot_select_kernel(const float* z, int T, const int* hot, const int* nrows,
                                                                 int* sid, const float* xz, const int* xid, const int* xn) {
    __shared__ HotShared sh;
    pdl_trigger();
    pdl_wait();
    const int row = blockIdx.y, t = threadIdx.x;
    if (row >= *nrows) return;   // the whole cluster (one row)
    unsigned crank;
    asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
    const int c = int(crank), S = T / kHotCluster, b0 = c * S, n = min(kDraftScreenK, S);
    const float* zr = z + size_t(row) * T + b0;
    uint32_t key[E];
#pragma unroll
    for (int k = 0; k < E; ++k) {
        const int j = t + kHotThreads * k;
        key[k] = j < S ? hot_key(zr[j]) : 0u;
    }
    // taken: (key & m1) > p1, or == p1 and (all of those, or the need1 lowest rows: (~row & m2) >= p2)
    uint32_t p1, m1, eq1, p2 = 0, m2 = 0, eq2;
    int need1, need2;
    hot_nth<E, 0>(key, S, b0, 0u, n, sh, p1, m1, need1, eq1);
    const bool all_ties = eq1 == uint32_t(need1);   // else m1 is all 4 bytes: ties of the full key
    if (!all_ties) hot_nth<E, 1>(key, S, b0, p1, need1, sh, p2, m2, need2, eq2);
    if (t == 0) sh.n = 0;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < E; ++k) {
        const int j = t + kHotThreads * k;
        const uint32_t km = key[k] & m1;
        if (j < S && (km > p1 || (km == p1 && (all_ties || (~uint32_t(b0 + j) & m2) >= p2)))) {
            const int p = atomicAdd(&sh.n, 1);
            sh.lk[p] = key[k], sh.li[p] = b0 + j;
        }
    }
    cluster_sync_all();   // every CTA's n best are in its shared memory
    const int M = kHotCluster * n;
    if (c == 0 && t < M) {
        const int r = t / n, q = t % n;
        sh.mk[t] = ld_cluster_u32(&sh.lk[q], r);
        sh.mi[t] = int(ld_cluster_u32(&sh.li[q], r));
    }
    cluster_sync_all();   // CTA 0 has read them (and its own threads see mk, mi); the others may leave
    if (c != 0) return;
    const int nx = xn ? min(max(xn[row], 0), kDraftExtra) : 0;
    if (nx == 0) {
        if (t >= M) return;
        const uint32_t kt = sh.mk[t];
        const int it = sh.mi[t];
        int rank = 0;
        for (int q = 0; q < M; ++q) rank += sh.mk[q] > kt || (sh.mk[q] == kt && sh.mi[q] < it);
        if (rank < kDraftScreenK) sid[row * kDraftScreenK + rank] = hot ? hot[it] : it;
        return;
    }
    for (int j = t; j < nx; j += kHotThreads) {   // the extras after the screen's candidates, column T + j
        sh.mk[M + j] = hot_key(xz[size_t(row) * kDraftExtra + j]);
        sh.mi[M + j] = T + j;
    }
    __syncthreads();
    const int K = M + nx;
    for (int u = t; u < K; u += kHotThreads) {
        const uint32_t kt = sh.mk[u];
        const int it = sh.mi[u];
        int rank = 0;
        for (int q = 0; q < K; ++q) rank += sh.mk[q] > kt || (sh.mk[q] == kt && sh.mi[q] < it);
        if (rank < kDraftScreenK)
            sid[row * kDraftScreenK + rank] = it >= T ? xid[size_t(row) * kDraftExtra + it - T] : hot ? hot[it] : it;
    }
}

// Each row of rows 1..7 gets its ring's extra ids and their count (xid, xn: the per-row form head2_rescore_ids takes).
__global__ void __launch_bounds__(256) extra_ids_kernel(const DraftSlot* slots, const int* extra, const int* extra_n,
                                                        const int* cnt, int* xid, int* xn) {
    pdl_trigger();
    pdl_wait();
    const int row = blockIdx.x;
    if (row >= cnt[1]) return;
    const int ring = slots[row / kDraftDrafts].ring;
    const int n = min(max(extra_n[ring], 0), kDraftExtra);
    for (int i = threadIdx.x; i < n; i += 256) xid[size_t(row) * kDraftExtra + i] = extra[size_t(ring) * kDraftExtra + i];
    if (threadIdx.x == 0) xn[row] = n;
}

// The extra ids' exact scores from the BF16 head (as rescore_kernel: f32 FMA chain per lane, then the butterfly).
// One CTA per row, warp per id.
__global__ void __launch_bounds__(256) extra_bf16_kernel(const uint16_t* lm, const uint16_t* h16, const int* cnt,
                                                         const int* xid, const int* xn, float* xz) {
    pdl_trigger();
    pdl_wait();
    const int row = blockIdx.x, lane = threadIdx.x & 31;
    if (row >= cnt[1]) return;
    const uint16_t* hr = h16 + size_t(row) * N;
    for (int j = threadIdx.x >> 5; j < xn[row]; j += 8) {
        const uint16_t* wr = lm + size_t(xid[size_t(row) * kDraftExtra + j]) * N;
        float acc = 0.f;
        for (int i = 0; i < N / 256; ++i) {
            float w8[8], h8[8];
            ld8bf(wr + 256 * i + 8 * lane, w8);
            ld8bf(hr + 256 * i + 8 * lane, h8);
#pragma unroll
            for (int k = 0; k < 8; ++k) acc = __fmaf_rn(w8[k], h8[k], acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) xz[size_t(row) * kDraftExtra + j] = acc;
    }
}

// Grid (kHotCluster, rows) in clusters of kHotCluster; E = keys per thread (S <= 512 E).
cudaError_t hot_select(const float* z, int T, int rows, const int* nrows, const int* hot, int* sid, cudaStream_t st,
                       bool pdl, const float* xz = nullptr, const int* xid = nullptr, const int* xn = nullptr) {
    if (T < kHotCluster * kDraftScreenK || T % kHotCluster || T / kHotCluster > kHotThreads * 64 || rows < 1)
        return cudaErrorInvalidValue;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = kHotCluster;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(kHotCluster, rows);
    cfg.blockDim = dim3(kHotThreads);
    cfg.stream = st;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 2 : 1;
    const int S = T / kHotCluster;
    if (S <= kHotThreads * 16) return cudaLaunchKernelEx(&cfg, hot_select_kernel<16>, z, T, hot, nrows, sid, xz, xid, xn);
    if (S <= kHotThreads * 32) return cudaLaunchKernelEx(&cfg, hot_select_kernel<32>, z, T, hot, nrows, sid, xz, xid, xn);
    return cudaLaunchKernelEx(&cfg, hot_select_kernel<64>, z, T, hot, nrows, sid, xz, xid, xn);
}

// The hot screen's selection from its chunk keys (lever 18b): at 9..64 rows the screen (draft_screen_rows) also writes
// per row the largest key of every 128 ids. kappa = the 32nd largest of these: the 32 chunks with keys >= kappa hold 32
// ids with keys >= kappa, so an id of a chunk whose key is below kappa has 32 better ones and is not among the row's 32
// best (nor among the 32 best of the row and its extras). So the kernel reads only the chunks with keys >= kappa (32 of
// 1,024 at 131,072 ids; more only when chunk maxima tie at kappa) and the extras, in passes of 32 chunks that carry the
// best 32 so far, each pass a radix select as in hot_select_kernel (the 32nd largest key, then the lowest columns of
// its ties). The order (key desc, column asc) is strict, so the 32 ids, ranked, are hot_select_kernel's for any values.
// One CTA of 512 threads per row.
constexpr int kPickChunk = 128, kPickMaxChunks = 2048;   // ids per chunk key (a CTA of the screen); T <= 262,144
constexpr int kPickE = 9;   // per thread: 8 of a pass's 4,096 ids, and one extra (first pass) or carried id
struct PickShared {
    unsigned hist[256];
    uint32_t prefix, eq;
    int need, n, nq;
    uint32_t lk[kDraftScreenK];   // the best so far (any order)
    int li[kDraftScreenK];
    int qual[kPickMaxChunks];     // the chunks with keys >= kappa
};
// The n-th largest of this CTA's elements v[k] with ok[k] (at least n of them), a byte at a time from the top: hot_nth's
// histogram, digit scan and early stop, the elements given explicitly.
template <int E>
__device__ __forceinline__ void pick_nth(const uint32_t (&v)[E], const bool (&ok)[E], int n, PickShared& sh,
                                         uint32_t& prefix, uint32_t& mask, int& need, uint32_t& eq) {
    const int t = threadIdx.x, lane = t & 31;
    mask = 0, prefix = 0, need = n;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256) sh.hist[t] = 0;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < E; ++k) {
            const bool m = ok[k] && (v[k] & mask) == prefix;
            const unsigned act = __ballot_sync(0xffffffffu, m);
            if (act) {   // the first active lane's digit takes one atomic for all lanes that share it
                const unsigned bin = (v[k] >> shift) & 255u;
                const int ref = __ffs(act) - 1;
                const unsigned rb = __shfl_sync(0xffffffffu, bin, ref);
                const unsigned same = __ballot_sync(0xffffffffu, m && bin == rb);
                if (lane == ref) atomicAdd(&sh.hist[rb], unsigned(__popc(same)));
                else if (m && bin != rb) atomicAdd(&sh.hist[bin], 1u);
            }
        }
        __syncthreads();
        if (t < 32) {   // lane l: digits 255 - 8 l .. 248 - 8 l; the digit d with #(> d) < need <= #(>= d)
            unsigned c[8], s = 0;
#pragma unroll
            for (int u = 0; u < 8; ++u) c[u] = sh.hist[255 - 8 * lane - u], s += c[u];
            unsigned inc = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned w = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += w;
            }
            const unsigned exc = inc - s;
            if (exc < unsigned(need) && unsigned(need) <= inc) {
                unsigned cc = exc, cu = 0;
                int du = 7;
                bool found = false;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (!found && (u == 7 || cc + c[u] >= unsigned(need))) found = true, du = u, cu = c[u];
                    else if (!found) cc += c[u];
                }
                sh.prefix = prefix | uint32_t(255 - 8 * lane - du) << shift;
                sh.need = need - int(cc);
                sh.eq = cu;
            }
        }
        __syncthreads();
        prefix = sh.prefix, need = sh.need, eq = sh.eq, mask |= 255u << shift;
        if (eq == uint32_t(need)) break;   // the same in every thread
    }
}
__global__ void __launch_bounds__(kHotThreads) hot_pick_kernel(const float* z, int T, const uint32_t* ck, int ldc,
                                                               const int* hot, const int* nrows, int* sid, const float* xz,
                                                               const int* xid, const int* xn) {
    __shared__ PickShared sh;
    pdl_trigger();
    pdl_wait();
    const int row = blockIdx.x, t = threadIdx.x;
    if (row >= *nrows) return;
    const int G = T / kPickChunk;
    {   // kappa; the chunks with keys >= kappa are those with (key & mask) >= prefix: with the early stop the chosen
        // digit's chunks are all needed (exactly the 32 best), else prefix is kappa itself
        constexpr int EC = kPickMaxChunks / kHotThreads;
        uint32_t kc[EC];
        bool okc[EC];
#pragma unroll
        for (int k = 0; k < EC; ++k) {
            const int j = t + kHotThreads * k;
            okc[k] = j < G;
            kc[k] = okc[k] ? ck[size_t(row) * ldc + j] : 0u;
        }
        uint32_t p, m, e;
        int nd;
        pick_nth<EC>(kc, okc, kDraftScreenK, sh, p, m, nd, e);
        if (t == 0) sh.nq = 0;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < EC; ++k)
            if (okc[k] && (kc[k] & m) >= p) sh.qual[atomicAdd(&sh.nq, 1)] = t + kHotThreads * k;
        __syncthreads();
    }
    const int Q = sh.nq;
    const int nx = xn ? min(max(xn[row], 0), kDraftExtra) : 0;
    const float* zr = z + size_t(row) * T;
    int nc = 0;   // ids carried in lk / li
    for (int b = 0; b < Q; b += kDraftScreenK) {
        uint32_t key[kPickE], col[kPickE];
        bool ok[kPickE];
#pragma unroll
        for (int k = 0; k < kPickE - 1; ++k) {   // id e of chunks b .. b + 31 of the list
            const int e = t + kHotThreads * k, q = b + e / kPickChunk;
            ok[k] = q < Q;
            col[k] = ok[k] ? uint32_t(sh.qual[q] * kPickChunk + e % kPickChunk) : 0u;
            key[k] = ok[k] ? hot_key(zr[col[k]]) : 0u;
        }
        if (b == 0) {   // the extras, as columns T .. T + nx - 1
            ok[kPickE - 1] = t < nx;
            col[kPickE - 1] = uint32_t(T + t);
            key[kPickE - 1] = t < nx ? hot_key(xz[size_t(row) * kDraftExtra + t]) : 0u;
        } else {
            ok[kPickE - 1] = t < nc;
            col[kPickE - 1] = t < nc ? uint32_t(sh.li[t]) : 0u;
            key[kPickE - 1] = t < nc ? sh.lk[t] : 0u;
        }
        // taken: (key & m1) > p1, or == p1 and (all of those, or the need1 lowest columns: (~col & m2) >= p2)
        uint32_t p1, m1, eq1, p2 = 0, m2 = 0, eq2;
        int need1, need2;
        pick_nth<kPickE>(key, ok, kDraftScreenK, sh, p1, m1, need1, eq1);
        const bool all_ties = eq1 == uint32_t(need1);   // else m1 is all 4 bytes: ties of the full key
        if (!all_ties) {
            uint32_t nc2[kPickE];
            bool ok2[kPickE];
#pragma unroll
            for (int k = 0; k < kPickE; ++k) nc2[k] = ~col[k], ok2[k] = ok[k] && key[k] == p1;
            pick_nth<kPickE>(nc2, ok2, need1, sh, p2, m2, need2, eq2);
        }
        if (t == 0) sh.n = 0;   // lk / li were read above, before pick_nth's barriers
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kPickE; ++k) {
            const uint32_t km = key[k] & m1;
            if (ok[k] && (km > p1 || (km == p1 && (all_ties || (~col[k] & m2) >= p2)))) {
                const int p = atomicAdd(&sh.n, 1);
                sh.lk[p] = key[k], sh.li[p] = int(col[k]);
            }
        }
        __syncthreads();
        nc = sh.n;
    }
    if (t < kDraftScreenK) {
        const uint32_t kt = sh.lk[t];
        const int it = sh.li[t];
        int rank = 0;
#pragma unroll
        for (int q = 0; q < kDraftScreenK; ++q) {
            const uint32_t kq = __shfl_sync(0xffffffffu, kt, q);
            const int iq = __shfl_sync(0xffffffffu, it, q);
            rank += kq > kt || (kq == kt && iq < it);
        }
        sid[row * kDraftScreenK + rank] = it >= T ? xid[size_t(row) * kDraftExtra + it - T] : hot ? hot[it] : it;
    }
}
cudaError_t hot_pick(const float* z, int T, const uint32_t* ck, int ldc, int rows, const int* nrows, const int* hot,
                     int* sid, cudaStream_t st, bool pdl, const float* xz = nullptr, const int* xid = nullptr,
                     const int* xn = nullptr) {
    if (T % kPickChunk || T / kPickChunk < kDraftScreenK || T / kPickChunk > kPickMaxChunks || ldc < T / kPickChunk ||
        rows < 1 || !z || !ck || !nrows || !sid)
        return cudaErrorInvalidValue;
    return launch(hot_pick_kernel, rows, kHotThreads, 0, st, pdl, z, T, ck, ldc, hot, nrows, sid, xz, xid, xn);
}

Theta theta_of(const DraftModel& m) {
    Theta t;
    for (int d = 0; d < 64; ++d) t.t[d] = m.theta[d];
    return t;
}

ProdMatrix bf16m(const uint16_t* w, int M, int K) {
    return ProdMatrix{WFmt::bf16, M, K, prod_chains(WFmt::bf16, M, K), w, nullptr, 1.f};
}

}  // namespace

DraftModel draft_model(const DraftWeights& w) {
    DraftModel m;
    m.w = w;
    for (int l = 0; l < kDraftLayers; ++l) {
        const DraftLayerWeights& L = w.layer[l];
        auto& P = m.layer[l];
        P.kpa = bf16m(L.attn_conv_proj, 512, N);
        P.q = bf16m(L.q_proj, N, N);
        P.k = bf16m(L.k_proj, 256, N);
        P.v = bf16m(L.v_proj, 256, N);
        P.o = bf16m(L.o_proj, N, N);
        P.kpm = bf16m(L.mlp_conv_proj, 512, N);
        P.gate = bf16m(L.gate_proj, kDraftFF, N);
        P.up = bf16m(L.up_proj, kDraftFF, N);
        P.down = bf16m(L.down_proj, N, kDraftFF);
    }
    m.fc = bf16m(w.fc, N, kDraftTapWidth);
    m.hidden_proj = bf16m(w.hidden_proj, kDraftRank, N);
    for (int d = 0; d < 64; ++d) m.theta[d] = static_cast<float>(std::pow(1e7, -d / 64.0));
    return m;
}

size_t draft_scratch_bytes(int slots) { return slots >= 1 && slots <= kDraftMaxSlots ? layout(slots).total : 0; }

cudaError_t draft_hot_select(const float* z, int T, int rows, const int* nrows, const int* hot, int* sid,
                             cudaStream_t st, bool pdl, const float* xz, const int* xid, const int* xn) {
    return hot_select(z, T, rows, nrows, hot, sid, st, pdl, xz, xid, xn);
}
cudaError_t draft_hot_pick(const float* z, int T, const uint32_t* ck, int ldc, int rows, const int* nrows, const int* hot,
                           int* sid, cudaStream_t st, bool pdl, const float* xz, const int* xid, const int* xn) {
    return hot_pick(z, T, ck, ldc, rows, nrows, hot, sid, st, pdl, xz, xid, xn);
}
int g_draft_hot_pick = -1;
int g_draft_kp_split = -1;
int g_draft_many = -1;

int draft_hot_rows(int hot) {
    if (hot <= 0) return 0;
    const int T = std::max((hot + 127) / 128 * 128, 1024);
    return T + kDraftAdded >= kDraftAdded0 ? 0 : T;
}

size_t draft_screen_bytes(int hot) {
    const size_t T = size_t(draft_hot_rows(hot));
    if (!T) return kScreenCodeBytes + kScreenScaleBytes;
    return (T * kDraftHidden / 2 + T * kDraftHidden / 16 + T * 4 + 255) / 256 * 256;
}

// BF16 matrices of K columns stacked [M_0 + M_1 + ..][K] -> one NVFP4 matrix: codes (M K / 2 bytes) and scales
// (M K / 16 bytes) in fragment order, one scale2 for all (the largest magnitude of all of them); *mat gets it.
// `word`: 4 bytes of device memory for that magnitude (may lie in the scale area: written before the scales).
static cudaError_t nvfp4_build(std::initializer_list<std::pair<const uint16_t*, int>> src, int K, uint8_t* codes,
                               uint8_t* scales, unsigned* word, cudaStream_t st, ProdMatrix* mat, bool search = true) {
    cudaError_t e;
    if ((e = cudaMemsetAsync(word, 0, 4, st)) != cudaSuccess) return e;
    int M = 0;
    for (const auto& [W, m] : src) {
        screen_amax_kernel<<<48 * 8, 256, 0, st>>>(W, size_t(m) * K, word);
        M += m;
    }
    unsigned bits = 0;
    if ((e = cudaMemcpyAsync(&bits, word, 4, cudaMemcpyDeviceToHost, st)) != cudaSuccess) return e;
    if ((e = cudaStreamSynchronize(st)) != cudaSuccess) return e;
    float a;
    const uint32_t u = bits << 16;
    std::memcpy(&a, &u, 4);
    if (!(a > 0.f)) return cudaErrorInvalidValue;
    const float scale2 = a / (6.f * 448.f);   // the largest block scale is E4M3's largest finite value
    size_t row0 = 0;
    for (const auto& [W, m] : src) {
        const size_t nc = size_t(m / 16) * (K / 64) * 32, ns = size_t(m / 16) * (K / 256) * 16;
        nvfp4_codes_kernel<<<unsigned((nc + 255) / 256), 256, 0, st>>>(W, m, K, scale2, codes + row0 * K / 2, nullptr, search);
        nvfp4_scales_kernel<<<unsigned((ns + 255) / 256), 256, 0, st>>>(W, m, K, scale2, scales + row0 * K / 16, nullptr, search);
        row0 += size_t(m);
    }
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    *mat = ProdMatrix{WFmt::nvfp4, M, K, prod_chains(WFmt::nvfp4, M, K), codes, scales, scale2};
    return cudaSuccess;
}

// Rows r0 .. r0 + m - 1 of an NVFP4 matrix as a matrix of its own (tiles are stored one after another).
static ProdMatrix nvfp4_rows(const ProdMatrix& a, int r0, int m) {
    const uint8_t* c = static_cast<const uint8_t*>(a.w) + size_t(r0) * a.K / 2;
    const uint8_t* sc = static_cast<const uint8_t*>(a.s) + size_t(r0) * a.K / 16;
    return ProdMatrix{WFmt::nvfp4, m, a.K, prod_chains(WFmt::nvfp4, m, a.K), c, sc, a.scale2};
}

cudaError_t nvfp4_compress(const uint16_t* w, int M, int K, void* scratch, cudaStream_t st, ProdMatrix* out, bool search) {
    if (!w || !scratch || !out || M < 16 || M % 16 || K < 256 || K % 256) return cudaErrorInvalidValue;
    const size_t cb = size_t(M) * K / 2, sb = size_t(M) * K / 16;
    uint8_t* codes = static_cast<uint8_t*>(scratch);
    ProdMatrix t;
    cudaError_t e = nvfp4_build({{w, M}}, K, codes, codes + cb, reinterpret_cast<unsigned*>(codes + cb), st, &t, search);
    if (e != cudaSuccess) return e;
    uint8_t* dst = reinterpret_cast<uint8_t*>(const_cast<uint16_t*>(w));
    if ((e = cudaMemcpyAsync(dst, codes, cb + sb, cudaMemcpyDeviceToDevice, st)) != cudaSuccess) return e;
    if ((e = cudaStreamSynchronize(st)) != cudaSuccess) return e;
    *out = ProdMatrix{WFmt::nvfp4, M, K, t.chains, dst, dst + cb, t.scale2};
    return cudaSuccess;
}

cudaError_t draft_compress(DraftModel& m, void* scratch, cudaStream_t st) {
    if (!scratch || m.nvfp4) return cudaErrorInvalidValue;
    // Quantise the stacked BF16 matrices into the scratch, then copy codes + scales over the first one's memory.
    auto put = [&](std::initializer_list<std::pair<const uint16_t*, int>> src, int K, ProdMatrix* out) -> cudaError_t {
        int M = 0;
        for (const auto& x : src) M += x.second;
        const size_t cb = size_t(M) * K / 2, sb = size_t(M) * K / 16;
        uint8_t* codes = static_cast<uint8_t*>(scratch);
        ProdMatrix t;
        cudaError_t e = nvfp4_build(src, K, codes, codes + cb, reinterpret_cast<unsigned*>(codes + cb), st, &t);
        if (e != cudaSuccess) return e;
        uint8_t* dst = reinterpret_cast<uint8_t*>(const_cast<uint16_t*>(src.begin()->first));
        if ((e = cudaMemcpyAsync(dst, codes, cb + sb, cudaMemcpyDeviceToDevice, st)) != cudaSuccess) return e;
        if ((e = cudaStreamSynchronize(st)) != cudaSuccess) return e;   // the scratch is reused by the next matrix
        *out = ProdMatrix{WFmt::nvfp4, M, K, t.chains, dst, dst + cb, t.scale2};
        return cudaSuccess;
    };
    cudaError_t e;
    if ((e = put({{m.w.fc, N}}, kDraftTapWidth, &m.fc)) != cudaSuccess) return e;
    for (int l = 0; l < kDraftLayers; ++l) {
        const DraftLayerWeights& W = m.w.layer[l];
        auto& L = m.layer[l];
        if ((e = put({{W.attn_conv_proj, 512}}, N, &L.kpa)) != cudaSuccess) return e;
        if ((e = put({{W.q_proj, N}, {W.k_proj, 256}, {W.v_proj, 256}}, N, &L.qkv)) != cudaSuccess) return e;
        if ((e = put({{W.o_proj, N}}, N, &L.o)) != cudaSuccess) return e;
        if ((e = put({{W.mlp_conv_proj, 512}}, N, &L.kpm)) != cudaSuccess) return e;
        if ((e = put({{W.gate_proj, kDraftFF}, {W.up_proj, kDraftFF}}, N, &L.gu)) != cudaSuccess) return e;
        if ((e = put({{W.down_proj, N}}, kDraftFF, &L.down)) != cudaSuccess) return e;
        L.q = nvfp4_rows(L.qkv, 0, N);
        L.k = nvfp4_rows(L.qkv, N, 256);
        L.v = nvfp4_rows(L.qkv, N + 256, 256);
        L.kv = nvfp4_rows(L.qkv, N, 512);
        L.gate = nvfp4_rows(L.gu, 0, kDraftFF);
        L.up = nvfp4_rows(L.gu, kDraftFF, kDraftFF);
    }
    m.nvfp4 = m.tc_attn = true;
    // draft_prod_rows' counters start at zero (the staging above overwrote the scratch); every call leaves them so
    return cudaMemsetAsync(at<int>(scratch, layout(m.scratch_slots).cnt) + 16, 0, 4 * kRowsCounters, st);
}

cudaError_t draft_screen_build(DraftModel& m, void* buffer, cudaStream_t st, int hot, const int* order, int n) {
    if (!buffer || !m.w.lm_head) return cudaErrorInvalidValue;
    uint8_t* codes = static_cast<uint8_t*>(buffer);
    const int T = draft_hot_rows(hot);
    m.hot = nullptr;
    if (!T) {
        uint8_t* scales = codes + kScreenCodeBytes;
        return nvfp4_build({{m.w.lm_head, kVocab}}, N, codes, scales, reinterpret_cast<unsigned*>(scales), st, &m.screen);
    }
    // Hot rows: the added tokens and the first T - 33 others of order, then of the merge ranks, ascending; codes and
    // scales as in the full screen (the same scale2: the largest magnitude of the whole head), so a hot id's screen value
    // has the full screen's bits for that row.
    uint8_t* scales = codes + size_t(T) * N / 2;
    int* ids = reinterpret_cast<int*>(scales + size_t(T) * N / 16);
    std::vector<char> in(kVocab, 0);
    std::vector<int> h;
    h.reserve(T);
    auto add = [&](int id) {
        if (id >= 0 && id < kDraftAdded0 && !in[id] && int(h.size()) < T - kDraftAdded) in[id] = 1, h.push_back(id);
    };
    if (!order) order = kHotOrder, n = int(sizeof(kHotOrder) / sizeof(kHotOrder[0]));
    for (int i = 0; i < n; ++i) add(order[i]);
    for (int id = 0; id < kDraftAdded0; ++id) add(id);
    for (int i = 0; i < kDraftAdded; ++i) h.push_back(kDraftAdded0 + i);
    std::sort(h.begin(), h.end());
    unsigned* word = reinterpret_cast<unsigned*>(scales);
    cudaError_t e;
    if ((e = cudaMemcpyAsync(ids, h.data(), size_t(T) * 4, cudaMemcpyHostToDevice, st)) != cudaSuccess) return e;
    if ((e = cudaMemsetAsync(word, 0, 4, st)) != cudaSuccess) return e;
    screen_amax_kernel<<<48 * 8, 256, 0, st>>>(m.w.lm_head, size_t(kVocab) * N, word);
    unsigned bits = 0;
    if ((e = cudaMemcpyAsync(&bits, word, 4, cudaMemcpyDeviceToHost, st)) != cudaSuccess) return e;
    if ((e = cudaStreamSynchronize(st)) != cudaSuccess) return e;
    float a;
    const uint32_t u = bits << 16;
    std::memcpy(&a, &u, 4);
    if (!(a > 0.f)) return cudaErrorInvalidValue;
    const float scale2 = a / (6.f * 448.f);
    const size_t nc = size_t(T / 16) * (N / 64) * 32, ns = size_t(T / 16) * (N / 256) * 16;
    nvfp4_codes_kernel<<<unsigned((nc + 255) / 256), 256, 0, st>>>(m.w.lm_head, T, N, scale2, codes, ids);
    nvfp4_scales_kernel<<<unsigned((ns + 255) / 256), 256, 0, st>>>(m.w.lm_head, T, N, scale2, scales, ids);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    m.screen = ProdMatrix{WFmt::nvfp4, T, N, 1, codes, scales, scale2};   // one K-chain, as the full screen
    m.hot = ids;
    return cudaSuccess;
}

cudaError_t draft_rings_clear(const DraftRings& rings, int ring, cudaStream_t stream) {
    if (ring < 0) return cudaMemsetAsync(rings.tag, 0xFF, kDraftRingTagBytes * rings.count, stream);
    if (ring >= rings.count) return cudaErrorInvalidValue;
    return cudaMemsetAsync(rings.tag + size_t(ring) * kDraftRingCells, 0xFF, kDraftRingTagBytes, stream);
}

// The commit with f32 taps (any drafter) or f16 taps (NVFP4 drafter: the fc product rounds its input to f16 anyway, so
// both give the same bits; the f16 rows go through draft_prod_rows, which reads them once per CTA).
static cudaError_t commit(const DraftModel& m, const DraftRings& rings, const void* taps, XFmt tf, int ldt,
                          const DraftCommitRow* rows, int ncap, const int* n_live, const int* ring_end, void* scratch,
                          cudaStream_t st, bool pdl) {
    if (ncap < 1 || ncap > kDraftMaxCommit || !taps || ldt % 8 || ldt < kDraftTapWidth || !rows || !scratch ||
        (tf == XFmt::x16 && m.fc.fmt != WFmt::nvfp4))
        return cudaErrorInvalidValue;
    const Layout L = layout(m.scratch_slots);
    float* e = at<float>(scratch, L.ce);
    float* c = at<float>(scratch, L.cc);
    float* kv = at<float>(scratch, L.ckv);
    uint16_t* c16 = at<uint16_t>(scratch, L.c16);
    cudaError_t r;
    if (tf == XFmt::x16)   // partial sums in the candidate logits' space (free between a walk and the next block)
        r = draft_prod_rows(m.fc, static_cast<const uint16_t*>(taps), ldt, e, N, ncap, n_live, at<float>(scratch, L.logits),
                            at<int>(scratch, L.cnt) + 16, st, pdl);
    else
        r = prod(m.fc, XFmt::f32, taps, ldt, e, N, ncap, n_live, st, pdl);
    if (r != cudaSuccess) return r;
    if ((r = launch(commit_norm_kernel, ncap, 256, 0, st, pdl, (const float*)e, c, c16, m.w.hidden_norm, ncap, n_live, m.nvfp4)) !=
        cudaSuccess)
        return r;
    for (int l = 0; l < kDraftLayers; ++l) {
        if (m.layer[l].kv.M) {   // NVFP4: k | v of the layer as one product, straight into [k_l | v_l]
            if ((r = prod(m.layer[l].kv, XFmt::x16, c16, N, kv + 2 * l * 256, 2560, ncap, n_live, st, pdl)) != cudaSuccess)
                return r;
            continue;
        }
        if ((r = prod(m.layer[l].k, XFmt::x16, c16, N, kv + 2 * l * 256, 2560, ncap, n_live, st, pdl)) != cudaSuccess)
            return r;
        if ((r = prod(m.layer[l].v, XFmt::x16, c16, N, kv + (2 * l + 1) * 256, 2560, ncap, n_live, st, pdl)) !=
            cudaSuccess)
            return r;
    }
    CommitStore a{kv, rows, n_live, ring_end, rings.kv, rings.tag, {}, ncap, theta_of(m)};
    for (int l = 0; l < kDraftLayers; ++l) a.k_norm[l] = m.w.layer[l].k_norm;
    return launch(commit_store_kernel, ncap, 320, 0, st, pdl, a);
}

cudaError_t draft_commit(const DraftModel& m, const DraftRings& rings, const float* taps, int ldt,
                         const DraftCommitRow* rows, int ncap, const int* n_live, const int* ring_end, void* scratch,
                         cudaStream_t st, bool pdl) {
    return commit(m, rings, taps, XFmt::f32, ldt, rows, ncap, n_live, ring_end, scratch, st, pdl);
}
cudaError_t draft_commit(const DraftModel& m, const DraftRings& rings, const uint16_t* taps16, int ldt,
                         const DraftCommitRow* rows, int ncap, const int* n_live, const int* ring_end, void* scratch,
                         cudaStream_t st, bool pdl) {
    return commit(m, rings, taps16, XFmt::x16, ldt, rows, ncap, n_live, ring_end, scratch, st, pdl);
}

int g_draft_commit_fc = -1, g_draft_commit_kv = -1;

// Lever 68b: the same five steps over all rows at once. Each step is per row (the products give prod()'s bits for a
// row whatever the others, the norm and the store kernels run a CTA per row), so a row's cells are the 32-row
// commit's. fc's output is normed in place (its f32 copy is read by nothing; the products take the f16 rows) and k|v
// go over it once the norm is done.
cudaError_t draft_commit_rows(const DraftModel& m, const DraftRings& rings, const uint16_t* taps16, int ldt,
                              const DraftCommitRow* rows, int ncap, const int* n_live, const int* ring_end, void* work,
                              void* scratch, cudaStream_t st, bool pdl) {
    if (ncap >= 1 && ncap <= kDraftMaxCommit)
        return commit(m, rings, taps16, XFmt::x16, ldt, rows, ncap, n_live, ring_end, scratch, st, pdl);
    if (ncap < 1 || !taps16 || ldt % 8 || ldt < kDraftTapWidth || !rows || !work || !scratch || m.fc.fmt != WFmt::nvfp4)
        return cudaErrorInvalidValue;
    constexpr int kKv = 2 * kDraftLayers * 256;
    float* e = static_cast<float*>(work);
    float* kv = e;
    uint16_t* c16 = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(work) + al(size_t(ncap) * kKv * 4));
    const Layout L = layout(m.scratch_slots);
    // the tile shapes (ProdTileLaunch; 0 = prod_rows' default, 64 x 128); fc 0 = draft_prod_rows (tests). fc's K of
    // 10,240 runs best on 128 x 64 tiles (kern_draft_tests commitspeed, two sessions, the pass at 2,048 rows 2.41 ->
    // 2.31 ms and 3.63 -> 3.22, 3-9 % faster at every row count from 128); k|v keep the default (alone 423 us against
    // 460 / 577 and 537 against 635 / 736)
    const int fc_form = g_draft_commit_fc < 0 ? 2 : g_draft_commit_fc, kv_form = g_draft_commit_kv < 0 ? 0 : g_draft_commit_kv;
    cudaError_t r;
    if (g_draft_commit_fc == 0) {
        if (ncap > kDraftRowsMax) return cudaErrorInvalidValue;
        r = draft_prod_rows(m.fc, taps16, ldt, e, N, ncap, n_live, at<float>(scratch, L.logits), at<int>(scratch, L.cnt) + 16,
                            st, pdl);
    } else {
        r = prod_rows_tiles(m.fc, taps16, ldt, e, N, ncap, n_live, st, pdl, ProdTileLaunch{fc_form});
    }
    if (r != cudaSuccess) return r;
    if ((r = launch(commit_norm_kernel, ncap, 256, 0, st, pdl, (const float*)e, e, c16, m.w.hidden_norm, ncap, n_live, m.nvfp4)) !=
        cudaSuccess)
        return r;
    for (int l = 0; l < kDraftLayers; ++l)
        if ((r = prod_rows_tiles(m.layer[l].kv, c16, N, kv + 2 * l * 256, kKv, ncap, n_live, st, pdl, ProdTileLaunch{kv_form})) !=
            cudaSuccess)
            return r;
    CommitStore a{kv, rows, n_live, ring_end, rings.kv, rings.tag, {}, ncap, theta_of(m)};
    for (int l = 0; l < kDraftLayers; ++l) a.k_norm[l] = m.w.layer[l].k_norm;
    return launch(commit_store_kernel, ncap, 320, 0, st, pdl, a);
}

// Which product takes an NVFP4 matrix of the drafter at R f16 rows (README "Many-row products"; kern_draft_tests
// rowspeed): draft_prod_rows wherever it measured faster than prod() / the prod_rows tiles: gate|up (768 tiles of 4
// chains) at any row count up to 64 (from 33 rows all chains of a tile in one warp), the long-K products (down, fc) at
// any row count up to 64, the 512-row kernel projections from 33 rows (but draft_block runs them as prod() per 32 rows,
// faster in the round: lever 18b), q|k|v (2,560 rows), o and the screen from 17 rows (q|k|v and o at 33..64 rows four
// chains per CTA, rows.cu). The choice never changes a bit (all give prod()'s bits).
static bool rows_path(const ProdMatrix& m, int R) {
    if (m.fmt != WFmt::nvfp4 || R > 64) return false;
    if (m.M <= 512) return R > 32;
    if (m.M >= 8192 && m.chains > 1) return true;
    if (m.K >= 6144) return true;
    return R > 16;
}

cudaError_t draft_block(const DraftModel& m, const DraftRings& rings, const DraftSlot* slots, int ncap,
                        const int* n_live, void* scratch, cudaStream_t st, bool pdl) {
    if (ncap < 1 || ncap > m.scratch_slots || ncap > kDraftMaxSlots || !slots || !scratch) return cudaErrorInvalidValue;
    static bool attr_set = false;
    const size_t attn_smem = kAttnSmem;
    if (!attr_set) {
        cudaError_t e = cudaFuncSetAttribute(attn_chunk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(attn_smem));
        if (e != cudaSuccess) return e;
        e = cudaFuncSetAttribute(attn_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kTcSmem));
        if (e != cudaSuccess) return e;
        e = cudaFuncSetAttribute(attn_tc2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kTc2Smem));
        if (e != cudaSuccess) return e;
        attr_set = true;
    }
    const Layout L = layout(m.scratch_slots);
    int* cnt = at<int>(scratch, L.cnt);
    float *r = at<float>(scratch, L.r), *a = at<float>(scratch, L.a), *dA = at<float>(scratch, L.dA);
    float *q = at<float>(scratch, L.q), *kraw = at<float>(scratch, L.kraw), *vraw = at<float>(scratch, L.vraw);
    float* qkv = at<float>(scratch, L.qkv);
    uint16_t* kvb = at<uint16_t>(scratch, L.kvb);
    float *part = at<float>(scratch, L.part), *o = at<float>(scratch, L.o), *mm = at<float>(scratch, L.m);
    float *dM = at<float>(scratch, L.dM), *gt = at<float>(scratch, L.gt);
    float *up = at<float>(scratch, L.up), *f = at<float>(scratch, L.f);
    uint16_t *a16 = at<uint16_t>(scratch, L.a16), *a1_16 = at<uint16_t>(scratch, L.a1_16);
    uint16_t *att16 = at<uint16_t>(scratch, L.att16), *m16 = at<uint16_t>(scratch, L.m16);
    uint16_t *m1_16 = at<uint16_t>(scratch, L.m1_16), *sg16 = at<uint16_t>(scratch, L.sg16);
    uint16_t* h7_16 = at<uint16_t>(scratch, L.h7_16);
    float *h = at<float>(scratch, L.h), *h7 = at<float>(scratch, L.h7);
    const int R = ncap * B;
    const Theta th = theta_of(m);
    // the NVFP4 products: draft_prod_rows or prod_rows (rows_path); its partial sums use the candidate logits' space
    // (free until the walk), its counters follow the counts
    float* rpart = at<float>(scratch, L.logits);
    auto mp = [&](const ProdMatrix& P, const uint16_t* x, int ldx, float* y, int ldy) {
        if (P.fmt == WFmt::nvfp4 && P.M <= 512 && R > kProdRows && R <= 64 && g_draft_kp_split != 0) {
            // the 512-row kernel projections at 33..64 rows: prod() per 32 rows (lever 18b, ktrace at 56 rows: kpa +
            // kpm of the 5 layers 97 against 134 us per round in draft_prod_rows' 4 groups of 8 chains); the same bits
            for (int g = 0; g * kProdRows < R; ++g) {
                const cudaError_t e2 = prod(P, XFmt::x16, x + size_t(g) * kProdRows * ldx, ldx, y + size_t(g) * kProdRows * ldy,
                                            ldy, std::min(kProdRows, R - g * kProdRows), cnt + 8 + g, st, pdl);
                if (e2 != cudaSuccess) return e2;
            }
            return cudaSuccess;
        }
        if (P.fmt == WFmt::nvfp4 && P.M > 512 && R > 64 && g_draft_many != 0) {
            // 9..16 slots, 128 rows (lever 20f; kern_draft_tests rows, us, default 64 x 128 tiles against the shape
            // taken): gate|up on 128 x 128 tiles (113.8 -> 99.5), q|k|v, o and down on 128 x 64 (26.7 / 25.7 / 67.7 ->
            // 25.3 / 24.5 / 63.8). kp stays on the default tiles: draft_prod_rows was faster alone (23.7 -> 19.9) but
            // not in the round (ktrace, 259 against 260 us per call). Every shape gives prod()'s bits per row.
            return prod_rows_tiles(P, x, ldx, y, ldy, R, cnt, st, pdl, ProdTileLaunch{P.chains <= 4 ? 3 : 2});
        }
        return rows_path(P, R) ? draft_prod_rows(P, x, ldx, y, ldy, R, cnt, rpart, cnt + 16, st, pdl)
                               : prod_rows(P, XFmt::x16, x, ldx, y, ldy, R, cnt, st, pdl);
    };
    cudaError_t e;
#define DCK(x)                                \
    if ((e = (x)) != cudaSuccess) return e;
    float* rope = at<float>(scratch, L.rope);
    DCK(launch(embed_norm_kernel, R, 256, 0, st, pdl, slots, ncap, n_live, m.w.embed, m.w.layer[0].input_norm, r, a,
               a16, cnt, m.nvfp4, rope, th));
    for (int l = 0; l < kDraftLayers; ++l) {
        const auto& P = m.layer[l];
        const auto& W = m.w.layer[l];
        float* a1 = at<float>(scratch, L.a1) + size_t(l) * L.rows * N;
        float* Q = at<float>(scratch, L.Q) + size_t(l) * L.rows * N;
        float* att = at<float>(scratch, L.att) + size_t(l) * L.rows * N;
        if (l > 0) {   // B14 of layer l-1, then B1 of layer l
            ConvNorm c{f, dM, m.w.layer[l - 1].mlp_conv_base, 1, r, W.input_norm, a, a16, nullptr, nullptr, cnt, m.nvfp4};
            DCK(launch(conv_addnorm_kernel, R, 256, 0, st, pdl, c));
        }
        DCK(mp(P.kpa, a16, N, dA, 512));                       // B2
        DCK(launch(conv_kernel, R, 256, 0, st, pdl, ConvNorm{a, dA, W.attn_conv_base, 0, nullptr, nullptr, a1, a1_16, nullptr, nullptr, cnt, m.nvfp4}));
        QkPrep qp{q, kraw, vraw, W.q_norm, W.k_norm, slots, cnt, Q, kvb, rope};
        if (P.qkv.M) {   // NVFP4: q | k | v as one product
            DCK(mp(P.qkv, a1_16, N, qkv, kQkv));                // B4
            qp.q = qkv, qp.k = qkv + N, qp.v = qkv + N + 256, qp.ldq = qp.ldkv = kQkv;
        } else {
            DCK(mp(P.q, a1_16, N, q, N));                         // B4
            DCK(mp(P.k, a1_16, N, kraw, 256));
            DCK(mp(P.v, a1_16, N, vraw, 256));
        }
        if (!m.tc_attn) DCK(launch(qk_prep_kernel, R, 576, 0, st, pdl, qp));   // tensor cores: inside attn_tc_kernel
        const Attn at_{Q, kvb, rings.kv, rings.tag, l, slots, cnt, part, att, att16, m.nvfp4};
        {
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[0].val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(ncap, kDraftKvHeads, kChunks);
            cfg.blockDim = dim3(256);
            cfg.dynamicSmemBytes = attn_smem;
            cfg.stream = st;
            cfg.attrs = pdl ? attr : nullptr;
            cfg.numAttrs = pdl ? 1 : 0;
            if (m.tc_attn) {
                cfg.gridDim = dim3(ncap, kDraftKvHeads, (kDraftWindow - 1 + kTcChunk - 1) / kTcChunk + 1);
                cfg.blockDim = dim3(128);
                // one slot: 34 CTAs, the two-buffer kernel's shorter chain; more: 68+ CTAs, two per SM (README
                // "Attention with one key/value buffer"); both give the same bits
                if (ncap == 1) {
                    cfg.dynamicSmemBytes = kTcSmem;
                    DCK(cudaLaunchKernelEx(&cfg, attn_tc_kernel, at_, qp));
                } else {
                    cfg.dynamicSmemBytes = kTc2Smem;
                    DCK(cudaLaunchKernelEx(&cfg, attn_tc2_kernel, at_, qp));
                }
            } else {
                DCK(cudaLaunchKernelEx(&cfg, attn_chunk_kernel, at_));
            }
            cfg.gridDim = dim3(ncap, B, 1);
            cfg.blockDim = dim3(512);
            cfg.dynamicSmemBytes = 0;
            if (m.tc_attn) {
                DCK(cudaLaunchKernelEx(&cfg, attn_merge_kernel<kTcChunk>, at_));
            } else {
                DCK(cudaLaunchKernelEx(&cfg, attn_merge_kernel<kKeyChunk>, at_));
            }
        }
        DCK(mp(P.o, att16, N, o, N));                           // B8
        DCK(launch(conv_addnorm_kernel, R, 256, 0, st, pdl,
                   ConvNorm{o, dA, W.attn_conv_base, 1, r, W.post_norm, mm, m16, nullptr, nullptr, cnt, m.nvfp4}));   // B9, B10
        DCK(mp(P.kpm, m16, N, dM, 512));                       // B11
        DCK(launch(conv_kernel, R, 256, 0, st, pdl, ConvNorm{mm, dM, W.mlp_conv_base, 0, nullptr, nullptr, nullptr, m1_16, nullptr, nullptr, cnt, m.nvfp4}));
        const bool gu = P.gu.M != 0;   // NVFP4: gate | up as one product into gt (rows of 2 kDraftFF over gt and up)
        if (gu) {
            DCK(mp(P.gu, m1_16, N, gt, 2 * kDraftFF));          // B13
        } else {
            DCK(mp(P.gate, m1_16, N, gt, kDraftFF));             // B13
            DCK(mp(P.up, m1_16, N, up, kDraftFF));
        }
        {
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[0].val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(kDraftFF / 256, R);
            cfg.blockDim = dim3(256);
            cfg.stream = st;
            cfg.attrs = pdl ? attr : nullptr;
            cfg.numAttrs = pdl ? 1 : 0;
            DCK(cudaLaunchKernelEx(&cfg, silu_mul_kernel, (const float*)gt, gu ? (const float*)gt + kDraftFF : (const float*)up,
                                   gu ? 2 * kDraftFF : kDraftFF, sg16, (const int*)cnt, m.nvfp4));
        }
        DCK(mp(P.down, sg16, kDraftFF, f, N));
    }
    // B14 of layer 4 and B15
    DCK(launch(conv_addnorm_kernel, R, 256, 0, st, pdl,
               ConvNorm{f, dM, m.w.layer[kDraftLayers - 1].mlp_conv_base, 1, r, m.w.norm, h, nullptr, h7, h7_16, cnt, false,
                        at<uint16_t>(scratch, L.h7h)}));
#undef DCK
    return cudaSuccess;
}

cudaError_t draft_walk(const DraftModel& m, const DraftSlot* slots, int ncap, const DraftOut& out, void* scratch,
                       cudaStream_t st, bool pdl) {
    if (ncap < 1 || ncap > m.scratch_slots || ncap > kDraftMaxSlots || !slots || !scratch || !out.drafts || !out.q ||
        (out.sample && !out.qtab))
        return cudaErrorInvalidValue;
    const Layout L = layout(m.scratch_slots);
    int* cnt = at<int>(scratch, L.cnt);
    const uint16_t* h7 = at<uint16_t>(scratch, L.h7_16);
    float* g = at<float>(scratch, L.g);
    const int R7 = ncap * kDraftDrafts;
    HeadOut ho;
    ho.logits = at<float>(scratch, L.logits);
    ho.ldl = kVocab;
    ho.argmax = at<int>(scratch, L.argmax);
    ho.max_logit = at<float>(scratch, L.mx);
    ho.lse = at<float>(scratch, L.lse);
    ho.top_id = at<int>(scratch, L.tid);
    ho.top_logit = at<float>(scratch, L.tlogit);
    ho.top_logprob = at<float>(scratch, L.tlogprob);
    // The head's selection and rescoring take at most 32 rows per call: rows 1..7 of all slots in groups of 32 (one
    // group, with the pass's own count, up to 4 slots). Per-row kernels, so the grouping never changes a bit.
    const int groups = (R7 + kProdRows - 1) / kProdRows;
    auto grows = [&](int gi) { return std::min(kProdRows, R7 - kProdRows * gi); };
    auto glive = [&](int gi) -> const int* { return groups == 1 ? cnt + 1 : cnt + 4 + gi; };
    auto gout = [&](HeadOut o, int gi, int k) {   // o's rows from 32 gi on
        const size_t r0 = size_t(kProdRows) * gi;
        o.logits += r0 * kVocab, o.argmax += r0, o.max_logit += r0, o.lse += r0;
        o.top_id += r0 * k, o.top_logit += r0 * k, o.top_logprob += r0 * k;
        return o;
    };
    cudaError_t e;
    if (m.screen.M) {   // S1, S2 through the screen: NVFP4 scores of all ids, the best kDraftScreenK rescored exactly
        // f16 rows (h7h) give the bits of prod()'s own f32 -> f16 rounding; above 32 rows the tiles read them
        // (hot screen: rows of screen.M values, the selection of its own)
        const uint16_t* h7h = at<uint16_t>(scratch, L.h7h);
        const int ldz = m.hot ? m.screen.M : kVocab;
        // hot screen on the staged rows kernel: its epilogue also writes each 128 ids' largest key, and the selection
        // reads only the chunks that can hold one of the 32 best (lever 18b; hot_select read all of z)
        // At 9..16 slots (112 rows, lever 20f) too: there the staged rows kernel alone is slower than the tiles
        // (kern_draft_tests rowspeed: 1,328 against 1,205 us), but the pick instead of hot_select's pass over all of z
        // and the skipped stores pay more (kern_draft_tests many: candidates + walk -22 %).
        const bool wide = R7 > 64 && R7 <= kDraftRowsMax && g_draft_many != 0;
        const bool pick = m.hot && (rows_path(m.screen, R7) || wide) && m.screen.chains == 1 &&
                          m.screen.M % kPickChunk == 0 && m.screen.M / kPickChunk >= kDraftScreenK &&
                          m.screen.M / kPickChunk <= kPickMaxChunks && g_draft_hot_pick != 0;
        uint32_t* ck = at<uint32_t>(scratch, L.ck);
        if ((e = pick ? draft_screen_rows(m.screen, h7h, N, ho.logits, ldz, R7, cnt + 1, ck, kPickMaxChunks, st, pdl,
                                          reinterpret_cast<uint32_t*>(cnt + 16 + kRowsCounters))
                 : rows_path(m.screen, R7) ? draft_prod_rows(m.screen, h7h, N, ho.logits, ldz, R7, cnt + 1, nullptr, nullptr, st, pdl)
                                           : prod_rows(m.screen, XFmt::x16, h7h, N, ho.logits, ldz, R7, cnt + 1, st, pdl)) !=
            cudaSuccess)
            return e;
        HeadOut so = ho;
        so.top_id = at<int>(scratch, L.sid);
        so.top_logit = at<float>(scratch, L.sval);
        so.top_logprob = at<float>(scratch, L.slp);
        if (m.hot) {
            // extras: the ring's prompt ids outside the hot set, scored exactly (README "Prompt ids outside the hot set")
            const bool ex = m.extra && m.extra_n;
            int* xid = at<int>(scratch, L.xid);
            int* xn = at<int>(scratch, L.xn);
            float* xz = at<float>(scratch, L.xz);
            if (ex) {
                if ((e = launch(extra_ids_kernel, R7, 256, 0, st, pdl, slots, m.extra, m.extra_n, (const int*)cnt, xid, xn)) !=
                    cudaSuccess)
                    return e;
                if (m.head2.planes) {
                    for (int gi = 0; gi < groups; ++gi) {
                        const size_t r0 = size_t(kProdRows) * gi;
                        if ((e = head2_rescore_ids(m.head2, XFmt::x16, h7 + r0 * N, N, grows(gi), glive(gi),
                                                   xid + r0 * kDraftExtra, kDraftExtra, xz + r0 * kDraftExtra,
                                                   at<void>(scratch, L.head), st, pdl, xn + r0)) != cudaSuccess)
                            return e;
                    }
                } else if ((e = launch(extra_bf16_kernel, R7, 256, 0, st, pdl, m.w.lm_head, h7, (const int*)cnt,
                                       (const int*)xid, (const int*)xn, xz)) != cudaSuccess)
                    return e;
            }
            if ((e = pick ? hot_pick(ho.logits, m.screen.M, ck, kPickMaxChunks, R7, cnt + 1, m.hot, so.top_id, st, pdl,
                                     ex ? (const float*)xz : nullptr, ex ? (const int*)xid : nullptr, ex ? (const int*)xn : nullptr)
                          : hot_select(ho.logits, m.screen.M, R7, cnt + 1, m.hot, so.top_id, st, pdl,
                                       ex ? (const float*)xz : nullptr, ex ? (const int*)xid : nullptr,
                                       ex ? (const int*)xn : nullptr)) != cudaSuccess)
                return e;
        } else {
            for (int gi = 0; gi < groups; ++gi)
                if ((e = head_select(grows(gi), glive(gi), kDraftScreenK, gout(so, gi, kDraftScreenK),
                                     at<void>(scratch, L.head), st, pdl)) != cudaSuccess)
                    return e;
        }
        if (m.head2.planes) {   // stage-2 head: the screened ids' exact two-plane values (ho.logits is free now)
            for (int gi = 0; gi < groups; ++gi) {
                const size_t r0 = size_t(kProdRows) * gi;
                if ((e = head2_rescore_ids(m.head2, XFmt::x16, h7 + r0 * N, N, grows(gi), glive(gi),
                                           so.top_id + r0 * kDraftScreenK, kDraftScreenK, ho.logits + r0 * kDraftScreenK,
                                           at<void>(scratch, L.head), st, pdl)) != cudaSuccess)
                    return e;
            }
            if ((e = launch(rank_kernel, R7, kDraftScreenK, 0, st, pdl, (const int*)so.top_id, (const float*)ho.logits,
                            (const int*)(cnt), ho.top_id, ho.top_logit)) != cudaSuccess)
                return e;
        } else if ((e = launch(rescore_kernel, R7, 32 * kDraftScreenK, 0, st, pdl, m.w.lm_head, h7, (const int*)so.top_id,
                               (const int*)(cnt), ho.top_id, ho.top_logit)) != cudaSuccess)
            return e;
    } else {   // the full head per group of 32 rows (16-bit drafter; reads the head once per group)
        for (int gi = 0; gi < groups; ++gi) {
            const uint16_t* hg = h7 + size_t(kProdRows) * gi * N;
            if (m.head2.planes)
                e = head2(m.head2, XFmt::x16, hg, N, grows(gi), glive(gi), kDraftCand, nullptr, nullptr,
                          gout(ho, gi, kDraftCand), nullptr, at<void>(scratch, L.head), st, pdl);
            else
                e = head(m.w.lm_head, XFmt::x16, hg, N, grows(gi), glive(gi), kDraftCand, gout(ho, gi, kDraftCand),
                         at<void>(scratch, L.head), st, pdl);   // S1, S2
            if (e != cudaSuccess) return e;
        }
    }
    // S3, per group of 32 rows as prod() (lever 18b: above 32 rows prod_rows' tiles ran 4 CTAs, 23 us at 56 rows;
    // prod_rows has prod()'s bits per row, so the split changes none)
    for (int gi = 0; gi < groups; ++gi) {
        const size_t r0 = size_t(kProdRows) * gi;
        if ((e = prod(m.hidden_proj, XFmt::x16, h7 + r0 * N, N, g + r0 * kDraftRank, kDraftRank, grows(gi), glive(gi), st, pdl)) !=
            cudaSuccess)
            return e;
    }
    Lattice la{slots, ho.top_id, ho.top_logit, g, m.w.pred_codebook, m.w.succ_codebook, cnt,
               at<float>(scratch, L.lattice), at<float>(scratch, L.path), out};
    {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(ncap, kDraftDrafts);
        cfg.blockDim = dim3(512);
        cfg.stream = st;
        cfg.attrs = pdl ? attr : nullptr;
        cfg.numAttrs = pdl ? 1 : 0;
        if ((e = cudaLaunchKernelEx(&cfg, lattice_kernel, la)) != cudaSuccess) return e;
    }
    return launch(walk_kernel, ncap, 32, 0, st, pdl, la);
}

cudaError_t draft_round(const DraftModel& m, const DraftRings& rings, const DraftSlot* slots, int ncap,
                        const int* n_live, const DraftOut& out, void* scratch, cudaStream_t st, bool pdl) {
    cudaError_t e = draft_block(m, rings, slots, ncap, n_live, scratch, st, pdl);
    if (e != cudaSuccess) return e;
    return draft_walk(m, slots, ncap, out, scratch, st, pdl);
}

DraftDebug draft_debug(const void* scratch, int slots) {
    const Layout L = layout(slots);
    void* s = const_cast<void*>(scratch);
    return DraftDebug{at<float>(s, L.h),  at<int>(s, L.tid),  at<float>(s, L.tlogit), at<float>(s, L.g),
                      at<float>(s, L.path), at<float>(s, L.a1), at<float>(s, L.Q), at<float>(s, L.att),
                      at<float>(s, L.cc), at<float>(s, L.lattice), at<float>(s, L.logits)};
}

}  // namespace fp4::kern
