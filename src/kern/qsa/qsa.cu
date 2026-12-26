// The QSA kernels (qsa.h). Exactness (F4, A3): every result of a row is a function of that row's own data and
// position. Reductions on the CUDA cores have a fixed order (per lane a sequential FMA chain, then an XOR butterfly over
// the lane offsets 16, 8, 4, 2, 1; a "transposed" butterfly that hands different sums to different lanes adds the same
// pairs in the same order, because a + b == b + a). Attention runs on the tensor cores; each output element of an mma
// depends only on its own row of A, column of B and accumulator (lab/mma), so the layout of the other rows and columns
// never changes a bit. Built with --fmad=false; FMAs are written as __fmaf_rn.
#include "src/kern/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdlib>
#include <type_traits>

#include "src/kern/prod/q8g.cuh"
#include "src/kern/prod/w17_quant.cuh"

namespace fp4::qsa {
namespace {

constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// inv_freq[i] = float32(1e7^(-i/32)), correctly rounded (spec 03 4.2; the reference's own float32 power function is
// platform-dependent in the last bit, so the engine fixes one value).
__constant__ uint32_t kInvFreq[32] = {
    0x3f800000, 0x3f1ab32b, 0x3ebaf81a, 0x3e61f836, 0x3e088d77, 0x3da50957, 0x3d47763f, 0x3cf11176,
    0x3c91ad39, 0x3c301052, 0x3bd4ca14, 0x3b80967d, 0x3b1b690d, 0x3abbd3ec, 0x3a6301e2, 0x3a092e02,
    0x39a5cb5f, 0x394860c1, 0x38f22ce3, 0x3892587f, 0x3830df51, 0x37d5c442, 0x37812dac, 0x371c1fc4,
    0x36bcb0c1, 0x36640cc6, 0x3609cf4b, 0x35a68e4c, 0x35494c56, 0x34f3499c, 0x3493048e, 0x3431af44};

// Lane i's rotary pair for position p: the float32 angle float32(p) * inv_freq[i] (one rounding, spec 03 4.2), its
// cosine and sine in float64 rounded once to float32. One function for every path (prompt, window, single token).
__device__ __forceinline__ void rope_lane(int p, int lane, float& c, float& s) {
    const float ang = __fmul_rn((float)p, __uint_as_float(kInvFreq[lane]));
    double sd, cd;
    sincos((double)ang, &sd, &cd);
    c = (float)cd;
    s = (float)sd;
}
// Three position axes (M-RoPE, spec 16 3.1): frequency i takes axis i mod 3 (the reference overwrites frequencies
// 1, 4, .., 31 of the T row with H and 2, 5, .., 29 with W), then the one-axis arithmetic. t = h = w = p is
// rope_lane(p) bit for bit.
__device__ __forceinline__ void rope_lane3(int t, int h, int w, int lane, float& c, float& s) {
    const int a = lane % 3;
    rope_lane(a == 0 ? t : a == 1 ? h : w, lane, c, s);
}

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(kFull, v, o));
    return v;
}

// RMS norm of a vector of 32 E values held E per lane (lane l: elements E l .. E l + E - 1), gain 1 + w (spec 03 4.1).
template <int E>
__device__ __forceinline__ void rms_norm(float (&x)[E], const uint16_t* w, int lane) {
    float ss = __fmul_rn(x[0], x[0]);
#pragma unroll
    for (int e = 1; e < E; ++e) ss = __fmaf_rn(x[e], x[e], ss);
    ss = warp_sum(ss);
    const float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fmul_rn(ss, 1.f / (32 * E)), 1e-6f)));
#pragma unroll
    for (int e = 0; e < E; ++e) x[e] = __fmul_rn(__fmul_rn(x[e], inv), __fadd_rn(1.f, bf16f(w[E * lane + e])));
}

// Rotation of components 0..63 in pairs (i, i + 32) (spec 03 4.3). c, s: lane i holds frequency i.
template <int E>
__device__ __forceinline__ void rotate(float (&x)[E], float c, float s, int lane) {
    constexpr int P = 32 / E;   // lanes 0..P-1 hold components 0..31, lanes P..2P-1 components 32..63
    float pt[E], ce[E], se[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        pt[e] = __shfl_xor_sync(kFull, x[e], P);
        ce[e] = __shfl_sync(kFull, c, E * (lane & (P - 1)) + e);
        se[e] = __shfl_sync(kFull, s, E * (lane & (P - 1)) + e);
    }
    if (lane < P) {
#pragma unroll
        for (int e = 0; e < E; ++e) x[e] = __fsub_rn(__fmul_rn(x[e], ce[e]), __fmul_rn(pt[e], se[e]));
    } else if (lane < 2 * P) {
#pragma unroll
        for (int e = 0; e < E; ++e) x[e] = __fadd_rn(__fmul_rn(x[e], ce[e]), __fmul_rn(pt[e], se[e]));
    }
}

template <int E>
__device__ __forceinline__ void load_f32(const float* p, float (&x)[E]) {
#pragma unroll
    for (int i = 0; i < E; i += 4) {
        const float4 v = *reinterpret_cast<const float4*>(p + i);
        x[i] = v.x, x[i + 1] = v.y, x[i + 2] = v.z, x[i + 3] = v.w;
    }
}
template <int E>
__device__ __forceinline__ void store_f32(float* p, const float (&x)[E]) {
#pragma unroll
    for (int i = 0; i < E; i += 4) *reinterpret_cast<float4*>(p + i) = make_float4(x[i], x[i + 1], x[i + 2], x[i + 3]);
}

struct Row {
    int pos, row0, pos0, state, nrows;   // pos: the row's cell
    int anchor = -1;   // a leaf (README "Leaves"): the window row of its parent at pos - 1; -1: not a leaf
    int delta = 0;     // rotary position minus cell (Slot::delta)
};

// The slot that owns window row r (slot table read before the wait, see Slot).
__device__ __forceinline__ bool find_row(const Slot* slots, int max_slots, int r, Row& out) {
    for (int i = 0; i < max_slots; ++i) {
        const Slot s = slots[i];
        if (s.nrows > 0 && r >= s.row0 && r < s.row0 + s.nrows) {
            out = {s.pos0 + (r - s.row0), s.row0, s.pos0, s.state, s.nrows, s.anchor - 1, s.delta};
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ uint8_t* layer_block(const Layer& L, int state, int pos) {
    const int page = L.pages[(size_t)state * L.ld_pages + (pos >> 8)];
    return L.pool + (size_t)page * page_bytes(L.kv8) + (size_t)L.layer * layer_bytes(L.kv8);
}
// Key16 (qsa.h): the copy's layer block of the page that holds position pos
__device__ __forceinline__ uint8_t* k16_block(const Layer& L, int state, int pos) {
    const int page = L.pages[(size_t)state * L.ld_pages + (pos >> 8)];
    return L.ikey16 + (size_t)page * kK16Page + (size_t)L.layer * kK16Layer;
}

// ---- kv8 (qsa.h): int8 codes times a power-of-two scale per group of values, exactly a bf16 -----------------------
// The exponent of a group with largest magnitude a: the smallest e with a <= 127 2^e, at least -100 (bit arithmetic,
// exact; a is finite).
__device__ __forceinline__ int kv8_exp(float a) {
    const int e0 = (int)((__float_as_uint(a) >> 23) & 0xFF) - 127;   // floor(log2 a) for normal a
    int e = e0 - 6;
    if (e >= -100 && a > __fmul_rn(127.f, __uint_as_float((uint32_t)(e + 127) << 23))) ++e;
    return e < -100 ? -100 : e;
}
__device__ __forceinline__ float pow2f(int e) { return __uint_as_float((uint32_t)(e + 127) << 23); }   // -126..127
// Code of x for exponent e: rint(x 2^-e) (exact scaling, RN even), in -127..127.
__device__ __forceinline__ int kv8_code(float x, int e) { return (int)rintf(__fmul_rn(x, pow2f(-e))); }
// e of the group of 8 values per lane over `lanes` lanes (aligned, a power of two <= 32).
__device__ __forceinline__ int kv8_group_exp(const float (&x)[8], int lanes) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(x[i]));
    for (int o = 1; o < lanes; o <<= 1) a = fmaxf(a, __shfl_xor_sync(kFull, a, o));
    return kv8_exp(a);
}
// Gate emulation (Layer::kvq): x replaced by its kv8 value c 2^e (exact in f32 and in bf16), groups of g values.
__device__ __forceinline__ void kv8_round(float (&x)[8], int g) {
    if (g <= 8) {   // groups inside a lane
        for (int b = 0; b < 8; b += g) {
            float a = 0.f;
            for (int i = b; i < b + g; ++i) a = fmaxf(a, fabsf(x[i]));
            const int e = kv8_exp(a);
            for (int i = b; i < b + g; ++i) x[i] = __fmul_rn((float)kv8_code(x[i], e), pow2f(e));
        }
        return;
    }
    const int e = kv8_group_exp(x, g / 8);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = __fmul_rn((float)kv8_code(x[i], e), pow2f(e));
}
// A lane's 8 values (dims 8 lane .. 8 lane + 7) of one K or V row into the kv8 cell: codes at row + 8 lane, the group's
// exponent at exps[lane / 8] (kKv8Group = 64: 8 lanes per group).
__device__ __forceinline__ void kv8_store(const float (&x)[8], uint8_t* row, int8_t* exps, int lane) {
    static_assert(kKv8Group == 64, "kv8_store: 8 lanes per group");
    const int e = kv8_group_exp(x, kKv8Group / 8);
    uint32_t w[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        w[h] = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) w[h] |= (uint32_t)(kv8_code(x[4 * h + i], e) + 128) << (8 * i);
    }
    *reinterpret_cast<uint2*>(row + 8 * lane) = make_uint2(w[0], w[1]);
    if ((lane & 7) == 0) exps[lane >> 3] = (int8_t)e;
}
// 16 codes (biased bytes) of exponent e -> 16 bf16 values (exact): f32 2^23 + b, then (2^23 + b - 2^23 - 128) 2^e
// as one exact fma, then RN to bf16 (exact).
__device__ __forceinline__ void kv8_decode16(uint4 d, int e, uint4& lo, uint4& hi) {
    const float s = pow2f(e), c = __fmul_rn(-8388736.f, s);
    const uint32_t w[4] = {d.x, d.y, d.z, d.w};
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float f[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) f[k] = __fmaf_rn(__uint_as_float(__byte_perm(w[i], 0x4B000000u, 0x7540u + k)), s, c);
        o[2 * i] = pack_bf16(f[0], f[1]);
        o[2 * i + 1] = pack_bf16(f[2], f[3]);
    }
    lo = make_uint4(o[0], o[1], o[2], o[3]);
    hi = make_uint4(o[4], o[5], o[6], o[7]);
}

// ---- f16 forms of the group keys (bound, kg16, Key16) ---------------------------------------------------------
__device__ __forceinline__ uint32_t f16_bits(float x) {   // RN, f16 subnormals -> 0
    const uint32_t h = __half_as_ushort(__float2half_rn(x));
    return (h & 0x7c00u) ? h : 0u;
}
__device__ __forceinline__ float f16_val(uint32_t h) { return __half2float(__ushort_as_half((unsigned short)h)); }
// f16(lo), f16(hi) rounded to nearest in one word (lo in the low half), each half with a zero exponent (f16
// subnormal, +-0) set to +0: f16_bits of both. y = (h & 0x7c007c00) + 0x7c007c00 has bit 15 of a half set iff its
// exponent is nonzero (no carry between the halves); prmt replicates bits 15 and 31 over their halves.
__device__ __forceinline__ uint32_t f16x2_bits(float lo, float hi) {
    uint32_t h, m;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(hi), "f"(lo));
    const uint32_t y = (h & 0x7c007c00u) + 0x7c007c00u;
    asm("prmt.b32 %0, %1, %1, 0xBB99;" : "=r"(m) : "r"(y));
    return h & m;
}

// Key16: a group key held 4 dims per lane (lane l: dims 4 l .. 4 l + 3) into its copy at group gs of a layer block:
// the f16 values in fragment order (dims 16 kk + 2 t' + 8 hf, + 1 at word 2 (8 t' + kk) + hf: lane l's pairs are
// t' = 2 (l & 1) and + 1, kk = l >> 2, hf = (l >> 1) & 1), B1 = |k| and B2 = |dk| + 2^-14 (|k| + |dk|), every sum and
// root rounded up (kg16_kernel's formula; any order of the rounded-up sums gives values >= the real ones).
__device__ __forceinline__ void put_key16(const float (&m)[4], uint8_t* blk, int gs, int lane) {
    const uint32_t hb[2] = {f16x2_bits(m[0], m[1]), f16x2_bits(m[2], m[3])};
    float a = 0.f, d = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const __half2 h2 = *reinterpret_cast<const __half2*>(&hb[c >> 1]);
        const float dx = __fsub_rn(m[c], (c & 1) ? __high2float(h2) : __low2float(h2));
        a = __fmaf_ru(m[c], m[c], a);
        d = __fmaf_ru(dx, dx, d);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a = __fadd_ru(a, __shfl_xor_sync(kFull, a, o));
        d = __fadd_ru(d, __shfl_xor_sync(kFull, d, o));
    }
    const int kk = lane >> 2, tp = 2 * (lane & 1), hf = (lane >> 1) & 1;
    uint32_t* kw = reinterpret_cast<uint32_t*>(blk + (size_t)gs * 256);
    kw[(tp * 8 + kk) * 2 + hf] = hb[0];
    kw[((tp + 1) * 8 + kk) * 2 + hf] = hb[1];
    if (lane == 0) {
        const float b1 = __fsqrt_ru(__fadd_ru(a, 0x1p-100f)), dn = __fsqrt_ru(__fadd_ru(d, 0x1p-100f));
        const float b2 = __fmaf_ru(0x1p-14f, __fadd_ru(b1, dn), dn);
        *reinterpret_cast<float2*>(blk + kK16Norms + (size_t)gs * 8) = make_float2(b1, b2);
    }
}

// Cells of a row: T = pos + 1 tokens; dense while its complete groups cg <= budget.
__device__ __forceinline__ bool row_dense(int pos, int budget) { return ((pos + 1) >> 2) <= budget; }
__device__ __forceinline__ int row_cells(int pos, int budget) {
    const int T = pos + 1, cg = T >> 2;
    return cg <= budget ? T : kGroup * budget + (T & 3);
}

// ---------------------------------------------------------------------------------------------------------------
// prep: one CTA per row, warp roles 0..15 query heads, 16..17 key/value heads, 18..21 index query heads, 22 raw
// index key and group key. Rows below hist_rows also zero their score histogram.
constexpr int kPrepWarps = 23;

__global__ void __launch_bounds__(32 * kPrepWarps) prep_kernel(const Layer L, int hist_rows) {
    pdl_trigger();
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool rot = w == 0 || w == 22;
    // Three-axis positions (Layer::pos3): the flag is loaded before the slot search, so the two latencies overlap.
    const bool three = rot && L.pos3 != nullptr && *L.pos3_on != 0;
    Row row;
    const bool found = find_row(L.slots, L.max_slots, r, row);
    // The rotary pairs of the row's position (warp 0) and of its group's first position (warp 22), once per row: the
    // double-precision sincos is slow, every warp computing its own cost about half of prep at 4,096 rows (measured).
    __shared__ float s_rot[2][2][32];
    if (found && rot) {   // positions are known before the wait
        float c0, s0;
        if (three) {   // the row's own (t, h, w), or those of its group's first cell
            const int32_t* p = L.pos3 + (size_t)r * 8 + (w == 22 ? 3 : 0);
            rope_lane3(p[0], p[1], p[2], lane, c0, s0);
        } else {   // the group starts at cell pos & ~3, its position is that cell's + delta (not (pos + delta) & ~3)
            rope_lane((w == 22 ? (row.pos & ~3) : row.pos) + row.delta, lane, c0, s0);
        }
        s_rot[w == 22][0][lane] = c0, s_rot[w == 22][1][lane] = s0;
    }
    __syncthreads();
    const float c = s_rot[w == 22][0][lane], s = s_rot[w == 22][1][lane];
    pdl_wait();
    if (w == 0 && L.hist && r < hist_rows) {
#pragma unroll
        for (int i = 0; i < 8; ++i) L.hist[(size_t)r * 256 + 32 * i + lane] = 0;
    }
    // Match the standalone W17 packer's zero padding even for a 64-row bucket.
    // No live row is written until attention finishes, so prep can own all padding.
    if (L.w17_q4) {
        for (int p = found ? r + gridDim.x : r; p < L.w17_mpad; p += gridDim.x) {
            if (threadIdx.x < kOut / 32)
                reinterpret_cast<uint4*>(L.w17_q4)[((size_t)(threadIdx.x >> 1) * L.w17_mpad + p) * 2 + (threadIdx.x & 1)] = {};
            if (threadIdx.x < kOut / 64)
                reinterpret_cast<uint32_t*>(L.w17_s4)[(size_t)threadIdx.x * L.w17_mpad + p] = 0;
        }
    }
    if (!found) return;
    const int pos = row.pos;
    if (w < 16) {
        if (!L.qn) return;
        float x[8];
        load_f32(L.q + (size_t)r * L.ld_q + 512 * w + 8 * lane, x);
        rms_norm(x, L.w.q_norm, lane);
        rotate(x, c, s, lane);
        store_f32(L.qn + ((size_t)r * kHeads + w) * kDim + 8 * lane, x);
    } else if (w < 18) {
        const int j = w - 16;
        float x[8], v[8];
        load_f32(L.k + (size_t)r * L.ld_k + kDim * j + 8 * lane, x);
        load_f32(L.v + (size_t)r * L.ld_v + kDim * j + 8 * lane, v);
        rms_norm(x, L.w.k_norm, lane);
        rotate(x, c, s, lane);
        // a leaf's cells go to leaf_kv: the pool cell of its position belongs to its slot's row 1
        uint8_t* blk = row.anchor >= 0 ? L.leaf_kv : layer_block(L, row.state, pos);
        if (L.kv8) {   // int8 codes + exponents, the same function for every path (window, prompt, leaf)
            const size_t ci = row.anchor >= 0 ? (size_t)(2 * r + j) : (size_t)j * kPageTokens + (pos & (kPageTokens - 1));
            kv8_store(x, blk + ci * kCell8, reinterpret_cast<int8_t*>(blk + kLayerKe8) + ci * kKv8Exps, lane);
            kv8_store(v, blk + kLayerV8 + ci * kCell8, reinterpret_cast<int8_t*>(blk + kLayerVe8) + ci * kKv8Exps, lane);
            return;
        }
        if (L.kvq) kv8_round(x, L.kvq), kv8_round(v, L.kvq);
        const size_t cell = (row.anchor >= 0 ? (size_t)r * kLeafCell + (size_t)j * kCellBytes
                                             : ((size_t)j * kPageTokens + (pos & (kPageTokens - 1))) * kCellBytes) +
                            16 * lane;
        *reinterpret_cast<uint4*>(blk + kLayerK + cell) =
            make_uint4(pack_bf16(x[0], x[1]), pack_bf16(x[2], x[3]), pack_bf16(x[4], x[5]), pack_bf16(x[6], x[7]));
        *reinterpret_cast<uint4*>(blk + kLayerV + cell) =
            make_uint4(pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3]), pack_bf16(v[4], v[5]), pack_bf16(v[6], v[7]));
    } else if (w < 22) {
        if (!L.iq || row_dense(pos, L.budget)) return;
        const int h = w - 18;
        float x[4];
        load_f32(L.ik + (size_t)r * L.ld_ik + kIdxDim * h + 4 * lane, x);
        rms_norm(x, L.w.iq_norm, lane);
        rotate(x, c, s, lane);
        store_f32(L.iq + ((size_t)r * kIdxHeads + h) * kIdxDim + 4 * lane, x);
    } else {
        const float* key = L.ik + kIdxHeads * kIdxDim + 4 * lane;
        float m[4];
        load_f32(key + (size_t)r * L.ld_ik, m);
        store_f32(L.rwin + (size_t)r * kIdxDim + 4 * lane, m);
        if ((pos & 3) != 3) return;
        // Group pos / 4 is complete: mean of its 4 raw keys in index order, norm, rotation at its first position.
        float a[3][4];
        const float* tail = L.tail + (size_t)row.state * kTailFloats + (size_t)L.layer * 4 * kIdxDim + 4 * lane;
#pragma unroll
        for (int d = 3; d >= 1; --d) {
            const int q = pos - d;
            // window rows from the slot's first uncommitted position on (a leaf: its parent at pos - 1)
            const int bpos = row.anchor >= 0 ? row.pos0 - 1 : row.pos0, brow = row.anchor >= 0 ? row.anchor : row.row0;
            const float* src = q >= bpos ? key + (size_t)(brow + q - bpos) * L.ld_ik : tail + (size_t)(q & 3) * kIdxDim;
            load_f32(src, a[3 - d]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) m[e] = __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(a[0][e], a[1][e]), a[2][e]), m[e]), 0.25f);
        rms_norm(m, L.w.ik_norm, lane);
        rotate(m, c, s, lane);
        const int g = pos >> 2;
        if (row.anchor >= 0) {
            store_f32(reinterpret_cast<float*>(L.leaf_kv + kLeafKg) + (size_t)r * kIdxDim + 4 * lane, m);
            if (L.ikey16) put_key16(m, L.ikey16 + (size_t)L.ikey16_leaf * kK16Page + (size_t)L.layer * kK16Layer, r, lane);
            return;
        }
        uint8_t* blk = layer_block(L, row.state, pos);
        store_f32(reinterpret_cast<float*>(blk + layer_kg(L.kv8)) + (size_t)(g & 63) * kIdxDim + 4 * lane, m);
        if (L.ikey16) put_key16(m, k16_block(L, row.state, pos), g & 63, lane);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// score: CTA x takes slice x of the groups of every batch (a slot's rows inside [rb, re), R at a time). A warp reads
// one group key (512 bytes, 4 values per lane), forms the 4 R partial dot products of its rows and heads and reduces
// them with a transposed butterfly (offsets 16, 8, ... as long as values remain, then a plain one): lane l ends with
// value l >> S, S = 5 - log2(4 R). Every dot product adds the same lane pairs in the same order (16, 8, 4, 2, 1)
// whatever R is, so R (chosen from the bucket) never changes a bit. Scores and histogram rows are r - rb (a prompt
// scores its chunk in tiles of rows that share one scratch).
constexpr int kScoreWarps = 4, kScoreX = 192, kScoreUnroll = 4;

template <int R>
__global__ void __launch_bounds__(32 * kScoreWarps) score_kernel(const Layer L, int batches_per_slot, int rb, int re) {
    pdl_trigger();
    constexpr int V = 4 * R, LV = R == 1 ? 2 : R == 2 ? 3 : R == 4 ? 4 : 5, S = 5 - LV;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    __shared__ uint32_t sh[R][256];   // per row of the batch: counts of the scores' top byte (select's first round)
    // Lane i holds slot i (max_slots <= 32): one load latency before the wait instead of one per slot after it.
    Slot my_slot{};
    if (lane < L.max_slots) my_slot = L.slots[lane];
    pdl_wait();
    for (int bt = 0; bt < L.max_slots * batches_per_slot; ++bt) {
        const int si = bt / batches_per_slot, bi = bt % batches_per_slot;
        const int nrows = __shfl_sync(kFull, my_slot.nrows, si), row0 = __shfl_sync(kFull, my_slot.row0, si),
                  pos0 = __shfl_sync(kFull, my_slot.pos0, si), state = __shfl_sync(kFull, my_slot.state, si),
                  anchor = __shfl_sync(kFull, my_slot.anchor, si);
        const int a = max(row0, rb), b = min(row0 + nrows, re);   // this slot's rows of the tile
        const int r0 = a + R * bi, nb = min(R, b - r0);
        if (nb <= 0) continue;
        const int p0 = pos0 + (r0 - row0);
        const int cg_max = (p0 + nb) >> 2;
        if (cg_max <= L.budget) continue;
        const int g_begin = (int)((long long)cg_max * blockIdx.x / gridDim.x);
        const int g_end = (int)((long long)cg_max * (blockIdx.x + 1) / gridDim.x);
        if (g_begin >= g_end) continue;
        for (int i = threadIdx.x; i < R * 256; i += blockDim.x) (&sh[0][0])[i] = 0;
        __syncthreads();
        float q[R][kIdxHeads][4];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const bool on = i < nb && ((p0 + i + 1) >> 2) > L.budget;
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                if (on) load_f32(L.iq + ((size_t)(r0 + i) * kIdxHeads + h) * kIdxDim + 4 * lane, q[i][h]);
                else q[i][h][0] = q[i][h][1] = q[i][h][2] = q[i][h][3] = 0.f;
            }
        }
        const int32_t* pages = L.pages + (size_t)state * L.ld_pages;
        const uint8_t* base = L.pool + (size_t)L.layer * layer_bytes(L.kv8) + layer_kg(L.kv8) + 16 * lane;
        // a leaf that closes its group reads that group's key from leaf_kv (README "Leaves")
        const int leaf_g = anchor > 0 && (pos0 & 3) == 3 ? pos0 >> 2 : -1;
        const uint8_t* leaf_kg = L.leaf_kv + kLeafKg + (size_t)row0 * kIdxDim * 4 + 16 * lane;
        const int mine = lane >> S;                       // value index this lane holds after the reduction
        const int mine_i = mine >> 2;                     // its row
        const int my_cg = (p0 + mine_i + 1) >> 2;
        const bool my_on = (lane & ((4 << S) - 1)) == 0 && mine_i < nb && my_cg > L.budget;   // holds head 0
        float* my_out = L.scores + (size_t)(r0 - rb + mine_i) * L.ld_scores;
        for (int g0 = g_begin + w * kScoreUnroll; g0 < g_end; g0 += kScoreWarps * kScoreUnroll) {
            float4 kg[kScoreUnroll];
#pragma unroll
            for (int u = 0; u < kScoreUnroll; ++u) {
                const int g = g0 + u;
                if (g < g_end)
                    kg[u] = g == leaf_g ? __ldcg(reinterpret_cast<const float4*>(leaf_kg))
                                        : __ldg(reinterpret_cast<const float4*>(base + (size_t)pages[g >> 6] * page_bytes(L.kv8) +
                                                                                (size_t)(g & 63) * kIdxDim * 4));
            }
#pragma unroll
            for (int u = 0; u < kScoreUnroll; ++u) {
                const int g = g0 + u;
                if (g >= g_end) break;
                float p[V];
#pragma unroll
                for (int i = 0; i < R; ++i)
#pragma unroll
                    for (int h = 0; h < kIdxHeads; ++h) {
                        float acc = __fmul_rn(q[i][h][0], kg[u].x);
                        acc = __fmaf_rn(q[i][h][1], kg[u].y, acc);
                        acc = __fmaf_rn(q[i][h][2], kg[u].z, acc);
                        p[4 * i + h] = __fmaf_rn(q[i][h][3], kg[u].w, acc);
                    }
#pragma unroll
                for (int o = 16, n = V / 2; n >= 1; o >>= 1, n >>= 1) {
                    const bool up = lane & o;
#pragma unroll
                    for (int k = 0; k < n; ++k) {
                        const float send = up ? p[k] : p[k + n], keep = up ? p[k + n] : p[k];
                        p[k] = __fadd_rn(keep, __shfl_xor_sync(kFull, send, o));
                    }
                }
#pragma unroll
                for (int o = (1 << S) >> 1; o > 0; o >>= 1) p[0] = __fadd_rn(p[0], __shfl_xor_sync(kFull, p[0], o));
                const float rl = p[0] > 0.f ? p[0] : 0.f;
                const float r1 = __shfl_down_sync(kFull, rl, 1 << S), r2 = __shfl_down_sync(kFull, rl, 2 << S),
                            r3 = __shfl_down_sync(kFull, rl, 3 << S);
                if (my_on && g < my_cg) {
                    const float sc = __fadd_rn(__fadd_rn(__fadd_rn(rl, r1), r2), r3);
                    my_out[g] = sc;
                    atomicAdd(&sh[mine_i][__float_as_uint(sc) >> 24], 1u);
                }
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < nb * 256; i += blockDim.x) {
            const uint32_t c = (&sh[0][0])[i];
            if (c) atomicAdd(L.hist + (size_t)(r0 - rb + i / 256) * 256 + (i & 255), c);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// select: one CTA per selecting row. Radix select of the budget-th largest score (scores are >= +0, so their bit
// patterns order like the values), then a compaction in index order: every score above the threshold, and the
// lowest-indexed scores equal to it until the budget is full (ties to the lower group, spec 03 9 question 1).
constexpr int kSelThreads = 1024;

__device__ __forceinline__ unsigned long long block_excl_scan(unsigned long long v, unsigned long long* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    unsigned long long incl = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long t = __shfl_up_sync(kFull, incl, o);
        if (lane >= o) incl += t;
    }
    if (lane == 31) sh[w] = incl;
    __syncthreads();
    if (w == 0) {
        unsigned long long t = lane < (int)(blockDim.x >> 5) ? sh[lane] : 0ull, ti = t;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned long long u = __shfl_up_sync(kFull, ti, o);
            if (lane >= o) ti += u;
        }
        sh[lane] = ti - t;
    }
    __syncthreads();
    return sh[w] + incl - v;
}

// Warp 0: the bin of hist (scanned from the top) that holds the k-th largest element, and k within that bin.
__device__ __forceinline__ void pick_bin(const uint32_t* hist, uint32_t k, uint32_t* s_bin, uint32_t* s_k) {
    const int lane = threadIdx.x & 31;
    uint32_t cnt[8], tot = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) tot += (cnt[e] = hist[255 - 8 * lane - e]);
    uint32_t incl = tot;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t t = __shfl_up_sync(kFull, incl, o);
        if (lane >= o) incl += t;
    }
    const unsigned hit = __ballot_sync(kFull, incl >= k);
    if (lane == __ffs(hit) - 1) {
        uint32_t run = incl - tot;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (run + cnt[e] >= k) {
                *s_bin = 255 - 8 * lane - e;
                *s_k = k - run;
                break;
            }
            run += cnt[e];
        }
    }
}

// Shared memory of a select CTA. whist: per-warp histograms, or the gathered keys of round 1's bin (8,192), or the
// two-pass candidates (kCand indices, then kCand scores).
struct SelShared {
    uint32_t whist[kSelThreads / 32][256];
    uint32_t hist[256];
    uint32_t bin, k, cnt;
    uint32_t c_lo, s_lo;   // pick: the smallest candidate lb, the smallest sure lb
    unsigned long long scan[32];
};

// Thread t's keys of a row: t E .. t E + E - 1 (E = 4..32 from the row's group count). Returns how many are valid.
template <int E>
__device__ __forceinline__ int load_keys(const uint32_t* row, int cg, uint32_t (&key)[E]) {
    const int b = threadIdx.x * E;
#pragma unroll
    for (int e = 0; e < E; e += 4) {
        if (b + e + 4 <= cg) {
            const uint4 v = __ldcg(reinterpret_cast<const uint4*>(row + b + e));
            key[e] = v.x, key[e + 1] = v.y, key[e + 2] = v.z, key[e + 3] = v.w;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) key[e + i] = b + e + i < cg ? __ldcg(row + b + e + i) : 0u;
        }
    }
    return max(0, min(E, cg - b));
}

// Radix select over keys held E per thread: the k-th largest key's bits 31 .. low (low = 16 or 0) into prefix (lower
// bits 0) and k within the keys that share them. Round 1 comes from the histogram of the top bytes in sh.hist. Its
// candidates (the keys whose top byte is the threshold's, at most 8,192 of them) are gathered into shared memory
// (whist's space) and the later rounds count only them. With more candidates each warp counts its own keys into its
// own 256-bin histogram per round: lanes with the same bin are merged with __match_any_sync and only the lowest of
// them adds. Either way the threshold is the exact k-th largest value, so the selection is the same.
template <int E>
__device__ __forceinline__ void radix_regs(const uint32_t (&key)[E], int nv, uint32_t k_in, int low, SelShared& sh,
                                           uint32_t& prefix, uint32_t& k) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (tid == 0) sh.cnt = 0;
    if (tid < 32) pick_bin(sh.hist, k_in, &sh.bin, &sh.k);
    __syncthreads();
    prefix = sh.bin << 24, k = sh.k;
    uint32_t mask = 0xff000000u;
    const uint32_t n1 = sh.hist[sh.bin];
    uint32_t* cand = &sh.whist[0][0];
    if (n1 <= kSelThreads * 8) {
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const bool on = e < nv && (key[e] & mask) == prefix;
            const unsigned bal = __ballot_sync(kFull, on);
            if (!bal) continue;
            uint32_t base = 0;
            if (lane == __ffs(bal) - 1) base = atomicAdd(&sh.cnt, (uint32_t)__popc(bal));
            base = __shfl_sync(kFull, base, __ffs(bal) - 1);
            if (on) cand[base + __popc(bal & ((1u << lane) - 1))] = key[e];
        }
        __syncthreads();   // the candidates are in; every thread has read n1
        for (int shift = 16; shift >= low; shift -= 8) {
            if (tid < 256) sh.hist[tid] = 0;
            __syncthreads();
            for (int i = tid; i < (int)n1; i += kSelThreads) {
                const uint32_t x = cand[i];
                if ((x & mask) == prefix) atomicAdd(&sh.hist[(x >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid < 32) pick_bin(sh.hist, k, &sh.bin, &sh.k);
            __syncthreads();
            prefix |= sh.bin << shift;
            mask |= 255u << shift;
            k = sh.k;
        }
    } else {
        for (int shift = 16; shift >= low; shift -= 8) {
            __syncthreads();   // every thread has read the last round's bin and count
#pragma unroll
            for (int i = 0; i < 8; ++i) (&sh.whist[0][0])[tid * 8 + i] = 0;
            __syncthreads();
#pragma unroll
            for (int e = 0; e < E; ++e) {
                const bool on = e < nv && (key[e] & mask) == prefix;
                if (!__any_sync(kFull, on)) continue;
                const uint32_t bin = on ? (key[e] >> shift) & 255u : 256u;
                const unsigned same = __match_any_sync(kFull, bin);
                if (on && lane == __ffs(same) - 1) sh.whist[w][bin] += __popc(same);
            }
            __syncthreads();
            if (tid < 256) {
                uint32_t c = 0;
                for (int i = 0; i < kSelThreads / 32; ++i) c += sh.whist[i][tid];
                sh.hist[tid] = c;
            }
            __syncthreads();
            if (tid < 32) pick_bin(sh.hist, k, &sh.bin, &sh.k);
            __syncthreads();
            prefix |= sh.bin << shift;
            mask |= 255u << shift;
            k = sh.k;
        }
    }
    __syncthreads();   // whist and the scan space are free again
}

// The same over n keys x(i) anywhere (global memory above 32,768 groups, or shared memory): every round reads them
// again. top: sh.hist holds round 1's counts already.
template <class X>
__device__ __forceinline__ void radix_scan(X x, int n, uint32_t k_in, int low, bool top, SelShared& sh,
                                           uint32_t& prefix, uint32_t& k) {
    const int tid = threadIdx.x;
    prefix = 0, k = k_in;
    uint32_t mask = 0;
    for (int shift = 24; shift >= low; shift -= 8) {
        if (shift != 24 || !top) {
            if (tid < 256) sh.hist[tid] = 0;
            __syncthreads();
            for (int i = tid; i < n; i += kSelThreads) {
                const uint32_t v = x(i);
                if ((v & mask) == prefix) atomicAdd(&sh.hist[(v >> shift) & 255u], 1u);
            }
            __syncthreads();
        }
        if (tid < 32) pick_bin(sh.hist, k, &sh.bin, &sh.k);
        __syncthreads();
        prefix |= sh.bin << shift;
        mask |= 255u << shift;
        k = sh.k;
        __syncthreads();   // every thread has read the bin before the next round writes it
    }
}

// The selection in index order from the threshold key and k: thread t's n elements x(j), j = 0 .. n - 1, at
// ascending indices idx(j) (N > 0: n <= N, unrolled; N = 0: any n).
template <int N, class X, class Idx>
__device__ __forceinline__ void emit_sel(int n, uint32_t prefix, uint32_t k, X x, Idx idx, int32_t* out,
                                         SelShared& sh) {
    uint32_t gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < (N ? N : n); ++j) {
        if (N && j >= n) break;
        const uint32_t v = x(j);
        gt += v > prefix;
        eq += v == prefix;
    }
    const unsigned long long ex = block_excl_scan(((unsigned long long)gt << 32) | eq, sh.scan);
    uint32_t gt_b = (uint32_t)(ex >> 32), eq_b = (uint32_t)ex;
#pragma unroll
    for (int j = 0; j < (N ? N : n); ++j) {
        if (N && j >= n) break;
        const uint32_t v = x(j);
        if (v > prefix || (v == prefix && eq_b < k)) out[gt_b + min(eq_b, k)] = idx(j);
        gt_b += v > prefix;
        eq_b += v == prefix;
    }
}

// select of row r from its scores (scratch row rs); sh.hist holds the counts of their top bytes.
template <int E>
__device__ __forceinline__ void select_body(const Layer& L, int r, int rs, int cg, SelShared& sh) {
    uint32_t key[E];
    const int nv = load_keys<E>(reinterpret_cast<const uint32_t*>(L.scores + (size_t)rs * L.ld_scores), cg, key);
    uint32_t prefix, k;
    radix_regs<E>(key, nv, (uint32_t)L.budget, 0, sh, prefix, k);
    const int b = threadIdx.x * E;
    emit_sel<E>(nv, prefix, k, [&](int j) { return key[j]; }, [&](int j) { return b + j; },
                L.sel + (size_t)r * kBudget, sh);
}

__device__ __noinline__ void select_global(const Layer& L, int r, int rs, int cg, SelShared& sh) {
    const uint32_t* key = reinterpret_cast<const uint32_t*>(L.scores + (size_t)rs * L.ld_scores);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    uint32_t prefix = 0, k = (uint32_t)L.budget;

    // Round 1 from precomputed top-byte histogram; when round-1 bin fits in sh.whist (<= 8,192 keys, typical case),
    // gather all matching keys in a single coalesced pass and run rounds 2..4 entirely in shared memory.
    if (tid == 0) sh.cnt = 0;
    if (tid < 32) pick_bin(sh.hist, k, &sh.bin, &sh.k);
    __syncthreads();
    const uint32_t b1 = sh.bin, k1 = sh.k, n1 = sh.hist[b1];
    if (n1 <= kSelThreads * 8) {
        prefix = b1 << 24;
        k = k1;
        uint32_t mask = 0xff000000u;
        uint32_t* cand = &sh.whist[0][0];
        for (int base_g = 0; base_g < cg; base_g += 4 * kSelThreads) {
            uint32_t vals[4];
            const int g0 = base_g + 4 * tid;
            if (g0 + 4 <= cg) {
                const uint4 v = __ldcg(reinterpret_cast<const uint4*>(key + g0));
                vals[0] = v.x, vals[1] = v.y, vals[2] = v.z, vals[3] = v.w;
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) vals[e] = g0 + e < cg ? __ldcg(key + g0 + e) : 0u;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool on = (g0 + e < cg) && ((vals[e] & mask) == prefix);
                const unsigned bal = __ballot_sync(kFull, on);
                if (!bal) continue;
                uint32_t dst = 0;
                if (lane == __ffs(bal) - 1) dst = atomicAdd(&sh.cnt, (uint32_t)__popc(bal));
                dst = __shfl_sync(kFull, dst, __ffs(bal) - 1);
                if (on) cand[dst + __popc(bal & ((1u << lane) - 1))] = vals[e];
            }
        }
        __syncthreads();
        for (int shift = 16; shift >= 0; shift -= 8) {
            if (tid < 256) sh.hist[tid] = 0;
            __syncthreads();
            for (int i = tid; i < (int)n1; i += kSelThreads) {
                const uint32_t x = cand[i];
                if ((x & mask) == prefix) atomicAdd(&sh.hist[(x >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid < 32) pick_bin(sh.hist, k, &sh.bin, &sh.k);
            __syncthreads();
            prefix |= sh.bin << shift;
            mask |= 255u << shift;
            k = sh.k;
        }
    } else {
        radix_scan([&](int i) { return __ldcg(key + i); }, cg, (uint32_t)L.budget, 0, true, sh, prefix, k);
    }
    __syncthreads();

    // Coalesced single-pass chunk emission (16,384 groups/chunk = 512 warp ballots in sh.whist):
    // preserves exact ascending group index order and lower-index tie breaking.
    uint32_t* gt_m = &sh.whist[0][0];   // 512 words
    uint32_t* eq_m = &sh.whist[2][0];   // 512 words
    int32_t* out = L.sel + (size_t)r * kBudget;
    uint32_t skip = 0, out_base = 0;
    for (int start = 0; start < cg && out_base < (uint32_t)L.budget; start += 16384) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int g = start + (j * 32 + w) * 32 + lane;
            const uint32_t v = g < cg ? __ldcg(key + g) : 0u;
            const unsigned gm = __ballot_sync(kFull, g < cg && v > prefix);
            const unsigned em = __ballot_sync(kFull, g < cg && v == prefix);
            if (lane == 0) {
                gt_m[j * 32 + w] = gm;
                eq_m[j * 32 + w] = em;
            }
        }
        __syncthreads();
        uint32_t ties = tid < 512 ? eq_m[tid] : 0u;
        const uint32_t nt = __popc(ties);
        const uint32_t eq_before = skip + (uint32_t)block_excl_scan((unsigned long long)nt, sh.scan);
        uint32_t bits = tid < 512 ? gt_m[tid] : 0u;
        const int take = min((int)nt, max(0, (int)k - (int)eq_before));
        for (int i = 0; i < take; ++i) {
            bits |= ties & -ties;
            ties &= ties - 1u;
        }
        const uint32_t num = __popc(bits);
        const uint32_t pos_in_chunk = (uint32_t)block_excl_scan((unsigned long long)num, sh.scan);
        if (tid == 511) {
            sh.bin = eq_before + nt;
            sh.k = out_base + pos_in_chunk + num;
        }
        uint32_t p = out_base + pos_in_chunk;
        while (bits) {
            out[p++] = start + tid * 32 + (__ffs(bits) - 1);
            bits &= bits - 1u;
        }
        __syncthreads();
        skip = sh.bin;
        out_base = sh.k;
    }
}

__device__ __forceinline__ void select_row(const Layer& L, int r, int rs, int cg, SelShared& sh) {
    if (cg <= 4 * kSelThreads) select_body<4>(L, r, rs, cg, sh);
    else if (cg <= 8 * kSelThreads) select_body<8>(L, r, rs, cg, sh);
    else if (cg <= 16 * kSelThreads) select_body<16>(L, r, rs, cg, sh);
    else if (cg <= 32 * kSelThreads) select_body<32>(L, r, rs, cg, sh);
    else select_global(L, r, rs, cg, sh);
}

// CTA x selects for row rb + x; its scores and histogram are row x of the tile scratch.
__global__ void __launch_bounds__(kSelThreads) select_kernel(const Layer L, int rb) {
    pdl_trigger();
    const int rs = blockIdx.x, r = rb + rs;
    Row row;
    const bool found = find_row(L.slots, L.max_slots, r, row);
    __shared__ SelShared sh;
    pdl_wait();
    if (!found) return;
    const int cg = (row.pos + 1) >> 2;
    if (cg <= L.budget) return;
    if (threadIdx.x < 256) sh.hist[threadIdx.x] = __ldcg(L.hist + (size_t)rs * 256 + threadIdx.x);
    __syncthreads();
    select_row(L, r, rs, cg, sh);
    // The histogram row is scratch of a tile: leave it zero for the next tile (prep zeroes it once per pass).
    __syncthreads();
    if (threadIdx.x < 256) L.hist[(size_t)rs * 256 + threadIdx.x] = 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Attention of one row over one chunk of 64 of its cells, on the tensor cores (bf16 m16n8k16, f32 accumulate). The
// canonical arithmetic, the same in every kernel below (design A3: a function of the row's own cells and position):
//
//   S^T[cell][head] = K[cell][:] . q[head][:]   cells are the 16 rows of A (K rows from the cache, exact bf16), the
//                                               8 query heads of a key/value head the 8 columns of B. q (f32) is
//                                               split into hi = bf16(q), lo = bf16(q - hi): two accumulator chains
//                                               over the 16 k-steps of 16 dims, s = 0.0625 x (hi + lo).
//   m_z = max over the chunk's cells, e = expf(s - m_z) (0 for cells past the row's n).
//   l_z = sum of e: per tile of 16 cells (e[g] + e[g + 8]) then an XOR butterfly over g (4, 8, 16), then the tiles
//         added in ascending order.
//   o_z[d][head] = V^T . P: dims are the 16 rows of A (V rows transposed by ldmatrix), cells the k axis, heads the
//         columns; P split like q; one chain over the k-steps (tiles of 16 cells, ascending), hi then lo per step.
//   Merge of the chunks, ascending z: M' = max(M, m_z), a = expf(M - M'), b = expf(m_z - M'), l = l_z b + l a,
//         o = o_z b + o a (each one fma after one product); u = o / l x sigmoid(gate).
//
// Two layouts compute it. Warp per row: one warp does all 4 tiles and all 16 dim tiles of its row (rows that share
// the chunk's cells share the loads). Split: the 4 warps of a CTA share one row: warp w scores tile w and accumulates
// dims 64 w .. 64 w + 63; maxima, tile sums and P fragments go through shared memory. Both add the same values in
// the same order. The 64-cell chunk sits in shared memory as K [64][512 B] then V [64][512 B] (one key/value head),
// 16-byte pieces XOR-swizzled by (cell & 7) so ldmatrix reads 8 cells without bank conflicts.
constexpr int kChunkBytes = 2 * kChunk * 512;   // 64 KB: K and V of one chunk of one key/value head
constexpr int kSplitWarps = 4, kRowWarps = 4, kPromptWarps = 8;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ uint32_t mov_t(uint32_t x) {
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}
// (x0, x1) -> bf16x2 hi = rn(x), lo = rn(x - hi); x - hi is exact in f32.
__device__ __forceinline__ void split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(x0, x1);
    const float2 hf = __bfloat1622float2(h);
    const __nv_bfloat162 l = __floats2bfloat162_rn(__fsub_rn(x0, hf.x), __fsub_rn(x1, hf.y));
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// Byte offset of 16-byte piece c (0..31) of chunk cell s (0..63) inside the K or V half.
__device__ __forceinline__ uint32_t swz(int s, int c) { return (uint32_t)(s * 512 + ((c ^ (s & 7)) << 4)); }

// B fragments of q for one row and key/value head j: lane (g, t) holds head g, dims 16 kk + 2t, +1 (b0) and
// 16 kk + 8 + 2t, +1 (b1), hi and lo parts.
struct QFrag {
    uint32_t h[16][2], l[16][2];
};
__device__ __forceinline__ void load_qfrag(const float* q8, int lane, QFrag& f) {
    const float* p = q8 + (lane >> 2) * kDim + 2 * (lane & 3);
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        const float2 a = *reinterpret_cast<const float2*>(p + 16 * kk);
        const float2 b = *reinterpret_cast<const float2*>(p + 16 * kk + 8);
        split2(a.x, a.y, f.h[kk][0], f.l[kk][0]);
        split2(b.x, b.y, f.h[kk][1], f.l[kk][1]);
    }
}

// Scores of chunk tile i (cells 16 i .. 16 i + 15): s[0], s[1] = cell 16 i + g, heads 2t, 2t + 1; s[2], s[3] = cell
// 16 i + g + 8.
__device__ __forceinline__ void qk_tile(uint32_t sK, int i, const QFrag& f, int lane, float (&s)[4]) {
    const int sr = 16 * i + (lane & 7) + 8 * ((lane >> 3) & 1), hc = lane >> 4;
    const uint32_t row = sK + sr * 512;
    float ah[4] = {0.f, 0.f, 0.f, 0.f}, al[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        uint32_t a[4];
        ldsm_x4(a, row + (((2 * kk + hc) ^ (sr & 7)) << 4));
        mma_bf16(ah, a, f.h[kk][0], f.h[kk][1]);
        mma_bf16(al, a, f.l[kk][0], f.l[kk][1]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) s[e] = __fmul_rn(__fadd_rn(ah[e], al[e]), 0.0625f);
}

// Maximum of tile i's valid cells per head (this lane's two heads), not yet reduced over g.
__device__ __forceinline__ void tile_max(const float (&s)[4], int i, int n, int lane, float& m0, float& m1) {
    const int c = 16 * i + (lane >> 2);
    if (c < n) m0 = fmaxf(m0, s[0]), m1 = fmaxf(m1, s[1]);
    if (c + 8 < n) m0 = fmaxf(m0, s[2]), m1 = fmaxf(m1, s[3]);
}
__device__ __forceinline__ float max_over_g(float m) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor_sync(kFull, m, o));
    return m;
}
// e of tile i, its per-head sum y (the same value in every lane of a head) and its P fragments for the PV mma.
__device__ __forceinline__ void tile_exp(const float (&s)[4], int i, int n, int lane, float m0, float m1, float& y0,
                                         float& y1, uint32_t (&p)[4]) {
    const int c = 16 * i + (lane >> 2);
    const bool v0 = c < n, v1 = c + 8 < n;
    const float e0 = v0 ? expf(__fsub_rn(s[0], m0)) : 0.f, e1 = v0 ? expf(__fsub_rn(s[1], m1)) : 0.f;
    const float e2 = v1 ? expf(__fsub_rn(s[2], m0)) : 0.f, e3 = v1 ? expf(__fsub_rn(s[3], m1)) : 0.f;
    y0 = __fadd_rn(e0, e2);
    y1 = __fadd_rn(e1, e3);
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
        y0 = __fadd_rn(y0, __shfl_xor_sync(kFull, y0, o));
        y1 = __fadd_rn(y1, __shfl_xor_sync(kFull, y1, o));
    }
    uint32_t h0, l0, h1, l1;
    split2(e0, e1, h0, l0);   // cell g:     heads 2t, 2t + 1
    split2(e2, e3, h1, l1);   // cell g + 8
    p[0] = mov_t(h0), p[1] = mov_t(h1), p[2] = mov_t(l0), p[3] = mov_t(l1);   // -> head g: cells 2t, 2t + 1 (+ 8)
}
// o (dims 16 mt .. 16 mt + 15, this lane's rows g, g + 8 and heads 2t, 2t + 1) += V^T . P over chunk tile kb.
__device__ __forceinline__ void pv_step(uint32_t sV, int kb, int mt, const uint32_t (&p)[4], int lane, float (&o)[4]) {
    const int sr = 16 * kb + (lane & 7) + 8 * (lane >> 4), c = 2 * mt + ((lane >> 3) & 1);
    uint32_t a[4];
    ldsm_x4_t(a, sV + swz(sr, c));
    mma_bf16(o, a, p[0], p[1]);
    mma_bf16(o, a, p[2], p[3]);
}

// One merge step of the recurrence (the decode merge kernel runs the same lines on stored chunk results).
__device__ __forceinline__ void merge_factors(float& M, float mz, float& a, float& b) {
    const float Mn = fmaxf(M, mz);
    a = expf(__fsub_rn(M, Mn));
    b = expf(__fsub_rn(mz, Mn));
    M = Mn;
}
__device__ __forceinline__ float merge_one(float acc, float z, float a, float b) {
    return __fmaf_rn(z, b, __fmul_rn(acc, a));
}
__device__ __forceinline__ float gate_out(float o, float l, float g) {
    return __fmul_rn(__fdiv_rn(o, l), __fdiv_rn(1.f, __fadd_rn(1.f, expf(-g))));
}
// u of row r, column c into the prompt output: f32 (out) or, with out16, RN to bf16 (the o_proj input as
// prod_round_rows makes it).
__device__ __forceinline__ void store_u(const Layer& L, int r, int c, float u) {
    if (L.out16 && L.out16_h)   // NVFP4 o_proj (dense_w4): f16(bf16(u)), as prod_round_rows_bh makes it
        L.out16[(size_t)r * L.ld_out16 + c] = __half_as_ushort(__float2half_rn(__bfloat162float(__float2bfloat16_rn(u))));
    else if (L.out16) L.out16[(size_t)r * L.ld_out16 + c] = __bfloat16_as_ushort(__float2bfloat16_rn(u));
    else L.out[(size_t)r * L.ld_out + c] = u;
}
// The dense and BF16 selected kernels distribute one scale group across the
// eight lanes of a head (lane 4*g+t owns g and g+8). Pair adjacent nibbles.
template <int M>
__device__ __forceinline__ void store_u_w17(const Layer& L, int r, int h, int d0, int g, const float (&u)[M][2]) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float a = __bfloat162float(__float2bfloat16_rn(u[m][0]));
        const float b = __bfloat162float(__float2bfloat16_rn(u[m][1]));
        float am = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
        for (int step = 4; step <= 16; step *= 2) am = fmaxf(am, __shfl_xor_sync(kFull, am, step));
        uint8_t sc;
        const float inv = kern::w17::inverse_scale(am, sc);
        const unsigned pair = kern::w17::e2m1_pair_away(a * inv, b * inv);
        const unsigned other = __shfl_xor_sync(kFull, pair, 4);
        const int d = kDim * h + d0 + 16 * m;
        const size_t off = (size_t)(d >> 6) * L.w17_mpad + r;
        if (!(g & 1)) {
            uint8_t* q = L.w17_q4 + off * 32 + ((d & 63) + g) / 2;
            q[0] = (pair & 15) | (other << 4);
            q[4] = (pair >> 4) | (other & 0xf0);
        }
        if (!g) L.w17_s4[off * 4 + ((d >> 4) & 3)] = sc;
    }
}

// Layer::q8: u of head h at dims d0 + 16 m + g and d0 + 16 m + g + 8 (m = 0..M-1; lane = 4 g + t, d0 a multiple of
// 32) as W8A8 group codes and scales, the bytes prod8g_quantize makes of store_u's bf16 values (q8g.cuh). Group c is
// dims d0 + 32 c .. + 31: four values in each of the 8 lanes of one t (lanes t, t + 4, .., t + 28). Every lane of the
// warp must call it (the amax shuffles).
template <int M>
__device__ __forceinline__ void store_u_q8(const Layer& L, int r, int h, int d0, int g, const float (&u)[M][2]) {
    namespace q8g = kern::q8g;
#pragma unroll
    for (int c = 0; c < M / 2; ++c) {
        // dims 32 c + g, + 8, + 16, + 24 as bf16 (store_u's rounding), packed as two pairs
        const uint32_t w0 = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(u[2 * c][0])) |
                            (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(u[2 * c][1])) << 16;
        const uint32_t w1 = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(u[2 * c + 1][0])) |
                            (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(u[2 * c + 1][1])) << 16;
        float a = q8g::amax4(w0, w1);
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
        const float p = q8g::scale(a);
        const int k = kDim * h + d0 + 32 * c;
        if (g == 0) L.qs8[(size_t)r * (kOut / 32) + (k >> 5)] = p;
        const q8g::Coder cd(p);
        const uint32_t q = q8g::codes4(cd, w0, w1);   // bytes: dims + 0, + 8, + 16, + 24
        int8_t* qr = L.q8 + (size_t)r * L.ld_q8;
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) qr[q8g::byte_of(k + 8 * tt + g)] = (int8_t)(q >> (8 * tt));
    }
}

// Warp-per-row softmax of one chunk: tiles 0..nt-1 scored, maximum, P fragments, l_z. Returns nt.
__device__ __forceinline__ int warp_softmax(uint32_t sK, int n, const QFrag& f, int lane, uint32_t (&pf)[4][4],
                                            float& m0, float& m1, float& l0, float& l1) {
    const int nt = (n + 15) >> 4;
    float s[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (i < nt) qk_tile(sK, i, f, lane, s[i]);
    m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (i < nt) tile_max(s[i], i, n, lane, m0, m1);
    m0 = max_over_g(m0), m1 = max_over_g(m1);
    l0 = 0.f, l1 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (i < nt) {
            float y0, y1;
            tile_exp(s[i], i, n, lane, m0, m1, y0, y1, pf[i]);
            l0 = i ? __fadd_rn(l0, y0) : y0;
            l1 = i ? __fadd_rn(l1, y1) : y1;
        }
    return nt;
}

// Shared memory of the split layout.
struct SplitShared {
    float mx[kSplitWarps][8];
    float y[kSplitWarps][8];
    uint32_t pf[kSplitWarps][4][32];
};

// Split softmax and PV of one chunk on 4 warps: warp w ends with o[m] for dims 64 w + 16 m .. and l, m of its heads.
// K is read only before the first barrier: v_load() then may fill V (possibly into K's buffer), and v_wait() makes
// it complete before the second barrier.
template <class VLoad, class VWait>
__device__ __forceinline__ void split_chunk(uint32_t sK, uint32_t sV, int n, const QFrag& f, int w, int lane,
                                            SplitShared& sh, float (&o)[4][4], float& m0, float& m1, float& l0,
                                            float& l1, VLoad v_load, VWait v_wait) {
    const int nt = (n + 15) >> 4, t = lane & 3;
    float s[4];
    if (w < nt) {
        qk_tile(sK, w, f, lane, s);
        float a0 = -INFINITY, a1 = -INFINITY;
        tile_max(s, w, n, lane, a0, a1);
        a0 = max_over_g(a0), a1 = max_over_g(a1);
        if (lane < 4) sh.mx[w][2 * t] = a0, sh.mx[w][2 * t + 1] = a1;
    }
    __syncthreads();
    v_load();
    m0 = sh.mx[0][2 * t], m1 = sh.mx[0][2 * t + 1];
    for (int i = 1; i < nt; ++i) m0 = fmaxf(m0, sh.mx[i][2 * t]), m1 = fmaxf(m1, sh.mx[i][2 * t + 1]);
    if (w < nt) {
        float y0, y1;
        uint32_t p[4];
        tile_exp(s, w, n, lane, m0, m1, y0, y1, p);
        if (lane < 4) sh.y[w][2 * t] = y0, sh.y[w][2 * t + 1] = y1;
#pragma unroll
        for (int k = 0; k < 4; ++k) sh.pf[w][k][lane] = p[k];
    }
    v_wait();
    __syncthreads();
    l0 = sh.y[0][2 * t], l1 = sh.y[0][2 * t + 1];
    for (int i = 1; i < nt; ++i) l0 = __fadd_rn(l0, sh.y[i][2 * t]), l1 = __fadd_rn(l1, sh.y[i][2 * t + 1]);
#pragma unroll
    for (int m = 0; m < 4; ++m) o[m][0] = o[m][1] = o[m][2] = o[m][3] = 0.f;
    for (int kb = 0; kb < nt; ++kb) {
        uint32_t p[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) p[k] = sh.pf[kb][k][lane];
#pragma unroll
        for (int m = 0; m < 4; ++m) pv_step(sV, kb, 4 * w + m, p, lane, o[m]);
    }
}

// Byte offsets (from L.pool) of the K rows (key/value head j) of chunk cells s = 0..63 into off[]; cells from n on
// get cell 0's (they are zero-filled, but the address must be valid). Threads 0..63; the caller syncs.
// leaf_pos >= 0 (a leaf, README "Leaves"): the cell of that position comes from leaf_kv row leaf_row.
template <class CellFn>
__device__ __forceinline__ void cell_offsets(long long* off, const Layer& L, const int32_t* pages, int j, int n,
                                             CellFn cell, int tid, int leaf_pos = -1, int leaf_row = 0) {
    if (tid < kChunk) {
        const int p = cell(tid < n ? tid : 0);
        off[tid] = p == leaf_pos ? (long long)(L.leaf_kv - L.pool) + (long long)leaf_row * kLeafCell + (long long)j * kCellBytes
                                 : (long long)pages[p >> 8] * kPageBytes + (long long)L.layer * kLayerBytes +
                                       ((long long)j * kPageTokens + (p & (kPageTokens - 1))) * kCellBytes;
    }
}
// Loads K (kind 0) and/or V (kind 1) of the chunk from the offsets (one 512-byte row per 32 threads, coalesced);
// kind0 goes to sbase, kind 1 after it.
__device__ __forceinline__ void load_cells(uint32_t sbase, const Layer& L, const long long* off, int n, int kind0,
                                           int kind1, int tid, int nthreads) {
    for (int i = tid; i < (kind1 - kind0 + 1) * kChunk * 32; i += nthreads) {
        const int kind = kind0 + (i >> 11), s = (i >> 5) & 63, c = i & 31;
        const uint8_t* src = L.pool + off[s] + (kind ? kLayerV : kLayerK) + 16 * c;
        cp_async16(sbase + (kind - kind0) * (kChunk * 512) + swz(s, c), src, s < n);
    }
}

// ---- kv8 cells (qsa.h): decoded to the bf16 layouts above in shared memory, so the mma code is the BF16 code ------
// The offsets (from L.pool) of the K8 rows of the chunk cells (off) and of their K exponents (eo); V8 rows and V
// exponents follow at fixed distances (the leaf block has the same layout, qsa.h). As cell_offsets.
template <class CellFn>
__device__ __forceinline__ void cell_offsets8(long long* off, long long* eo, const Layer& L, const int32_t* pages, int j,
                                              int n, CellFn cell, int tid, int leaf_pos = -1, int leaf_row = 0) {
    if (tid < kChunk) {
        const int p = cell(tid < n ? tid : 0);
        const bool leaf = p == leaf_pos;
        const long long base = leaf ? (long long)(L.leaf_kv - L.pool)
                                    : (long long)pages[p >> 8] * (long long)kPageBytes8 + (long long)L.layer * kLayerBytes8;
        const long long ci = leaf ? 2 * leaf_row + j : (long long)j * kPageTokens + (p & (kPageTokens - 1));
        off[tid] = base + ci * (long long)kCell8;
        eo[tid] = base + (long long)kLayerKe8 + ci * kKv8Exps;
    }
}
// A thread's share of one piece of a chunk in registers, between its load (issue) and its decode into shared memory
// (land): the loads run beside the work in between, as cp.async does for BF16 cells. Item: 16 codes (dims 16 m ..
// 16 m + 15 of a cell) and their exponent. Cells from n on get code 0 (value 0), like the zero-filled BF16 cells.
template <int N>
struct Stage8 {
    uint4 d[N];
    int e[N];
};
__device__ __forceinline__ void ld8(const Layer& L, long long off, long long eo, int kind, int m, bool ok, uint4& d, int& e) {
    if (ok) {
        d = __ldcg(reinterpret_cast<const uint4*>(L.pool + off + (kind ? kLayerV8 : 0) + 16 * m));
        e = __ldcg(reinterpret_cast<const signed char*>(L.pool + eo + (kind ? kLayerVe8 - kLayerKe8 : 0) + (m >> 2)));
    } else {
        d = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        e = 0;
    }
}
__device__ __forceinline__ void sts128(uint32_t a, uint4 v) {
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
// The 16 decoded values as bf16 pieces lo (dims 16 m ..) at a_lo and hi (16 m + 8 ..) at a_hi; flip: hi first (lanes
// m and m + 4 then hit other banks).
__device__ __forceinline__ void st8(uint32_t a_lo, uint32_t a_hi, uint4 d, int e, bool flip) {
    uint4 lo, hi;
    kv8_decode16(d, e, lo, hi);
    if (flip) sts128(a_hi, hi), sts128(a_lo, lo);
    else sts128(a_lo, lo), sts128(a_hi, hi);
}
// Whole rows (attend, prompt_dense): item i = cell s0 + (i >> 4), m = i & 15, into
// [64][512 B] at sbase + swz(s, piece) like load_cells. N items per thread of nthr.
template <int N>
__device__ __forceinline__ void issue_rows(Stage8<N>& st, const Layer& L, const long long* off, const long long* eo,
                                           int n, int kind, int s0, int tid, int nthr) {
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const int i = tid + nthr * k, s = s0 + (i >> 4), m = i & 15;
        ld8(L, off[s], eo[s], kind, m, s < n, st.d[k], st.e[k]);
    }
}
template <int N>
__device__ __forceinline__ void land_rows(const Stage8<N>& st, uint32_t sbase, int s0, int tid, int nthr) {
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const int i = tid + nthr * k, s = s0 + (i >> 4), m = i & 15;
        st8(sbase + swz(s, 2 * m), sbase + swz(s, 2 * m + 1), st.d[k], st.e[k], m & 4);
    }
}

// Position of cell ci of a row that selects: its selected groups (ascending), then the open group's cells.
__device__ __forceinline__ int sel_cell(const int32_t* sel_row, int ci, int budget, int cg) {
    return ci < kGroup * budget ? kGroup * sel_row[ci >> 2] + (ci & 3) : kGroup * cg + (ci - kGroup * budget);
}

// Stores one row's chunk result (decode windows): o of dims 16 mt + g (+ 8), heads 2t, 2t + 1; m, l by lanes 0..3.
__device__ __forceinline__ void store_part(const Layer& L, int r, int j, int z, int mt, const float (&o)[4], int lane) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        float* po = L.part_o + (((size_t)r * kHeads + 8 * j + 2 * t + hh) * kMaxChunks + z) * kDim + 16 * mt + g;
        po[0] = o[hh];
        po[8] = o[2 + hh];
    }
}
__device__ __forceinline__ void store_ml(const Layer& L, int r, int j, int z, float m0, float m1, float l0, float l1,
                                         int lane) {
    if (lane >= 4) return;
    float* ml = L.part_ml + (((size_t)r * kHeads + 8 * j + 2 * lane) * kMaxChunks + z) * 2;
    ml[0] = m0, ml[1] = l0;
    ml[kMaxChunks * 2] = m1, ml[kMaxChunks * 2 + 1] = l1;
}

// ---------------------------------------------------------------------------------------------------------------
// attend (windows): CTA (row r, key/value head j, chunk z), 4 warps. Dense rows of a slot are taken 4 at a time by
// the CTA of the first of them (window offset a multiple of 4): the chunk's cells are the same for all of them, so
// they are loaded once and each warp scores one row. A lone row (one dense row, or a row that selects) uses the split
// layout. Each (row, head, chunk) result goes to part_o / part_ml; merge adds them up.
// kv8: the same steps; the cells are loaded into registers (Stage8) and decoded into the buffer where BF16 cells
// wait for their cp.async.
template <bool KV8>
__global__ void __launch_bounds__(32 * kRowWarps) attend_kernel(const Layer L) {
    pdl_trigger();
    extern __shared__ __align__(128) uint8_t dsm[];
    __shared__ SplitShared sh;
    __shared__ long long s_off[kChunk];
    __shared__ long long s_eo[KV8 ? kChunk : 1];
    const int r = blockIdx.x, j = blockIdx.y, z = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    Row row;
    const bool found = find_row(L.slots, L.max_slots, r, row);
    pdl_wait();
    if (!found) return;
    const int c0 = z * kChunk;
    const int32_t* pages = L.pages + (size_t)row.state * L.ld_pages;
    const uint32_t sK = smem_u32(dsm);   // K of the chunk, then its V (two phases: 3 CTAs per SM)
    constexpr int nthr = 32 * kRowWarps;
    Stage8<KV8 ? kChunk * 16 / nthr : 1> st;
    auto offsets = [&](int n, auto cell) {
        if constexpr (KV8) cell_offsets8(s_off, s_eo, L, pages, j, n, cell, tid, row.anchor >= 0 ? row.pos : -1, r);
        else cell_offsets(s_off, L, pages, j, n, cell, tid, row.anchor >= 0 ? row.pos : -1, r);
    };
    auto load = [&](int n, int kind) {   // K (0) or V (1) of the chunk into sK: start
        if constexpr (KV8) issue_rows(st, L, s_off, s_eo, n, kind, 0, tid, nthr);
        else load_cells(sK, L, s_off, n, kind, kind, tid, nthr), cp_commit();
    };
    auto arrive = [&] {                  // ... and complete (this thread's part; the caller syncs)
        if constexpr (KV8) land_rows(st, sK, 0, tid, nthr);
        else cp_wait<0>();
    };
    if (row_dense(row.pos, L.budget)) {
        const int off = r - row.row0;
        if (off & (kRowWarps - 1)) return;   // not the first row of its group of 4
        int nr = 0;
        while (nr < kRowWarps && off + nr < row.nrows && row_dense(row.pos + nr, L.budget)) ++nr;
        const int Tmax = row.pos + nr;        // T of the group's last row
        if (c0 >= Tmax) return;
        const int nload = min(kChunk, Tmax - c0);
        offsets(nload, [&](int s) { return c0 + s; });
        __syncthreads();
        load(nload, 0);
        if (nr == 1) {
            QFrag f;
            load_qfrag(L.qn + ((size_t)r * kHeads + 8 * j) * kDim, lane, f);
            arrive();
            __syncthreads();
            float o[4][4], m0, m1, l0, l1;
            split_chunk(sK, sK, min(kChunk, row.pos + 1 - c0), f, w, lane, sh, o, m0, m1, l0, l1,
                        [&] { load(nload, 1); }, [&] { arrive(); });
#pragma unroll
            for (int m = 0; m < 4; ++m) store_part(L, r, j, z, 4 * w + m, o[m], lane);
            if (w == 0) store_ml(L, r, j, z, m0, m1, l0, l1, lane);
            return;
        }
        const int rw = r + w, n = row.pos + w + 1 - c0;   // this warp's row and its cells in the chunk
        const bool on = w < nr && n > 0;
        QFrag f;
        if (on) load_qfrag(L.qn + ((size_t)rw * kHeads + 8 * j) * kDim, lane, f);
        arrive();
        __syncthreads();
        uint32_t pf[4][4];
        float m0, m1, l0, l1;
        int nt = 0;
        if (on) nt = warp_softmax(sK, min(kChunk, n), f, lane, pf, m0, m1, l0, l1);
        __syncthreads();   // K read by all rows
        load(nload, 1);
        if (on) store_ml(L, rw, j, z, m0, m1, l0, l1, lane);
        arrive();
        __syncthreads();
        if (!on) return;
#pragma unroll
        for (int h = 0; h < 2; ++h) {   // dims in two halves: fewer live accumulators
            float o[8][4];
#pragma unroll
            for (int m = 0; m < 8; ++m) o[m][0] = o[m][1] = o[m][2] = o[m][3] = 0.f;
            for (int kb = 0; kb < nt; ++kb)
#pragma unroll
                for (int m = 0; m < 8; ++m) pv_step(sK, kb, 8 * h + m, pf[kb], lane, o[m]);
#pragma unroll
            for (int m = 0; m < 8; ++m) store_part(L, rw, j, z, 8 * h + m, o[m], lane);
        }
        return;
    }
    // A row that selects: its own cells.
    const int ncells = row_cells(row.pos, L.budget);
    if (c0 >= ncells) return;
    const int n = min(kChunk, ncells - c0), cg = (row.pos + 1) >> 2;
    const int32_t* sel = L.sel + (size_t)r * kBudget;
    offsets(n, [&](int s) { return sel_cell(sel, c0 + s, L.budget, cg); });
    __syncthreads();
    load(n, 0);
    QFrag f;
    load_qfrag(L.qn + ((size_t)r * kHeads + 8 * j) * kDim, lane, f);
    arrive();
    __syncthreads();
    float o[4][4], m0, m1, l0, l1;
    split_chunk(sK, sK, n, f, w, lane, sh, o, m0, m1, l0, l1, [&] { load(n, 1); }, [&] { arrive(); });
#pragma unroll
    for (int m = 0; m < 4; ++m) store_part(L, r, j, z, 4 * w + m, o[m], lane);
    if (w == 0) store_ml(L, r, j, z, m0, m1, l0, l1, lane);
}

// ---------------------------------------------------------------------------------------------------------------
// merge (windows): CTA (row, head), thread d = component d; the recurrence above over the row's chunks in ascending
// order (the factors a, b first, so that the loads and exponentials of all chunks are independent), then the gate.
__global__ void __launch_bounds__(kDim) merge_kernel(const Layer L) {
    pdl_trigger();
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    Row row;
    const bool found = find_row(L.slots, L.max_slots, r, row);
    pdl_wait();
    if (!found) return;
    const int nch = (row_cells(row.pos, L.budget) + kChunk - 1) / kChunk;
    const size_t base = ((size_t)r * kHeads + h) * kMaxChunks;
    const float2* ml = reinterpret_cast<const float2*>(L.part_ml + base * 2);
    const float* po = L.part_o + base * kDim + d;
    const float g = L.q[(size_t)r * L.ld_q + 512 * h + kDim + d];
    // The chunks in batches of kMB, the next batch's loads in flight while this one merges (same order of merges, so
    // the same bits). All 33 in registers at once took 136 registers: one CTA per SM, and beside attend's CTAs the
    // 128 merge CTAs ran in waves (lever 6: 3.3 us between the first and the last CTA's start, layer 3 at 1 slot).
    constexpr int kMB = 11;
    static_assert(3 * kMB >= kMaxChunks);
    float2 mlz[kMB];
    float oz[kMB];
#pragma unroll
    for (int u = 0; u < kMB; ++u)
        if (u < nch) mlz[u] = ml[u], oz[u] = po[(size_t)u * kDim];
    float M = -INFINITY, l = 0.f, o = 0.f;
    for (int z0 = 0; z0 < nch; z0 += kMB) {
        float2 nml[kMB];
        float noz[kMB];
#pragma unroll
        for (int u = 0; u < kMB; ++u) {
            nml[u] = make_float2(0.f, 0.f), noz[u] = 0.f;
            if (z0 + kMB + u < nch) nml[u] = ml[z0 + kMB + u], noz[u] = po[(size_t)(z0 + kMB + u) * kDim];
        }
#pragma unroll
        for (int u = 0; u < kMB; ++u)
            if (z0 + u < nch) {
                float a, b;
                merge_factors(M, mlz[u].x, a, b);
                l = merge_one(l, mlz[u].y, a, b);
                o = merge_one(o, oz[u], a, b);
            }
#pragma unroll
        for (int u = 0; u < kMB; ++u) mlz[u] = nml[u], oz[u] = noz[u];
    }
    const float u = gate_out(o, l, g);
    L.out[(size_t)r * L.ld_out + kDim * h + d] = u;
    // windows with out16: the o_proj input rows as well (the rounding pass they replace, store_u's values)
    if (L.out16) store_u(L, r, kDim * h + d, u);
}

// ---------------------------------------------------------------------------------------------------------------
// Scores of a prompt tile in two passes. The selection needs the exact score s (score_kernel's arithmetic) only of the
// groups that can make the cut. bound2_kernel computes for every (row, group) a lower bound lb <= s from one f16
// tensor-core product; with the row's width W (below) ub = U(lb) >= s too. pick_kernel takes L, the budget-th largest
// lb of the row, computes s only for the candidates, the groups with ub >= L, and selects among them. That is the
// one-pass selection: at least budget groups have s >= lb >= L, so the budget-th largest s, T, is >= L; every group
// with s >= T (all that are selected, and all that tie with the last one) has ub >= s >= T >= L and is a candidate, so
// the top budget of the candidates by s, ties to the lower group, are the same groups. Most candidates are selected
// whatever their exact score: with H = U(L), a candidate g with lb_g > H is "sure": every group j that ranks before g
// has U(lb_j) >= s_j >= s_g >= lb_g > H = U(L), so lb_j > L (U is non-decreasing in lb), and at most budget - 1 groups
// have lb > L. So fewer than budget groups rank before g. The sure groups (at most budget - 1) are selected; the rest
// of the selection is the top of the other candidates ("uncertain") by s, ties to the lower group: only their s is
// computed (real text: ~60 of ~550 candidates).
//
// The bound, per head (the first form's, 2026-12-09; bound2_kernel below adds the heads' error terms into one per
// (row, group)). q = the row's index query of the head, k = the group key, both f32, 128 dims; the reals below are
// exact, |.| the 2-norm. qh = f16(q) rounded to nearest, f16 subnormals set to 0 (the mma's handling of
// subnormal inputs is unspecified), dq = q - qh (exact in f32: qh is 0 or within a factor 2 of q). Likewise kh, dk.
//   q.k - qh.kh = dq.k + qh.dk, so |q.k - qh.kh| <= |dq| |k| + |qh| |dk|                    (Cauchy-Schwarz)
//   D = the mma's qh.kh: 8 chained m16n8k16 steps of 16 exact products each (f16 x f16 fits f32). PTX: accumulation
//       "with at least single precision", order unspecified. Any order of the 17 additions of a step with relative
//       error <= 2^-23 each (round or truncate to >= 24 bits) errs by <= 16 2^-23 (|C| + sum |p|); over the 8
//       steps <= 2^-16 (1 + 1e-5) sum |qh_i kh_i| <= 2^-15 |qh| |kh| (lab/mma measures truncation, <= 3.9 2^-24 per
//       step). Products are multiples of 2^-48: no subnormal sums.
//   d = the exact path's dot (mul + 3 FMA per lane, 5 butterfly adds; every product meets <= 9 roundings):
//       |d - q.k| <= gamma_9 sum |q_i k_i| <= 2^-20 |q| |k|, plus < 2^-139 from subnormal results.
//   With a' = |dq|, a = |q| + |dq| >= |qh|, |q| and b = |k|, b' = |dk| (|kh| <= b + b'):
//   |D - d| <= a' b + a b' + 2^-15 a (b + b') + 2^-20 a b + 2^-139 <= a' B1 + a B2 + 2^-100 =: E,
//       B1 = b, B2 = b' + 2^-14 (b + b').
// The norms are sums of squares rounded up (__fmaf_ru, __fadd_ru from 2^-100 up: no result is subnormal) and
// __fsqrt_ru, E is evaluated rounded up: every computed value is >= the real one. Then RD(D - E) <= d, ReLU keeps
// the order, and the heads are added in the exact path's order rounded down (RD(x) <= RN(y) when x <= y): lo <= s.
// A NaN (an infinite f16 or norm) makes the head's term 0. lb = lo rounded down to f16 (>= +0: f16 bits order like
// the values); the score histogram counts lb's top byte (0..123).
//
// The upper bound. relu(D + E) <= relu(D - E) + 2E, relu(D - E) <= l_h (1 + 2^-22) + 2^-140 (l_h = the computed
// head term), the RD sum of the l_h is lo, lo < N = the next f16 above lb (+inf above 65504), and s is the RN sum
// of the relu(d_h) <= relu(D_h + E_h): s <= N (1 + 2^-19) + 2 (1 + 2^-20) sum_h E_h + 2^-130. sum_h E_h <=
// (A1 M1 + A2 M2 + 2^-98) (1 + 2^-22) with A1 = sum_h a'_h, A2 = sum_h a_h of the row and M1, M2 the largest B1, B2
// of the tile's groups. So, evaluated rounded up, U(lb) = N (1 + 2^-19) + W >= s with W = (2 + 2^-17) (A1 M1 + A2 M2)
// + 2^-96 per row (measured: 535-575 candidates per row with W from the maxima, 530-560 with per-group B1, B2).
// The tile scratch keeps lb as f16 (2 bytes per row and group; at 128K the u32 keys of a 256-row tile overflowed
// L2); A1, A2, M1 and M2 go to the row's histogram words 252-255 (counts use 0..123). kern_qsa_tests checks lb <= s
// <= U(lb) for every group of sampled rows and the selection, with near-ties and f16-hostile keys.
//
// bound2_kernel: CTA 8 warps x 8 rows (64 rows) x a slice of the groups; warp w keeps the f16 B fragments of its rows
// (the 4 heads, 128 dims) in registers; the slot's f16 group keys and their norms (kg16_kernel, once per chunk) arrive
// in blocks of 32 by cp.async into a 3-stage ring. mma: A = 16 groups x 16 dims (ldmatrix), B = 16 dims x 8 rows of
// one head; the accumulators of the 4 heads give each lane 2 rows x 2 groups with all their heads.
constexpr int kBdWarps = 8, kBdRows = 8 * kBdWarps, kBdBlock = 32, kBdCtas = 96;
// Packing pays for its extra exact scores only on deep rows. The dispatch is
// per row, independent of group slice and tile boundaries (including joint chunks).
constexpr int kPackMin = 32768;
constexpr int kNormWord = 252;      // histogram words 252..255 of a row: A1, A2, M1, M2 (f32 bits)
constexpr int kPickPages = 2048;    // page table entries pick_kernel keeps in shared memory (512K positions)
constexpr int kCand = 4096;         // candidates a row keeps in shared memory; more: every group exactly (one pass)

__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ---------------------------------------------------------------------------------------------------------------
// bound2_kernel (2026-12-17): the same mma and norms, one error term per (row, group) instead of one per head.
// ncu showed the per-head form (bound_kernel, removed 2026-12-22) limited by its instructions (~3.6 per pair and warp:
// per 32-group block a warp issued ~900, 380 of them in the per-pair epilogue, 270 converting keys, 100 fetching them,
// 160 mma). The bound:
//   E_h = a'_h B1 + a_h B2 + 2^-100 (the per-head error above), sum_h E_h = A1 B1 + A2 B2 + 4 2^-100 with
//   A1 = sum_h a'_h, A2 = sum_h a_h of the row (the same rounded-up A1, A2 that go to histogram words 252, 253).
//   E = RU(RU(A1 B1 + 2^-98) + A2 B2) >= sum_h E_h (every value rounded up, all terms >= 0).
//   r_h = relu(d_h) >= relu(D_h) - E_h (relu is monotone and 1-Lipschitz, |D_h - d_h| <= E_h), so
//   sum_h r_h >= R - E with R = sum_h relu(D_h) (exact). P = the RD sum of the relu(D_h) <= R (rounding down, any
//   order). s = the exact path's RN sum of the r_h >= (1 - 2^-24)^3 sum_h r_h >= c sum_h r_h, c = 1 - 2^-22.
//   x = RD(c P - E) <= c P - E <= c (P - E) (E >= 0) <= c max(0, sum_h r_h) <= s; lo = max(x, +0) <= s (s >= 0).
//   lb = lo rounded to f16 toward zero (= down, lo >= +0; RZ saturates at 65504 <= lo) <= s.
// A NaN or infinite D_h or norm (infinite f16 inputs, NaN keys): max(NaN, 0) = +0 for a head (relu(d_h) >= 0 - E_h
// holds), and P - E is then NaN or -inf (an infinite D needs an infinite f16 input, whose norm makes E infinite), so
// lo = +0 (max returns +0 for NaN, negative values and -0: PTX max, +0 > -0).
// The upper bound U(lb) = N (1 + 2^-19) + W of pick_kernel holds unchanged: s <= (1 + 2^-22) sum_h r_h and
// r_h <= relu(D_h) + E_h give s <= (1 + 2^-22) (R + sum_h E_h); R <= P (1 - 2^-23)^-3 (RD error per addition, no
// absolute term: sums of floats in the subnormal range are exact); x >= (c P - E) (1 - 2^-23) - 2^-149 when c P >= E,
// so c P <= E + (lo + 2^-149) (1 + 2^-22) in both cases. Then s <= (1 + 2^-22)^2 k (lo + 2^-149) +
// (1 + 2^-22) (1 + k) E with k = (1 - 2^-23)^-3 / c < 1 + 2^-20, and lo < N, E <= (A1 M1 + A2 M2 + 2^-98)(1 + 2^-22.9):
// s < N (1 + 2^-19) + (2 + 2^-18) (A1 M1 + A2 M2) + 2^-96 <= U(lb).
// Looser than the per-head bound where a head is below its E_h (relu(D_h - E_h) = 0 there, here -E_h is subtracted):
// a few more uncertain candidates, the same selection (pick's proof needs only lb <= s <= U(lb)).
// Instructions: the 4 heads' terms cost 4 max + 3 add + 2 fma for E + 1 fma + 1 max per pair; f16 conversion and the
// 4-byte store per two groups (a lane holds two adjacent groups of a row: the 16-group tile's ldmatrix row m holds
// group 2 (m & 7) + (m >> 3), so accumulator rows g and g + 8 are groups 2 g and 2 g + 1); the histogram by red.shared
// from one row address; key rows padded to 272 B instead of swizzled (ldmatrix addresses are immediates;
// 8 consecutive rows hit 8 different 16-byte bank groups); the keys' f16 rounding and norms once per chunk
// (kg16_kernel: a lane converts 64 B of one group, two values at once with the subnormal flush on both halves).
constexpr int kBdPitch = kIdxDim + 8;   // f16 per key row in shared memory (272 B)
constexpr int kBdHistPitch = 65;       // histogram words per row: the 4 rows a warp instruction counts into sit in
                                        // different banks (64: same bank, ncu 4.05M -> 2.72M conflicts per 256K tile)
constexpr int kBdStages = 3;            // key stages of the ring (below)

struct Bd2Shared {
    uint16_t key[kBdStages][kBdBlock][kBdPitch];   // f16 group keys, block group gq at row pq (issue)
    float4 bn[kBdStages][kBdBlock / 2];            // groups 2 i, 2 i + 1 of the block: B1, B2, B1, B2
    uint32_t hist[kBdRows][kBdHistPitch];          // counts of lb's top byte, 2 x 16 bits per word
    unsigned long long full[kBdStages], empty[kBdStages];   // ring barriers
    uint32_t m1, m2;                               // largest B1, B2 of the slice (f32 bits, >= 0)
};

// CTA-scope mbarriers of the bound ring: arrive releases this thread's (after __syncwarp: its warp's) shared
// accesses before it; the wait acquires them.
__device__ __forceinline__ void bd_bar_init(unsigned long long* b, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void bd_bar_arrive(unsigned long long* b) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
// One arrival on b once every cp.async this thread issued before has landed (counted in the barrier's arrivals).
__device__ __forceinline__ void bd_bar_cp_arrive(unsigned long long* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void bd_bar_wait(unsigned long long* b, uint32_t parity) {
    const uint32_t a = smem_u32(b);
    uint32_t ok;
    do {
        asm volatile(
            "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\n"
            " selp.u32 %0, 1, 0, p;\n}"
            : "=r"(ok)
            : "r"(a), "r"(parity)
            : "memory");
    } while (!ok);
}

// two lb values >= +0 to f16 toward zero (= rounded down), lo in the low half
__device__ __forceinline__ uint32_t f16x2_rz(float lo, float hi) {
    uint32_t h;
    asm("cvt.rz.satfinite.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(hi), "f"(lo));
    return h;
}
// lb's count into the row's histogram at shared address row (word lb >> 9, half (lb >> 8) & 1)
__device__ __forceinline__ void hist_add(uint32_t row, uint32_t lb) {
    asm volatile("red.shared.add.u32 [%0], %1;" ::"r"(row + ((lb >> 7) & 0x1fcu)), "r"((lb & 0x100u) ? 0x10000u : 1u)
                 : "memory");
}

// The key ring (bound form 3 of 2026-12-17): the group keys come as f16 bits with their B1, B2 from L.kg16, which
// kg16_kernel wrote once per chunk (each 64-row CTA used to load 512 B of f32 per group and convert it: per 256-row
// tile every group 4 times). cp.async puts 256 B per group straight into a stage of a 3-stage ring with full / empty
// mbarriers per stage; the copies arrive on the stage's full barrier (cp.async.mbarrier.arrive). Block b + 2 goes into
// the stage of block b - 1 once every warp has finished block b - 1 (empty), and a warp starts block b once its copies
// have landed (full): warps may drift up to a block apart, one warp's mma beside another's epilogue (with one
// __syncthreads per block all 8 warps ran their mma at the same time, then all their epilogues), and no prefetch
// registers are live across the mma. M1, M2: the norms of the block's groups from the stage (groups past gb with the
// norms of a zero key). The forms with one barrier per block and with each CTA converting the f32 keys itself
// (NIBBLER_BOUND_FORM 1, 2) gave the same bounds bit for bit; removed 2026-12-22.
// Joint chunks (lever 21, src/engine README "Joint prompt chunks"): the rows of a chunk may belong to several slots,
// each slot's f16 keys at its own offset in L.kg16 (kg16_offset). A CTA whose rows hold several selecting slots runs
// one pass per slot over that slot's groups (the other rows' stores and counts masked off); the ring's stages and
// phases go on across the passes (global block index bb + b). A CTA of one slot runs one pass: the old kernel's work.
__host__ __device__ __forceinline__ int kg16_cap(const Layer& L) { return L.kg16_groups > 0 ? L.kg16_groups : L.ld_scores; }
__device__ __forceinline__ int kg16_offset(const Layer& L, int state) {
    int off = 0;
    for (int i = 0; i < L.max_slots; ++i) {
        const Slot s = L.slots[i];
        if (s.nrows <= 0) continue;
        if (s.state == state) break;
        const int G = (s.pos0 + s.nrows) >> 2;
        if (G > L.budget) off += (G + 1) & ~1;   // even: the 16-byte copies of two groups' norms stay aligned
    }
    return off;
}

template <bool Compact>
__global__ void __launch_bounds__(32 * kBdWarps, 2) bound2_kernel(const Layer L, int rb, int re) {
    pdl_trigger();
    __shared__ __align__(16) Bd2Shared sh;
    __shared__ int s_st[kBdRows], s_cgr[kBdRows];   // per row: its slot's state when it selects (-1: done or none), groups
    __shared__ int s_pass, s_cg, s_off;              // the pass: slot state (-1: none left), its largest groups, kg16 offset
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    // lane (g, t): B fragments of row 8 w + g; results of rows 8 w + 2 t, + 1
    const int r = rb + kBdRows * blockIdx.x + 8 * w + g;
    Row row;
    const bool found = r < re && find_row(L.slots, L.max_slots, r, row);
    const int cg = found ? (row.pos + 1) >> 2 : 0;
    const int sel = cg > L.budget ? cg : 0;   // groups of row 8 w + g that get bounds (in its slot's pass)
    const int st_row = sel ? row.state : -1;
    if (tid == 0)
        for (int i = 0; i < kBdStages; ++i) bd_bar_init(&sh.full[i], 32 * kBdWarps), bd_bar_init(&sh.empty[i], kBdWarps);
    if (t == 0) s_st[8 * w + g] = st_row, s_cgr[8 * w + g] = sel;
    __syncthreads();
    pdl_wait();
    bool any = false;
    for (int i = 0; i < kBdRows; ++i) any |= s_st[i] >= 0;
    if (!any) return;
    for (int i = tid; i < kBdRows * kBdHistPitch; i += 32 * kBdWarps) (&sh.hist[0][0])[i] = 0;
    uint32_t qf[kIdxHeads][8][2];
    float ra1[2], ra2[2];   // A1, A2 of rows 8 w + 2 t + j
    {
        const float* qp = L.iq + (size_t)r * kIdxHeads * kIdxDim + 2 * t;
        float a1 = 0.f, a2 = 0.f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            float ss = 0x1p-100f, sd = 0x1p-100f;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk)
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const float2 v = sel ? *reinterpret_cast<const float2*>(qp + h * kIdxDim + 16 * kk + 8 * hf)
                                         : make_float2(0.f, 0.f);
                    const uint32_t h0 = f16_bits(v.x), h1 = f16_bits(v.y);
                    const float d0 = __fsub_rn(v.x, f16_val(h0)), d1 = __fsub_rn(v.y, f16_val(h1));
                    ss = __fmaf_ru(v.y, v.y, __fmaf_ru(v.x, v.x, ss));
                    sd = __fmaf_ru(d1, d1, __fmaf_ru(d0, d0, sd));
                    qf[h][kk][hf] = h0 | (h1 << 16);
                }
            for (int o = 1; o <= 2; o <<= 1) {
                ss = __fadd_ru(ss, __shfl_xor_sync(kFull, ss, o));
                sd = __fadd_ru(sd, __shfl_xor_sync(kFull, sd, o));
            }
            const float dn = __fsqrt_ru(sd), an = __fadd_ru(__fsqrt_ru(ss), dn);
            a1 = h ? __fadd_ru(a1, dn) : dn;
            a2 = h ? __fadd_ru(a2, an) : an;
        }
        if (t == 0 && sel && blockIdx.y == 0) {
            uint32_t* hw = L.hist + (size_t)(r - rb) * 256 + kNormWord;
            hw[0] = __float_as_uint(a1);
            hw[1] = __float_as_uint(a2);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {   // every lane of row g holds its A1, A2
            ra1[j] = __shfl_sync(kFull, a1, 8 * t + 4 * j);
            ra2[j] = __shfl_sync(kFull, a2, 8 * t + 4 * j);
        }
    }
    const uint32_t hrow = smem_u32(&sh.hist[8 * w + 2 * t][0]);   // row 8 w + 2 t + j: hrow + 4 kBdHistPitch j
    uint16_t* out = reinterpret_cast<uint16_t*>(L.scores) + (size_t)(r - rb - g + 2 * t) * 2 * L.ld_scores;
    // ldmatrix: lane l gives the address of physical row (l & 7) + 8 ((l >> 3) & 1), dims 8 (l >> 4) + 16 kk ..
    const uint32_t aoff = (uint32_t)(((lane & 7) + 8 * ((lane >> 3) & 1)) * kBdPitch * 2 + 16 * (lane >> 4));
    constexpr int la = kBdStages - 1;   // blocks issued ahead
    int bb = 0;                         // blocks of the earlier passes
    for (;;) {
        __syncthreads();   // the last pass's ring, m1, m2 and rows are done with
        if (tid == 0) {
            int ps = -1, cm = 0;
            for (int i = 0; i < kBdRows; ++i)
                if (s_st[i] >= 0 && (ps < 0 || s_st[i] == ps)) ps = s_st[i], cm = max(cm, s_cgr[i]), s_st[i] = -1;
            s_pass = ps, s_cg = cm, s_off = ps >= 0 ? kg16_offset(L, ps) : 0;
            sh.m1 = 0, sh.m2 = 0;
        }
        __syncthreads();
        const int ps = s_pass;
        if (ps < 0) break;
        const int cg_max = s_cg;
        const int on = st_row == ps ? sel : 0;   // groups of row 8 w + g in this pass
        // slice edges even (4-byte stores of two groups), the last one cg_max
        auto edge = [&](int y) { return y == (int)gridDim.y ? cg_max : (int)((long long)cg_max * y / gridDim.y) & ~1; };
        const int ga = edge(blockIdx.y), gb = edge(blockIdx.y + 1);
        const int ng0 = __shfl_sync(kFull, on, 8 * t), ng1 = __shfl_sync(kFull, on, 8 * t + 4);
        const int lim0 = min(gb, ng0), lim1 = min(gb, ng1);
        if (ga >= gb) continue;
        // block b's keys and norms by cp.async into its stage, then this thread's arrival on full when they land.
        // Thread tid copies 16-byte pieces tid and tid + 256 of the block's 32 x 256 B keys (piece c: group c >> 4 at
        // its physical row: ldmatrix row m of a 16-group tile holds group 2 (m & 7) + (m >> 3)) and threads 0..15 the
        // norms of groups 2 tid, 2 tid + 1; pieces past gb are zero-filled.
        const uint8_t* k16 = L.kg16 + (size_t)s_off * 256;
        const uint8_t* kn16 = L.kg16 + (size_t)kg16_cap(L) * 256 + (size_t)s_off * 8;
        auto issue = [&](int b) {
            const int st = (bb + b) % kBdStages, g0 = ga + kBdBlock * b;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int c = tid + 32 * kBdWarps * k, gq = c >> 4, gg = g0 + gq;
                const int pq = (gq & ~15) + ((gq & 15) >> 1) + 8 * (gq & 1);
                cp_async16(smem_u32(&sh.key[st][pq][0]) + 16 * (c & 15), k16 + (size_t)min(gg, gb - 1) * 256 + 16 * (c & 15),
                           gg < gb);
            }
            if (tid < kBdBlock / 2)
                cp_async16(smem_u32(&sh.bn[st][tid]), kn16 + (size_t)min(g0 + 2 * tid, gb - 1) * 8, g0 + 2 * tid < gb);
            bd_bar_cp_arrive(&sh.full[st]);
        };
        // the largest B1, B2 bits of the blocks warp w read (blocks b with b % 8 == w; one group per lane)
        uint32_t pm1 = 0, pm2 = 0;
        auto norms_max = [&](int b) {
            const int gg = ga + kBdBlock * b + lane;
            float b1, b2;
            if (gg < gb) {
                const float2 v = reinterpret_cast<const float2*>(&sh.bn[(bb + b) % kBdStages][0])[lane];
                b1 = v.x, b2 = v.y;
            } else {   // a zero key's norms (kg16_kernel's formula)
                b1 = __fsqrt_ru(__fadd_ru(0.f, 0x1p-100f));
                const float dn = __fsqrt_ru(__fadd_ru(0.f, 0x1p-100f));
                b2 = __fmaf_ru(0x1p-14f, __fadd_ru(b1, dn), dn);
            }
            pm1 = max(pm1, __float_as_uint(b1));   // NaN bits order above +inf: W becomes NaN, every group a candidate
            pm2 = max(pm2, __float_as_uint(b2));
        };
        const int nb = (gb - ga + kBdBlock - 1) / kBdBlock;
        auto arrive = [&](unsigned long long* bar) {   // this warp's shared accesses of a stage are done
            __syncwarp();
            if (lane == 0) bd_bar_arrive(bar);
        };
        for (int i = 0; i < kBdStages - 1 && i < nb; ++i) issue(i);
        __syncthreads();   // also the zeroed histogram
        for (int b = 0; b < nb; ++b) {
            const int B = bb + b, st = B % kBdStages, g0 = ga + kBdBlock * b;
            bd_bar_wait(&sh.full[st], (uint32_t)(B / kBdStages) & 1u);
            if ((b & (kBdWarps - 1)) == w) norms_max(b);
            const uint32_t kbase = smem_u32(&sh.key[st][0][0]) + aoff;
#pragma unroll 1
            for (int mt = 0; mt < kBdBlock / 16; ++mt) {
                if (g0 + 16 * mt >= gb) break;
                float acc[kIdxHeads][4] = {};
                const uint32_t abase = kbase + mt * 16 * kBdPitch * 2;
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    uint32_t a[4];
                    ldsm_x4(a, abase + 32 * kk);
#pragma unroll
                    for (int h = 0; h < kIdxHeads; ++h) mma_f16(acc[h], a, qf[h][kk][0], qf[h][kk][1]);
                }
                // acc[h][e]: group gp + (e >> 1), row 8 w + 2 t + (e & 1)
                const int gp = g0 + 16 * mt + 2 * g;
                const float4 bq = sh.bn[st][8 * mt + g];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float lo[2];
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int e = j + 2 * k;
                        float p = fmaxf(acc[0][e], 0.f);
#pragma unroll
                        for (int h = 1; h < kIdxHeads; ++h) p = __fadd_rd(p, fmaxf(acc[h][e], 0.f));
                        const float E = __fmaf_ru(ra2[j], k ? bq.w : bq.y, __fmaf_ru(ra1[j], k ? bq.z : bq.x, 0x1p-98f));
                        lo[k] = fmaxf(__fmaf_rd(p, 1.f - 0x1p-22f, -E), 0.f);
                    }
                    const uint32_t pk = f16x2_rz(lo[0], lo[1]);
                    const int lim = j ? lim1 : lim0;
                    if (Compact && (j ? ng1 : ng0) > kPackMin) {
                        if (gp < lim) {
                            // 8+4 bit planes. Each pair belongs to one lane, even across slice edges.
                            auto* hi = reinterpret_cast<uint8_t*>(out + (size_t)j * 2 * L.ld_scores);
                            *reinterpret_cast<uint16_t*>(hi + gp) = (uint16_t)__byte_perm(pk, 0, 0x31);
                            hi[L.ld_scores + gp / 2] = (uint8_t)(((pk >> 4) & 15u) | ((pk >> 16) & 240u));
                            hist_add(hrow + 4 * kBdHistPitch * j, pk & 0xffffu);
                            if (gp + 1 < lim) hist_add(hrow + 4 * kBdHistPitch * j, pk >> 16);
                        }
                    } else if (gp + 1 < lim) {
                        *reinterpret_cast<uint32_t*>(out + (size_t)j * 2 * L.ld_scores + gp) = pk;
                        hist_add(hrow + 4 * kBdHistPitch * j, pk & 0xffffu);
                        hist_add(hrow + 4 * kBdHistPitch * j, pk >> 16);
                    } else if (gp < lim) {
                        out[(size_t)j * 2 * L.ld_scores + gp] = (uint16_t)pk;
                        hist_add(hrow + 4 * kBdHistPitch * j, pk & 0xffffu);
                    }
                }
            }
            arrive(&sh.empty[st]);
            if (b + la < nb) {   // into the stage of block b - 1, once every warp is done with it
                const int s2 = (B + la) % kBdStages;
                if (b >= 1) bd_bar_wait(&sh.empty[s2], (uint32_t)((B - 1) / kBdStages) & 1u);
                issue(b + la);
            }
        }
        bb += nb;
        pm1 = __reduce_max_sync(kFull, pm1);
        pm2 = __reduce_max_sync(kFull, pm2);
        if (lane == 0) atomicMax(&sh.m1, pm1), atomicMax(&sh.m2, pm2);
        __syncthreads();
        // M1, M2 of this slice into the rows that select in this pass (the row's histogram words 254, 255)
        if (t == 0 && on) {
            uint32_t* hw = L.hist + (size_t)(r - rb) * 256 + kNormWord + 2;
            atomicMax(hw, sh.m1);
            atomicMax(hw + 1, sh.m2);
        }
    }
    for (int i = tid; i < kBdRows * 64; i += 32 * kBdWarps) {
        const uint32_t n = sh.hist[i >> 6][i & 63];
        const int rs = kBdRows * blockIdx.x + (i >> 6);
        if (n & 0xffffu) atomicAdd(L.hist + (size_t)rs * 256 + 2 * (i & 63), n & 0xffffu);
        if (n >> 16) atomicAdd(L.hist + (size_t)rs * 256 + 2 * (i & 63) + 1, n >> 16);
    }
}

// Undo put_key16's fragment permutation into bound2's contiguous half rows.
// The stored B1/B2 are conservative (upward-rounded) in either reduction order.
// pick still re-scores all uncertain groups against the original f32 keys.
__global__ void __launch_bounds__(32 * kBdWarps) gather_key16_kernel(const Layer L) {
    pdl_trigger();
    const Slot sl = L.slots[0];
    const int groups = (sl.pos0 + sl.nrows) >> 2;
    pdl_wait();
    if (sl.nrows <= 0 || groups <= L.budget) return;
    const int lane = threadIdx.x & 31;
    float2* norms = reinterpret_cast<float2*>(L.kg16 + (size_t)kg16_cap(L) * 256);
    for (int g = blockIdx.x * kBdWarps + (threadIdx.x >> 5); g < groups; g += gridDim.x * kBdWarps) {
        const uint8_t* blk = k16_block(L, sl.state, 4 * g);
        const uint2 halves = reinterpret_cast<const uint2*>(blk)[(g & 63) * 32 + lane];
        uint32_t* dst = reinterpret_cast<uint32_t*>(L.kg16) + (size_t)g * 64 + (lane & 7) * 8 + (lane >> 3);
        dst[0] = halves.x;
        dst[4] = halves.y;
        if (!lane) norms[g] = reinterpret_cast<const float2*>(blk + kK16Norms)[g & 63];
    }
}

// kg16_kernel (bound form 3, 2026-12-17): the f16 group keys and their B1, B2 of the chunk's slot, groups 0 .. G - 1
// with G = (pos0 + nrows) / 4 (the groups of the chunk's last row), into L.kg16 ([kg16_cap][128] f16, then
// [kg16_cap][2] f32): per group 8 lanes (c8: dims 4 c8 + 32 i ..), the keys rounded by f16x2_bits, the norms of the
// bound's proof (sums of squares rounded up, reduced over the 8 lanes rounded up, roots rounded up). Nothing when no
// row selects (G <= budget). Memory-bound: 512 B read, 264 B written per group.
// A joint chunk (lever 21): every slot of the table whose last row selects, one after the other, each at its offset
// (kg16_offset: the groups of the selecting slots before it, each rounded up to even; the engine keeps their sum within
// kg16_cap). One slot:
// offset 0, the work of before.
__global__ void __launch_bounds__(32 * kBdWarps) kg16_kernel(const Layer L) {
    pdl_trigger();
    pdl_wait();   // prep wrote the chunk's group keys (and bound must see prep done when this kernel ends)
    const int tid = threadIdx.x, lane = tid & 31, c8 = lane & 7, gi = tid >> 3;
    const uint8_t* kgbase = L.pool + (size_t)L.layer * layer_bytes(L.kv8) + layer_kg(L.kv8);
    int off = 0;
    for (int si = 0; si < L.max_slots; ++si) {
        const Slot sl = L.slots[si];
        if (sl.nrows <= 0) continue;
        const int G = (sl.pos0 + sl.nrows) >> 2;
        if (G <= L.budget) continue;
        const int32_t* pages = L.pages + (size_t)sl.state * L.ld_pages;
        uint8_t* const kg = L.kg16 + (size_t)off * 256;
        float2* norms = reinterpret_cast<float2*>(L.kg16 + (size_t)kg16_cap(L) * 256) + off;
        off += (G + 1) & ~1;   // kg16_offset's even offsets
        for (int g0 = kBdBlock * blockIdx.x; g0 < G; g0 += kBdBlock * gridDim.x) {
            const int gg = g0 + gi;
            float4 kv[4];
            if (gg < G) {
                const float4* p = reinterpret_cast<const float4*>(kgbase + (size_t)pages[gg >> 6] * page_bytes(L.kv8) +
                                                                  (size_t)(gg & 63) * kIdxDim * 4) + c8;
#pragma unroll
                for (int i = 0; i < 4; ++i) kv[i] = __ldg(p + 8 * i);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) kv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
            uint8_t* krow = kg + (size_t)gg * 256 + 8 * c8;
            float a = 0.f, d = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float x[4] = {kv[i].x, kv[i].y, kv[i].z, kv[i].w};
                const uint32_t hb[2] = {f16x2_bits(x[0], x[1]), f16x2_bits(x[2], x[3])};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const __half2 h2 = *reinterpret_cast<const __half2*>(&hb[c >> 1]);
                    const float dx = __fsub_rn(x[c], (c & 1) ? __high2float(h2) : __low2float(h2));
                    a = __fmaf_ru(x[c], x[c], a);
                    d = __fmaf_ru(dx, dx, d);
                }
                if (gg < G) *reinterpret_cast<uint2*>(krow + 64 * i) = make_uint2(hb[0], hb[1]);
            }
#pragma unroll
            for (int o = 1; o <= 4; o <<= 1) {   // over the group's 8 lanes, rounded up
                a = __fadd_ru(a, __shfl_xor_sync(kFull, a, o));
                d = __fadd_ru(d, __shfl_xor_sync(kFull, d, o));
            }
            if (c8 == 0 && gg < G) {
                const float b1 = __fsqrt_ru(__fadd_ru(a, 0x1p-100f)), dn = __fsqrt_ru(__fadd_ru(d, 0x1p-100f));
                norms[gg] = make_float2(b1, __fmaf_ru(0x1p-14f, __fadd_ru(b1, dn), dn));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// bound16_kernel (Key16, 2026-12-17): the lower bounds of decode windows from the f16 copy of the group keys (qsa.h),
// for pick_kernel, which then selects exactly what score + select select. score reads each slot's f32 keys (512 B per
// group) once per batch of up to 8 rows; this reads 264 B per group once per pass of up to 32 rows of a slot: at 1M
// positions 66 MB per layer instead of 128 MB per 8 rows. The bound is bound2's (proof above bound2_kernel): the same
// f16 rounding of q and of the keys, the same norms (B1, B2 come with the copy, computed by prep from the f32 key with
// the same formula), the same mma chains (8 k-steps per head, in order) and lb = RZ_f16(max(RD(c P - E), 0)). The
// per-pair error terms need only that every norm is >= its real value, whatever order the rounded-up sums took. The
// row's A1, A2 and the largest B1, B2 of the slot's groups go to histogram words 252-255 as in the prompt tiles, so
// U(lb) and pick are unchanged.
// Grid kB16X CTAs x 8 warps, each CTA a slice of every selecting slot's 16-group tiles. Per pass of up to 32 rows of a
// slot the CTA puts the rows' f16 B fragments (4 row blocks of 8) into shared memory; a warp takes a tile, its lane
// (g, t) loads groups 2 g and 2 g + 1 (mma rows g and g + 8: the accumulators of q-row 2 t + j are the adjacent groups,
// one 4-byte store of both bounds) as 4 x 16 bytes each straight into its A fragments (the copy's fragment order),
// then each row block takes 32 mma and the epilogue of bound2. A leaf entry (anchor > 0) that closes its group reads
// that group's copy from block ikey16_leaf (prep put it at the leaf's window row). Groups past the slot's last row's
// count in its last tile are loaded (same page) but neither stored nor counted.
constexpr int kB16Warps = 8, kB16X = 96, kB16Rows = 32;

struct B16Shared {
    uint2 qf[kB16Rows / 8][kIdxHeads][8][32];   // B fragments [row block][head][k-step][lane]: (b0, b1)
    float a1[kB16Rows], a2[kB16Rows];           // the rows' A1, A2 (rounded up)
    uint32_t hist[kB16Rows][kBdHistPitch];      // counts of lb's top byte, 2 x 16 bits per word
    uint32_t m1, m2;                            // largest B1, B2 of the slice's groups (f32 bits, >= 0)
};

__global__ void __launch_bounds__(32 * kB16Warps, 2) bound16_kernel(const Layer L) {
    pdl_trigger();
    __shared__ __align__(16) B16Shared sh;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    Slot my_slot{};   // lane i holds slot i (max_slots <= 32), read before the wait (Slot contract)
    if (lane < L.max_slots) my_slot = L.slots[lane];
    pdl_wait();
    const uint8_t* leafblk = L.ikey16 + (size_t)L.ikey16_leaf * kK16Page + (size_t)L.layer * kK16Layer;
    for (int si = 0; si < L.max_slots; ++si) {
        const int nrows = __shfl_sync(kFull, my_slot.nrows, si), row0 = __shfl_sync(kFull, my_slot.row0, si),
                  pos0 = __shfl_sync(kFull, my_slot.pos0, si), state = __shfl_sync(kFull, my_slot.state, si),
                  anchor = __shfl_sync(kFull, my_slot.anchor, si);
        const int cg_max = (pos0 + nrows) >> 2;   // groups of the slot's last row
        if (nrows <= 0 || cg_max <= L.budget) continue;
        const int nt = (cg_max + 15) >> 4;
        const int ta = (int)((long long)nt * blockIdx.x / gridDim.x), tb = (int)((long long)nt * (blockIdx.x + 1) / gridDim.x);
        if (ta >= tb) continue;
        const bool first = ta == 0;   // this CTA holds tile 0: it writes the rows' A1, A2
        const int leaf_g = anchor > 0 && (pos0 & 3) == 3 ? pos0 >> 2 : -1;
        const int32_t* pages = L.pages + (size_t)state * L.ld_pages;
        const int i0 = max(0, 4 * (L.budget + 1) - 1 - pos0);   // the slot's first row that selects
        for (int c0 = i0; c0 < nrows; c0 += kB16Rows) {
            const int nr = min(kB16Rows, nrows - c0), nrb = (nr + 7) >> 3;
            __syncthreads();   // the last pass is done with the shared memory
            for (int i = tid; i < kB16Rows * kBdHistPitch; i += 32 * kB16Warps) (&sh.hist[0][0])[i] = 0;
            if (tid == 0) sh.m1 = 0, sh.m2 = 0;
            // q fragments and norms, a warp per row (rows of the last block past nr: zeros). Lane l holds dims
            // 4 l .. 4 l + 3 of each head: k-step kk = l >> 2, pairs t' = 2 (l & 1) and + 1, half hf = (l >> 1) & 1
            for (int i = w; i < 8 * nrb; i += kB16Warps) {
                const bool on = i < nr;
                const int r = row0 + c0 + i, kk = lane >> 2, tp = 2 * (lane & 1), hf = (lane >> 1) & 1;
                float a1 = 0.f, a2 = 0.f;
#pragma unroll
                for (int h = 0; h < kIdxHeads; ++h) {
                    const float4 v = on ? *reinterpret_cast<const float4*>(L.iq + ((size_t)r * kIdxHeads + h) * kIdxDim + 4 * lane)
                                        : make_float4(0.f, 0.f, 0.f, 0.f);
                    const float x[4] = {v.x, v.y, v.z, v.w};
                    const uint32_t hb[2] = {f16x2_bits(x[0], x[1]), f16x2_bits(x[2], x[3])};
                    float ss = 0x1p-100f, sd = 0x1p-100f;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const __half2 h2 = *reinterpret_cast<const __half2*>(&hb[c >> 1]);
                        const float dx = __fsub_rn(x[c], (c & 1) ? __high2float(h2) : __low2float(h2));
                        ss = __fmaf_ru(x[c], x[c], ss);
                        sd = __fmaf_ru(dx, dx, sd);
                    }
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        ss = __fadd_ru(ss, __shfl_xor_sync(kFull, ss, o));
                        sd = __fadd_ru(sd, __shfl_xor_sync(kFull, sd, o));
                    }
                    const float dn = __fsqrt_ru(sd), an = __fadd_ru(__fsqrt_ru(ss), dn);
                    a1 = h ? __fadd_ru(a1, dn) : dn;
                    a2 = h ? __fadd_ru(a2, an) : an;
                    uint2* qrow = &sh.qf[i >> 3][h][kk][4 * (i & 7)];
                    reinterpret_cast<uint32_t*>(&qrow[tp])[hf] = hb[0];
                    reinterpret_cast<uint32_t*>(&qrow[tp + 1])[hf] = hb[1];
                }
                if (lane == 0) {
                    sh.a1[i] = a1, sh.a2[i] = a2;
                    if (on && first) {
                        uint32_t* hw = L.hist + (size_t)r * 256 + kNormWord;
                        hw[0] = __float_as_uint(a1);
                        hw[1] = __float_as_uint(a2);
                    }
                }
            }
            __syncthreads();
            uint32_t m1 = 0, m2 = 0;
            for (int ti = ta + w; ti < tb; ti += kB16Warps) {
                const int gp = 16 * ti + 2 * g;   // this lane's groups gp, gp + 1 (mma rows g, g + 8)
                uint4 ka[2][4];
                float2 nb[2];
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int gg = gp + k;
                    if (gg == leaf_g) {
                        const uint4* src = reinterpret_cast<const uint4*>(leafblk + (size_t)row0 * 256 + 64 * t);
#pragma unroll
                        for (int i = 0; i < 4; ++i) ka[k][i] = __ldcg(src + i);
                        nb[k] = __ldcg(reinterpret_cast<const float2*>(leafblk + kK16Norms + (size_t)row0 * 8));
                    } else {
                        const uint8_t* blk = L.ikey16 + (size_t)pages[gg >> 6] * kK16Page + (size_t)L.layer * kK16Layer;
                        const uint4* src = reinterpret_cast<const uint4*>(blk + (size_t)(gg & 63) * 256 + 64 * t);
#pragma unroll
                        for (int i = 0; i < 4; ++i) ka[k][i] = __ldg(src + i);
                        nb[k] = __ldg(reinterpret_cast<const float2*>(blk + kK16Norms + (size_t)(gg & 63) * 8));
                    }
                    if (gg < cg_max) {   // NaN bits order above +inf: W becomes NaN, every group a candidate (pick)
                        m1 = max(m1, __float_as_uint(nb[k].x));
                        m2 = max(m2, __float_as_uint(nb[k].y));
                    }
                }
                for (int rbk = 0; rbk < nrb; ++rbk) {
                    float acc[kIdxHeads][4] = {};
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        const uint4 v = ka[0][kk >> 1], u = ka[1][kk >> 1];
                        const uint32_t a[4] = {(kk & 1) ? v.z : v.x, (kk & 1) ? u.z : u.x, (kk & 1) ? v.w : v.y,
                                               (kk & 1) ? u.w : u.y};
#pragma unroll
                        for (int h = 0; h < kIdxHeads; ++h) {
                            const uint2 b = sh.qf[rbk][h][kk][lane];
                            mma_f16(acc[h], a, b.x, b.y);
                        }
                    }
                    // acc[h][e]: group gp + (e >> 1), q-row 8 rbk + 2 t + (e & 1)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int i = 8 * rbk + 2 * t + j;
                        if (i >= nr) continue;
                        const int lim = (pos0 + c0 + i + 1) >> 2;
                        const float ra1 = sh.a1[i], ra2 = sh.a2[i];
                        float lo[2];
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int e = j + 2 * k;
                            float p = fmaxf(acc[0][e], 0.f);
#pragma unroll
                            for (int h = 1; h < kIdxHeads; ++h) p = __fadd_rd(p, fmaxf(acc[h][e], 0.f));
                            const float E = __fmaf_ru(ra2, nb[k].y, __fmaf_ru(ra1, nb[k].x, 0x1p-98f));
                            lo[k] = fmaxf(__fmaf_rd(p, 1.f - 0x1p-22f, -E), 0.f);
                        }
                        const uint32_t pk = f16x2_rz(lo[0], lo[1]);
                        uint16_t* out = reinterpret_cast<uint16_t*>(L.scores) + (size_t)(row0 + c0 + i) * 2 * L.ld_scores;
                        const uint32_t hrow = smem_u32(&sh.hist[i][0]);
                        if (gp + 1 < lim) {
                            *reinterpret_cast<uint32_t*>(out + gp) = pk;
                            hist_add(hrow, pk & 0xffffu);
                            hist_add(hrow, pk >> 16);
                        } else if (gp < lim) {
                            out[gp] = (uint16_t)pk;
                            hist_add(hrow, pk & 0xffffu);
                        }
                    }
                }
            }
            m1 = __reduce_max_sync(kFull, m1);
            m2 = __reduce_max_sync(kFull, m2);
            if (lane == 0) atomicMax(&sh.m1, m1), atomicMax(&sh.m2, m2);
            __syncthreads();
            for (int i = tid; i < nr * 64; i += 32 * kB16Warps) {
                const uint32_t n = sh.hist[i >> 6][i & 63];
                uint32_t* hr = L.hist + (size_t)(row0 + c0 + (i >> 6)) * 256 + 2 * (i & 63);
                if (n & 0xffffu) atomicAdd(hr, n & 0xffffu);
                if (n >> 16) atomicAdd(hr + 1, n >> 16);
            }
            if (tid < nr) {   // M1, M2 of this slice into the rows' histogram words 254, 255
                uint32_t* hw = L.hist + (size_t)(row0 + c0 + tid) * 256 + kNormWord + 2;
                atomicMax(hw, sh.m1);
                atomicMax(hw + 1, sh.m2);
            }
        }
    }
}

// The exact score of one group by 8 lanes (c = lane & 7; sq: the row's index queries in shared memory): score_kernel's
// chains (chain l = dims 4 l .. 4 l + 3, mul + 3 FMA) and its butterfly's tree over them (level 1 adds chains l and
// l + 16, then distances 8, 4, 2, 1). Lane c holds the chains c + 8 m (m = 0..3) and builds levels 1 and 2 alone
// (m = 0, 2 and 1, 3 are the pairs at distance 16, then the two sums the pair at distance 8: each addition is one of
// the butterfly's, between the same two values, a + b == b + a); levels 3-5 are the butterfly's own xor steps 4, 2, 1
// across the 8 lanes. Then ReLU, heads in order: the same bits as every other path (score_twin), in all 8 lanes.
__device__ __forceinline__ float exact_8(const float (*sq)[kIdxDim], const float4 (&kk)[4], int c) {
    float d[kIdxHeads];
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        float v[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float4 q = *reinterpret_cast<const float4*>(&sq[h][4 * (c + 8 * m)]);
            float a = __fmul_rn(q.x, kk[m].x);
            a = __fmaf_rn(q.y, kk[m].y, a);
            a = __fmaf_rn(q.z, kk[m].z, a);
            v[m] = __fmaf_rn(q.w, kk[m].w, a);
        }
        d[h] = __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]));
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1)
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) d[h] = __fadd_rn(d[h], __shfl_xor_sync(kFull, d[h], o));
    float sc = 0.f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float x = d[h] > 0.f ? d[h] : 0.f;
        sc = h ? __fadd_rn(sc, x) : x;
    }
    return sc;
}

// Candidates of a row in index order into cidx (if there are at most kCand): thread t's n elements j, class cls(j)
// (0: no candidate, 1: uncertain, 2: sure; sure ones get bit 31 in cidx), group idx(j); the positions in cidx of the
// uncertain ones, ascending, into uidx. Returns the candidate count, *nu the uncertain count.
template <int N, class C, class Idx>
__device__ __forceinline__ int compact(int n, C cls, Idx idx, int32_t* cidx, uint16_t* uidx, SelShared& sh, int* nu) {
    uint32_t c = 0, u = 0;
#pragma unroll
    for (int j = 0; j < (N ? N : n); ++j) {
        if (N && j >= n) break;
        const int x = cls(j);
        c += x != 0;
        u += x == 1;
    }
    const unsigned long long ex = block_excl_scan(((unsigned long long)c << 32) | u, sh.scan);
    if (threadIdx.x == kSelThreads - 1) sh.cnt = (uint32_t)(ex >> 32) + c, sh.k = (uint32_t)ex + u;
    __syncthreads();
    const int total = (int)sh.cnt;
    *nu = (int)sh.k;
    if (total <= kCand) {
        int p = (int)(ex >> 32), q = (int)(uint32_t)ex;
#pragma unroll
        for (int j = 0; j < (N ? N : n); ++j) {
            if (N && j >= n) break;
            const int x = cls(j);
            if (x == 1) uidx[q++] = (uint16_t)p;
            if (x) cidx[p++] = idx(j) | (x == 2 ? (int)0x80000000u : 0);
        }
    }
    return total;
}

// U(lb) (the two-pass scores above bound2_kernel), rounded up: lb's next f16 (+inf above 65504), times 1 + 2^-19,
// plus the row's width w.
__device__ __forceinline__ float ub_of(uint32_t lb, float w) {
    return __fadd_ru(__fmul_ru(f16_val(lb + 1), 1.f + 0x1p-19f), w);
}
// A group's class by its bound lb: 0 no candidate (U(lb) < L), 2 sure (lb > H = U(L)), else 1 (its exact score
// decides). U and the f16 value are non-decreasing in lb (lb <= 0x7bff: finite), so both tests are thresholds on lb:
// sh.c_lo = the smallest lb with U(lb) >= L, sh.s_lo = the smallest with lb > H (0x7c00: none), found by warp 0
// (32-ary search, 3 ballots each). Call with every thread of the CTA (one barrier).
template <bool Compact = false>
__device__ __forceinline__ void class_bounds(uint32_t lkey, float w, SelShared& sh) {
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        // Compact codes are lower endpoints of [x, x | 15]. Use the upper endpoint
        // for U(L), and round each inclusive rejection threshold down to its bin.
        const float l = f16_val(lkey), h = ub_of(Compact ? (lkey | 15u) : lkey, w);
        int c = 0, t = 0;   // the first x in [c, c + span) with U(x) >= L, the first with f16(x) > H
        for (int span = 32768; span > 1; span >>= 5) {
            const int step = span >> 5, xc = c + step * (lane + 1) - 1, xt = t + step * (lane + 1) - 1;
            const unsigned bc = __ballot_sync(kFull, xc > 0x7bff || ub_of((uint32_t)xc, w) >= l);
            const unsigned bt = __ballot_sync(kFull, xt > 0x7bff || f16_val((uint32_t)xt) > h);
            c += step * (__ffs(bc) - 1);
            t += step * (__ffs(bt) - 1);
        }
        if (lane == 0) {
            sh.c_lo = Compact ? ((uint32_t)c & ~15u) : (uint32_t)c;
            sh.s_lo = (uint32_t)t;
        }
    }
    __syncthreads();
}
// The first lb x with U(x) >= l, by class_bounds' search (U(0x7bff) = +inf, so there is one). Call with a full warp.
__device__ __forceinline__ uint32_t first_ub(float l, float w) {
    const int lane = threadIdx.x & 31;
    int c = 0;
    for (int span = 32768; span > 1; span >>= 5) {
        const int step = span >> 5, xc = c + step * (lane + 1) - 1;
        c += step * (__ffs(__ballot_sync(kFull, xc > 0x7bff || ub_of((uint32_t)xc, w) >= l)) - 1);
    }
    return (uint32_t)c;
}
__device__ __forceinline__ int cand_class(uint32_t lb, uint32_t c_lo, uint32_t s_lo) {
    return lb < c_lo ? 0 : lb >= s_lo ? 2 : 1;
}

// L from the bounds (sh.hist: counts of lb's top byte), then the candidates. Returns their count; *lf = L, *nu the
// uncertain count.
template <int E>
__device__ __forceinline__ int gather_body(const uint16_t* row, int cg, uint32_t k_in, float w, int32_t* cidx,
                                           uint16_t* uidx, SelShared& sh, float* lf, int* nu) {
    uint32_t key[E];
    const int b = threadIdx.x * E;
#pragma unroll
    for (int e = 0; e < E; e += 4) {   // keys as lb << 16: they order like lb
        if (b + e + 4 <= cg) {
            const uint2 v = __ldcg(reinterpret_cast<const uint2*>(row + b + e));
            key[e] = v.x << 16, key[e + 1] = v.x & 0xffff0000u, key[e + 2] = v.y << 16, key[e + 3] = v.y & 0xffff0000u;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) key[e + i] = b + e + i < cg ? (uint32_t)__ldcg(row + b + e + i) << 16 : 0u;
        }
    }
    const int nv = max(0, min(E, cg - b));
    uint32_t prefix, k;
    radix_regs<E>(key, nv, k_in, 16, sh, prefix, k);
    *lf = f16_val(prefix >> 16);
    class_bounds(prefix >> 16, w, sh);
    const uint32_t c_lo = sh.c_lo, s_lo = sh.s_lo;
    return compact<E>(nv, [&](int j) { return cand_class(key[j] >> 16, c_lo, s_lo); }, [&](int j) { return b + j; },
                      cidx, uidx, sh, nu);
}
template <bool Compact = false>
__device__ __noinline__ int gather_global(const uint16_t* row, int cg, uint32_t k_in, float w, int32_t* cidx,
                                          uint16_t* uidx, SelShared& sh, float* lf, int* nu, int ld = 0) {
    auto value = [&](int i) {
        if constexpr (!Compact) return (uint32_t)__ldcg(row + i);
        const auto* hi = reinterpret_cast<const uint8_t*>(row);
        return ((uint32_t)hi[i] << 8) | (((hi[ld + i / 2] >> (4 * (i & 1))) & 15u) << 4);
    };
    uint32_t prefix, k;
    radix_scan([&](int i) { return value(i) << 16; }, cg, k_in, 16, true, sh, prefix, k);
    *lf = f16_val(prefix >> 16);
    class_bounds<Compact>(prefix >> 16, w, sh);
    const uint32_t c_lo = sh.c_lo, s_lo = sh.s_lo;
    const int seg = (cg + kSelThreads - 1) / kSelThreads;
    const int b = min(cg, (int)threadIdx.x * seg), e = min(cg, b + seg);
    return compact<0>(e - b, [&](int j) { return cand_class(value(b + j), c_lo, s_lo); },
                      [&](int j) { return b + j; }, cidx, uidx, sh, nu);
}

// The same in one pass over the row (2026-12-16), for deep rows. The forms above read a deep row's bounds two or
// three times with one 2-byte load per thread and step (above 32,768 groups: ~250 dependent loads per pass at 1M
// positions, one CTA per SM, so latency-bound at a few GB/s). Here the CTA streams the row once in waves of 8,192
// bounds (16 bytes per thread, kWaveIn waves in flight) and keeps only the set S = {g : lb_g >= c0} in shared memory,
// in group order (per wave: each warp's count, one barrier, a scan of the 32 counts), where
//   B  = L's top byte, from the histogram bound2_kernel counted (round 1 of the radix select, as before),
//   c0 = the first lb with U(lb) >= f16(B << 8), the smallest value of bin B.
// S holds every candidate (L >= f16(B << 8) and U is non-decreasing, so U(lb) >= L implies lb >= c0) and every group
// of bin B and above (U(lb) >= f16(lb), so c0 <= B << 8). So round 2 (L's low byte, counting bin B's members of S),
// the classes (class_bounds) and the compaction of the candidates in group order need only S: L, the candidates and
// their classes are exactly those of the other forms. If S has more than kWaveCap groups it returns -1 with the
// histogram untouched and the caller runs another form: at once if the bins above c0's already hold more (the
// histogram), else after the pass. (The count of the bins from c0's up is no good test: c0's own bin is mostly below
// c0. tprompt, 512K: |S| 1,772 per row, that count 6,429, up to 8,877.) The 16-byte loads need ld_scores to be a
// multiple of 4 floats (the strides' contract; the engine's is).
constexpr int kWaveCap = 8192;   // S entries in shared memory: groups in whist, bounds in PickTail::slb
constexpr int kWaveIn = 4;       // waves of loads in flight (4 x 16 bytes per thread)
constexpr int kWaveLen = 8 * kSelThreads;

// Warp 0 of the one-pass gather (gather_wave, gather_parts, pick_part_kernel): B = L's top byte and L's rank in bin B
// from the histogram, c0 = the first lb with U(lb) >= f16(B << 8), and n = the groups of the bins above c0's (S holds
// at least those, so n > kWaveCap means S does not fit).
__device__ __forceinline__ void wave_start(const uint32_t* hist, uint32_t k_in, float w, uint32_t* s_bin, uint32_t* s_k,
                                           uint32_t* s_c0, uint32_t* s_n) {
    const int lane = threadIdx.x & 31;
    pick_bin(hist, k_in, s_bin, s_k);
    __syncwarp();
    const uint32_t c0 = first_ub(f16_val(*s_bin << 8), w);
    uint32_t n = 0;
    for (int b = (int)(c0 >> 8) + 1 + lane; b < kNormWord; b += 32) n += hist[b];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) n += __shfl_xor_sync(kFull, n, o);
    if (lane == 0) *s_c0 = c0, *s_n = n;
}

// After S (ns entries, group order: groups in sidx, bounds in slb) is in shared memory: round 2 (L's low byte from bin
// B's members of S), the classes and the compaction of the candidates.
template <bool Compact = false>
__device__ __forceinline__ int wave_finish(int ns, uint32_t bin, uint32_t k1, float w, int32_t* cidx, uint16_t* uidx,
                                           const uint32_t* sidx, const uint16_t* slb, SelShared& sh, float* lf, int* nu) {
    const int tid = threadIdx.x;
    if (tid < 256) sh.hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < ns; i += kSelThreads) {
        const uint32_t x = slb[i];
        if ((x >> 8) == bin) atomicAdd(&sh.hist[x & 255u], 1u);
    }
    __syncthreads();
    if (tid < 32) pick_bin(sh.hist, k1, &sh.bin, &sh.k);
    __syncthreads();
    const uint32_t lkey = (bin << 8) | sh.bin;
    *lf = f16_val(lkey);
    class_bounds<Compact>(lkey, w, sh);
    const uint32_t c_lo = sh.c_lo, s_lo = sh.s_lo;
    // thread t's S entries 8 t .. 8 t + 7 into registers: compact writes cidx (= sidx) and uidx (over slb) only after
    // its first barrier
    constexpr int P = kWaveCap / kSelThreads;
    const int b = tid * P, n = max(0, min(P, ns - b));
    uint32_t gi[P], lv[P];
#pragma unroll
    for (int j = 0; j < P; ++j) gi[j] = j < n ? sidx[b + j] : 0u, lv[j] = j < n ? slb[b + j] : 0u;
    return compact<P>(n, [&](int j) { return cand_class(lv[j], c_lo, s_lo); }, [&](int j) { return (int)gi[j]; },
                      cidx, uidx, sh, nu);
}

template <bool Compact>
__device__ __noinline__ int gather_wave(const uint16_t* row, int ld, int cg, uint32_t k_in, float w, int32_t* cidx,
                                        uint16_t* uidx, uint32_t* sidx, uint16_t* slb, SelShared& sh, float* lf,
                                        int* nu) {
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    constexpr int kDepth = Compact ? 2 : kWaveIn;
    if (tid < 32) wave_start(sh.hist, k_in, w, &sh.bin, &sh.k, &sh.c_lo, &sh.cnt);
    __syncthreads();
    const uint32_t bin = sh.bin, k1 = sh.k, bound = sh.cnt;
    const uint32_t c0 = Compact ? (sh.c_lo & ~15u) : sh.c_lo;
    __syncthreads();   // every thread has read them (a fallback form writes them again)
    if (bound > (uint32_t)kWaveCap) return -1;
    uint32_t* tot = reinterpret_cast<uint32_t*>(sh.scan);   // [2][32]: the warps' counts of a wave, by its parity
    const int nw = (cg + kWaveLen - 1) / kWaveLen;
    auto load = [&](int wv) {
        const int g = wv * kWaveLen + 8 * tid;
        if constexpr (Compact) {
            if (g >= cg) return make_uint4(0u, 0u, 0u, 0u);
            const auto* hi = reinterpret_cast<const uint8_t*>(row);
            if (g + 8 > cg) {
                uint32_t h[2] = {}, l = 0;
                for (int i = 0; g + i < cg; i += 2) {
                    h[i >> 2] |= (uint32_t)__ldcg(reinterpret_cast<const uint16_t*>(hi + g + i)) << (8 * (i & 3));
                    l |= (uint32_t)__ldcg(hi + ld + (g + i) / 2) << (4 * i);
                }
                return make_uint4(h[0], h[1], l, 0u);
            }
            const uint2 h = __ldcg(reinterpret_cast<const uint2*>(hi + g));
            const uint32_t l = __ldcg(reinterpret_cast<const uint32_t*>(hi + ld + g / 2));
            return make_uint4(h.x, h.y, l, 0u);
        }
        if (g + 8 <= cg) return __ldcg(reinterpret_cast<const uint4*>(row + g));
        uint32_t p[4] = {0u, 0u, 0u, 0u};
        for (int i = 0; i < 8 && g + i < cg; ++i) p[i >> 1] |= (uint32_t)__ldcg(row + g + i) << (16 * (i & 1));
        return make_uint4(p[0], p[1], p[2], p[3]);
    };
    uint4 buf[kDepth];
#pragma unroll
    for (int d = 0; d < kDepth; ++d) buf[d] = d < nw ? load(d) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t base = 0;
    for (int w0 = 0; w0 < nw; w0 += kDepth) {
#pragma unroll
        for (int d = 0; d < kDepth; ++d) {
            const int wv = w0 + d;
            if (wv >= nw) break;   // the same for every thread
            const uint32_t x[4] = {buf[d].x, buf[d].y, buf[d].z, buf[d].w};
            if (wv + kDepth < nw) buf[d] = load(wv + kDepth);
            const int g = wv * kWaveLen + 8 * tid;
            auto value = [&](int i) {
                if constexpr (Compact)
                    return (((x[i >> 2] >> (8 * (i & 3))) & 255u) << 8) | (((x[2] >> (4 * i)) & 15u) << 4);
                return (x[i >> 1] >> (16 * (i & 1))) & 0xffffu;
            };
            uint32_t m = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) m |= (uint32_t)(g + i < cg && value(i) >= c0) << i;
            const uint32_t cnt = __popc(m);
            uint32_t incl = cnt;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t t = __shfl_up_sync(kFull, incl, o);
                if (lane >= o) incl += t;
            }
            if (lane == 31) tot[32 * (wv & 1) + wp] = incl;
            __syncthreads();
            const uint32_t wt = tot[32 * (wv & 1) + lane];
            uint32_t wi = wt;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t t = __shfl_up_sync(kFull, wi, o);
                if (lane >= o) wi += t;
            }
            uint32_t p = base + __shfl_sync(kFull, wi - wt, wp) + incl - cnt;
            base += __shfl_sync(kFull, wi, 31);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if ((m >> i) & 1u) {
                    if (p < (uint32_t)kWaveCap) sidx[p] = (uint32_t)(g + i), slb[p] = (uint16_t)value(i);
                    ++p;
                }
        }
    }
    if (base > (uint32_t)kWaveCap) return -1;   // the same for every thread; the histogram is untouched
    return wave_finish<Compact>((int)base, bin, k1, w, cidx, uidx, sidx, slb, sh, lf, nu);
}

// Partitioned pass (lever 32, 2026-12-21). gather_wave streams a deep row's bounds through one 1,024-thread CTA: one
// SM for a row, which is all a decode window of a few rows gets (1M positions: 512 KB of bounds, ~50 us per layer).
// pick_part_kernel runs that pass over partitions of the row, one 256-thread CTA each (grid: partitions x rows), and
// leaves each partition's members of S in the free upper half of the row's scratch (the bounds take its lower half:
// 2 bytes per group of a row of ld_scores floats): partition p = groups [e_p, e_p+1) owns the u32 words
// [ld/2 + e_p/2, ld/2 + e_p+1/2): its count, then (group - e_p) << 16 | lb per member in group order. pick then
// concatenates the partitions' lists (gather_parts) and goes on as after gather_wave's pass: the same S in the same
// order, so the same L, candidates and selection bits. The same tests decide in both kernels (B, c0 and the bound
// from the same histogram); a partition whose members outgrow its slot makes pick take gather_wave itself.
constexpr int kPartThreads = 256;              // = the histogram's words: one per thread
constexpr int kPartWave = 8 * kPartThreads;    // bounds per wave of a partition CTA
constexpr int kPartMin = 2048;                 // fewest groups per partition
constexpr int kPartsMax = 64;                  // partitions per row (gather_parts' scan: two per lane)
constexpr int kPickPartsLeast = 24;            // fewer per row from the policy (kPickPartsCtas / rows): none
constexpr int kPartMax = 65536;                // most groups per partition (16-bit offsets)
// A row of cg groups in a launch of np partitions per row: n partitions of at least kPartMin groups, edges multiples
// of 8 (16-byte loads), the last at cg.
__device__ __forceinline__ int part_count(int cg, int np) { return max(1, min(min(np, kPartsMax), cg / kPartMin)); }
__device__ __forceinline__ int part_edge(int cg, int n, int p) {
    return p >= n ? cg : (int)(((long long)p * cg / n) & ~7ll);
}
// Entries partition [b0, b1) has room for: its words of the upper half but the count.
__device__ __forceinline__ uint32_t slot_cap(int b0, int b1) { return (uint32_t)(b1 / 2 - b0 / 2 - 1); }
// Partitions in use for the row (both kernels test the same): at least two, each under kPartMax groups.
__device__ __forceinline__ bool parts_on(int cg, int n) { return n >= 2 && cg / n + 8 <= kPartMax; }
// The row's width W (the two-pass scores above bound2_kernel) from histogram words 252-255, rounded up (a NaN:
// every group a candidate).
__device__ __forceinline__ float row_width(const uint32_t* hrow) {
    const float* nw = reinterpret_cast<const float*>(hrow + kNormWord);
    const float x = __fmaf_ru(__ldcg(nw + 1), __ldcg(nw + 3), __fmul_ru(__ldcg(nw), __ldcg(nw + 2)));
    const float wv = __fmaf_ru(2.f + 0x1p-17f, x, 0x1p-96f);
    return wv == wv ? wv : INFINITY;
}

// CTA (p, x): partition p of tile scratch row x (row rb + x), for rows of more than min_groups groups.
__global__ void __launch_bounds__(kPartThreads) pick_part_kernel(const Layer L, int rb, int min_groups) {
    pdl_trigger();
    const int rs = blockIdx.y, r = rb + rs, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    Row row;
    const bool found = find_row(L.slots, L.max_slots, r, row);
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_bin, s_k, s_c0, s_n, tot[2][kPartThreads / 32];
    __shared__ float s_w;
    pdl_wait();
    if (!found) return;
    const int cg = (row.pos + 1) >> 2, n = part_count(cg, (int)gridDim.x), p = blockIdx.x;
    if (cg <= L.budget || cg <= min_groups || !parts_on(cg, n) || p >= n) return;
    const uint32_t* hrow = L.hist + (size_t)rs * 256;
    const uint32_t hv = __ldcg(hrow + tid);
    hist[tid] = tid < kNormWord ? hv : 0u;
    if (tid == 0) s_w = row_width(hrow);
    __syncthreads();
    if (tid < 32) wave_start(hist, (uint32_t)L.budget, s_w, &s_bin, &s_k, &s_c0, &s_n);
    __syncthreads();
    if (s_n > (uint32_t)kWaveCap) return;   // pick takes the older gather (the same test there)
    const uint32_t c0 = s_c0;
    const int b0 = part_edge(cg, n, p), b1 = part_edge(cg, n, p + 1);
    const uint16_t* row16 = reinterpret_cast<const uint16_t*>(L.scores + (size_t)rs * L.ld_scores);
    uint32_t* slot = reinterpret_cast<uint32_t*>(L.scores + (size_t)rs * L.ld_scores) + L.ld_scores / 2 + b0 / 2;
    const uint32_t cap = slot_cap(b0, b1);
    const int nw = (b1 - b0 + kPartWave - 1) / kPartWave;
    auto load = [&](int wv) {
        const int g = b0 + wv * kPartWave + 8 * tid;
        if (g + 8 <= b1) return __ldcg(reinterpret_cast<const uint4*>(row16 + g));
        uint32_t q[4] = {0u, 0u, 0u, 0u};
        for (int i = 0; i < 8 && g + i < b1; ++i) q[i >> 1] |= (uint32_t)__ldcg(row16 + g + i) << (16 * (i & 1));
        return make_uint4(q[0], q[1], q[2], q[3]);
    };
    uint4 buf[kWaveIn];
#pragma unroll
    for (int d = 0; d < kWaveIn; ++d) buf[d] = d < nw ? load(d) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t base = 0;
    for (int w0 = 0; w0 < nw; w0 += kWaveIn) {
#pragma unroll
        for (int d = 0; d < kWaveIn; ++d) {
            const int wv = w0 + d;
            if (wv >= nw) break;   // the same for every thread
            const uint32_t x[4] = {buf[d].x, buf[d].y, buf[d].z, buf[d].w};
            if (wv + kWaveIn < nw) buf[d] = load(wv + kWaveIn);
            const int g = b0 + wv * kPartWave + 8 * tid;
            uint32_t m = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) m |= (uint32_t)(g + i < b1 && ((x[i >> 1] >> (16 * (i & 1))) & 0xffffu) >= c0) << i;
            const uint32_t cnt = __popc(m);
            uint32_t incl = cnt;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t t = __shfl_up_sync(kFull, incl, o);
                if (lane >= o) incl += t;
            }
            if (lane == 31) tot[wv & 1][wp] = incl;
            __syncthreads();
            uint32_t before = 0, all = 0;
#pragma unroll
            for (int i = 0; i < kPartThreads / 32; ++i) {
                const uint32_t t = tot[wv & 1][i];
                before += i < wp ? t : 0u;
                all += t;
            }
            uint32_t q = base + before + incl - cnt;
            base += all;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if ((m >> i) & 1u) {
                    if (q < cap) slot[1 + q] = (uint32_t)(g + i - b0) << 16 | ((x[i >> 1] >> (16 * (i & 1))) & 0xffffu);
                    ++q;
                }
        }
    }
    if (tid == 0) slot[0] = base;   // more than cap: pick sees it and takes gather_wave
}

// pick's side of the partitioned pass: the partitions' counts, their lists into S (sidx, slb) in group order, then
// gather_wave's round 2 and compaction. Returns -1 when S cannot fit (the older gather follows, as after gather_wave),
// -2 when the row has no partitions or one of them overflowed its slot (gather_wave follows); the histogram is
// untouched then.
__device__ __noinline__ int gather_parts(const uint32_t* ps, int cg, int np, uint32_t k_in, float w, int32_t* cidx,
                                         uint16_t* uidx, uint32_t* sidx, uint16_t* slb, uint32_t* poff, SelShared& sh,
                                         float* lf, int* nu) {
    const int tid = threadIdx.x, lane = tid & 31;
    const int n = part_count(cg, np);
    if (!parts_on(cg, n)) return -2;
    if (tid < 32) wave_start(sh.hist, k_in, w, &sh.bin, &sh.k, &sh.c_lo, &sh.cnt);
    __syncthreads();
    const uint32_t bin = sh.bin, k1 = sh.k, bound = sh.cnt;
    __syncthreads();   // every thread has read them
    if (bound > (uint32_t)kWaveCap) return -1;
    if (tid < 32) {   // two partitions per lane: counts, overflow, offsets in S (poff[p], p = 0..64; past n: the total)
        uint32_t c[2];
        bool over = false;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int p = 2 * lane + j;
            c[j] = 0;
            if (p < n) {
                const int e0 = part_edge(cg, n, p), e1 = part_edge(cg, n, p + 1);
                c[j] = __ldcg(ps + e0 / 2);
                over |= c[j] > slot_cap(e0, e1);
            }
        }
        const uint32_t t = c[0] + c[1];
        uint32_t incl = t;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t u = __shfl_up_sync(kFull, incl, o);
            if (lane >= o) incl += u;
        }
        poff[2 * lane] = incl - t;
        poff[2 * lane + 1] = incl - t + c[0];
        if (lane == 31) poff[2 * 32] = incl;
        const bool any_over = __any_sync(kFull, over);
        if (lane == 31) sh.cnt = any_over ? ~0u : incl;
    }
    __syncthreads();
    const uint32_t ns = sh.cnt;
    __syncthreads();   // every thread has read it (gather_wave writes it again)
    if (ns == ~0u) return -2;
    if (ns > (uint32_t)kWaveCap) return -1;
    constexpr int P = kWaveCap / kSelThreads;
    uint32_t v[P];
    int e[P];
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const int i = tid + j * kSelThreads;
        v[j] = 0, e[j] = 0;
        if (i < (int)ns) {
            int lo = 0, hi = n;   // poff[lo] <= i < poff[hi]
            while (hi - lo > 1) {
                const int mid = (lo + hi) >> 1;
                if (poff[mid] <= (uint32_t)i) lo = mid;
                else hi = mid;
            }
            e[j] = part_edge(cg, n, lo);
            v[j] = __ldcg(ps + e[j] / 2 + 1 + (i - (int)poff[lo]));
        }
    }
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const int i = tid + j * kSelThreads;
        if (i < (int)ns) sidx[i] = (uint32_t)e[j] + (v[j] >> 16), slb[i] = (uint16_t)(v[j] & 0xffffu);
    }
    __syncthreads();
    return wave_finish((int)ns, bin, k1, w, cidx, uidx, sidx, slb, sh, lf, nu);
}

// pick_kernel: CTA x for row rb + x (tile scratch row x). Candidates from the bounds, the exact scores of the
// uncertain ones, the selection. For the tests the scratch row keeps the bounds (f16 lb at u16 index g) and, from
// float ld_scores / 2 on if it fits, the candidate count, L, W, then (group, exact score or ~0 for a sure one) per
// candidate. A row with more than kCand candidates scores every group exactly (over the whole scratch row) and
// selects as select_kernel does. Wave (2026-12-16): rows with more than wave_min groups (kPickWaveMin; tests may set
// another threshold) try gather_wave first, the others take the older gathers (gather_body, gather_global).
struct PickTail {   // after the gather: the page table, the uncertain candidates' positions and scores; during
    union {         // gather_wave: the bounds of S
        struct {
            int32_t spg[kPickPages];    // the row's page table
            uint16_t uidx[kCand];       // positions in cidx of the uncertain candidates
            uint32_t usc[kSelThreads];  // their exact scores (up to kSelThreads of them)
        } a;
        struct {
            uint16_t slb[kWaveCap];
            uint32_t poff[kPartsMax + 1];   // gather_parts: each partition's first entry in S
        } w;
    };
};

template <bool Compact>
__global__ void __launch_bounds__(kSelThreads) pick_kernel(const Layer L, int rb, int wave_min, int parts, int part_min) {
    pdl_trigger();
    const int rs = blockIdx.x, r = rb + rs, tid = threadIdx.x;
    Row row;
    const bool found = find_row(L.slots, L.max_slots, r, row);
    __shared__ SelShared sh;
    __shared__ __align__(16) float sq[kIdxHeads][kIdxDim];
    __shared__ __align__(16) PickTail pt;
    int32_t* const spg = pt.a.spg;
    uint16_t* const uidx = pt.a.uidx;
    uint32_t* const usc = pt.a.usc;
    __shared__ float s_w;
    pdl_wait();
    if (!found) return;
    const int cg = (row.pos + 1) >> 2;
    if (cg <= L.budget) return;
    int32_t* cidx = reinterpret_cast<int32_t*>(&sh.whist[0][0]);
    uint32_t* csc = &sh.whist[0][0] + kCand;
    const int32_t* pages = L.pages + (size_t)row.state * L.ld_pages;
    for (int i = tid; i < kIdxHeads * kIdxDim; i += kSelThreads)
        (&sq[0][0])[i] = L.iq[(size_t)r * kIdxHeads * kIdxDim + i];
    const bool packed = Compact && cg > kPackMin;
    const bool wave = packed || cg > wave_min;   // gather_wave keeps S's bounds where spg goes: load it after
    if (!wave)
        for (int i = tid; i <= min(cg >> 6, kPickPages - 1); i += kSelThreads) spg[i] = pages[i];
    if (tid < 256) {
        const uint32_t v = __ldcg(L.hist + (size_t)rs * 256 + tid);
        sh.hist[tid] = tid < kNormWord ? v : 0u;
        if (tid == kNormWord) s_w = row_width(L.hist + (size_t)rs * 256);   // the row's width W
    }
    __syncthreads();
    const float w = s_w;
    const uint16_t* krow = reinterpret_cast<const uint16_t*>(L.scores + (size_t)rs * L.ld_scores);
    const uint32_t kb = (uint32_t)L.budget;
    float lf;
    int nc = -1, nu;
    if (packed) {
        // A wave overflow need not rescore an entire deep row. The second scan still
        // classifies the same conservative intervals. Invalid width or > kCand falls
        // through to the native exact score + select, with its full float scratch.
        nc = kCand + 1;
        if (isfinite(w)) {
            nc = gather_wave<true>(krow, L.ld_scores, cg, kb, w, cidx, uidx, reinterpret_cast<uint32_t*>(cidx),
                                   pt.w.slb, sh, &lf, &nu);
            if (nc < 0) nc = gather_global<true>(krow, cg, kb, w, cidx, uidx, sh, &lf, &nu, L.ld_scores);
        }
    } else {
        const bool parted = !Compact && wave && parts > 0 && cg > part_min;   // pick_part_kernel ran the pass (lever 32)
        if (parted)
            nc = gather_parts(reinterpret_cast<const uint32_t*>(L.scores + (size_t)rs * L.ld_scores) + L.ld_scores / 2, cg,
                              parts, kb, w, cidx, uidx, reinterpret_cast<uint32_t*>(cidx), pt.w.slb, pt.w.poff, sh, &lf, &nu);
        if (wave && (!parted || nc == -2))
            nc = gather_wave<false>(krow, L.ld_scores, cg, kb, w, cidx, uidx, reinterpret_cast<uint32_t*>(cidx),
                                    pt.w.slb, sh, &lf, &nu);
        if (nc >= 0) {
        } else if (cg <= 4 * kSelThreads) nc = gather_body<4>(krow, cg, kb, w, cidx, uidx, sh, &lf, &nu);
        else if (cg <= 8 * kSelThreads) nc = gather_body<8>(krow, cg, kb, w, cidx, uidx, sh, &lf, &nu);
        else if (cg <= 16 * kSelThreads) nc = gather_body<16>(krow, cg, kb, w, cidx, uidx, sh, &lf, &nu);
        else if (cg <= 32 * kSelThreads) nc = gather_body<32>(krow, cg, kb, w, cidx, uidx, sh, &lf, &nu);
        else nc = gather_global(krow, cg, kb, w, cidx, uidx, sh, &lf, &nu);
    }
    if (wave)   // the page table now (no thread reads S's bounds any more; the barrier below orders it)
        for (int i = tid; i <= min(cg >> 6, kPickPages - 1); i += kSelThreads) spg[i] = pages[i];
    const bool all = nc > kCand;
    const int n = all ? cg : nu;   // groups scored exactly: every group, or the uncertain candidates
    if (all && tid < 256) sh.hist[tid] = 0;
    __syncthreads();
    if (!all)   // a sure candidate's key: above every score (the uncertain ones get theirs below)
        for (int i = tid; i < nc; i += kSelThreads)
            if (cidx[i] < 0) csc[i] = ~0u;
    const uint8_t* kgbase = L.pool + (size_t)L.layer * layer_bytes(L.kv8) + layer_kg(L.kv8);
    float* srow = L.scores + (size_t)rs * L.ld_scores;
    // the tests' copy of the candidates (if requested and it fits the upper half of the scratch row)
    uint32_t* list = reinterpret_cast<uint32_t*>(srow) + L.ld_scores / 2;
    const bool keep = L.keep_cand_list && !all && 3 + 2 * nc <= L.ld_scores / 2;
    if (keep && tid == 0) list[0] = (uint32_t)nc, list[1] = __float_as_uint(lf), list[2] = __float_as_uint(w);
    // 4 groups per warp and step, 8 lanes each (lane c reads 16 bytes at 16 (c + 8 m): 128 contiguous bytes per m)
    const int lane = tid & 31, c = lane & 7;
    // a leaf (decode windows, Key16) that closes its group reads that group's key from leaf_kv (README "Leaves")
    const int leaf_g = row.anchor >= 0 && (row.pos & 3) == 3 ? row.pos >> 2 : -1;
    for (int i0 = 4 * (tid >> 5); i0 < n; i0 += 4 * (kSelThreads / 32)) {
        const int i = i0 + (lane >> 3), g = i < n ? (all ? i : cidx[uidx[i]] & 0x7fffffff) : 0;
        const int pg = (g >> 6) < kPickPages ? spg[g >> 6] : pages[g >> 6];
        const float4* kp =
            g == leaf_g ? reinterpret_cast<const float4*>(L.leaf_kv + kLeafKg + (size_t)row.row0 * kIdxDim * 4) + c
                        : reinterpret_cast<const float4*>(kgbase + (size_t)pg * page_bytes(L.kv8) + (size_t)(g & 63) * kIdxDim * 4) + c;
        float4 kk[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) kk[m] = __ldg(kp + 8 * m);
        const float sc = exact_8(sq, kk, c);
        if (c == 0 && i < n) {
            if (all) {
                srow[g] = sc;
                atomicAdd(&sh.hist[__float_as_uint(sc) >> 24], 1u);
            } else {
                csc[uidx[i]] = __float_as_uint(sc);
            }
        }
    }
    __syncthreads();
    if (all) {
        select_row(L, r, rs, cg, sh);
    } else {
        if (keep)
            for (int i = tid; i < nc; i += kSelThreads)
                list[3 + 2 * i] = cidx[i] & 0x7fffffff, list[4 + 2 * i] = csc[i];
        // the sure ones (nc - nu < budget) are selected; the rest is the top ku of the uncertain ones by exact score,
        // ties to the lower group (= the lower position)
        const uint32_t ku = kb - (uint32_t)(nc - nu);
        uint32_t prefix = ~0u, k = kb;
        if (nu <= kSelThreads) {   // few (real text: 60-110): each one's rank among them; the chosen ones become ~0
            const int pos = tid < nu ? uidx[tid] : 0;
            const uint32_t v = tid < nu ? csc[pos] : 0u;
            if (tid < nu) usc[tid] = v;
            __syncthreads();
            uint32_t rank = 0;
            if (tid < nu)
                for (int j = 0; j < nu; ++j) {
                    const uint32_t x = usc[j];
                    rank += x > v || (x == v && j < tid);
                }
            if (tid < nu) csc[pos] = rank < ku ? ~0u : 0u;   // then exactly budget candidates are ~0: emit those
            __syncthreads();
        } else {
            radix_scan([&](int i) { return csc[uidx[i]]; }, nu, ku, 0, false, sh, prefix, k);
        }
        const int per = (nc + kSelThreads - 1) / kSelThreads;   // <= 4
        const int b = min(nc, tid * per), e = min(nc, b + per);
        emit_sel<kCand / kSelThreads>(e - b, prefix, k, [&](int j) { return csc[b + j]; },
                                      [&](int j) { return cidx[b + j] & 0x7fffffff; }, L.sel + (size_t)r * kBudget, sh);
    }
    // The histogram row is scratch of a tile: leave it zero for the next tile (prep zeroes it once per pass).
    __syncthreads();
    if (tid < 256) L.hist[(size_t)rs * 256 + tid] = 0;
}

// A dense prompt row's u from its merged accumulators (all 16 dim tiles of its key/value head j).
__device__ __forceinline__ void store_rows_u(const Layer& L, int r, int j, int lane, const float (&acc)[16][4], float L0,
                                             float L1) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int h = 8 * j + 2 * t + hh;
        const float l = hh ? L1 : L0;
        const float* gate = L.q + (size_t)r * L.ld_q + 512 * h + kDim;
        if (L.q8 || L.w17_q4) {
            float u[16][2];
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                const int d = 16 * m + g;
                u[m][0] = gate_out(acc[m][hh], l, gate[d]);
                u[m][1] = gate_out(acc[m][2 + hh], l, gate[d + 8]);
            }
            if (L.w17_q4) store_u_w17<16>(L, r, h, 0, g, u);
            else store_u_q8<16>(L, r, h, 0, g, u);
            continue;
        }
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const int d = 16 * m + g;
            store_u(L, r, kDim * h + d, gate_out(acc[m][hh], l, gate[d]));
            store_u(L, r, kDim * h + d + 8, gate_out(acc[m][2 + hh], l, gate[d + 8]));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Prompt chunks (A16). Dense rows: CTA (8 consecutive rows, key/value head j), warp w = row 8x + w. The CTA walks the
// chunks of its longest row; K of chunk z + 1 loads while the rows multiply V of chunk z, V of z + 1 while they score
// K of z + 1. Every row keeps its merged result in registers and writes u at the end.
// kv8: the cells come through registers (Stage8, one piece at a time): K of z + 1 is loaded while the rows multiply
// V of z and decoded into sK after that, V of z + 1 is loaded while they score K of z + 1 (2 barriers per chunk).
template <bool KV8>
__global__ void __launch_bounds__(32 * kPromptWarps, 1) prompt_dense_kernel(const Layer L) {
    pdl_trigger();
    extern __shared__ __align__(128) uint8_t dsm[];
    __shared__ int s_T[kPromptWarps], s_S[kPromptWarps];
    __shared__ long long s_off[2][kChunk];
    __shared__ long long s_eo[KV8 ? 2 : 1][kChunk];
    const int j = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int r = kPromptWarps * blockIdx.x + w;
    Row row;
    const bool found = find_row(L.slots, L.max_slots, r, row);
    pdl_wait();
    const bool dense = found && row_dense(row.pos, L.budget);
    if (lane == 0) s_T[w] = dense ? row.pos + 1 : 0, s_S[w] = found ? row.state : -1;
    __syncthreads();
    // The CTA's rows read one slot's cells together. A joint chunk (lever 21) may put rows of several slots into one
    // CTA: one pass per slot, in row order, each over its own rows (a row's chunks and merges are its own either way).
    // The rows of one slot: one pass, the work of before.
    unsigned left = 0;
#pragma unroll
    for (int i = 0; i < kPromptWarps; ++i) left |= s_T[i] > 0 ? 1u << i : 0u;
    while (left) {
        const int state = s_S[__ffs(left) - 1];
        int Tmax = 0;
        unsigned in = 0;
#pragma unroll
        for (int i = 0; i < kPromptWarps; ++i)
            if (((left >> i) & 1u) && s_S[i] == state) Tmax = max(Tmax, s_T[i]), in |= 1u << i;
        left &= ~in;
        const bool mine = (in >> w) & 1u;
        const int T = mine ? s_T[w] : 0;
        const int32_t* pages = L.pages + (size_t)state * L.ld_pages;
        const uint32_t sK = smem_u32(dsm), sV = sK + kChunk * 512;
        const int nch = (Tmax + kChunk - 1) / kChunk;
        auto offsets = [&](int z) {
            const int c0 = z * kChunk;
            if constexpr (KV8)
                cell_offsets8(s_off[z & 1], s_eo[z & 1], L, pages, j, min(kChunk, Tmax - c0), [c0](int s) { return c0 + s; }, tid);
            else cell_offsets(s_off[z & 1], L, pages, j, min(kChunk, Tmax - c0), [c0](int s) { return c0 + s; }, tid);
        };
        offsets(0);
        __syncthreads();
        if constexpr (KV8) {
            constexpr int nthr = 32 * kPromptWarps;
            Stage8<kChunk * 16 / nthr> st;
            issue_rows(st, L, s_off[0], s_eo[0], min(kChunk, Tmax), 0, 0, tid, nthr);
            land_rows(st, sK, 0, tid, nthr);
            issue_rows(st, L, s_off[0], s_eo[0], min(kChunk, Tmax), 1, 0, tid, nthr);
            QFrag f;
            if (mine) load_qfrag(L.qn + ((size_t)r * kHeads + 8 * j) * kDim, lane, f);
            float acc[16][4];
#pragma unroll
            for (int m = 0; m < 16; ++m) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f;
            float M0 = -INFINITY, M1 = -INFINITY, L0 = 0.f, L1 = 0.f;
            for (int z = 0; z < nch; ++z) {
                const int c0 = z * kChunk, n = min(kChunk, T - c0), nn = min(kChunk, Tmax - c0 - kChunk);
                const bool next = z + 1 < nch;
                if (next) offsets(z + 1);
                __syncthreads();   // K of chunk z in sK (and V of z - 1 read by all rows), offsets of z + 1
                uint32_t pf[4][4];
                float m0 = 0.f, m1 = 0.f, l0 = 0.f, l1 = 0.f;
                int nt = 0;
                if (n > 0) nt = warp_softmax(sK, n, f, lane, pf, m0, m1, l0, l1);
                land_rows(st, sV, 0, tid, nthr);   // V of chunk z
                if (next) issue_rows(st, L, s_off[(z + 1) & 1], s_eo[(z + 1) & 1], nn, 0, 0, tid, nthr);
                __syncthreads();   // K read by all rows, V of chunk z in sV
                if (n > 0) {
                    float a0, b0, a1, b1;
                    merge_factors(M0, m0, a0, b0);
                    merge_factors(M1, m1, a1, b1);
                    L0 = merge_one(L0, l0, a0, b0);
                    L1 = merge_one(L1, l1, a1, b1);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float o[8][4];
#pragma unroll
                        for (int m = 0; m < 8; ++m) o[m][0] = o[m][1] = o[m][2] = o[m][3] = 0.f;
                        for (int kb = 0; kb < nt; ++kb)
#pragma unroll
                            for (int m = 0; m < 8; ++m) pv_step(sV, kb, 8 * h + m, pf[kb], lane, o[m]);
#pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            acc[8 * h + m][0] = merge_one(acc[8 * h + m][0], o[m][0], a0, b0);
                            acc[8 * h + m][1] = merge_one(acc[8 * h + m][1], o[m][1], a1, b1);
                            acc[8 * h + m][2] = merge_one(acc[8 * h + m][2], o[m][2], a0, b0);
                            acc[8 * h + m][3] = merge_one(acc[8 * h + m][3], o[m][3], a1, b1);
                        }
                    }
                }
                if (next) {
                    land_rows(st, sK, 0, tid, nthr);   // K of chunk z + 1 (sK is free since the barrier above)
                    issue_rows(st, L, s_off[(z + 1) & 1], s_eo[(z + 1) & 1], nn, 1, 0, tid, nthr);
                }
            }
            if (mine) store_rows_u(L, r, j, lane, acc, L0, L1);
        } else {
            load_cells(sK, L, s_off[0], min(kChunk, Tmax), 0, 0, tid, 32 * kPromptWarps);
            cp_commit();
            load_cells(sV, L, s_off[0], min(kChunk, Tmax), 1, 1, tid, 32 * kPromptWarps);
            cp_commit();
            QFrag f;
            if (mine) load_qfrag(L.qn + ((size_t)r * kHeads + 8 * j) * kDim, lane, f);
            float acc[16][4];
#pragma unroll
            for (int m = 0; m < 16; ++m) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f;
            float M0 = -INFINITY, M1 = -INFINITY, L0 = 0.f, L1 = 0.f;
            for (int z = 0; z < nch; ++z) {
                const int c0 = z * kChunk, n = min(kChunk, T - c0);
                const bool next = z + 1 < nch;
                if (next) offsets(z + 1);
                cp_wait<1>();   // K of chunk z
                __syncthreads();
                uint32_t pf[4][4];
                float m0 = 0.f, m1 = 0.f, l0 = 0.f, l1 = 0.f;
                int nt = 0;
                if (n > 0) nt = warp_softmax(sK, n, f, lane, pf, m0, m1, l0, l1);
                __syncthreads();   // K free
                if (next) {
                    load_cells(sK, L, s_off[(z + 1) & 1], min(kChunk, Tmax - c0 - kChunk), 0, 0, tid, 32 * kPromptWarps);
                    cp_commit();
                    cp_wait<1>();   // V of chunk z
                } else {
                    cp_wait<0>();
                }
                __syncthreads();
                if (n > 0) {
                    float a0, b0, a1, b1;
                    merge_factors(M0, m0, a0, b0);
                    merge_factors(M1, m1, a1, b1);
                    L0 = merge_one(L0, l0, a0, b0);
                    L1 = merge_one(L1, l1, a1, b1);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float o[8][4];
#pragma unroll
                        for (int m = 0; m < 8; ++m) o[m][0] = o[m][1] = o[m][2] = o[m][3] = 0.f;
                        for (int kb = 0; kb < nt; ++kb)
#pragma unroll
                            for (int m = 0; m < 8; ++m) pv_step(sV, kb, 8 * h + m, pf[kb], lane, o[m]);
#pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            acc[8 * h + m][0] = merge_one(acc[8 * h + m][0], o[m][0], a0, b0);
                            acc[8 * h + m][1] = merge_one(acc[8 * h + m][1], o[m][1], a1, b1);
                            acc[8 * h + m][2] = merge_one(acc[8 * h + m][2], o[m][2], a0, b0);
                            acc[8 * h + m][3] = merge_one(acc[8 * h + m][3], o[m][3], a1, b1);
                        }
                    }
                }
                __syncthreads();   // V free
                if (next) {
                    load_cells(sV, L, s_off[(z + 1) & 1], min(kChunk, Tmax - c0 - kChunk), 1, 1, tid, 32 * kPromptWarps);
                    cp_commit();
                }
            }
            if (mine) store_rows_u(L, r, j, lane, acc, L0, L1);
        }
        __syncthreads();   // the next pass reuses the cell buffers and offsets
    }
}

// Rows that select: CTA (row, key/value head j), split layout, chunks in order with the merge in registers (warp w
// keeps dims 64 w .. 64 w + 63). One 32 KB buffer (2 CTAs per SM hide each other's loads; measured 17-20% faster than
// K and V of 64 KB with loads overlapped inside one CTA per SM) of two 16 KB halves A, B streams the pieces of every
// chunk: K dims 0-127 (A), K dims 128-255 (B), V cells 0-31 (A), V cells 32-63 (B). A half is refilled with the next
// piece as soon as every warp has read it, so loads run beside the QK steps and the PV products. The mma chains are
// the same (QK k-steps 0-7 from A, then 8-15 from B; PV tiles in ascending order), so are the bits.
constexpr uint32_t kHalfBytes = kChunk * 256;   // 16 KB

// K dims 128 h .. 128 h + 127 of the chunk cells into a half: [64 cells][256 B], 16-byte pieces swizzled by (cell & 7).
__device__ __forceinline__ void load_k_half(uint32_t dst, const Layer& L, const long long* off, int n, int h, int tid) {
#pragma unroll
    for (int k = 0; k < kChunk * 16 / (32 * kSplitWarps); ++k) {
        const int i = tid + 32 * kSplitWarps * k, s = i >> 4, c = i & 15;
        cp_async16(dst + s * 256 + ((c ^ (s & 7)) << 4), L.pool + off[s] + kLayerK + 256 * h + 16 * c, s < n);
    }
}
// V cells 32 h .. 32 h + 31 into half h of the buffer at sbuf (the chunk's V layout of pv_step).
__device__ __forceinline__ void load_v_half(uint32_t sbuf, const Layer& L, const long long* off, int n, int h, int tid) {
#pragma unroll
    for (int k = 0; k < kChunk / 2 * 32 / (32 * kSplitWarps); ++k) {
        const int i = tid + 32 * kSplitWarps * k, s = 32 * h + (i >> 5), c = i & 31;
        cp_async16(sbuf + swz(s, c), L.pool + off[s] + kLayerV + 16 * c, s < n);
    }
}
// qk_tile's k-steps 8 h .. 8 h + 7 from a K half (load_k_half's layout), into the two accumulator chains.
__device__ __forceinline__ void qk_half(uint32_t sk, int i, const QFrag& f, int lane, int h, float (&ah)[4],
                                        float (&al)[4]) {
    const int sr = 16 * i + (lane & 7) + 8 * ((lane >> 3) & 1), hc = lane >> 4;
    const uint32_t row = sk + sr * 256;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t a[4];
        ldsm_x4(a, row + (((2 * k + hc) ^ (sr & 7)) << 4));
        mma_bf16(ah, a, f.h[8 * h + k][0], f.h[8 * h + k][1]);
        mma_bf16(al, a, f.l[8 * h + k][0], f.l[8 * h + k][1]);
    }
}

// A selecting prompt row's u from warp w's merged accumulators (dims 64 w .. 64 w + 63 of key/value head j).
__device__ __forceinline__ void store_sel_u(const Layer& L, int r, int j, int w, int lane, const float (&acc)[4][4],
                                            float L0, float L1) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int h = 8 * j + 2 * t + hh;
        const float l = hh ? L1 : L0;
        const float* gate = L.q + (size_t)r * L.ld_q + 512 * h + kDim;
        if (L.q8 || L.w17_q4) {
            float u[4][2];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int d = 64 * w + 16 * m + g;
                u[m][0] = gate_out(acc[m][hh], l, gate[d]);
                u[m][1] = gate_out(acc[m][2 + hh], l, gate[d + 8]);
            }
            if (L.w17_q4) store_u_w17<4>(L, r, h, 64 * w, g, u);
            else store_u_q8<4>(L, r, h, 64 * w, g, u);
            continue;
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int d = 64 * w + 16 * m + g;
            store_u(L, r, kDim * h + d, gate_out(acc[m][hh], l, gate[d]));
            store_u(L, r, kDim * h + d + 8, gate_out(acc[m][2 + hh], l, gate[d + 8]));
        }
    }
}

// BF16 pages only: kv8 rows that select run prompt_sel8 (below). Its kv8 form of 2026-12-09 (the same pieces through
// registers, 5 barriers per chunk; NIBBLER_SEL8=old) gave prompt_sel8's bits and was removed 2026-12-22.
__global__ void __launch_bounds__(32 * kSplitWarps) prompt_sel_kernel(const Layer L) {
    pdl_trigger();
    extern __shared__ __align__(128) uint8_t dsm[];
    __shared__ SplitShared sh;
    __shared__ long long s_off[2][kChunk];
    const int r = blockIdx.x, j = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    Row row;
    const bool found = find_row(L.slots, L.max_slots, r, row);
    pdl_wait();
    if (!found || row_dense(row.pos, L.budget)) return;
    const int ncells = row_cells(row.pos, L.budget), cg = (row.pos + 1) >> 2;
    const int nch = (ncells + kChunk - 1) / kChunk;
    const int32_t* pages = L.pages + (size_t)row.state * L.ld_pages;
    const int32_t* sel = L.sel + (size_t)r * kBudget;
    const uint32_t sA = smem_u32(dsm), sB = sA + kHalfBytes;
    auto offsets = [&](int z) {
        const int c0 = z * kChunk;
        auto cell = [&](int s) { return sel_cell(sel, c0 + s, L.budget, cg); };
        cell_offsets(s_off[z & 1], L, pages, j, min(kChunk, ncells - c0), cell, tid);
    };
    offsets(0);
    __syncthreads();
    load_k_half(sA, L, s_off[0], min(kChunk, ncells), 0, tid);
    cp_commit();
    load_k_half(sB, L, s_off[0], min(kChunk, ncells), 1, tid);
    cp_commit();
    QFrag f;
    load_qfrag(L.qn + ((size_t)r * kHeads + 8 * j) * kDim, lane, f);
    float acc[4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f;
    float M0 = -INFINITY, M1 = -INFINITY, L0 = 0.f, L1 = 0.f;
    for (int z = 0; z < nch; ++z) {
        const int c0 = z * kChunk, n = min(kChunk, ncells - c0), nn = min(kChunk, ncells - c0 - kChunk);
        const bool next = z + 1 < nch;
        const int nt = (n + 15) >> 4, t = lane & 3;
        if (next) offsets(z + 1);
        cp_wait<1>();   // K dims 0-127 of chunk z (A)
        __syncthreads();
        float ah[4] = {0.f, 0.f, 0.f, 0.f}, al[4] = {0.f, 0.f, 0.f, 0.f}, s[4];
        if (w < nt) qk_half(sA, w, f, lane, 0, ah, al);
        cp_wait<0>();   // K dims 128-255 (B)
        __syncthreads();   // A read by every warp
        load_v_half(sA, L, s_off[z & 1], n, 0, tid);   // V cells 0-31 -> A
        cp_commit();
        if (w < nt) {
            qk_half(sB, w, f, lane, 1, ah, al);
#pragma unroll
            for (int e = 0; e < 4; ++e) s[e] = __fmul_rn(__fadd_rn(ah[e], al[e]), 0.0625f);
            float a0 = -INFINITY, a1 = -INFINITY;
            tile_max(s, w, n, lane, a0, a1);
            a0 = max_over_g(a0), a1 = max_over_g(a1);
            if (lane < 4) sh.mx[w][2 * t] = a0, sh.mx[w][2 * t + 1] = a1;
        }
        __syncthreads();   // B read, maxima in
        load_v_half(sA, L, s_off[z & 1], n, 1, tid);   // V cells 32-63 -> B
        cp_commit();
        float o[4][4], m0, m1, l0, l1;
        m0 = sh.mx[0][2 * t], m1 = sh.mx[0][2 * t + 1];
        for (int i = 1; i < nt; ++i) m0 = fmaxf(m0, sh.mx[i][2 * t]), m1 = fmaxf(m1, sh.mx[i][2 * t + 1]);
        if (w < nt) {
            float y0, y1;
            uint32_t p[4];
            tile_exp(s, w, n, lane, m0, m1, y0, y1, p);
            if (lane < 4) sh.y[w][2 * t] = y0, sh.y[w][2 * t + 1] = y1;
#pragma unroll
            for (int k = 0; k < 4; ++k) sh.pf[w][k][lane] = p[k];
        }
        cp_wait<1>();   // V cells 0-31 (A)
        __syncthreads();   // and the P fragments
        l0 = sh.y[0][2 * t], l1 = sh.y[0][2 * t + 1];
        for (int i = 1; i < nt; ++i) l0 = __fadd_rn(l0, sh.y[i][2 * t]), l1 = __fadd_rn(l1, sh.y[i][2 * t + 1]);
#pragma unroll
        for (int m = 0; m < 4; ++m) o[m][0] = o[m][1] = o[m][2] = o[m][3] = 0.f;
        auto pv = [&](int kb) {
            uint32_t p[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) p[k] = sh.pf[kb][k][lane];
#pragma unroll
            for (int m = 0; m < 4; ++m) pv_step(sA, kb, 4 * w + m, p, lane, o[m]);
        };
        for (int kb = 0; kb < min(nt, 2); ++kb) pv(kb);
        cp_wait<0>();   // V cells 32-63 (B)
        __syncthreads();   // A read by every warp
        if (next) load_k_half(sA, L, s_off[(z + 1) & 1], nn, 0, tid);
        cp_commit();
        for (int kb = 2; kb < nt; ++kb) pv(kb);
        float a0, b0, a1, b1;
        merge_factors(M0, m0, a0, b0);
        merge_factors(M1, m1, a1, b1);
        L0 = merge_one(L0, l0, a0, b0);
        L1 = merge_one(L1, l1, a1, b1);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            acc[m][0] = merge_one(acc[m][0], o[m][0], a0, b0);
            acc[m][1] = merge_one(acc[m][1], o[m][1], a1, b1);
            acc[m][2] = merge_one(acc[m][2], o[m][2], a0, b0);
            acc[m][3] = merge_one(acc[m][3], o[m][3], a1, b1);
        }
        __syncthreads();   // B and the exchange buffers free
        if (next) load_k_half(sB, L, s_off[(z + 1) & 1], nn, 1, tid);
        cp_commit();
    }
    store_sel_u(L, r, j, w, lane, acc, L0, L1);
}

// ---------------------------------------------------------------------------------------------------------------
// kv8 rows that select, rebuilt (prompt_sel8, 2026-12-16). The arithmetic of prompt_sel and of attend's kv8 path: the
// same 64-cell chunks in the row's order, the same QK chains (k-steps 0..15 ascending, q hi and lo), softmax, PV
// chains (tiles ascending, P hi then lo) and merge, on the same decoded values, so the same bits as the decode path.
// What changed against the kv8 prompt_sel of 2026-12-09 (removed 2026-12-22) is how the cells reach the mma:
// - Warp w only ever reads its own K tile (cells 16 w .. 16 w + 15, all dims) and its own V slice (dims 64 w .. 64 w
//   + 63 = V exponent group w, all 64 cells). So each warp streams its own four pieces per chunk (K dims 0-127, K dims
//   128-255, V cells 0-31, V cells 32-63; 2 KB of codes each; the chunk's exponent words once per CTA, v3 below), as
//   stored, by cp.async through a private ring of 3 slots, two pieces ahead, synced by cp.async.wait_group and
//   __syncwarp. No register staging, no bf16 copy; the only CTA barriers are the softmax's two per chunk (was 5).
// - Each lane decodes exactly the values of its own mma A fragments, once, from the codes in shared memory: PRMT to
//   the f32 2^23 + b, one exact FFMA (kv8_decode16's), and the two bf16 halves joined by a PRMT of the upper halves
//   instead of a conversion (the values are exact bf16, so that is RN).
// - PV's mma rows are dims 64 w + 8 g + 2 jj (row g) and that + 1 (row g + 8) instead of 16 m + g and + 8: a lane's
//   8 dims of a cell are then 8 adjacent bytes (one 64-bit load per cell). An mma output depends only on its own row,
//   column and accumulator (lab/mma), so which dims share an mma changes no bit; the epilogue stores them where they
//   belong.
// - 33.5 KB of shared memory and at most 168 registers (q stays in registers): 3 CTAs, 12 warps per SM (was 8).
// A16 (Layer::a16, the engine's prompt_a16; docs/research/basalt-0.8-attention.md R2): q rounded once to bf16 and P
// once to bf16 (the eager reference's own precision) instead of hi + lo pairs, so one mma per k-step for QK and for
// PV; the softmax in the log2 domain, log2(e) / 16 folded into the score scale, ex2.approx instead of expf (chunk
// exponents and merge factors alike). Same pieces, chunks, tiles and merge order. Not the bits of attend / the
// windows: prompt chunks only, by design.
constexpr int kSel8Ctas = 3;                                   // CTAs per SM the kernel is built for (registers)
constexpr uint32_t kSel8Codes = 2048;                           // codes of one piece

// ---- A16 pieces (prompt_sel8_kernel<true>) ----
constexpr float kLog2eScale = 0.0625f * 1.44269504088896341f;   // 1/sqrt(256) x log2(e), rounded once to f32
__device__ __forceinline__ float ex2a(float x) {   // 2^x, MUFU (ex2.approx: about 2 ulp), -inf -> +0
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
// q of one row and key/value head j as single bf16 B fragments (load_qfrag's layout, hi only).
struct QFrag16 {
    uint32_t h[16][2];
};
__device__ __forceinline__ void load_qfrag16(const float* q8, int lane, QFrag16& f) {
    const float* p = q8 + (lane >> 2) * kDim + 2 * (lane & 3);
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        const float2 a = *reinterpret_cast<const float2*>(p + 16 * kk);
        const float2 b = *reinterpret_cast<const float2*>(p + 16 * kk + 8);
        f.h[kk][0] = pack_bf16(a.x, a.y);
        f.h[kk][1] = pack_bf16(b.x, b.y);
    }
}
// tile_exp in the log2 domain (s, m0, m1 already times log2 e): e = 2^(s - m), P as one bf16 fragment pair.
__device__ __forceinline__ void tile_exp16(const float (&s)[4], int i, int n, int lane, float m0, float m1, float& y0,
                                           float& y1, uint32_t& p0, uint32_t& p1) {
    const int c = 16 * i + (lane >> 2);
    const bool v0 = c < n, v1 = c + 8 < n;
    const float e0 = v0 ? ex2a(__fsub_rn(s[0], m0)) : 0.f, e1 = v0 ? ex2a(__fsub_rn(s[1], m1)) : 0.f;
    const float e2 = v1 ? ex2a(__fsub_rn(s[2], m0)) : 0.f, e3 = v1 ? ex2a(__fsub_rn(s[3], m1)) : 0.f;
    y0 = __fadd_rn(e0, e2);
    y1 = __fadd_rn(e1, e3);
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
        y0 = __fadd_rn(y0, __shfl_xor_sync(kFull, y0, o));
        y1 = __fadd_rn(y1, __shfl_xor_sync(kFull, y1, o));
    }
    p0 = mov_t(pack_bf16(e0, e1));   // -> head g: cells 2t, 2t + 1
    p1 = mov_t(pack_bf16(e2, e3));   //            cells 2t + 8, 2t + 9
}
__device__ __forceinline__ void merge_factors16(float& M, float mz, float& a, float& b) {   // log2 domain
    const float Mn = fmaxf(M, mz);
    a = ex2a(__fsub_rn(M, Mn));
    b = ex2a(__fsub_rn(mz, Mn));
    M = Mn;
}

__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ uint32_t ld_sh32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint2 ld_sh64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ int ld_sh8(const uint8_t* p) { return *reinterpret_cast<const signed char*>(p); }

// The decode of kv8_decode16 for one value: byte (selector 0x7540 + k picks byte k of w) -> f32 2^23 + b ->
// (2^23 + b) s + c with c = -(2^23 + 128) s, exact. M = the magic word 0x4B000000, held in a register by the caller
// (prompt_sel8_kernel), so that PRMT takes its selector as an immediate.
__device__ __forceinline__ float dec8(uint32_t w, uint32_t sel, uint32_t M, float s, float c) {
    return __fmaf_rn(__uint_as_float(__byte_perm(w, M, sel)), s, c);
}
// Byte k (0..7, a constant after unrolling) of 8 codes.
__device__ __forceinline__ float dec8b(const uint2& v, int k, uint32_t M, float s, float c) {
    return dec8(k < 4 ? v.x : v.y, 0x7540u + (uint32_t)(k & 3), M, s, c);
}
// Two values that are exact bf16 (held as f32) into one bf16x2, lo in the low half: their upper halves. The same
// bits as pack_bf16 (RN of an exact value).
__device__ __forceinline__ uint32_t pack_hi(float lo, float hi) {
    return __byte_perm(__float_as_uint(lo), __float_as_uint(hi), 0x7632u);
}
// The scale pair of a group: s = 2^e, c = -(2^23 + 128) s; cells past the row get s = 0 (their codes are zero-filled
// bytes): fma(f, 0, -0) = +0, the value the other kv8 paths give them.
__device__ __forceinline__ void kv8_scale(int e, bool ok, float& s, float& c) {
    s = ok ? pow2f(e) : 0.f;
    c = __fmul_rn(-8388736.f, s);
}

// A selecting row's u from prompt_sel8's accumulators: warp w's rows are dims 64 w + 8 g + 2 jj (acc[jj][hh]) and
// + 1 (acc[jj][2 + hh]), heads 8 j + 2 t + hh. A lane thus holds 8 adjacent dims d0 .. d0 + 7 (d0 = 64 w + 8 g) of each
// of its two heads: their gates come as two 16-byte loads and u goes out as one 16-byte store (out16) or two (f32),
// instead of one 2- or 4-byte access per value 32 bytes apart (8 requests per sector; 2026-12-16). The values and
// their roundings are store_u's. Alignment: d0 is a multiple of 8, and every caller's ld_q, ld_out and ld_out16 is a
// multiple of 8 (12,352 / 8,192 / 9,856 and 4,096) on buffers aligned to 256 bytes.
__device__ __forceinline__ void store_sel8_u(const Layer& L, int r, int j, int w, int lane, const float (&acc)[4][4],
                                             float L0, float L1) {
    const int g = lane >> 2, t = lane & 3, d0 = 64 * w + 8 * g;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int h = 8 * j + 2 * t + hh;
        const float l = hh ? L1 : L0;
        const float4* gp = reinterpret_cast<const float4*>(L.q + (size_t)r * L.ld_q + 512 * h + kDim + d0);
        const float4 ga = gp[0], gb = gp[1];
        const float gv[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
        float u[8];
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            u[2 * jj] = gate_out(acc[jj][hh], l, gv[2 * jj]);
            u[2 * jj + 1] = gate_out(acc[jj][2 + hh], l, gv[2 * jj + 1]);
        }
        const size_t c = (size_t)kDim * h + d0;
        if (L.w17_q4) {
            // KV8 selected attention already owns eight consecutive elements per lane.
            float am = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                u[i] = __bfloat162float(__float2bfloat16_rn(u[i]));
                am = fmaxf(am, fabsf(u[i]));
            }
            am = fmaxf(am, __shfl_xor_sync(kFull, am, 4));
            uint8_t sc;
            const float inv = kern::w17::inverse_scale(am, sc);
            uint32_t q = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                q |= kern::w17::e2m1_pair_away(u[2 * i] * inv, u[2 * i + 1] * inv) << (8 * i);
            const size_t off = (c >> 6) * L.w17_mpad + r;
            reinterpret_cast<uint32_t*>(L.w17_q4)[off * 8 + g] = q;
            if (!(g & 1)) L.w17_s4[off * 4 + (g >> 1)] = sc;
        } else if (L.q8) {   // W8A8 o_proj: codes and scales of store_u's bf16 values (q8g.cuh); a group is lanes g 0-3 or 4-7 of one t
            namespace q8g = kern::q8g;
            uint32_t p[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                p[i] = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(u[2 * i])) |
                       (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(u[2 * i + 1])) << 16;
            float a = fmaxf(q8g::amax4(p[0], p[1]), q8g::amax4(p[2], p[3]));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
            const float sc = q8g::scale(a);
            if ((g & 3) == 0) L.qs8[(size_t)r * (kOut / 32) + (c >> 5)] = sc;
            const q8g::Coder cd(sc);
            *reinterpret_cast<uint2*>(L.q8 + (size_t)r * L.ld_q8 + q8g::byte_of((int)c)) =
                make_uint2(q8g::codes4(cd, p[0], p[1]), q8g::codes4(cd, p[2], p[3]));
        } else if (L.out16) {
            uint32_t p[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t lo, hi;
                if (L.out16_h) {   // f16(bf16(u)), as store_u
                    lo = __half_as_ushort(__float2half_rn(__bfloat162float(__float2bfloat16_rn(u[2 * i]))));
                    hi = __half_as_ushort(__float2half_rn(__bfloat162float(__float2bfloat16_rn(u[2 * i + 1]))));
                } else {
                    lo = __bfloat16_as_ushort(__float2bfloat16_rn(u[2 * i]));
                    hi = __bfloat16_as_ushort(__float2bfloat16_rn(u[2 * i + 1]));
                }
                p[i] = lo | (hi << 16);
            }
            *reinterpret_cast<uint4*>(L.out16 + (size_t)r * L.ld_out16 + c) = make_uint4(p[0], p[1], p[2], p[3]);
        } else {
            float4* op = reinterpret_cast<float4*>(L.out + (size_t)r * L.ld_out + c);
            op[0] = make_float4(u[0], u[1], u[2], u[3]);
            op[1] = make_float4(u[4], u[5], u[6], u[7]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// prompt_sel8 v3 (2026-12-21, docs/LEVERS.md 31): the arithmetic, pieces, ring, chunks and merge order of the form of
// 2026-12-16 (v1, removed 2026-12-22) unchanged (the same bits), with what ncu showed v1 waiting on or spending issue
// slots for (tsel 32768, A16):
// - The decode's magic word 0x4B000000 sits in a register (M), so PRMT takes its byte selector as an immediate. With
//   both constant ptxas put the selector in a register that the PRMT result then overwrote, one MOV per decoded V
//   value: ~10 % of v1's instructions were MOVs.
// - The cells' positions and page entries are loaded a whole chunk before they are used, by every warp for its own 16
//   cells. In v1 threads 0..63 loaded a selection entry and used it at once (the kernel's largest long-scoreboard
//   stall), and warps 0 and 1 arrived late at the softmax barrier with it (its largest barrier stall).
// - A piece's cell offsets are read from shared memory before its copies are issued, not one by one between them.
// - The exponent words of a chunk are copied once per CTA (warp w: its 16 cells' K and V words, one 4-byte copy per
//   lane, with K piece A) into s.ex, not with every piece (v1: the K words with both K pieces, the V words by all four
//   warps): 64 fewer copy requests per chunk and CTA. QK reads its K words there (its own warp's cells: the warp's
//   own wait suffices), PV its V words (after the softmax barrier).
constexpr uint32_t kSel8Warp = 3 * kSel8Codes;                   // a warp's ring: 3 slots of codes, 6,144 B
constexpr size_t kSel8Smem = (size_t)kSplitWarps * kSel8Warp;    // 24,576 B dynamic

struct Sel8Shared {
    float mx[kSplitWarps][8];
    float y[kSplitWarps][8];
    uint4 pf[kSplitWarps][32];   // tile w's P fragments, lane by lane (one 16-byte load per tile in PV; A16: .x, .y)
    long long off[3][kChunk];    // chunk z's cell offsets (K codes) in off[z % 3]
    long long eo[3][kChunk];     // and of the cells' K exponent words
    uint32_t ex[3][2][kChunk];   // chunk z's K and V exponent words in ex[z % 3]
};

// QK k-steps 8 H .. 8 H + 7 of the warp's tile from its K piece at sp ([16 cells][128 B], 16-byte pieces swizzled
// by (cell & 7)) and the K exponent words at ke (the chunk's s.ex[.][0]): the A fragments of qk_half (rows g, g + 8;
// dims 16 kk + 2 t, + 1 in a[0], a[1] and + 8 in a[2], a[3]), decoded from the lane's own bytes, into the same two
// chains. selA, selB pick bytes 2 (t & 1) and + 1 of a word; M the magic word (dec8).
// A16 (QF = QFrag16): one chain, ah only.
template <int H, bool A16, class QF>
__device__ __forceinline__ void qk8(const uint8_t* sp, const uint8_t* ke, const QF& f, int w, int n, int lane,
                                    uint32_t M, uint32_t selA, uint32_t selB, float (&ah)[4], float (&al)[4]) {
    const int g = lane >> 2, t = lane & 3;
    float sa[2], ca[2], sb[2], cb[2];   // rows g, g + 8: groups 2 H, 2 H + 1
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        kv8_scale(ld_sh8(ke + 4 * (16 * w + g) + 2 * H + u), 16 * w + g < n, sa[u], ca[u]);
        kv8_scale(ld_sh8(ke + 4 * (16 * w + g + 8) + 2 * H + u), 16 * w + g + 8 < n, sb[u], cb[u]);
    }
    const uint8_t* rp = sp + g * 128 + 4 * (t >> 1);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int o = (k ^ g) << 4, u = k >> 2;
        const uint32_t x0 = ld_sh32(rp + o), x2 = ld_sh32(rp + o + 8);
        const uint32_t y0 = ld_sh32(rp + 1024 + o), y2 = ld_sh32(rp + 1024 + o + 8);
        uint32_t a[4];
        a[0] = pack_hi(dec8(x0, selA, M, sa[u], ca[u]), dec8(x0, selB, M, sa[u], ca[u]));
        a[1] = pack_hi(dec8(y0, selA, M, sb[u], cb[u]), dec8(y0, selB, M, sb[u], cb[u]));
        a[2] = pack_hi(dec8(x2, selA, M, sa[u], ca[u]), dec8(x2, selB, M, sa[u], ca[u]));
        a[3] = pack_hi(dec8(y2, selA, M, sb[u], cb[u]), dec8(y2, selB, M, sb[u], cb[u]));
        mma_bf16(ah, a, f.h[8 * H + k][0], f.h[8 * H + k][1]);
        if constexpr (!A16) mma_bf16(al, a, f.l[8 * H + k][0], f.l[8 * H + k][1]);
    }
}

// PV of chunk tile KB from the warp's V piece at sp ([32 cells][64 B]: cell cl at 64 (cl ^ ((cl >> 1) & 1))) and the
// V exponent words at ve (the chunk's s.ex[.][1], indexed by the chunk's cell): o[jj] += V^T P over cells 16 KB ..
// 16 KB + 15 for the mma rows dims 64 w + 8 g + 2 jj (row g) and + 1 (row g + 8). The lane's cells 2 t, 2 t + 1,
// 2 t + 8, 2 t + 9 of the tile, one 8-byte load each (dims 64 w + 8 g .. + 7: byte 2 jj is row g's dim, 2 jj + 1 row
// g + 8's).
// A16: P in pp.x, pp.y only, one mma per jj.
template <int KB, bool A16>
__device__ __forceinline__ void pv8(const uint8_t* sp, const uint8_t* ve, const uint4& pp, int w, int n, int lane,
                                    uint32_t M, float (&o)[4][4]) {
    const int g = lane >> 2, t = lane & 3;
    uint2 v[4];
    float s[4], c[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = (i & 1) + 8 * (i >> 1), cl = 16 * (KB & 1) + 2 * t + d, cz = 16 * KB + 2 * t + d;
        v[i] = ld_sh64(sp + 64 * (cl ^ ((cl >> 1) & 1)) + 8 * g);
        kv8_scale(ld_sh8(ve + 4 * cz + w), cz < n, s[i], c[i]);
    }
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
        uint32_t a[4];
        a[0] = pack_hi(dec8b(v[0], 2 * jj, M, s[0], c[0]), dec8b(v[1], 2 * jj, M, s[1], c[1]));
        a[1] = pack_hi(dec8b(v[0], 2 * jj + 1, M, s[0], c[0]), dec8b(v[1], 2 * jj + 1, M, s[1], c[1]));
        a[2] = pack_hi(dec8b(v[2], 2 * jj, M, s[2], c[2]), dec8b(v[3], 2 * jj, M, s[3], c[3]));
        a[3] = pack_hi(dec8b(v[2], 2 * jj + 1, M, s[2], c[2]), dec8b(v[3], 2 * jj + 1, M, s[3], c[3]));
        mma_bf16(o[jj], a, pp.x, pp.y);
        if constexpr (!A16) mma_bf16(o[jj], a, pp.z, pp.w);
    }
}

// Pieces: 4 z + k (k 0, 1: K dims 128 k .. of the warp's tile; 2, 3: V of cells 32 (k - 2) ..) lives in slot
// (z + k) % 3 of the warp's ring and is loaded when the piece 3 before it has been read, so two are always in flight.
// Cell c of a chunk belongs to warp c / 16: lanes l and l + 16 of that warp hold its selection entry and page entry
// ahead of time; lanes 0..15 write its offsets into s.off / s.eo two chunks ahead (chunk z + 2 during chunk z, after
// QK, before the softmax barrier): the first piece that needs them (KA(z + 2)) is loaded after QK of chunk z + 1.
template <bool A16>
__global__ void __launch_bounds__(32 * kSplitWarps, kSel8Ctas) prompt_sel8_kernel(const Layer L) {
    pdl_trigger();
    extern __shared__ __align__(128) uint8_t dsm[];
    __shared__ Sel8Shared sh;
    const int r = blockIdx.x, j = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, t = lane & 3;
    Row row;
    const bool found = find_row(L.slots, L.max_slots, r, row);
    pdl_wait();
    if (!found || row_dense(row.pos, L.budget)) return;
    const int ncells = row_cells(row.pos, L.budget), cg = (row.pos + 1) >> 2;
    const int nch = (ncells + kChunk - 1) / kChunk;
    const int32_t* pages = L.pages + (size_t)row.state * L.ld_pages;
    const int32_t* sel = L.sel + (size_t)r * kBudget;
    // A runtime value (L.layer < 256) so that ptxas keeps the decode's magic word in a register (see above).
    const uint32_t M = 0x4B000000u + ((uint32_t)L.layer >> 8);
    const int cw = 16 * w + (lane & 15);   // this lane's cell of every chunk (lanes l and l + 16 alike)
    // the cell's index in chunk zz's row order (cells past the row: the chunk's cell 0, a valid address)
    auto cell_ci = [&](int zz) {
        const int c0 = zz * kChunk, nn = min(kChunk, ncells - c0);
        return c0 + (cw < nn ? cw : 0);
    };
    auto cell_group = [&](int ci) { return ci < kGroup * L.budget ? sel[ci >> 2] : cg; };   // sel_cell's group
    auto put_offsets = [&](int b, int p, int page) {   // as cell_offsets8 (no leaves in prompt chunks)
        const long long base = (long long)page * (long long)kPageBytes8 + (long long)L.layer * (long long)kLayerBytes8;
        const long long ci = (long long)j * kPageTokens + (p & (kPageTokens - 1));
        sh.off[b][cw] = base + ci * (long long)kCell8;
        sh.eo[b][cw] = base + (long long)kLayerKe8 + ci * kKv8Exps;
    };
    // ahead of chunk z: p2 the position of the cell in chunk z + 2 and pg2 its page entry, g3 its group in chunk z + 3
    int p2 = 0, pg2 = 0, g3 = 0;
    {
        int ci = cell_ci(0), p = kGroup * cell_group(ci) + (ci & 3);
        if (lane < 16) put_offsets(0, p, pages[p >> 8]);
        if (nch > 1) {
            ci = cell_ci(1), p = kGroup * cell_group(ci) + (ci & 3);
            if (lane < 16) put_offsets(1, p, pages[p >> 8]);
        }
        if (nch > 2) {
            ci = cell_ci(2), p2 = kGroup * cell_group(ci) + (ci & 3);
            pg2 = pages[p2 >> 8];
        }
        if (nch > 3) g3 = cell_group(cell_ci(3));
    }
    __syncthreads();
    const uint32_t ring = smem_u32(dsm) + w * kSel8Warp;
    const uint8_t* ringp = dsm + w * kSel8Warp;
    auto issue = [&](int zz, int k, int b, int slot) {   // piece 4 zz + k (offsets, exponent words in buffer b)
        if (zz < nch) {
            const int nn = min(kChunk, ncells - zz * kChunk);
            const uint32_t dst = ring + slot * kSel8Codes;
            if (k < 2) {
                long long o[4];
#pragma unroll
                for (int i0 = 0; i0 < 4; ++i0) o[i0] = sh.off[b][16 * w + (lane >> 3) + 4 * i0];
#pragma unroll
                for (int i0 = 0; i0 < 4; ++i0) {
                    const int rl = (lane >> 3) + 4 * i0, cc = lane & 7;
                    cp_async16(dst + rl * 128 + ((cc ^ (rl & 7)) << 4), L.pool + o[i0] + 128 * k + 16 * cc, 16 * w + rl < nn);
                }
                if (k == 0)   // the exponent words of the warp's cells: K (lanes 0..15), V (16..31)
                    cp_async4(smem_u32(&sh.ex[b][lane >> 4][cw]),
                              L.pool + sh.eo[b][cw] + (lane >> 4 ? (long long)(kLayerVe8 - kLayerKe8) : 0ll), cw < nn);
            } else {
                long long o[4];
#pragma unroll
                for (int i0 = 0; i0 < 4; ++i0) o[i0] = sh.off[b][32 * (k - 2) + (lane >> 2) + 8 * i0];
#pragma unroll
                for (int i0 = 0; i0 < 4; ++i0) {
                    const int cl = (lane >> 2) + 8 * i0, c = lane & 3;
                    cp_async16(dst + 64 * (cl ^ ((cl >> 1) & 1)) + 16 * c, L.pool + o[i0] + kLayerV8 + 64 * w + 16 * c,
                               32 * (k - 2) + cl < nn);
                }
            }
        }
        cp_commit();   // a group per piece, empty ones too: wait_group<2> below always means "this piece"
    };
    auto arrive = [] {   // the oldest piece in flight is in its slot, for every lane of the warp
        cp_wait<2>();
        __syncwarp();
    };
    std::conditional_t<A16, QFrag16, QFrag> f;
    if constexpr (A16) load_qfrag16(L.qn + ((size_t)r * kHeads + 8 * j) * kDim, lane, f);
    else load_qfrag(L.qn + ((size_t)r * kHeads + 8 * j) * kDim, lane, f);
    const uint32_t selA = 0x7540u + 2 * (t & 1), selB = selA + 1;
    issue(0, 0, 0, 0);
    issue(0, 1, 0, 1);
    issue(0, 2, 0, 2);
    float acc[4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f;
    float M0 = -INFINITY, M1 = -INFINITY, L0 = 0.f, L1 = 0.f;
    for (int z = 0, z0 = 0; z < nch; ++z, z0 = z0 == 2 ? 0 : z0 + 1) {
        const int z1 = z0 == 2 ? 0 : z0 + 1, z2 = z1 == 2 ? 0 : z1 + 1;   // z % 3, (z + 1) % 3, (z + 2) % 3
        const int c0 = z * kChunk, n = min(kChunk, ncells - c0), nt = (n + 15) >> 4;
        const uint8_t* ex = reinterpret_cast<const uint8_t*>(&sh.ex[z0][0][0]);
        float ah[4] = {0.f, 0.f, 0.f, 0.f}, al[4] = {0.f, 0.f, 0.f, 0.f}, s[4];
        arrive();   // KA(z) and the exponent words of the warp's cells, slot z % 3
        if (w < nt) qk8<0, A16>(ringp + z0 * kSel8Codes, ex, f, w, n, lane, M, selA, selB, ah, al);
        __syncwarp();
        issue(z, 3, z0, z0);   // VB(z)
        arrive();   // KB(z), slot (z + 1) % 3
        if (w < nt) qk8<1, A16>(ringp + z1 * kSel8Codes, ex, f, w, n, lane, M, selA, selB, ah, al);
        __syncwarp();
        issue(z + 1, 0, z1, z1);   // KA(z + 1) with its exponent words
        if (z + 2 < nch) {   // offsets of chunk z + 2 (page entry loaded during chunk z - 1)
            if (lane < 16) put_offsets(z2, p2, pg2);
            p2 = 0;
            if (z + 3 < nch) {   // chunk z + 3: position from the group loaded during chunk z - 1, page entry load
                p2 = kGroup * g3 + (cell_ci(z + 3) & 3);
                pg2 = pages[p2 >> 8];
            }
            if (z + 4 < nch) g3 = cell_group(cell_ci(z + 4));
        }
        const int t2 = 2 * t;
        if (w < nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e)
                s[e] = A16 ? __fmul_rn(ah[e], kLog2eScale) : __fmul_rn(__fadd_rn(ah[e], al[e]), 0.0625f);
            float a0 = -INFINITY, a1 = -INFINITY;
            tile_max(s, w, n, lane, a0, a1);
            a0 = max_over_g(a0), a1 = max_over_g(a1);
            if (lane < 4) sh.mx[w][t2] = a0, sh.mx[w][t2 + 1] = a1;
        }
        __syncthreads();   // maxima in; offsets of chunk z + 2 in; V exponent words of chunk z in
        float o[4][4], m0, m1, l0, l1;
        m0 = sh.mx[0][t2], m1 = sh.mx[0][t2 + 1];
        for (int i = 1; i < nt; ++i) m0 = fmaxf(m0, sh.mx[i][t2]), m1 = fmaxf(m1, sh.mx[i][t2 + 1]);
        if (w < nt) {
            float y0, y1;
            if constexpr (A16) {
                uint2 p;
                tile_exp16(s, w, n, lane, m0, m1, y0, y1, p.x, p.y);
                reinterpret_cast<uint2*>(&sh.pf[w][0])[lane] = p;
            } else {
                uint32_t p[4];
                tile_exp(s, w, n, lane, m0, m1, y0, y1, p);
                sh.pf[w][lane] = make_uint4(p[0], p[1], p[2], p[3]);
            }
            if (lane < 4) sh.y[w][t2] = y0, sh.y[w][t2 + 1] = y1;
        }
        __syncthreads();   // tile sums and P fragments in
        l0 = sh.y[0][t2], l1 = sh.y[0][t2 + 1];
        for (int i = 1; i < nt; ++i) l0 = __fadd_rn(l0, sh.y[i][t2]), l1 = __fadd_rn(l1, sh.y[i][t2 + 1]);
#pragma unroll
        for (int m = 0; m < 4; ++m) o[m][0] = o[m][1] = o[m][2] = o[m][3] = 0.f;
        auto pfrag = [&](int kb) {
            if constexpr (A16) {
                const uint2 p = reinterpret_cast<const uint2*>(&sh.pf[kb][0])[lane];
                return make_uint4(p.x, p.y, 0u, 0u);
            } else {
                return sh.pf[kb][lane];
            }
        };
        const uint8_t* ve = ex + kChunk * 4;
        arrive();   // VA(z), slot (z + 2) % 3
        {
            const uint8_t* sp = ringp + z2 * kSel8Codes;
            pv8<0, A16>(sp, ve, pfrag(0), w, n, lane, M, o);
            if (nt > 1) pv8<1, A16>(sp, ve, pfrag(1), w, n, lane, M, o);
        }
        __syncwarp();
        issue(z + 1, 1, z1, z2);   // KB(z + 1)
        arrive();   // VB(z), slot z % 3
        {
            const uint8_t* sp = ringp + z0 * kSel8Codes;
            if (nt > 2) pv8<2, A16>(sp, ve, pfrag(2), w, n, lane, M, o);
            if (nt > 3) pv8<3, A16>(sp, ve, pfrag(3), w, n, lane, M, o);
        }
        __syncwarp();
        issue(z + 1, 2, z1, z0);   // VA(z + 1)
        float a0, b0, a1, b1;
        if constexpr (A16) {
            merge_factors16(M0, m0, a0, b0);
            merge_factors16(M1, m1, a1, b1);
        } else {
            merge_factors(M0, m0, a0, b0);
            merge_factors(M1, m1, a1, b1);
        }
        L0 = merge_one(L0, l0, a0, b0);
        L1 = merge_one(L1, l1, a1, b1);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            acc[m][0] = merge_one(acc[m][0], o[m][0], a0, b0);
            acc[m][1] = merge_one(acc[m][1], o[m][1], a1, b1);
            acc[m][2] = merge_one(acc[m][2], o[m][2], a0, b0);
            acc[m][3] = merge_one(acc[m][3], o[m][3], a1, b1);
        }
    }
    store_sel8_u(L, r, j, w, lane, acc, L0, L1);
}

// ---------------------------------------------------------------------------------------------------------------
// commit: CTA (slot, layer). TAIL entry q mod 4 <- rwin row of position q for the kept positions q >= pos0 of the
// new open group; entries of positions < pos0 are already right (same group, same entry).
__global__ void __launch_bounds__(kIdxDim) commit_kernel(const Commit C) {
    pdl_trigger();
    // row0, nrows, pos0, state come from the host before the launch: read before the wait (Slot contract). keep may
    // be written by accept earlier in the same graph: read only after the wait.
    const Slot* sp = C.slots + blockIdx.x;
    const int row0 = sp->row0, nrows = sp->nrows, n = sp->pos0, state = sp->state;
    const int layer = blockIdx.y, d = threadIdx.x;
    pdl_wait();
    if (nrows <= 0) return;
    const int n2 = n + sp->keep, take = sp->take - 1;   // take: the kept leaf's window row (position n + 1)
    float* tail = C.tail + (size_t)state * kTailFloats + (size_t)layer * 4 * kIdxDim;
    const float* rw = C.rwin + (size_t)layer * C.rwin_layer_stride;
    for (int q = max(n, n2 & ~3); q < n2; ++q)
        tail[(size_t)(q & 3) * kIdxDim + d] = rw[(size_t)(q == n + 1 && take >= 0 ? take : row0 + q - n) * kIdxDim + d];
    if (take < 0 || n2 < n + 2) return;
    // the kept leaf's K, V cells and (if it closes its group) group key into the pool at n + 1
    const int p = n + 1;
    if (C.ikey16 && (p & 3) == 3) {   // Key16: the leaf's copy (window row take) into its page's block
        const uint8_t* src = C.ikey16 + (size_t)C.ikey16_leaf * kK16Page + (size_t)layer * kK16Layer;
        uint8_t* dst = C.ikey16 + (size_t)C.pages[(size_t)state * C.ld_pages + (p >> 8)] * kK16Page + (size_t)layer * kK16Layer;
        const int gs = (p >> 2) & 63;
        if (d < 64)
            reinterpret_cast<uint32_t*>(dst + (size_t)gs * 256)[d] = __ldcg(reinterpret_cast<const uint32_t*>(src + (size_t)take * 256) + d);
        else if (d < 66)
            reinterpret_cast<float*>(dst + kK16Norms + (size_t)gs * 8)[d - 64] =
                __ldcg(reinterpret_cast<const float*>(src + kK16Norms + (size_t)take * 8) + (d - 64));
    }
    const uint8_t* lk = C.leaf_kv + (size_t)layer * C.leaf_layer_stride;
    uint8_t* blk = C.pool + (size_t)C.pages[(size_t)state * C.ld_pages + (p >> 8)] * page_bytes(C.kv8) +
                   (size_t)layer * layer_bytes(C.kv8);
    if (C.kv8) {   // codes: 16-byte pieces of K, V of 2 heads (cell 2 take + jj of the leaf block); exponents: 4 bytes each
        for (int i = d; i < 2 * kKvHeads * (int)(kCell8 / 16); i += kIdxDim) {
            const int kind = i / (kKvHeads * (int)(kCell8 / 16)), jj = (i / (int)(kCell8 / 16)) % kKvHeads,
                      c = i % (int)(kCell8 / 16);
            const size_t half = kind ? kLayerV8 : 0;
            *reinterpret_cast<uint4*>(blk + half + ((size_t)jj * kPageTokens + (p & (kPageTokens - 1))) * kCell8 + 16 * c) =
                __ldcg(reinterpret_cast<const uint4*>(lk + half + (size_t)(2 * take + jj) * kCell8 + 16 * c));
        }
        if (d < 2 * kKvHeads) {
            const int kind = d / kKvHeads, jj = d % kKvHeads;
            const size_t ex = kind ? kLayerVe8 : kLayerKe8;
            *reinterpret_cast<uint32_t*>(blk + ex + ((size_t)jj * kPageTokens + (p & (kPageTokens - 1))) * kKv8Exps) =
                __ldcg(reinterpret_cast<const uint32_t*>(lk + ex + (size_t)(2 * take + jj) * kKv8Exps));
        }
        if ((p & 3) == 3)
            reinterpret_cast<float*>(blk + kLayerKg8)[(size_t)((p >> 2) & 63) * kIdxDim + d] =
                __ldcg(reinterpret_cast<const float*>(lk + kLeafKg) + (size_t)take * kIdxDim + d);
        return;
    }
    for (int i = d; i < 2 * kKvHeads * (int)(kCellBytes / 16); i += kIdxDim) {   // 16-byte pieces: K, V of 2 heads
        const int kind = i / (kKvHeads * (int)(kCellBytes / 16)), jj = (i / (int)(kCellBytes / 16)) % kKvHeads,
                  c = i % (int)(kCellBytes / 16);
        const size_t half = kind ? kLayerV : kLayerK;
        *reinterpret_cast<uint4*>(blk + half + ((size_t)jj * kPageTokens + (p & (kPageTokens - 1))) * kCellBytes + 16 * c) =
            __ldcg(reinterpret_cast<const uint4*>(lk + half + (size_t)take * kLeafCell + (size_t)jj * kCellBytes + 16 * c));
    }
    if ((p & 3) == 3)
        reinterpret_cast<float*>(blk + kLayerKg)[(size_t)((p >> 2) & 63) * kIdxDim + d] =
            __ldcg(reinterpret_cast<const float*>(lk + kLeafKg) + (size_t)take * kIdxDim + d);
}

template <class... P, class... A>
cudaError_t launch(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, bool pdl, A&&... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cfg.attrs = pdl ? attr : nullptr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, static_cast<A&&>(args)...);
}

// Kernels with more than 48 KB of shared memory must ask for it once.
cudaError_t big_smem() {
    static const cudaError_t e = [] {
        cudaError_t r = cudaSuccess;
        for (const void* k : {(const void*)attend_kernel<false>, (const void*)prompt_dense_kernel<false>,
                              (const void*)prompt_sel_kernel, (const void*)attend_kernel<true>,
                              (const void*)prompt_dense_kernel<true>, (const void*)prompt_sel8_kernel<false>,
                              (const void*)prompt_sel8_kernel<true>}) {
            if (r == cudaSuccess) r = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kChunkBytes);
            if (r == cudaSuccess)   // the most shared memory: 2 CTAs of 32 KB per SM (prompt 16-20% faster, measured)
                r = cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        }
        return r;
    }();
    return e;
}

int g_wave_min = kPickWaveMin;   // set_pick_wave_min (tests)
int g_pick_parts = -1;           // set_pick_parts: -1 the default policy, 0 off, > 0 per row
int g_part_min = -2;             // rows of more groups take the partitioned pass: -2 not read yet

// Partitions per row of pick's pass (lever 32) for a launch of `rows` rows:
// set_pick_parts, else the policy: decode windows (forward, pick) of up to 4 rows min(64, kPickPartsCtas / rows),
// none for more (kPickPartsLeast; the break-even depth grows with the rows, tdecode A B B A, layer time with / without:
// 256K 1 / 2 / 4 / 8 rows 0.969 / 0.991 / 1.002 / 1.011, 512K 0.945 / 0.964 / 0.984 / 0.996, 16 rows 1.015; every
// launch costs ~1 us per layer when no row is deep enough: 4K 1 / 4 / 8 rows 1.034 / 1.016 / 1.003);
// prompt tiles none (256 rows: every SM already has rows of its own; tprompt 128K / 512K: 1.006-1.019 / 0.989-1.017
// with partitions). 0: no pick_part_kernel launch, pick streams the bounds itself.
int pick_parts(int rows, bool tile) {
    if (g_pick_parts >= 0) return g_pick_parts < 2 ? 0 : g_pick_parts > kPartsMax ? kPartsMax : g_pick_parts;
    const int n = kPickPartsCtas / rows;
    return tile || n < kPickPartsLeast ? 0 : n > kPartsMax ? kPartsMax : n;
}
// Rows of more groups than this take the partitioned pass: NIBBLER_PICK_PARTS_MIN=<groups> (read once), else
// kPickPartsMin; never fewer than wave_min (the one-pass gather is what gets partitioned).
int part_min() {
    if (g_part_min == -2) {
        const char* e = std::getenv("NIBBLER_PICK_PARTS_MIN");
        g_part_min = e ? std::atoi(e) : kPickPartsMin;
    }
    return g_part_min > g_wave_min ? g_part_min : g_wave_min;
}

// pick for rows rb .. rb + rows - 1 (tile scratch rows 0 .. rows - 1), after its partitioned pass if any
cudaError_t launch_pick(const Layer& L, int rows, int rb, bool tile, cudaStream_t s, bool pdl) {
    const int pm = part_min();
    // no row can be deeper than the scratch rows (the engine sizes them by its context): then no launch at all
    const int np = L.ld_scores > pm ? pick_parts(rows, tile) : 0;
    cudaError_t e = cudaSuccess;
    if (np > 0) e = launch(pick_part_kernel, dim3(np, rows), dim3(kPartThreads), 0, s, pdl, L, rb, pm);
    if (e == cudaSuccess) e = launch(pick_kernel<false>, dim3(rows), dim3(kSelThreads), 0, s, pdl, L, rb, g_wave_min, np, pm);
    return e;
}

cudaError_t score_rows(const Layer& L, int rows_cap, int rb, int re, cudaStream_t s, bool pdl) {
    // rows per batch from the bucket: only the registers and the reduction's lane mapping change, not the sums
    const int R = rows_cap <= 1 ? 1 : rows_cap <= 2 ? 2 : rows_cap <= 4 ? 4 : 8;
    const int bps = (re - rb + R - 1) / R;
    const dim3 grid(kScoreX), block(32 * kScoreWarps);
    switch (R) {
    case 1: return launch(score_kernel<1>, grid, block, 0, s, pdl, L, bps, rb, re);
    case 2: return launch(score_kernel<2>, grid, block, 0, s, pdl, L, bps, rb, re);
    case 4: return launch(score_kernel<4>, grid, block, 0, s, pdl, L, bps, rb, re);
    default: return launch(score_kernel<8>, grid, block, 0, s, pdl, L, bps, rb, re);
    }
}

}   // namespace

cudaError_t prep(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    return launch(prep_kernel, dim3(rows_cap), dim3(32 * kPrepWarps), 0, s, pdl, L, rows_cap);
}

cudaError_t score(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    return score_rows(L, rows_cap, 0, rows_cap, s, pdl);
}

cudaError_t select(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    return launch(select_kernel, dim3(rows_cap), dim3(kSelThreads), 0, s, pdl, L, 0);
}

cudaError_t attend(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    if (const cudaError_t e = big_smem(); e != cudaSuccess) return e;
    return launch(L.kv8 ? attend_kernel<true> : attend_kernel<false>, dim3(rows_cap, kKvHeads, kMaxChunks),
                  dim3(32 * kRowWarps), kChunkBytes / 2, s, pdl, L);
}

cudaError_t merge(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    return launch(merge_kernel, dim3(rows_cap, kHeads), dim3(kDim), 0, s, pdl, L);
}

cudaError_t forward(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    cudaError_t e = prep(L, rows_cap, s, pdl);
    if (L.ikey16) {   // Key16: bounds from the copy, exact scores of the uncertain candidates only (the same selection)
        if (e == cudaSuccess) e = bound16(L, rows_cap, s, pdl);
        if (e == cudaSuccess) e = pick(L, rows_cap, s, pdl);
    } else {
        if (e == cudaSuccess) e = score(L, rows_cap, s, pdl);
        if (e == cudaSuccess) e = select(L, rows_cap, s, pdl);
    }
    if (e == cudaSuccess) e = attend(L, rows_cap, s, pdl);
    if (e == cudaSuccess) e = merge(L, rows_cap, s, pdl);
    return e;
}

#ifdef NIBBLER_ENABLE_PROBES
cudaError_t prompt(const Layer& L, int rows_cap, int tile_rows, cudaStream_t s, bool pdl, BoundSample sample) {
#else
cudaError_t prompt(const Layer& L, int rows_cap, int tile_rows, cudaStream_t s, bool pdl) {
#endif
    if (tile_rows <= 0 || rows_cap <= 0 || L.kg16 == nullptr) return cudaErrorInvalidValue;
    if ((L.w17_s4 || L.w17_q4) && (!L.w17_s4 || !L.w17_q4 || L.max_slots != 1 || L.q8 ||
                                    L.w17_mpad != ((rows_cap + 127) & ~127))) return cudaErrorInvalidValue;
    cudaError_t e = big_smem();
    if (e == cudaSuccess) e = launch(prep_kernel, dim3(rows_cap), dim3(32 * kPrepWarps), 0, s, pdl, L, tile_rows);
    if (e == cudaSuccess) {   // up to 1,024 CTAs of 32 groups, a grid-stride loop beyond (1M: 8 per CTA)
        const int kc = kg16_cap(L);
        const bool reuse = L.ikey16 && L.max_slots == 1;
        const int per_cta = reuse ? kBdWarps : kBdBlock;
        e = launch(reuse ? gather_key16_kernel : kg16_kernel,
                   dim3(kc < 1024 * per_cta ? (kc + per_cta - 1) / per_cta : 1024), dim3(32 * kBdWarps), 0, s, pdl, L);
    }
    // Native bounds remain available for diagnostics, partition experiments and
    // small/unaligned scratch. Vector loads use aligned groups of eight.
    const char* setting = std::getenv("NIBBLER_QSA_BOUND12");
    bool compact = (!setting || setting[0] != '0') && L.ld_scores % 8 == 0 && !L.keep_cand_list &&
                   L.ld_scores > kPackMin && g_pick_parts <= 0 && g_wave_min == kPickWaveMin;
#ifdef NIBBLER_ENABLE_PROBES
    if (sample.rows) compact = false;
#endif
    for (int t0 = 0; t0 < rows_cap && e == cudaSuccess; t0 += tile_rows) {
        const int nt = rows_cap - t0 < tile_rows ? rows_cap - t0 : tile_rows;
        // slices of the groups: about 2 CTAs per SM, and < 65,536 groups per slice (16-bit histogram counts)
        // (bound2's even slice edges add up to one group at each end: at most ceil(ld / ns) + 1 <= 65,535)
        const int nrb = (nt + kBdRows - 1) / kBdRows, ns0 = kBdCtas / nrb, ns1 = L.ld_scores / 65534 + 1;
        const int ns = ns0 > ns1 ? ns0 : ns1;
        e = launch(compact ? bound2_kernel<true> : bound2_kernel<false>, dim3(nrb, ns), dim3(32 * kBdWarps), 0,
                   s, pdl, L, t0, t0 + nt);
#ifdef NIBBLER_ENABLE_PROBES
        if (sample.rows && e == cudaSuccess && t0 + nt == rows_cap) {
            if (sample.rows < 0 || sample.rows > nt || !sample.codes || !sample.norms) return cudaErrorInvalidValue;
            const size_t first = nt - sample.rows, pitch = sizeof(float) * L.ld_scores;
            e = cudaMemcpy2DAsync(sample.codes, pitch / 2, L.scores + first * L.ld_scores, pitch, pitch / 2,
                                  sample.rows, cudaMemcpyDeviceToDevice, s);
            if (e == cudaSuccess)
                e = cudaMemcpy2DAsync(sample.norms, 16, L.hist + first * 256 + kNormWord, 1024, 16,
                                      sample.rows, cudaMemcpyDeviceToDevice, s);
        }
#endif
        if (e == cudaSuccess) {
            // On deep tiles pick is faster starting with the entire grid free than
            // sharing SMs with the tail of bound2 (the next bound can still use PDL).
            if (compact)
                e = launch(pick_kernel<true>, dim3(nt), dim3(kSelThreads), 0, s, false, L, t0, kPickWaveMin, 0, 0);
            else e = launch_pick(L, nt, t0, true, s, pdl);
        }
    }
    if (e == cudaSuccess)
        e = launch(L.kv8 ? prompt_dense_kernel<true> : prompt_dense_kernel<false>,
                   dim3((rows_cap + kPromptWarps - 1) / kPromptWarps, kKvHeads), dim3(32 * kPromptWarps), kChunkBytes, s,
                   pdl, L);
    if (e == cudaSuccess) e = prompt_sel(L, rows_cap, s, pdl);
    return e;
}

cudaError_t prompt_sel(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    if (const cudaError_t e = big_smem(); e != cudaSuccess) return e;
    const dim3 grid(rows_cap, kKvHeads), block(32 * kSplitWarps);
    if (L.kv8)   // prompt_a16: the A16 form (kv8 only)
        return L.a16 ? launch(prompt_sel8_kernel<true>, grid, block, kSel8Smem, s, pdl, L)
                     : launch(prompt_sel8_kernel<false>, grid, block, kSel8Smem, s, pdl, L);
    return launch(prompt_sel_kernel, grid, block, kChunkBytes / 2, s, pdl, L);
}

cudaError_t bound16(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    (void)rows_cap;   // the slot table says which rows select
    return launch(bound16_kernel, dim3(kB16X), dim3(32 * kB16Warps), 0, s, pdl, L);
}

cudaError_t pick(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) { return launch_pick(L, rows_cap, 0, false, s, pdl); }

void set_pick_wave_min(int groups) { g_wave_min = groups; }
void set_pick_parts(int parts) { g_pick_parts = parts; }
int pick_parts_now() { return g_pick_parts < 0 ? -1 : g_pick_parts < 2 ? 0 : g_pick_parts; }

cudaError_t commit(const Commit& C, cudaStream_t s, bool pdl) {
    return launch(commit_kernel, dim3(C.max_slots, kLayers), dim3(kIdxDim), 0, s, pdl, C);
}

}   // namespace fp4::qsa
