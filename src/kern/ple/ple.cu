// ple.cu - gather and mix of layer 1's PLE block (spec 06), for windows (up to 32 rows) and prompt chunks (any number
// of rows). Arithmetic in f32 with explicit roundings (design A5: "f32"), fixed reduction orders, nothing that depends
// on the number of rows or on the path; README.md lists every step.
#include "src/kern/hc/device.cuh"
#include "src/kern/ple/ple.h"

namespace fp4::ple {
namespace {

using namespace fp4::kdev;

constexpr int kGatherThreads = kHeads * 8;    // 16 bytes per thread
constexpr int kGridRows = 4;                  // rows in flight per thread of the persistent gather
constexpr int kMixThreads = 256;              // 8 values of one stream per thread
constexpr int kMixCtas = kMaxWindow * 4;      // CTA (row j, stream s) = (b / 4, b % 4), at most (grid barrier)

// What one launch of the mix kernel does: a window (N into the ring, grid barrier, conv) or one of the two halves of
// a prompt sub-chunk (no grid barrier: kRing writes N, kConv recomputes H, G, N with the same bits and reads the taps).
enum class MixMode : int { kWindow = 0, kRing = 1, kConv = 2 };

// ---- gather -------------------------------------------------------------------------------------------------------
// The pieces both gather kernels share, so the one-CTA-per-row form and the persistent form give the same bits.

// scale * E4M3(b), exact in f32 (an integer below 316 times a power of two). 0x7F / 0xFF are NaN.
__device__ __forceinline__ void fill_lut(float* lut, const float scale) {
    for (int b = threadIdx.x; b < 256; b += kGatherThreads) {
        const int e = (b >> 3) & 15, m = b & 7;
        float v = e == 0 ? ldexpf((float)m, -9) : ldexpf((float)(8 + m), e - 10);
        if ((b & 0x7F) == 0x7F) v = __int_as_float(0x7fc00000);
        lut[b] = __fmul_rn((b & 0x80) ? -v : v, scale);
    }
}

// Spec 06 4.1: c2 = EOS when p1 is EOS; products below 2^63, XOR, remainder by the head's prime P (offset O; both
// passed in, so the persistent form loads them once).
__device__ __forceinline__ uint64_t table_row(const Consts& c, const uint64_t P, const uint64_t O, const Row r,
                                              const int h) {
    const uint64_t x0 = (uint32_t)r.id, c1 = (uint32_t)r.prev1, c2 = r.prev1 == kEos ? (uint64_t)kEos : (uint32_t)r.prev2;
    uint64_t mixed = (x0 * c.m[0]) ^ (c1 * c.m[1]);
    if (h >= 8) mixed ^= c2 * c.m[2];
    return mixed % P + O;
}

// This thread's 16 bytes of table row g (head h, piece part) as 16 BF16 values into row j of e.
__device__ __forceinline__ void store_part(uint16_t* e, int32_t* gout, const float* lut, const int j, const int h,
                                           const int part, const uint64_t g, const uint4 v) {
    const uint32_t wv[4] = {v.x, v.y, v.z, v.w};
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        o[2 * i] = pack_bf16(lut[wv[i] & 0xFF], lut[(wv[i] >> 8) & 0xFF]),
        o[2 * i + 1] = pack_bf16(lut[(wv[i] >> 16) & 0xFF], lut[wv[i] >> 24]);
    uint4* dst = reinterpret_cast<uint4*>(e + (size_t)j * kHidden + 128 * h + 16 * part);
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    if (gout && part == 0) gout[j * kHeads + h] = (int32_t)g;
}

// --ngram-ssd (Gather::staged): the host already hashed the rows and assembled their bytes (row j, head h at
// staged + j * 2048 + h * 128), so the address needs no hash and g stays 0. A template, so the default form (kStaged
// false) is the same code as without the option.
template <bool kStaged>
__device__ __forceinline__ const uint8_t* row_src(const Gather& a, const uint64_t P, const uint64_t O, const int j,
                                                  const int h, uint64_t& g) {
    if constexpr (kStaged) {
        g = 0;
        return a.staged + (size_t)j * (kHeads * kRowBytes) + kRowBytes * h;
    } else {
        g = table_row(a.c, P, O, a.rows[j], h);
        return a.table + g * kRowBytes;
    }
}

template <bool kStaged>
__global__ void __launch_bounds__(kGatherThreads) gather_kernel(const Gather a, const int ncap) {
    __shared__ float lut[256];
    const int tid = threadIdx.x, j = blockIdx.x;
    pdl_trigger();
    fill_lut(lut, a.c.scale);
    __syncthreads();
    // All of it before the wait (lever 6): the rows, their count and the staged bytes are host-written (the round's
    // first kernel copied them, without an early trigger), the table is constant, and e / g are read only by the
    // products after this kernel. The wait then only keeps completion transitive.
    const int W = min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
    if (j < W) {
        const int h = tid >> 3, part = tid & 7;
        uint64_t g;
        const uint8_t* src = row_src<kStaged>(a, a.c.P[h], a.c.O[h], j, h, g);
        store_part(a.e, a.g, lut, j, h, part, g, *reinterpret_cast<const uint4*>(src + 16 * part));
    }
    pdl_wait();
}

// Persistent form (gather_grid): a few CTAs walk the rows in groups of kGridRows, every thread with kGridRows table
// loads in flight before it converts any. The page walks of the mapped table are nearly serial anyway (lab/memory:
// 9-10 M rows/s whatever the batch), so few CTAs lose little and leave the SMs to the kernels beside the branch.
template <bool kStaged>
__global__ void __launch_bounds__(kGatherThreads) gather_grid_kernel(const Gather a, const int ncap) {
    __shared__ float lut[256];
    const int tid = threadIdx.x;
    pdl_trigger();
    fill_lut(lut, a.c.scale);
    __syncthreads();
    pdl_wait();
    const int W = min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
    const int h = tid >> 3, part = tid & 7;
    const uint64_t P = a.c.P[h], O = a.c.O[h];
    for (int j0 = blockIdx.x * kGridRows; j0 < W; j0 += gridDim.x * kGridRows) {
        uint64_t g[kGridRows];
        uint4 v[kGridRows];
#pragma unroll
        for (int k = 0; k < kGridRows; ++k) {
            g[k] = 0, v[k] = make_uint4(0u, 0u, 0u, 0u);
            if (j0 + k < W) v[k] = *reinterpret_cast<const uint4*>(row_src<kStaged>(a, P, O, j0 + k, h, g[k]) + 16 * part);
        }
#pragma unroll
        for (int k = 0; k < kGridRows; ++k)
            if (j0 + k < W) store_part(a.e, a.g, lut, j0 + k, h, part, g[k], v[k]);
    }
}

// ---- mix ----------------------------------------------------------------------------------------------------------

// 8 f32 (32 bytes) in one load, at L2 (ldcg4's cache operator). Two 16-byte loads 16 bytes apart per lane, 32 bytes
// between lanes, asked for every 32-byte sector twice; one 32-byte load per lane asks once (hc chunk.cu's ldcg8,
// 2026-12-16). Every caller's address is 32-byte aligned: 8 channels per thread from row starts of 8,192 / 2,048
// floats in buffers aligned to 256 bytes (engine arena, cudaMalloc).
__device__ __forceinline__ void load8(const float* p, float (&v)[8]) {
    asm volatile("ld.global.cg.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
                 : "l"(p)
                 : "memory");   // ordered like the ldcg4 it replaces (after the window's grid barrier)
}
// 8 BF16 stream values (prompt_r16, Mix::R16) in one 16-byte load at L2; 16-byte aligned like load8's addresses.
__device__ __forceinline__ uint4 load16(const uint16_t* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
// 8 f32 in one 32-byte store (aligned as load8's addresses): whole sectors per instruction instead of half ones.
__device__ __forceinline__ void store8(float* p, const float (&v)[8]) {
    asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(p), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
                 "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7])
                 : "memory");
}
__device__ __forceinline__ void gains8(const uint16_t* p, float (&v)[8]) {
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(p));
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) v[2 * i] = __fadd_rn(1.0f, bf_lo(w[i])), v[2 * i + 1] = __fadd_rn(1.0f, bf_hi(w[i]));
}

// Sum over the CTA in a fixed order: xor tree in each warp, then the 8 warp sums in warp order (every thread does
// the same additions, so all hold the same bits).
template <int NV>
__device__ __forceinline__ void cta_sum(float (&v)[NV], float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < NV; ++k) {
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) v[k] = __fadd_rn(v[k], __shfl_xor_sync(0xffffffffu, v[k], o));
        if (lane == 0) red[warp * NV + k] = v[k];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NV; ++k) {
        float s = red[k];
#pragma unroll
        for (int w = 1; w < kMixThreads / 32; ++w) s = __fadd_rn(s, red[w * NV + k]);
        v[k] = s;
    }
}

// Rows base .. base + gridDim.x / 4 - 1 of the call (base > 0 only for later sub-chunks of a prompt chunk).
// a.pring set (prompt ring, kRing / kConv only): N goes to the prompt ring, taps at positions >= rows[0].pos come
// from it and earlier ones from the slot's ring.
// R16 (prompt_r16, Mix::R16 set): BF16 streams; a template flag so that the f32 kernel (windows, every other chunk)
// stays the code it was.
template <bool R16>
__global__ void __launch_bounds__(kMixThreads, 2) mix_kernel(const Mix a, const int base, const int ncap, const MixMode mode) {
    __shared__ float red1[8 * 3], red2[8];
    const int tid = threadIdx.x, b = blockIdx.x, j = base + (b >> 2), s = b & 3;
    const int d0 = 8 * tid, c0 = s * kHidden + d0;   // this thread's 8 channels
    pdl_trigger();
    float gk[8], gq[8], gc[8];
    gains8(a.w.norm_key + c0, gk);
    gains8(a.w.norm_query + c0, gq);
    gains8(a.w.norm_conv + c0, gc);
    uint4 cw[4];   // conv taps of the 8 channels: channel c0 + i has taps 4 i .. 4 i + 3
#pragma unroll
    for (int i = 0; i < 4; ++i) cw[i] = __ldg(reinterpret_cast<const uint4*>(a.w.conv + (size_t)c0 * 4) + i);

    pdl_wait();
    const int W = min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
    const bool on = j < W;
    float H[8], G[8], N[8];
    Row r{};
    if (on) {
        r = a.rows[j];
        float K[8], V[8];
        if constexpr (R16) {   // prompt_r16: BF16 streams, the fold rounded as hc's chunk read rounds it (fold16)
            const uint4 u = load16(a.R16 + (size_t)j * kWidth + c0);
            const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) H[2 * i] = bf_lo(uw[i]), H[2 * i + 1] = bf_hi(uw[i]);
        } else {
            load8(a.R + (size_t)j * kWidth + c0, H);
        }
        if (a.y || (R16 && a.y16)) {
            float y[8];
            const size_t off = (size_t)j * kHidden + d0;
            if (R16 && a.y16) {
                const uint4 u = load16(a.y16 + off);
                const uint32_t b[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) y[2 * i] = bf_lo(b[i]), y[2 * i + 1] = bf_hi(b[i]);
            } else load8(a.y + off, y);
            const float w = a.w_in[j * 4 + s];
            if constexpr (R16) {
#pragma unroll
                for (int i = 0; i < 8; ++i) H[i] = round_bf16(__fmaf_rn(w, round_bf16(y[i]), H[i]));
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) H[i] = __fmaf_rn(w, y[i], H[i]);
            }
        }
        load8(a.K + (size_t)j * kWidth + c0, K);
        load8(a.V + (size_t)j * kHidden + d0, V);
        // Steps 8-9 in one pass: sum K^2, sum H^2, sum (K gk)(H gq); the norm factors leave the sum.
        float v3[3] = {0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v3[0] = __fmaf_rn(K[i], K[i], v3[0]);
            v3[1] = __fmaf_rn(H[i], H[i], v3[1]);
            v3[2] = __fmaf_rn(__fmul_rn(K[i], gk[i]), __fmul_rn(H[i], gq[i]), v3[2]);
        }
        cta_sum(v3, red1);
        const float rk = __frsqrt_rn(__fadd_rn(__fmul_rn(v3[0], 1.0f / kHidden), 1e-6f));
        const float rq = __frsqrt_rn(__fadd_rn(__fmul_rn(v3[1], 1.0f / kHidden), 1e-6f));
        const float z = __fdiv_rn(__fmul_rn(__fmul_rn(v3[2], rk), rq), 45.254833995939045f);
        // Step 10: sign(z) sqrt(max(|z|, 1e-6)), 0 for z = 0; step 11: sg = sigmoid(u), G = sg V.
        const float u = z == 0.f ? 0.f : copysignf(__fsqrt_rn(fmaxf(fabsf(z), 1e-6f)), z);
        const float sg = sigmoid(u);
        float v1[1] = {0.f};
#pragma unroll
        for (int i = 0; i < 8; ++i) G[i] = __fmul_rn(sg, V[i]), v1[0] = __fmaf_rn(G[i], G[i], v1[0]);
        cta_sum(v1, red2);
        const float rg = __frsqrt_rn(__fadd_rn(__fmul_rn(v1[0], 1.0f / kHidden), 1e-6f));
#pragma unroll
        for (int i = 0; i < 8; ++i) N[i] = __fmul_rn(__fmul_rn(G[i], rg), gc[i]);
        if (mode != MixMode::kConv) {
            float* dst = a.pring ? a.pring + (size_t)(r.pos % a.pring_rows) * kWidth + c0
                                 : a.ring + ((size_t)r.slot * a.ring_rows + r.pos % a.ring_rows) * kWidth + c0;
            store8(dst, N);
        }
    }
    if (mode == MixMode::kRing) return;
    // Every N of this pass is in the ring before any row reads its taps (rows of the same window 3, 6, 9 back); for
    // a prompt sub-chunk the kRing launch before this one wrote them.
    if (mode == MixMode::kWindow) grid_sync(static_cast<unsigned*>(a.work));
    if (!on) return;
    // Step 13: A = w0 N(t-9) + w1 N(t-6) + w2 N(t-3) + w3 N(t), summed from the oldest tap; positions < 0 are 0.
    float A[8];
    const uint32_t* cwu = reinterpret_cast<const uint32_t*>(cw);
    const int pos0 = a.pring ? a.rows[0].pos : 0x7fffffff;   // prompt ring: the chunk's first position
#pragma unroll
    for (int i = 0; i < 8; ++i) A[i] = 0.f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {   // tap k reads position pos - 3 (3 - k)
        const int q = r.pos - 3 * (3 - k);
        float Nq[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (q >= pos0) load8(a.pring + (size_t)(q % a.pring_rows) * kWidth + c0, Nq);
        else if (q >= 0) load8(a.ring + ((size_t)r.slot * a.ring_rows + q % a.ring_rows) * kWidth + c0, Nq);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t wbits = cwu[(4 * i + k) >> 1];
            const float wk = (k & 1) ? bf_hi(wbits) : bf_lo(wbits);
            A[i] = k == 0 ? __fmul_rn(wk, Nq[i]) : __fmaf_rn(wk, Nq[i], A[i]);
        }
    }
    float out[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float w3 = bf_hi(cwu[2 * i + 1]);
        A[i] = __fmaf_rn(w3, N[i], A[i]);
        out[i] = __fadd_rn(H[i], __fadd_rn(G[i], silu(A[i])));   // steps 14-15: H + (G + C)
    }
    if constexpr (R16)
        *reinterpret_cast<uint4*>(a.R16 + (size_t)j * kWidth + c0) =
            make_uint4(pack_bf16(out[0], out[1]), pack_bf16(out[2], out[3]), pack_bf16(out[4], out[5]), pack_bf16(out[6], out[7]));
    else
        store8(a.R + (size_t)j * kWidth + c0, out);
}

// Prompt ring, after the chunk's last sub-chunk: CTA i copies position end - ring_rows + i (if it is one of the
// chunk's) from the prompt ring into the slot's ring, which then holds what the sub-chunks through it would have left.
__global__ void __launch_bounds__(kMixThreads) ring_out_kernel(const Mix a, const int ncap) {
    pdl_trigger();
    pdl_wait();
    const int W = min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
    if (W <= 0) return;
    const Row r0 = a.rows[0];
    const int p = r0.pos + W - a.ring_rows + (int)blockIdx.x;
    if (p < r0.pos) return;
    const float* src = a.pring + (size_t)(p % a.pring_rows) * kWidth;
    float* dst = a.ring + ((size_t)r0.slot * a.ring_rows + p % a.ring_rows) * kWidth;
    for (int i = 4 * threadIdx.x; i < kWidth; i += 4 * kMixThreads) *reinterpret_cast<float4*>(dst + i) = ldcg4(src + i);
}


template <class K, class... A>
cudaError_t launch(K kernel, int grid, int threads, cudaStream_t stream, bool pdl, A... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

}  // namespace

cudaError_t gather_rows(const Gather& a, int ncap, cudaStream_t stream, bool pdl) {
    if (ncap < 1) return cudaErrorInvalidValue;
    if (a.staged) return launch(gather_kernel<true>, ncap, kGatherThreads, stream, pdl, a, ncap);
    return launch(gather_kernel<false>, ncap, kGatherThreads, stream, pdl, a, ncap);
}
cudaError_t gather(const Gather& a, cudaStream_t stream, bool pdl) { return gather_rows(a, kMaxRows, stream, pdl); }
cudaError_t gather_grid(const Gather& a, int ncap, int ctas, cudaStream_t stream, bool pdl) {
    if (ncap < 1 || ctas < 1) return cudaErrorInvalidValue;
    const int need = (ncap + kGridRows - 1) / kGridRows;   // more CTAs than row groups would only idle
    if (a.staged) return launch(gather_grid_kernel<true>, ctas < need ? ctas : need, kGatherThreads, stream, pdl, a, ncap);
    return launch(gather_grid_kernel<false>, ctas < need ? ctas : need, kGatherThreads, stream, pdl, a, ncap);
}

size_t workspace_bytes() { return 128; }

cudaError_t setup() {
    int per_sm = 0, sms = 0, dev = 0;
    cudaError_t e;
    if ((e = cudaGetDevice(&dev)) != cudaSuccess) return e;
    if ((e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mix_kernel<false>, kMixThreads, 0)) != cudaSuccess) return e;
    if ((e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev)) != cudaSuccess) return e;
    return per_sm * sms >= kMixCtas ? cudaSuccess : cudaErrorCooperativeLaunchTooLarge;
}

cudaError_t mix_rows(const Mix& a, int ncap, cudaStream_t stream, bool pdl) {
    if (ncap < 1) return cudaErrorInvalidValue;
    if (a.y16 && !a.R16) return cudaErrorInvalidValue;
    Mix m = a;
    auto mk = a.R16 ? mix_kernel<true> : mix_kernel<false>;
    if (ncap <= kMaxWindow) {
        m.pring = nullptr;
        return launch(mk, 4 * ncap, kMixThreads, stream, pdl, m, 0, ncap, MixMode::kWindow);
    }
    // Prompt chunk: sub-chunks of (ring) - 9 rows, so that the taps of a sub-chunk (9 positions back) and its own rows
    // never share a ring row. The ring is the prompt ring if there is one, else the slot's.
    if (m.pring && (m.pring_rows < m.ring_rows || m.pring_rows <= 9)) return cudaErrorInvalidValue;
    const int sub = (m.pring ? m.pring_rows : m.ring_rows) - 9;
    if (sub < 1) return cudaErrorInvalidValue;
    cudaError_t e;
    for (int base = 0; base < ncap; base += sub) {
        const int n = ncap - base < sub ? ncap - base : sub;
        if ((e = launch(mk, 4 * n, kMixThreads, stream, pdl, m, base, ncap, MixMode::kRing)) != cudaSuccess) return e;
        if ((e = launch(mk, 4 * n, kMixThreads, stream, pdl, m, base, ncap, MixMode::kConv)) != cudaSuccess) return e;
    }
    if (m.pring) return launch(ring_out_kernel, m.ring_rows, kMixThreads, stream, pdl, m, ncap);
    return cudaSuccess;
}

cudaError_t mix(const Mix& a, cudaStream_t stream, bool pdl) { return mix_rows(a, kMaxRows, stream, pdl); }

}  // namespace fp4::ple
