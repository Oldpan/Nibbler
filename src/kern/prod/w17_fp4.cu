// w17_fp4.cu - Opt-in slightly-lossy Phase 2 prefill GEMM kernels (default OFF):
//   1. W17 128x128xK128 2-CTA/SM 0-spill NVFP4xNVFP4 prefill GEMM (sm_120+ / GB10 sm_121a)
//   2. W17 64x64 FP8 E4M3 GDN BA projection GEMM
#include "src/kern/prod/w17_fp4.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>

#include "src/kern/prod/ptx.cuh"

namespace fp4::kern {
namespace {

using ptx::pdl_trigger;
using ptx::pdl_wait;

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ float astra8_away(float v) {
    return __uint_as_float(v == 0.0f ? 0u : (__float_as_uint(v) | 1u));
}

__device__ __forceinline__ unsigned e2m1_pair_away(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    unsigned x;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; cvt.u32.u8 %0, p; }"
        : "=r"(x)
        : "f"(astra8_away(a)), "f"(astra8_away(b)));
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

__device__ __forceinline__ float e2m1_val(unsigned nib) {
    const unsigned m = nib & 7u;
    const float v = m < 4u ? 0.5f * static_cast<float>(m) : static_cast<float>(2u << ((m - 4u) >> 1)) * ((m & 1u) ? 1.5f : 1.0f);
    return (nib & 8u) ? -v : v;
}

template <class F, class... Args>
cudaError_t launch_pdl(F kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, Args... args) {
    if (!pdl) {
        kernel<<<grid, block, smem, stream>>>(args...);
        return cudaGetLastError();
    }
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

// ---- Load-time K3 -> W17K64Block exact lossless repack -------------------------------------------------------
__global__ void __launch_bounds__(32)
w17_pack_from_k3_k(const uint8_t* __restrict__ k3_codes, const uint8_t* __restrict__ k3_scales, int K, int row_off,
                   int N_blks, W17K64Block* __restrict__ dst) {
    const int nb = static_cast<int>(blockIdx.x);
    const int k64 = static_cast<int>(blockIdx.y);
    const int nl = static_cast<int>(threadIdx.x);   // 0..31
    const int gr = row_off + nb * 32 + nl;
    const int t16 = gr >> 4;
    const int g = gr & 7;
    const int hi = (gr >> 3) & 1;
    const int steps = K >> 6;
    const int quads = steps >> 2;

    const uint4* c4 = reinterpret_cast<const uint4*>(k3_codes);
    const size_t step_base = (static_cast<size_t>(t16) * steps + k64) * 32;
    uint32_t q0[4], q1[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint4 v = c4[step_base + 4 * g + t];
        q0[t] = hi ? v.y : v.x;
        q1[t] = hi ? v.w : v.z;
    }

    const int q = k64 >> 2;
    const int j = k64 & 3;
    const size_t qbase = (static_cast<size_t>(t16) * quads + q) * 16;
    const uint8_t* p0 = k3_scales + (qbase + 2 * g) * 16 + 4 * j;
    const uint8_t* p1 = k3_scales + (qbase + 2 * g + 1) * 16 + 4 * j;
    const uint32_t s4 = static_cast<uint32_t>(p0[2 * hi]) | (static_cast<uint32_t>(p1[2 * hi]) << 8) |
                        (static_cast<uint32_t>(p0[2 * hi + 1]) << 16) | (static_cast<uint32_t>(p1[2 * hi + 1]) << 24);

    W17K64Block& blk = dst[static_cast<size_t>(k64) * N_blks + nb];
    blk.wq0[nl] = make_uint4(q0[0], q0[1], q0[2], q0[3]);
    blk.wq1[nl] = make_uint4(q1[0], q1[1], q1[2], q1[3]);
    blk.ws[nl] = s4;
}

// ---- Load-time BF16 -> W17K64Block quantizer (7-pt MSE E4M3 scale search, scale2 = 1.0f) ---------------------
__global__ void __launch_bounds__(32)
w17_quant_from_bf16_k(const uint16_t* __restrict__ bf16, int K, int row_off, int N_blks, W17K64Block* __restrict__ dst) {
    constexpr float kMults[7] = {0.68f, 0.78f, 0.86f, 0.93f, 1.00f, 1.08f, 1.18f};
    const int nb = static_cast<int>(blockIdx.x);
    const int k64 = static_cast<int>(blockIdx.y);
    const int nl = static_cast<int>(threadIdx.x);   // 0..31
    const int gr = row_off + nb * 32 + nl;
    const uint16_t* rp = bf16 + static_cast<size_t>(gr) * K + static_cast<size_t>(k64) * 64;

    uint32_t q0[4] = {0u, 0u, 0u, 0u};
    uint32_t q1[4] = {0u, 0u, 0u, 0u};
    uint32_t s4 = 0u;
    for (int g = 0; g < 4; ++g) {
        float v[16];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float x = __uint_as_float(static_cast<uint32_t>(rp[g * 16 + i]) << 16);
            v[i] = x;
            amax = fmaxf(amax, fabsf(x));
        }
        const float raw = fminf(fmaxf(amax * (1.0f / 6.0f), 1e-12f), 448.0f);
        __nv_fp8_e4m3 sc0(raw);
        uint8_t best_sb = sc0.__x;
        if (amax > 1e-12f) {
            float best_err = 1e30f;
            uint8_t prev_sb = 255u;
#pragma unroll
            for (int m = 0; m < 7; ++m) {
                const __nv_fp8_e4m3 cand(fminf(fmaxf(raw * kMults[m], 1e-12f), 448.0f));
                const uint8_t sb = cand.__x;
                if (m > 0 && sb == prev_sb) continue;
                prev_sb = sb;
                const float sf = static_cast<float>(cand);
                if (!(sf > 0.0f)) continue;
                const float inv = 1.0f / sf;
                float err = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; i += 2) {
                    const unsigned pr = e2m1_pair_away(v[i] * inv, v[i + 1] * inv);
                    const float d0 = v[i] - e2m1_val(pr & 15u) * sf;
                    const float d1 = v[i + 1] - e2m1_val((pr >> 4) & 15u) * sf;
                    err = __fmaf_rn(d0, d0, __fmaf_rn(d1, d1, err));
                }
                if (err < best_err) best_err = err, best_sb = sb;
            }
        }
        s4 |= static_cast<uint32_t>(best_sb) << (g * 8);
        __nv_fp8_e4m3 best_sc;
        best_sc.__x = best_sb;
        const float sf = static_cast<float>(best_sc);
        const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
        uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w0 |= e2m1_pair_away(v[2 * j] * inv, v[2 * j + 1] * inv) << (8 * j);
            w1 |= e2m1_pair_away(v[8 + 2 * j] * inv, v[8 + 2 * j + 1] * inv) << (8 * j);
        }
        if (g < 2) q0[2 * g] = w0, q0[2 * g + 1] = w1;
        else q1[2 * (g - 2)] = w0, q1[2 * (g - 2) + 1] = w1;
    }
    W17K64Block& blk = dst[static_cast<size_t>(k64) * N_blks + nb];
    blk.wq0[nl] = make_uint4(q0[0], q0[1], q0[2], q0[3]);
    blk.wq1[nl] = make_uint4(q1[0], q1[1], q1[2], q1[3]);
    blk.ws[nl] = s4;
}

// ---- Runtime BF16 [ncap][ldx] -> K-major NVFP4 codes + UE4M3 scales ------------------------------------------
__global__ void __launch_bounds__(256, 2)
w17_quant_bf16_to_k64_k(const uint16_t* __restrict__ x_bf16, int ldx, uint8_t* __restrict__ x_q4_k,
                        uint8_t* __restrict__ x_s4_k, int ncap, const int* __restrict__ n_live, int M_pad) {
    pdl_trigger();
    pdl_wait();
    const int M = n_live ? min(ncap, *n_live) : ncap;
    const int blk128 = static_cast<int>(blockIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * 64;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ch4 = blk128 * 128 + lane * 4;
    const int k64 = blk128 * 2 + (lane >> 4);
    for (int m_loc = wid; m_loc < 64; m_loc += 8) {
        const int row = m0 + m_loc;
        if (row >= M_pad) continue;
        if (row >= M) {
            reinterpret_cast<uint16_t*>(x_q4_k)[(static_cast<int64_t>(k64) * M_pad + row) * 16 + (lane & 15)] = 0u;
            if ((lane & 15) == 0) reinterpret_cast<uint32_t*>(x_s4_k)[static_cast<int64_t>(k64) * M_pad + row] = 0u;
            continue;
        }
        const uint2 bf_u2 = *reinterpret_cast<const uint2*>(x_bf16 + static_cast<int64_t>(row) * ldx + ch4);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bf_u2);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        const float raw = fminf(fmaxf(am * (1.0f / 6.0f), 1e-12f), 448.0f);
        const __nv_fp8_e4m3 sc(raw);
        const uint8_t sb = sc.__x;
        const float sf = static_cast<float>(sc);
        const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
        const uint16_t pk = static_cast<uint16_t>(e2m1_pair_away(f0.x * inv, f0.y * inv) |
                                                  (e2m1_pair_away(f1.x * inv, f1.y * inv) << 8));
        reinterpret_cast<uint16_t*>(x_q4_k)[(static_cast<int64_t>(k64) * M_pad + row) * 16 + (lane & 15)] = pk;
        const uint32_t s0 = sb;
        const uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 4);
        const uint32_t s2 = __shfl_xor_sync(0xffffffffu, s0, 8);
        const uint32_t s3 = __shfl_xor_sync(0xffffffffu, s1, 8);
        if ((lane & 15) == 0) {
            reinterpret_cast<uint32_t*>(x_s4_k)[static_cast<int64_t>(k64) * M_pad + row] =
                s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
    }
}

// ---- Runtime W17 128x128xK128 2-CTA/SM 0-spill NVFP4xNVFP4 GEMM -> float or BF16 Y[r][0..N_out-1] ------------
template <bool GATED = false, bool OUT_BF16 = false, int SWZ_N = 4>
__global__ void __launch_bounds__(256, 2)
w17_nvf4_k128_k(const uint32_t* __restrict__ X_q4_k, const uint32_t* __restrict__ X_s4_k,
                const W17K64Block* __restrict__ W, void* __restrict__ Y_out, int ldy, int ncap,
                const int* __restrict__ n_live, int M_pad, int N_blks, int K, float scale2,
                unsigned* __restrict__ gate_done, int gate_nwords, unsigned* __restrict__ gate_exits) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    pdl_trigger();
    const int num_n = (N_blks + 3) >> 2;
    const int num_m = M_pad >> 7;
    int m_tile, n_tile;
    if constexpr (GATED) {
        // Row-first launch: grid(num_n, num_m) dispatches early rows first to overlap with gdn::chunk_wy.
        n_tile = static_cast<int>(blockIdx.x);
        m_tile = static_cast<int>(blockIdx.y);
    } else {
        const int grp_sz = SWZ_N * num_m;
        const int grp_id = static_cast<int>(blockIdx.x) / grp_sz;
        const int first_n = grp_id * SWZ_N;
        const int w_n = min(SWZ_N, num_n - first_n);
        const int in_grp = static_cast<int>(blockIdx.x) - grp_id * grp_sz;
        const int m_raw = in_grp / w_n;
        m_tile = (grp_id & 1) ? (num_m - 1 - m_raw) : m_raw;
        n_tile = first_n + (in_grp - m_raw * w_n);
    }

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, t4 = lane & 3;
    const int n_warp = wid >> 2, m_warp = wid & 3;
    const int m_cta = m_tile * 128;
    const int k128_steps = K >> 7;

    if constexpr (GATED) {
        const unsigned need_end = static_cast<unsigned>(m_cta + 128);
        if (tid < 32) {
            for (;;) {
                unsigned v = 0xffffffffu;
                for (int i = tid; i < gate_nwords; i += 32) {
                    unsigned w;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(w) : "l"(gate_done + i) : "memory");
                    v = min(v, w);
                }
                if (__reduce_min_sync(0xffffffffu, v) >= need_end) break;
                __nanosleep(400);
            }
        }
        __syncthreads();
    } else {
        pdl_wait();
    }
    const int M = n_live ? min(ncap, *n_live) : ncap;
    if (m_cta < M) {

    union SharedMem {
        struct {
            alignas(16) uint32_t s_W[2][2][4][32][8];
            alignas(16) uint32_t s_Ws[2][2][4][32];
            alignas(16) uint32_t s_X[2][2][128][8];
            alignas(16) uint32_t s_Xs[2][2][128];
        } main;                            // 36,864 B -> 2 CTAs/SM fit easily in 101 KB SMEM
        alignas(16) float s_f32[64][132];  // 33,792 B -> 2-pass coalesced float4 epilogue
        alignas(16) uint16_t s_bf16[128][136];   // 34,816 B -> 1-pass coalesced uint4 (16B-aligned!) BF16 epilogue
    };
    __shared__ SharedMem sm;

    float c[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.0f;

    const int w_ns = wid >> 1, w_hf = wid & 1;
    const int w_nb = min(n_tile * 4 + w_ns, N_blks - 1);
    const int w_dst_c4 = (w_hf ^ ((lane >> 2) & 1)) * 4;
    const int x_ml = tid >> 1, x_hi = (tid & 1) * 4;
    const int x_m = m_cta + x_ml;
    const int x_dst_c4 = ((tid & 1) ^ ((x_ml >> 2) & 1)) * 4;
    const int la_r = lane & 15, la_c = ((lane >> 4) ^ ((la_r >> 2) & 1)) * 4;
    const int lb_r = lane & 7, lb_h = (lane >> 3) & 1;

    auto cp_ca_16 = [](void* smem, const void* gmem) {
        const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(gmem) : "memory");
    };
    auto issue_k128 = [&](int st, int k128) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k64 = k128 * 2 + sub;
            const W17K64Block* wp = &W[static_cast<int64_t>(k64) * N_blks + w_nb];
            cp_ca_16(&sm.main.s_W[st][sub][w_ns][lane][w_dst_c4],
                     (w_hf == 0) ? static_cast<const void*>(&wp->wq0[lane]) : static_cast<const void*>(&wp->wq1[lane]));
            if (w_hf == 0 && lane < 8) cp_ca_16(&sm.main.s_Ws[st][sub][w_ns][lane * 4], &wp->ws[lane * 4]);
            cp_ca_16(&sm.main.s_X[st][sub][x_ml][x_dst_c4],
                     X_q4_k + (static_cast<int64_t>(k64) * M_pad + x_m) * 8 + x_hi);
            if (tid < 32)
                cp_ca_16(&sm.main.s_Xs[st][sub][tid * 4],
                         X_s4_k + static_cast<int64_t>(k64) * M_pad + m_cta + tid * 4);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    issue_k128(0, 0);
    const int nb0 = n_warp * 2, m_off = m_warp * 32;
    const int sa_off = gid + (t4 & 1) * 8;

#pragma unroll 1
    for (int k128 = 0; k128 < k128_steps; ++k128) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const int cur = k128 & 1;
        if (k128 + 1 < k128_steps) issue_k128(cur ^ 1, k128 + 1);

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint32_t b0[4], b1[4], sb[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int mr = m_off + j * 8 + lb_r;
                const int lc = (lb_h ^ ((mr >> 2) & 1)) * 4;
                ldmatrix_x2(b0[j], b1[j], &sm.main.s_X[cur][sub][mr][lc]);
                sb[j] = sm.main.s_Xs[cur][sub][m_off + j * 8 + gid];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ns = nb0 + (i >> 1);
                const int r0 = (i & 1) * 16;
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &sm.main.s_W[cur][sub][ns][r0 + la_r][la_c]);
                const uint32_t sa = sm.main.s_Ws[cur][sub][ns][r0 + sa_off];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                        : "+f"(c[i][j][0]), "+f"(c[i][j][1]), "+f"(c[i][j][2]), "+f"(c[i][j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[j]), "r"(b1[j]), "r"(sa), "r"(sb[j]));
                }
            }
        }
    }
    __syncthreads();

    const int n_base_w = n_warp * 64;
    const int N_out = N_blks * 32;
    const int n_cta = n_tile * 128;

    if constexpr (OUT_BF16) {
        // Single-pass 128-row BF16 epilogue: half the DRAM writes and one fewer CTA barrier.
        const int m_loc_base = m_warp * 32;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col0 = n_base_w + i * 16 + gid;
            const int col1 = col0 + 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = m_loc_base + j * 8 + t4 * 2;
                sm.s_bf16[r0][col0] = __bfloat16_as_ushort(__float2bfloat16_rn(c[i][j][0] * scale2));
                sm.s_bf16[r0 + 1][col0] = __bfloat16_as_ushort(__float2bfloat16_rn(c[i][j][1] * scale2));
                sm.s_bf16[r0][col1] = __bfloat16_as_ushort(__float2bfloat16_rn(c[i][j][2] * scale2));
                sm.s_bf16[r0 + 1][col1] = __bfloat16_as_ushort(__float2bfloat16_rn(c[i][j][3] * scale2));
            }
        }
        __syncthreads();
        const int r_in16 = tid >> 4;     // 0..15 (16 rows/iter across 256 threads)
        const int c8 = (tid & 15) * 8;   // 0, 8, ..., 120 (16 threads = 128 BF16s = full row)
        if (n_cta + c8 < N_out) {
            uint16_t* Y_bf16 = static_cast<uint16_t*>(Y_out);
#pragma unroll
            for (int r0 = 0; r0 < 128; r0 += 16) {
                const int r = r0 + r_in16;
                const int gr = m_cta + r;
                if (gr < M) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&sm.s_bf16[r][c8]);
                    *reinterpret_cast<uint4*>(Y_bf16 + static_cast<int64_t>(gr) * ldy + n_cta + c8) = v;
                }
            }
        }
    } else {
        const int r_in8 = tid >> 5;       // 0..7 (8 rows per iteration across 256 threads)
        const int c4 = (tid & 31) * 4;    // 0, 4, .., 124 (32 threads = 128 floats = full row!)
        float* Y_f32 = static_cast<float*>(Y_out);

        // Two-pass coalesced float4 epilogue (rows 0..63 then rows 64..127) keeping SMEM <= 36.8 KB.
        for (int half = 0; half < 2; ++half) {
            if ((m_warp >> 1) == half) {
                const int m_loc_base = (m_warp & 1) * 32;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int col0 = n_base_w + i * 16 + gid;
                    const int col1 = col0 + 8;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int r0 = m_loc_base + j * 8 + t4 * 2;
                        sm.s_f32[r0][col0] = c[i][j][0] * scale2;
                        sm.s_f32[r0 + 1][col0] = c[i][j][1] * scale2;
                        sm.s_f32[r0][col1] = c[i][j][2] * scale2;
                        sm.s_f32[r0 + 1][col1] = c[i][j][3] * scale2;
                    }
                }
            }
            __syncthreads();
            if (n_cta + c4 < N_out) {
#pragma unroll
                for (int r0 = 0; r0 < 64; r0 += 8) {
                    const int r = r0 + r_in8;
                    const int gr = m_cta + half * 64 + r;
                    if (gr < M) {
                        const float4 v = *reinterpret_cast<const float4*>(&sm.s_f32[r][c4]);
                        *reinterpret_cast<float4*>(Y_f32 + static_cast<int64_t>(gr) * ldy + n_cta + c4) = v;
                    }
                }
            }
            if (half == 0) __syncthreads();
        }
    }
    }   // end if (m_cta < M)
    if constexpr (GATED) {
        if (tid == 0) {
            unsigned prev;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(gate_exits) : "memory");
            if (prev == gridDim.x * gridDim.y - 1) {
                pdl_wait();
                for (int i = 0; i < gate_nwords; ++i) gate_done[i] = 0;
                *gate_exits = 0;
            }
        }
    }
#endif
}

// ---- W17 FP8 E4M3 64-row GDN BA projection (--prompt-gdn-ba-fp8) ---------------------------------------------
__global__ void __launch_bounds__(256)
w17_fp8_quant_rows_k(const uint16_t* __restrict__ bf16, int ldx, int K, int ncap, const int* __restrict__ n_live,
                     uint8_t* __restrict__ out_fp8, float* __restrict__ out_sc) {
    pdl_trigger();
    pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n) return;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5;
    const uint16_t* src = bf16 + static_cast<size_t>(row) * ldx;
    float am = 0.0f;
    for (int c = tid * 4; c < K; c += 256 * 4) {
        const uint2 u = *reinterpret_cast<const uint2*>(src + c);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float m = lane < 8 ? sw[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) sw[0] = m;
    }
    __syncthreads();
    const float sc = sw[0] > 0.0f ? (sw[0] / 448.0f) : 0.0f;
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    if (tid == 0) out_sc[row] = sc;
    uint8_t* dst = out_fp8 + static_cast<size_t>(row) * K;
    for (int c = tid * 4; c < K; c += 256 * 4) {
        const uint2 u = *reinterpret_cast<const uint2*>(src + c);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
        uint16_t p0, p1;
        asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(f0.x * inv), "f"(f0.y * inv));
        asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(f1.x * inv), "f"(f1.y * inv));
        *reinterpret_cast<uint32_t*>(dst + c) = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    }
}

__device__ __forceinline__ void cp_async_cg_16(void* smem, const void* gmem, bool ok) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(gmem), "r"(ok ? 16 : 0) : "memory");
}

__global__ void __launch_bounds__(128, 3)
w17_ba64_fp8_k(const uint8_t* __restrict__ X, const float* __restrict__ X_sc, const uint8_t* __restrict__ W_fp8,
               const float* __restrict__ W_sc, float* __restrict__ Y, int ldy, int K, int ncap,
               const int* __restrict__ n_live) {
    pdl_trigger();
    pdl_wait();
    const int M = n_live ? min(ncap, *n_live) : ncap;
    const int m0 = static_cast<int>(blockIdx.x) * 64;
    if (m0 >= M) return;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;
    __shared__ alignas(16) uint4 sX[3][64][4], sW[3][64][4];
    __shared__ float sWsc[64], sXsc[64];
    if (tid < 64) {
        sWsc[tid] = W_sc[tid];
        sXsc[tid] = (m0 + tid < M) ? X_sc[m0 + tid] : 0.0f;
    }
    const int k16 = K >> 4;
    const int steps = K >> 6;   // 64 bytes per step
    const uint4* X4 = reinterpret_cast<const uint4*>(X) + static_cast<int64_t>(m0) * k16;
    const uint4* W4 = reinterpret_cast<const uint4*>(W_fp8);
    auto swz = [](int r, int c) { return c ^ ((r >> 1) & 3); };
    auto load = [&](int s, int step) {
        const int ku = step * 4;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 128 + tid;
            const int r = idx >> 2, c = idx & 3;
            cp_async_cg_16(&sX[s][r][swz(r, c)], X4 + static_cast<int64_t>(r) * k16 + ku + c, (m0 + r) < M);
            cp_async_cg_16(&sW[s][r][swz(r, c)], W4 + static_cast<int64_t>(r) * k16 + ku + c, true);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0, 0);
    if (steps > 1) load(1, 1);
    float acc[2][4][4] = {};
    const int ar = lane & 15, ac = (lane >> 4) & 1, br = lane & 7, bc = (lane >> 3) & 1;
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        const int cur = step % 3;
        if (step + 2 < steps) {
            load((step + 2) % 3, step + 2);
            asm volatile("cp.async.wait_group 2;" ::: "memory");
        } else if (step + 1 < steps) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int xr = wm + mi * 16 + ar;
                ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sX[cur][xr][swz(xr, ks * 2 + ac)]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t b0, b1;
                const int wr = wn + ni * 8 + br;
                ldmatrix_x2(b0, b1, &sW[cur][wr][swz(wr, ks * 2 + bc)]);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc[0][ni][0]), "+f"(acc[0][ni][1]), "+f"(acc[0][ni][2]), "+f"(acc[0][ni][3])
                    : "r"(a0[0]), "r"(a1[0]), "r"(a2[0]), "r"(a3[0]), "r"(b0), "r"(b1));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc[1][ni][0]), "+f"(acc[1][ni][1]), "+f"(acc[1][ni][2]), "+f"(acc[1][ni][3])
                    : "r"(a0[1]), "r"(a1[1]), "r"(a2[1]), "r"(a3[1]), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }
    const int gid = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + wm + mi * 16 + gid, r1 = r0 + 8;
        const float xs0 = sXsc[wm + mi * 16 + gid], xs1 = sXsc[wm + mi * 16 + gid + 8];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = wn + ni * 8 + t4 * 2;
            const float sc0 = sWsc[c0], sc1 = sWsc[c0 + 1];
            if (r0 < M)
                *reinterpret_cast<float2*>(Y + static_cast<int64_t>(r0) * ldy + c0) =
                    make_float2(acc[mi][ni][0] * sc0 * xs0, acc[mi][ni][1] * sc1 * xs0);
            if (r1 < M)
                *reinterpret_cast<float2*>(Y + static_cast<int64_t>(r1) * ldy + c0) =
                    make_float2(acc[mi][ni][2] * sc0 * xs1, acc[mi][ni][3] * sc1 * xs1);
        }
    }
}

}  // namespace

cudaError_t w17_pack_from_k3(const ProdMatrix& k3, W17K64Block* dst, W17Matrix* out, cudaStream_t stream,
                             int row_off, int sub_M) {
    if (k3.fmt != WFmt::nvfp4 || !k3.w || !k3.s || !dst || !out) return cudaErrorInvalidValue;
    const int M = sub_M > 0 ? sub_M : k3.M;
    if (row_off < 0 || row_off + M > k3.M || (row_off & 31) || (M & 31) || (k3.K & 127)) return cudaErrorInvalidValue;
    const int N_blks = M >> 5;
    w17_pack_from_k3_k<<<dim3(N_blks, k3.K >> 6), 32, 0, stream>>>(
        static_cast<const uint8_t*>(k3.w), static_cast<const uint8_t*>(k3.s), k3.K, row_off, N_blks, dst);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    *out = W17Matrix{M, k3.K, N_blks, dst, k3.scale2};
    return cudaSuccess;
}

cudaError_t w17_quant_from_bf16(const uint16_t* bf16, int M_full, int K, W17K64Block* dst, W17Matrix* out,
                                cudaStream_t stream, int row_off, int sub_M) {
    if (!bf16 || !dst || !out) return cudaErrorInvalidValue;
    const int M = sub_M > 0 ? sub_M : M_full;
    if (row_off < 0 || row_off + M > M_full || (row_off & 31) || (M & 31) || (K & 127)) return cudaErrorInvalidValue;
    const int N_blks = M >> 5;
    w17_quant_from_bf16_k<<<dim3(N_blks, K >> 6), 32, 0, stream>>>(bf16, K, row_off, N_blks, dst);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    *out = W17Matrix{M, K, N_blks, dst, 1.0f};
    return cudaSuccess;
}

cudaError_t w17_quant_bf16_to_k64(const uint16_t* x_bf16, int ldx, int K, int ncap, const int* n_live,
                                  void* scratch, cudaStream_t stream, bool pdl) {
    if (!x_bf16 || !scratch || (K & 127) || ncap < 1) return cudaErrorInvalidValue;
    const int M_pad = (ncap + 127) & ~127;
    const size_t q_bytes = (static_cast<size_t>(K >> 6) * M_pad * 32 + 255) & ~size_t{255};
    uint8_t* x_q4 = static_cast<uint8_t*>(scratch);
    uint8_t* x_s4 = x_q4 + q_bytes;
    return launch_pdl(w17_quant_bf16_to_k64_k, dim3(K >> 7, (M_pad + 63) >> 6), 256, 0, stream, pdl,
                      x_bf16, ldx, x_q4, x_s4, ncap, n_live, M_pad);
}

cudaError_t w17_gemm_f32(const W17Matrix& m, const void* act_scratch, float* y, int ldy, int ncap,
                         const int* n_live, cudaStream_t stream, bool pdl, const RowGate* gate) {
    if (!m.w || !act_scratch || !y || m.M < 32 || (m.M & 31) || (m.K & 127) || ncap < 1 || ldy < m.M)
        return cudaErrorInvalidValue;
    const int M_pad = (ncap + 127) & ~127;
    const size_t q_bytes = w17_act_q_bytes(ncap, m.K);
    const uint32_t* x_q4 = static_cast<const uint32_t*>(act_scratch);
    const uint32_t* x_s4 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(act_scratch) + q_bytes);
    const int num_n = (m.N_blks + 3) >> 2;
    const int num_m = M_pad >> 7;
    if (gate && gate->done && gate->exits && gate->nwords > 0) {
        return launch_pdl(w17_nvf4_k128_k<true, false, 4>, dim3(num_n, num_m), 256, 0, stream, pdl,
                          x_q4, x_s4, m.w, static_cast<void*>(y), ldy, ncap, n_live, M_pad, m.N_blks, m.K, m.scale2,
                          gate->done, gate->nwords, gate->exits);
    }
    return launch_pdl(w17_nvf4_k128_k<false, false, 4>, dim3(num_n * num_m), 256, 0, stream, pdl,
                      x_q4, x_s4, m.w, static_cast<void*>(y), ldy, ncap, n_live, M_pad, m.N_blks, m.K, m.scale2,
                      static_cast<unsigned*>(nullptr), 0, static_cast<unsigned*>(nullptr));
}

cudaError_t w17_gemm_bf16(const W17Matrix& m, const void* act_scratch, uint16_t* y_bf16, int ldy, int ncap,
                          const int* n_live, cudaStream_t stream, bool pdl, const RowGate* gate) {
    if (!m.w || !act_scratch || !y_bf16 || m.M < 32 || (m.M & 31) || (m.K & 127) || ncap < 1 || ldy < m.M || (ldy & 7))
        return cudaErrorInvalidValue;
    const int M_pad = (ncap + 127) & ~127;
    const size_t q_bytes = w17_act_q_bytes(ncap, m.K);
    const uint32_t* x_q4 = static_cast<const uint32_t*>(act_scratch);
    const uint32_t* x_s4 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(act_scratch) + q_bytes);
    const int num_n = (m.N_blks + 3) >> 2;
    const int num_m = M_pad >> 7;
    if (gate && gate->done && gate->exits && gate->nwords > 0) {
        return launch_pdl(w17_nvf4_k128_k<true, true, 4>, dim3(num_n, num_m), 256, 0, stream, pdl,
                          x_q4, x_s4, m.w, static_cast<void*>(y_bf16), ldy, ncap, n_live, M_pad, m.N_blks, m.K, m.scale2,
                          gate->done, gate->nwords, gate->exits);
    }
    return launch_pdl(w17_nvf4_k128_k<false, true, 4>, dim3(num_n * num_m), 256, 0, stream, pdl,
                      x_q4, x_s4, m.w, static_cast<void*>(y_bf16), ldy, ncap, n_live, M_pad, m.N_blks, m.K, m.scale2,
                      static_cast<unsigned*>(nullptr), 0, static_cast<unsigned*>(nullptr));
}

cudaError_t w17_ba_quant_from_bf16(const uint16_t* bf16, int K, void* dst, W17BaFp8Matrix* out, cudaStream_t stream) {
    if (!bf16 || !dst || !out || (K & 63)) return cudaErrorInvalidValue;
    const size_t w_bytes = (64ull * static_cast<size_t>(K) + 255) / 256 * 256;
    uint8_t* w_fp8 = static_cast<uint8_t*>(dst);
    float* w_sc = reinterpret_cast<float*>(w_fp8 + w_bytes);
    w17_fp8_quant_rows_k<<<64, 256, 0, stream>>>(bf16, K, K, 64, nullptr, w_fp8, w_sc);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    *out = W17BaFp8Matrix{K, w_fp8, w_sc};
    return cudaSuccess;
}

cudaError_t w17_fp8_quant_act(const uint16_t* x_bf16, int ldx, int K, int ncap, const int* n_live,
                              uint8_t* x_fp8, float* x_sc, cudaStream_t stream, bool pdl) {
    if (!x_bf16 || !x_fp8 || !x_sc || (K & 63) || ncap < 1) return cudaErrorInvalidValue;
    return launch_pdl(w17_fp8_quant_rows_k, dim3(ncap), 256, 0, stream, pdl, x_bf16, ldx, K, ncap, n_live, x_fp8, x_sc);
}

cudaError_t w17_ba64_fp8_gemm(const W17BaFp8Matrix& m, const uint8_t* x_fp8, const float* x_sc, float* y, int ldy,
                              int ncap, const int* n_live, cudaStream_t stream, bool pdl) {
    if (!m.w_fp8 || !m.w_sc || !x_fp8 || !x_sc || !y || (m.K & 63) || ncap < 1 || ldy < 64)
        return cudaErrorInvalidValue;
    return launch_pdl(w17_ba64_fp8_k, dim3((ncap + 63) >> 6), 128, 0, stream, pdl,
                      x_fp8, x_sc, m.w_fp8, m.w_sc, y, ldy, m.K, ncap, n_live);
}

}  // namespace fp4::kern
