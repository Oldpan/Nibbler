// w17_fp4.h - Opt-in slightly-lossy Phase 2 prefill GEMM kernels (default OFF):
//   1. W17 128x128xK128 2-CTA/SM 0-spill NVFP4xNVFP4 prefill GEMM (inspired by Aldrise V8.3 w17_nvf4_k128_k)
//   2. W17 FP8 E4M3 64-row GDN BA projection GEMM (inspired by Aldrise V8.3 w17_ba64_fp8_k)
//
// Zero memory overhead when disabled. On GB10 (sm_121a), W17 packs weights into 9/16 B/weight (identical to K3)
// so W17 prefill weights can reside in-place alongside K3/K8 decode weights inside the original BF16 tensor buffer.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kern/prod/prod.h"

namespace fp4::kern {

// 32 output rows x 64 input K values: 1024 B E2M1 codes + 128 B UE4M3 scales = 1152 B (9/16 B/weight).
struct alignas(128) W17K64Block {
    uint4 wq0[32];    // row nl (0..31), K offsets 0..31  (32 E2M1 nibbles = 16 B)
    uint4 wq1[32];    // row nl (0..31), K offsets 32..63 (32 E2M1 nibbles = 16 B)
    uint32_t ws[32];  // row nl (0..31), 4 UE4M3 scales for 16-elem groups 0..3
};
static_assert(sizeof(W17K64Block) == 1152, "W17K64Block must be 1152 bytes");

struct W17Matrix {
    int M = 0;                  // output rows (M % 32 == 0)
    int K = 0;                  // input cols  (K % 128 == 0)
    int N_blks = 0;             // M / 32
    const W17K64Block* w = nullptr;
    float scale2 = 1.0f;        // global weight scale2 (preserved from K3 GPTQ or 1.0 from BF16)
};

inline constexpr size_t w17_bytes(int M, int K) {
    return static_cast<size_t>(M / 32) * static_cast<size_t>(K / 64) * sizeof(W17K64Block);
}

inline constexpr size_t w17_act_q_bytes(int ncap, int K) {
    const size_t mp = static_cast<size_t>((ncap + 127) & ~127);
    const size_t k64 = static_cast<size_t>(K / 64);
    return (k64 * mp * 32 + 255) & ~size_t{255};
}

// Required activation scratch bytes for w17_quant_bf16_to_k64 (fits inside existing cq8 = chunk_cap * 4096 B).
inline constexpr size_t w17_act_bytes(int ncap, int K) {
    const size_t mp = static_cast<size_t>((ncap + 127) & ~127);
    const size_t k64 = static_cast<size_t>(K / 64);
    const size_t q_bytes = w17_act_q_bytes(ncap, K);
    const size_t s_bytes = (k64 * mp * 4 + 255) & ~size_t{255};
    return q_bytes + s_bytes;
}

// Load-time GPU repack: K3 NVFP4 (fragment order, exact GPTQ weights) -> W17K64Block layout.
// Preserves every E2M1 code, UE4M3 scale, and scale2 bit-for-bit.
// Optional row_off / sub_M allow repacking a contiguous row slice (e.g. rows 64..12351 of GDN in_proj).
cudaError_t w17_pack_from_k3(const ProdMatrix& k3, W17K64Block* dst, W17Matrix* out, cudaStream_t stream,
                             int row_off = 0, int sub_M = 0);

// Load-time GPU quantizer: BF16 [M][K] row-major -> W17K64Block layout (7-pt MSE E4M3 scale search, scale2 = 1.0f).
cudaError_t w17_quant_from_bf16(const uint16_t* bf16, int M, int K, W17K64Block* dst, W17Matrix* out,
                                cudaStream_t stream, int row_off = 0, int sub_M = 0);

// Runtime activation quantizer: BF16 [ncap][ldx] -> K-major NVFP4 codes + UE4M3 scales inside `scratch`.
// PDL-ready, graph-capturable, reads live row count from `n_live` if non-null.
cudaError_t w17_quant_bf16_to_k64(const uint16_t* x_bf16, int ldx, int K, int ncap, const int* n_live,
                                  void* scratch, cudaStream_t stream, bool pdl = true);

// Runtime W17 128x128xK128 2-CTA/SM 0-spill NVFP4xNVFP4 GEMM:
// Y[r][0..M-1] (row stride ldy floats) = (X_q4 * W^T) * scale2 for r < min(ncap, *n_live).
// Optional RowGate overlaps execution with a streaming producer (e.g. gdn::chunk_wy).
// PDL-ready, graph-capturable.
cudaError_t w17_gemm_f32(const W17Matrix& m, const void* act_scratch, float* y, int ldy, int ncap,
                         const int* n_live, cudaStream_t stream, bool pdl = true, const RowGate* gate = nullptr);

// Single-pass 128-row BF16 output variant (--prompt-fp4-bf16): writes uint16_t BF16 rows (ldy uint16_t stride,
// must be a multiple of 8, y_bf16 16-byte aligned), halving output DRAM traffic (e.g. GDN QKVZ).
cudaError_t w17_gemm_bf16(const W17Matrix& m, const void* act_scratch, uint16_t* y_bf16, int ldy, int ncap,
                          const int* n_live, cudaStream_t stream, bool pdl = true, const RowGate* gate = nullptr);

// ---- W17 FP8 E4M3 64-row GDN BA projection (--prompt-gdn-ba-fp8) ---------------------------------------------
struct W17BaFp8Matrix {
    int K = 0;                  // 2048
    const uint8_t* w_fp8 = nullptr;   // [64][K] E4M3 row-major
    const float* w_sc = nullptr;      // [64] per-row f32 scale
};

inline constexpr size_t w17_ba_fp8_bytes(int K) {
    return (64ull * static_cast<size_t>(K) + 255) / 256 * 256 + 256;
}

// Load-time GPU quantizer: BF16 [64][K] -> per-row FP8 E4M3 codes + f32 row scales.
cudaError_t w17_ba_quant_from_bf16(const uint16_t* bf16, int K, void* dst, W17BaFp8Matrix* out, cudaStream_t stream);

// Runtime activation quantizer: BF16 [ncap][ldx] -> row-major FP8 E4M3 [ncap][K] + per-row f32 scale [ncap].
cudaError_t w17_fp8_quant_act(const uint16_t* x_bf16, int ldx, int K, int ncap, const int* n_live,
                              uint8_t* x_fp8, float* x_sc, cudaStream_t stream, bool pdl = true);

// Runtime 64x64 FP8 E4M3 GEMM -> f32 Y[r][0..63] (stride ldy), multiplying by w_sc[c] * x_sc[r].
cudaError_t w17_ba64_fp8_gemm(const W17BaFp8Matrix& m, const uint8_t* x_fp8, const float* x_sc, float* y, int ldy,
                              int ncap, const int* n_live, cudaStream_t stream, bool pdl = true);

}  // namespace fp4::kern
