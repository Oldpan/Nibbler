// moe.h - the mixture-of-experts block of spec 04 for 1..64 rows (decode and windows): router + top-8, the routed
// NVFP4 experts gathered by index with f16 activations (design A8, W4A16), the shared expert with its sigmoid gate,
// and the rank-order combine (design A4). Six PDL kernels, graph-capturable, no allocation. Every row's bits are
// those of the row alone: grouping rows by expert never changes a row's order of summation. See README.md.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kern/prod/k8.h"

namespace fp4::kern {

inline constexpr int kMoeHidden = 2048, kMoeExperts = 256, kMoeTopK = 8, kMoeInner = 512;
inline constexpr int kMoeMaxRows = 32;   // rows of one product (4 n8 tiles): the dense stages run 32-row slices
// The most rows of one moe() call, with a scratch sized for them (lever 20g, README "33-64 rows"): the router, the
// shared expert and the combine run their tiles once per 32-row slice of the call (the slice's weights again from
// L2); the routed experts keep jobs of up to 32 pairs: an expert with more pairs takes two jobs, side by side in the
// grid, so the second job's weight reads mostly hit L2.
inline constexpr int kMoeMidRows = 64;
inline constexpr int kMoeLogitsLd = 264;   // router row: 256 expert logits, then z = wsg . x at index 256

// Per-expert sizes of the load-time layouts (README "Layouts"): gate+up fused and row-interleaved, then fragment
// order; down in fragment order. Experts are contiguous: expert e at base + e * these.
inline constexpr size_t kMoeGuCodeBytes = 1024ull * 2048 / 2, kMoeGuScaleBytes = 1024ull * 2048 / 16;
inline constexpr size_t kMoeDnCodeBytes = 2048ull * 512 / 2, kMoeDnScaleBytes = 2048ull * 512 / 16;
// The same scales as sc5 codes (MoeLayer::sc5; src/kern/prod/sc5.h): 64 tiles of 1,296 bytes, 128 of 336.
inline constexpr size_t kMoeGuSc5Bytes = 64ull * (16 + 8 * 128 + 4 * 64), kMoeDnSc5Bytes = 128ull * (16 + 2 * 128 + 64);

// Decode-only control, in device memory. Bit r identifies the first row
// of a slot. Zero mask disables capping (prompt and score replays).
struct MoeAnchors {
    uint32_t bits[4];
    uint8_t width[128];
};
inline constexpr int moe_layer_budget(int layer, int layers, int outer, int budget) {
    return layer >= outer && layer < layers - outer ? budget : 0;
}

// One layer's weights on the device.
struct MoeLayer {
    const void* router = nullptr;    // mlp.gate.weight, BF16 [256][2048] as shipped
    const void* gate_vec = nullptr;  // mlp.shared_expert_gate.weight, BF16 [1][2048] as shipped
    const void* sh_gu = nullptr;     // shared_expert gate_proj + up_proj, BF16 [1024][2048], moe_interleave_gate_up
    const void* sh_down = nullptr;   // shared_expert.down_proj.weight, BF16 [2048][512] as shipped
    const void* gu_codes = nullptr;  // 256 x kMoeGuCodeBytes: experts.e.gate_proj + up_proj, interleaved, fragment order
    const void* gu_scales = nullptr; // 256 x kMoeGuScaleBytes
    const void* dn_codes = nullptr;  // 256 x kMoeDnCodeBytes: experts.e.down_proj in fragment order
    const void* dn_scales = nullptr; // 256 x kMoeDnScaleBytes
    const float* gu_scale2 = nullptr;// [256] experts.e.gate_proj.weight_scale_2 (== up_proj's, S04 3.2)
    const float* dn_scale2 = nullptr;// [256] experts.e.down_proj.weight_scale_2
    // Debug input (tests/forward ref_match only; nullptr in the engine): [ncap][8] experts in rank order that
    // replace row r's top-8 choice when force[8 r] >= 0. The row's weights are then its own softmax probabilities
    // of these experts, renormalised in rank order (step 4 unchanged). Read after the PDL wait.
    const int* force = nullptr;
    // The route copy (moe() only; nullptr = off): the top-k kernel also stores row r's 8 experts in rank order as
    // bytes at route[r * route_ld + 0..7] (the engine: pinned mapped host memory, [rows][40 layers][8], for the
    // live model view of GET /api/routes). A store beside idx's: no kernel, no wait, the same bits.
    uint8_t* route = nullptr;
    int route_ld = 0;
    // Stage 2 (design A6, README "Shared expert as K8"): when sh_gu8.w is set, the shared expert runs as K8 (int8
    // rows + f32 row scale, src/kern/prod k8.h): sh_gu8 = the interleaved gate+up [1024][2048], sh_dn8 = down
    // [2048][512], both with the K-plans of moe_plans() (sh_gu, sh_down); they replace sh_gu and sh_down. The gate
    // vector stays BF16 (it rides with the router). Prompt chunks run both on the int8 tiles (tile_core kInt8).
    K8Matrix sh_gu8{}, sh_dn8{};
    // Stage 2 dense_w4 (README "Shared expert as NVFP4"): when sh_gu4.w is set, the shared expert is NVFP4 (K3 fragment
    // order, f16 activation rows, src/kern/prod): sh_gu4 = the interleaved gate+up [1024][2048] (K-plan 8, one
    // weight_scale_2 c for gate and up), sh_dn4 = down [2048][512] (K-plan 2, c_d). hs = f16(silu(c g) (c u)) (as the
    // routed experts' h), s = c_d (W_d hs). They replace sh_gu / sh_down (sh_gu8 must be unset). moe() and moe_prompt()
    // alike (A1).
    ProdMatrix sh_gu4{}, sh_dn4{};
    // Stage 2 (moe_y): how the routed experts' outputs y (the scratch's y, per (row, rank)) are stored between the
    // down product and the combine: kMoeYf32, or kMoeYf16 = rounded once (RN) to f16, half the bytes (|y| stays
    // below 160 on the gate's text, f16 holds 65,504; f16 passed the gate with half bf16's KLD). moe() and
    // moe_prompt() round alike, so their rows keep equal bits (A1).
    int yfmt = 0;
    // Stage 2 (moe_a8, README "W4A8"): the routed experts on the 8-bit tensor rate (form H4): gate+up as W4A8, x as
    // MXFP8 (E4M3, UE8M0 per 32), the NVFP4 weights transcoded to E4M3 with a UE8M0 per 32 (moe_a8.cuh); h as int8 with
    // a power of two per 32, the down weights as int8 likewise (transcoded in registers), s8 x s8 (inside the quality
    // budget, tests/gate README "h forms"). Not the bits of A16 (a budgeted quality loss). moe() and moe_prompt()
    // alike: their rows keep equal bits (A1). 0 = off; the value picks the prompt kernel's warp tile (same bits): 2 = 4
    // warps x 32 rows (the engine's, fastest), 1 = 8 x 16, 3 = 2 x 64. (Forms E1, h MXFP8 with a W4A8 down, and E2, h
    // f16 with the A16 down, were removed 2026-12-22.)
    int a8 = 0;
    // Tests only (kern_moe_tests storea8): with a8 = 2, time the prompt kernel as if the down (1) / gate+up (2)
    // / both (3) weights were stored pre-converted (moe_a8_prompt.cuh SIM; the outputs are garbage).
    int a8sim = 0;
    // prompt_k4x2 (moe_prompt() only, README "k4x2"): the routed experts' activations x and h each as two NVFP4 terms
    // (term 0 the W4A4 quantiser with unit sx (x) or sh (h), E4M3 scale per 16 values; term 1 the same on term 0's
    // error), both products on kind::mxf4nvf4 with the weights as stored. Not the bits of moe() (the engine sets it
    // only for its K8 prompt chunks, whose numerics differ from decode anyway); a8 is ignored when it is set.
    // sx, sh: the layer's input_scale of gate/up and of down (one value for all 256 experts, S04 3.4).
    int a4 = 0;   // 0 off, 1 k4x2, 2 k4x1 (only the first NVFP4 term)
    float sx = 0.f, sh = 0.f;
    // Scale codes (lever 66, README "Scale codes"): with sc5 set, gu_scales / dn_scales hold the routed experts' block
    // scales as sc5 codes (256 x kMoeGuSc5Bytes / kMoeDnSc5Bytes, the K3 tiles' bytes coded in place) and gu_ovf /
    // dn_ovf the escaped tiles' K3 bytes (sc5_encode's idx order, per matrix of the layer). Every kernel decodes the
    // stored scale bytes exactly: the same bits as the K3 scales, 4 % fewer expert bytes per read.
    int sc5 = 0;
    const void* gu_ovf = nullptr;
    const void* dn_ovf = nullptr;
    // Optional lossy speculative routing. For windows up to 128 rows only.
    const MoeAnchors* anchors = nullptr;
    int batch_ecap = 0;
};
// Bytes of one activation row in the k4x2 form (MoeLayer::a4): K code bytes (per 64-value step 64 bytes, lane t's 16
// at 16 t: term 0 values 8t..8t+7 and 32+8t..39+8t, then term 1 the same; nibble i = value 8t+i), then K / 8 bytes of
// E4M3 block scales (per step 8 bytes: term 0's for values 0-15, 16-31, 32-47, 48-63, then term 1's).
__host__ __device__ inline constexpr int moe_a4_row_bytes(int K) { return K + K / 8; }
inline constexpr int kMoeYf32 = 0, kMoeYf16 = 1;

// At most kMoeJobRows (row, rank) pairs of one expert, built on the device by the top-k kernel: experts ascending,
// pairs ascending, an expert with more pairs gets consecutive jobs. pair = row * 8 + rank. A row picks an expert at
// most once, so with 32 rows every expert is one job (with 64 rows at most two). Jobs of 8 pairs (one n8 tile each,
// the expert's later jobs from L2) were tried: 1.5-5 % slower at 1-32 rows (kern_moe_tests speed, interleaved), the
// extra jobs cost more than the smaller tiles save. The top-k kernel and the stages take any value of 8, 16 or 32.
inline constexpr int kMoeJobRows = kMoeMaxRows;
struct MoeJob {
    int expert;
    int n;
    uint16_t pair[kMoeJobRows];
};

// Device scratch of one MoE call for up to `rows` rows (32 or kMoeMidRows; moe_scratch_bytes(rows), 256-byte aligned
// base). Every buffer is overwritten by each call; the readable results besides `out` are the routing (idx, w) and
// the router logits. R = rows below.
struct MoeScratch {
    int rows;         // the row capacity: moe() takes ncap <= rows
    float* logits;    // [R][kMoeLogitsLd]: l[0..255] raw f32 router sums, [256] = z
    int* idx;         // [R][8] experts in rank order (rank 0 = largest probability)
    float* w;         // [R][8] renormalised weights
    MoeJob* jobs;     // [256 + R / 4] (an expert with c pairs takes ceil(c / kMoeJobRows) jobs)
    int* njobs;       // [1]
    int* nexp;        // [1] distinct experts of the call
    uint16_t* h;      // f16 [R * 8][512] silu(gate) * up of each (row, rank)
    float* y;         // [R * 8][2048] each (row, rank)'s expert output, times down's weight_scale_2 (f16 in the
                      // front half with MoeLayer::yfmt = kMoeYf16)
    uint16_t* hs;     // [R][512] shared expert's silu(gate) * up: bf16, f16 with sh_gu4
    uint16_t* xh;     // f16 [R][2048] x rounded once, the routed experts' input
    unsigned* start_cnt;   // [1] the decode start kernel's arrival counter (0 between calls; moe_scratch zeroes it)
    uint8_t* xq;      // stage 2 moe_a8: [R][2048] x as E4M3 (lane order), then [R][64] UE8M0 scales (h: 8-bit
                      // rows in h, 512 code bytes per pair, then 16 scale bytes per pair)
};
size_t moe_scratch_bytes(int rows = kMoeMaxRows);
MoeScratch moe_scratch(void* base, int rows = kMoeMaxRows);

// out[i][0..2047] (row stride ldo) = MoE(x[i]) for i < n (x row stride ldx floats, 16-byte aligned rows).
// n = ncap, or min(ncap, *n_live) read on the device after the previous kernel finished; 1 <= ncap <= s.rows.
cudaError_t moe(const MoeLayer& L, const float* x, int ldx, float* out, int ldo, int ncap, const int* n_live,
                const MoeScratch& s, cudaStream_t stream, bool pdl = true);

// ---- Prompt chunks (design A16): the same block for any number of rows (ncap >= 1, e.g. 4,096), every row with
// exactly the bits of moe() for that row alone (A1, A4). Products run as tensor-core tiles; the rows are grouped
// by expert (counting sort on the device), so every expert's weights are read once per 32 rows that chose it (from L2 after the first).
// Nine PDL kernels, graph-capturable, no allocation. n = ncap or min(ncap, *n_live) read on the device.
struct MoePromptScratch {
    int nmax = 0;
    int yfmt = 0;     // the y format the scratch is sized for: kMoeYf32 (f32 bytes, either layer format) or kMoeYf16
    uint16_t* xb;     // [nmax][2048] x rounded to bf16 (router, shared expert)
    uint16_t* xh;     // [nmax][2048] x rounded to f16 (routed experts)
    float* logits;    // [nmax][kMoeLogitsLd] router sums, z at 256 (readable after the call)
    int* idx;         // [nmax][8] experts in rank order (readable after the call)
    float* w;         // [nmax][8] weights (readable after the call)
    int* cnt;         // [256] rows per expert (zero again after each call)
    int* cursor;      // [256]
    int* nq;          // [1] column tiles
    void* qt;         // column tiles of the experts
    int* qdone;       // per column tile: gate+up jobs finished (the down jobs of the tile wait for all 8)
    int* spair;       // [nmax * 8] slot -> (row, rank) pair, grouped by expert
    uint16_t* h;      // [nmax * 8][512] f16, by slot
    float* y;         // [nmax * 8][2048] f32, by pair (64 KiB per row: the bulk of the scratch; f16 in the front
                      // half with MoeLayer::yfmt = kMoeYf16; only that half with a scratch sized for kMoeYf16)
    uint16_t* hs;     // [nmax][512] bf16 (f16 with sh_gu4)
    uint8_t* xq;      // stage 2 moe_a8: [nmax][2048] x as E4M3 (lane order), then [nmax][64] UE8M0 scales; with
                      // MoeLayer::a4: [nmax][moe_a4_row_bytes(2048)] x in the k4x2 form (h's k4x2 rows: in h)
    // Tests only (nullptr from moe_prompt_scratch, not part of its bytes): set to the caller's own
    // [1024 * 2048 + 2048 * 512] bf16 buffer (6 MiB), a K8 shared expert runs the M9 reference path instead of the
    // int8 tiles: both matrices expanded to bf16 (prod8_expand) into it, then the BF16 tiles. Same bits.
    uint16_t* w16 = nullptr;
    // Optional (src/engine README "Shared expert beside the routed ones"; nullptr from moe_prompt_scratch): the
    // shared expert's gate+up on a graph branch beside the router, the routing and the routed experts: `side` a second
    // stream, `fork` and `join` two events (no timing) of a fork and join; inside a stream capture they only add
    // edges. The shared down, which adds both, waits for the join. Same kernels on the same rows: the same bits.
    cudaStream_t side = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
    // Optional destination in place of out (same ldo), rounded once AFTER the rank-ordered f32 combine.
    uint16_t* out_bf16 = nullptr;
};
// yfmt kMoeYf16: y sized as f16 (115.6 KiB per row), for layers that all store y as f16 (moe_prompt refuses a
// kMoeYf32 layer on such a scratch).
size_t moe_prompt_scratch_bytes(int nmax, int yfmt = kMoeYf32);   // 147.6 KiB per row + 4.5 KiB
MoePromptScratch moe_prompt_scratch(void* base, int nmax, int yfmt = kMoeYf32);   // 256-byte aligned base

// out[i][0..2047] = MoE(x[i]) for i < n; x f32 rows (16-byte aligned, ldx % 4 == 0). ncap <= s.nmax.
// L.force (debug) works as in moe(): [ncap][8].
cudaError_t moe_prompt(const MoeLayer& L, const float* x, int ldx, float* out, int ldo, int ncap, const int* n_live,
                       const MoePromptScratch& s, cudaStream_t stream, bool pdl = true);
// The same with x already rounded once (RN) by its producer: xb = bf16(x) (router, shared expert), xh = f16(x) (routed
// experts), row stride ldx (% 8 == 0, 16-byte aligned rows; e.g. hc::Read::mixed_bf16 / mixed_f16 of read_chunk, or
// s.xb / s.xh themselves). Same bits as the f32 form for the same x; it skips the rounding kernel (8 kernels).
// Needs s.cnt zero at entry: every call of either form leaves it zero, so zero it once after moe_prompt_scratch()
// (cudaMemset(s.cnt, 0, 256 * 4)) unless an f32-form call comes first.
cudaError_t moe_prompt(const MoeLayer& L, const uint16_t* xb, const uint16_t* xh, int ldx, float* out, int ldo, int ncap,
                       const int* n_live, const MoePromptScratch& s, cudaStream_t stream, bool pdl = true);

// Tests only: the routed stage again (with L.a4 / L.a8 as in that call: the x quantisation and the k4x2 or W4A8
// kernel, or the A16 kernel), on the plan, the f16 rows s.xh and the routing that the last f32-form moe_prompt call left in s, its
// counters cleared first; for timing the stage alone. Writes h and y as that call did.
cudaError_t moe_prompt_routed(const MoeLayer& L, int ncap, const MoePromptScratch& s, cudaStream_t stream);

// The K-plans (prod.h, A1) of the block's matrices, fixed: router + gate vector, shared gate+up, shared down,
// routed gate+up, routed down.
struct MoePlans {
    int router, sh_gu, sh_down, gu, dn;
};
MoePlans moe_plans();

// Host reference of the gate/up row interleave: gate and up are [512][row_bytes] each; fused [1024][row_bytes]
// gets fused row 16 i + j = gate row 8 i + j and fused row 16 i + 8 + j = up row 8 i + j (i < 64, j < 8), so one
// lane of the product holds gate and up of the same unit. Applied to the code rows (1024 B) and scale rows (128 B)
// of the routed experts before prod_nvfp4_layout(M = 1024, K = 2048), and to the BF16 rows (4096 B) of the shared
// expert.
void moe_interleave_gate_up(const uint8_t* gate, const uint8_t* up, size_t row_bytes, uint8_t* fused);

}  // namespace fp4::kern
