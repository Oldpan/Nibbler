// PLE block of layer 1 with the n-gram embedding (spec 06): three launches per pass (windows of up to 32 rows; prompt
// chunks of any size with gather_rows, prod_rows and mix_rows),
//   gather  ids -> 16 table rows per row (hash of spec 06 4.1) -> e, BF16 [rows][2048]
//   K, V    the two BF16 products on e (key_proj 8192 x 2048, value_proj 2048 x 2048): fp4::kern::prod
//           (src/kern/prod) with XFmt::x16 rows, n_live = nrows
//   mix     folds layer 0's MoE write into the streams (H = R + w y), gate, norms, the dilated causal conv over a
//           position ring, H' = H + (G + silu(A)) back into R.
// Rows are independent and their bits do not depend on the window (design A1, F4); the ring by position needs no
// undo for rejected rows and no zeroing (spec 06 6). See README.md.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::ple {

inline constexpr int kHidden = 2048;
inline constexpr int kWidth = 8192;       // 4 streams
inline constexpr int kHeads = 16;         // 8 pair heads, 8 triple heads
inline constexpr int kRowBytes = 128;     // one table row: 128 E4M3 values
inline constexpr int kMaxRows = 16;       // rows per gather() / mix() call (the M1 interface)
inline constexpr int kMaxWindow = 32;     // rows per window call of mix_rows (one kernel, grid barrier)
inline constexpr int32_t kEos = 248044;   // the id that cuts the context and stands for "before the start"
inline constexpr uint64_t kTableRows = 160003584ull;   // the 128 shards joined in numeric order

// From the checkpoint: layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets, weight_scale.
struct Consts {
    uint64_t m[3];
    uint64_t P[kHeads];
    uint64_t O[kHeads];
    float scale;
};

// One row of the pass. prev1, prev2: the ids of positions pos - 1 and pos - 2 of the same sequence (from the
// window or the slot's committed ids; kEos before the start). The kernel applies the EOS cut itself.
struct Row {
    int32_t id, prev1, prev2;
    int32_t pos;    // position in the sequence, from 0
    int32_t slot;   // ring of the sequence
};

struct Gather {
    const uint8_t* table;    // [kTableRows][128] E4M3 (mapped host memory), shard k at rows k * 1250028 ..
    Consts c;
    const Row* rows;         // device or mapped
    const int32_t* nrows;    // live rows, read after the PDL wait (clamped to the call's cap)
    uint16_t* e;             // out: [rows][2048] BF16 bits of scale * E4M3 (exact in f32, rounded once)
    int32_t* g;              // optional out (tests): [rows][16] table rows
    // --ngram-ssd: [rows][16][128] E4M3 assembled on the host (row j, head h at staged + j * 2048 + h * 128);
    // non-null: the hash is skipped and the rows come from here instead of `table` (the same bytes)
    const uint8_t* staged = nullptr;
};
cudaError_t gather(const Gather& a, cudaStream_t stream, bool pdl = true);   // up to kMaxRows rows
// Up to ncap rows (any ncap >= 1: windows and prompt chunks), one CTA per row.
cudaError_t gather_rows(const Gather& a, int ncap, cudaStream_t stream, bool pdl = true);
// The same rows and bits with a persistent grid of up to `ctas` CTAs (4 rows in flight per thread): for a graph
// branch beside other kernels (the prompt chunk's layer 0), where one CTA per row would take their CTA slots.
cudaError_t gather_grid(const Gather& a, int ncap, int ctas, cudaStream_t stream, bool pdl = true);

struct Weights {             // BF16 bits as stored
    const uint16_t* norm_key;     // [8192], gain - 1
    const uint16_t* norm_query;   // [8192]
    const uint16_t* norm_conv;    // [8192]
    const uint16_t* conv;         // conv1d.weight [8192][1][4]
};

struct Mix {
    Weights w;
    const Row* rows;
    const int32_t* nrows;
    float* R;                // [rows][8192] streams before layer 0's MoE write; out: H' (layer 1's input streams)
    const float* y;          // [rows][2048] layer 0's MoE output (nullptr: R already holds H)
    const float* w_in;       // [rows][4] its injection weights (the w_out of layer 0's MoE read)
    const float* K;          // [rows][8192] key_proj(e), f32
    const float* V;          // [rows][2048] value_proj(e), f32
    float* ring;             // [slots][ring_rows][8192] N by position; never needs zeroing
    int32_t ring_rows;       // >= 9 + the largest window (spec 06 6): 25 for 16 rows, 41 for 32; a prompt chunk
                             // goes in sub-chunks of ring_rows - 9 rows
    void* work;              // workspace_bytes(), zeroed once (grid barrier)
    // Optional prompt ring (README "Prompt ring", 2026-12-16), read only by mix_rows with ncap > kMaxWindow: N by
    // position for the chunk's own rows, [pring_rows][8192] f32, so the chunk goes in sub-chunks of pring_rows - 9
    // rows instead of ring_rows - 9; taps before the chunk come from the slot's ring, and one more kernel copies the
    // chunk's last ring_rows positions into the slot's ring at the end (the slot's ring then holds what the sub-chunks
    // through it would have left). Needs one sequence per call with consecutive positions (rows[j].pos = rows[0].pos +
    // j) and pring_rows >= ring_rows. nullptr: the slot's ring, as before. Same bits either way.
    float* pring = nullptr;
    int32_t pring_rows = 0;
    // prompt_r16 (2026-12-16, the engine's K8 prompt chunks; hc.h Read::R16): the streams as BF16 bits [rows][8192]
    // (16-byte aligned) in place of R, which is then not touched. H = bf16(fma(w_in, bf16(y), R)) (y null: H = R),
    // H' rounded once (RN) to BF16 when stored; the rest in f32 as without it. Changes the numbers (as hc's
    // prompt_r16 does); nullptr: R in f32, the same kernel and bits as before.
    uint16_t* R16 = nullptr;
    // Optional with R16: already BF16-rounded y [rows][2048], instead of the f32 rows.
    const uint16_t* y16 = nullptr;
};
size_t workspace_bytes();
cudaError_t setup();         // once, before capture: checks that the 128 CTAs of a 32-row mix are resident together
cudaError_t mix(const Mix& a, cudaStream_t stream, bool pdl = true);   // up to kMaxRows rows
// Up to ncap rows. ncap <= kMaxWindow: one kernel of 4 ncap CTAs with a grid barrier. Larger ncap (prompt chunks):
// two kernels per sub-chunk of ring_rows - 9 rows, no grid barrier; the rows of one slot must come in position order
// (each sub-chunk reads taps written by the ones before it). With a prompt ring (Mix::pring): sub-chunks of
// pring_rows - 9 rows and one copy kernel at the end. Same bits per row either way.
cudaError_t mix_rows(const Mix& a, int ncap, cudaStream_t stream, bool pdl = true);

}  // namespace fp4::ple
