// Gated DeltaNet kernels (spec 02, design A2): everything of a linear-attention layer between its input products
// (in_proj_qkv / z / b / a, done by the prod family) and out_proj (prod again). Window form: the window never writes
// the recurrent state for its own rows; the kept rows are replayed with the same step (by the next window of the slot,
// the lazy commit, or by commit()), so every row's bits equal single-row decoding. With a log, the kept rows of
// several windows are replayed again by each next window and S is stored only now and then (README "Log").
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::gdn {

// Model sizes (spec 02 section 2). Head pairing in checkpoint order: value head h uses key head h / 2.
inline constexpr int kHeads = 32;         // value heads
inline constexpr int kKeyHeads = 16;
inline constexpr int kDim = 128;          // width of a key head and of a value head
inline constexpr int kQkv = 8192;         // channels of in_proj_qkv: q [16][128] | k [16][128] | v [32][128]
inline constexpr int kValue = 4096;       // 32 x 128: width of z and of the output r
inline constexpr int kTaps = 4;

// State of one layer for one slot (spec 02 5.1), f32: S[h][i][j] (i key dim, j value dim), then hist[3][8192] =
// the raw in_proj_qkv rows of the three tokens before the next one (hist[2] newest).
inline constexpr size_t kStateS = (size_t)kHeads * kDim * kDim;            // 524,288 floats
inline constexpr size_t kStateFloats = kStateS + 3 * (size_t)kQkv;        // 548,864 floats
inline constexpr size_t kStateBytes = kStateFloats * 4;                   // 2,195,456 B; 30 layers 65,863,680 B
// 16-bit state (CoreOptions::gdn16, Ultra mode; Layer::s16 != 0): S kept in 16 bits, S16[h][i][j] packed in the first
// kStateS / 2 floats, hist (f32) right after it. The step still runs in f32 registers; S is rounded once per store.
inline constexpr size_t kStateFloats16 = kStateS / 2 + 3 * (size_t)kQkv;  // 286,720 floats = 1,146,880 B
inline constexpr size_t state_floats(int s16) { return s16 ? kStateFloats16 : kStateFloats; }
inline constexpr size_t hist_offset(int s16) { return s16 ? kStateS / 2 : kStateS; }
inline constexpr int kS16Bf16 = 1, kS16F16 = 2;

// One staged window row of one layer, f32 (kept until the commit): kn [16][128], v [32][128], dec [32], beta [32],
// m [8192] (raw in_proj_qkv row, for the history).
inline constexpr int kRowKn = 0;
inline constexpr int kRowV = kRowKn + kKeyHeads * kDim;    // 2048
inline constexpr int kRowDec = kRowV + kValue;             // 6144
inline constexpr int kRowBeta = kRowDec + kHeads;          // 6176
inline constexpr int kRowM = kRowBeta + kHeads;            // 6208
inline constexpr int kRowFloats = kRowM + kQkv;            // 14,400 floats = 57,600 B per row and layer
// One row of a slot's log (README "Log", docs/LEVERS.md 57): kn, v, dec, beta at the staged row's offsets, without m
// (the window shifts hist at once, so a log row is never needed for the history). 24,832 B per row and layer.
inline constexpr int kLogFloats = kRowM;

// One slot's rows in a window. Rows of a slot are consecutive window rows. The table lives in device or mapped
// memory and is read by the kernels, so one captured graph serves every round (F3).
//   row0, nrows, state: written by the host before the graph launch; the kernels read them BEFORE griddepcontrol.wait.
//   flags, keep: may be written by kernels earlier in the same graph (cancel latch, accept); read after the wait.
//   nleaf (host, read before the wait) and take (accept, read after the wait): the draft tree (README "Leaves"). The
//   slot's last nleaf rows are leaves: further candidates for the position of row 1 (children of row 0), invisible
//   to every other row; the window gives them their outputs from the state after row 0 and never lets them change
//   it. take = k > 0: the commit replays row 0, then leaf k - 1 (keep = 2); take = 0: rows 0..keep-1 as before.
struct Slot {
    int32_t row0;    // first window row of this slot
    int32_t nrows;   // rows of this slot in the window, leaves included; 0 = slot not in this window (its CTAs exit)
    int32_t state;   // index of the slot's state block: S at state_base + state * state_stride
    int32_t flags;   // kInPlace: the window commits all nrows itself (a 1-row slot, a prompt chunk)
    int32_t keep;    // rows the commit keeps, 0..nrows (ignored for kInPlace slots)
    int32_t nleaf;   // leaves at the end of the slot's rows (0..kMaxLeaves; 0 for kInPlace slots and chunks)
    int32_t take;    // written by the accept: 0, or 1 + the leaf the commit replays after row 0
    // The lazy commit (README "Lazy commit"), all host-written, read before the wait. A window stages its rows in
    // buffer `buf` (0: Layer::stage, 1: Layer::stage_b); the kept rows of the slot's previous window wait in the other
    // buffer and the window replays them first: pkeep rows (0: none), the first at window row prow0, the second at
    // prow0 + palt (1, or the taken leaf's offset nchain + take - 1), the others at prow0 + i.
    int32_t buf;
    int32_t pkeep;
    int32_t prow0;
    int32_t palt;
    // Chunk mode only (host, read before the wait): k > 0 also copies S and hist after the slot's first k rows to
    // Layer::snap (a conversation snapshot taken inside a prompt chunk, src/engine README "Snapshot inside the
    // chunk"); 0 = none. The other kernels ignore it.
    int32_t snap;
    // The log (window mode with Layer::log; README "Log"; host-written, read before the wait). The state block holds S
    // as it was before the slot's nlog log rows; the window replays them first, then the pending rows. lput = 1: it
    // then appends the pending rows to the log (log rows nlog .. nlog + pkeep - 1) and does not store S; lput = 0: it
    // stores S after every replayed row as before (the log is empty afterwards). An in-place slot stores S at its end
    // anyway (lput must be 0). nlog = 0, lput = 0 is the form before the log.
    int32_t nlog;
    int32_t lput;
    int32_t pad[2];
};
static_assert(sizeof(Slot) == 64);
inline constexpr int kMaxLeaves = 2;
inline constexpr int32_t kInPlace = 1;

// Weights of one layer as stored in the checkpoint (BF16 bits), device pointers.
struct Weights {
    const uint16_t* conv;      // conv1d.weight [8192][1][4]
    const uint16_t* a_log;     // A_log [32]
    const uint16_t* dt_bias;   // dt_bias [32]
    const uint16_t* norm;      // norm.weight [128]
};

// Everything one layer's kernels touch. Row r of the window is row r of every [rows][..] buffer.
struct Layer {
    Weights w;
    // Products of this layer's input (f32, row strides in floats). b and a may point into one [rows][64] buffer.
    const float* m;  int ld_m;     // in_proj_qkv output [rows][8192]
    const float* z;  int ld_z;     // in_proj_z output [rows][4096]
    const float* b;  int ld_b;     // in_proj_b output [rows][32]
    const float* a;  int ld_a;     // in_proj_a output [rows][32]
    float* state_base;             // this layer's block of state 0
    size_t state_stride;           // floats from one state index to the next (kStateFloats * 30 for slot-major)
    float* stage;                  // [rows][kRowFloats] for this layer; must live until the commit (Slot::buf 0)
    float* stage_b = nullptr;      // a second [rows][kRowFloats] (Slot::buf 1): the lazy commit's double buffer
    float* qs;                     // [rows][2048] window scratch (scaled normalised q), may be shared by all layers
    float* out;  int ld_out;       // r [rows][4096], the input of out_proj
    float* o_debug;                // optional [rows][4096] raw recurrence output o (tests); nullptr in the engine
    const Slot* slots;             // [max_slots]
    int max_slots;
    // Optional 16-bit output (chunk mode only): r rounded once (RN) to bf16, [rows][4096] at stride ld_out16, the
    // input of out_proj as prod_round_rows would make it (K0 / K8 rows). Set: r goes only there (out is not written).
    uint16_t* out16 = nullptr;
    int ld_out16 = 0;
    // With out16: f16(bf16(r)) instead of bf16(r) (an NVFP4 out_proj, engine dense_w4: prod.h prod_round_rows_bh).
    bool out16_h = false;
    // Optional (chunk mode): r as the W8A8 out_proj reads it, the int8 group codes [rows][4096] (stride ld_q8 bytes,
    // group order) and scales [rows][128] f32 of bf16(r): prod8g_quantize's bytes for the out16 rows (src/kern/prod/
    // q8g.cuh; docs/LEVERS.md 26). Set: r goes only there (neither out16 nor out is written).
    int8_t* q8 = nullptr;
    int ld_q8 = 0;
    float* qs8 = nullptr;
    // Opt-in Phase 2 W17 output (chunk_wy only): wy_norm writes BF16-rounded K-major NVFP4 codes + UE4M3 scales
    // directly into w17_q4 / w17_s4 (matching w17_quant_bf16_to_k64 bit-for-bit, stride w17_mpad = (ncap+127)&~127).
    uint8_t* w17_q4 = nullptr;
    uint8_t* w17_s4 = nullptr;
    int w17_mpad = 0;
    // Opt-in Phase 2 BF16 QKVZ input (chunk_wy only, --prompt-fp4-bf16): halves QKVZ DRAM write+read traffic.
    const uint16_t* m16 = nullptr;
    int ld_m16 = 0;
    const uint16_t* z16 = nullptr;
    int ld_z16 = 0;
    // Optional progress words (chunk mode only; README "Out product behind the scan"): [max_slots][32], the CTA of
    // slot s and value head h stores (release) at done[32 s + h] the absolute end row of the rows it has finished
    // (r written), every 64 rows, and kern::kRowsDone (0x40000000) when it is done. A row-gated out_proj
    // (prod.h RowGate) waits on them and zeroes them again; they must be zero at the launch.
    unsigned* done = nullptr;
    // Optional (chunk mode only): one state block [kStateFloats] for this layer; with Slot::snap = k > 0 the chunk
    // stores S after row k - 1 and the hist of the three rows before row k here (the same bits a chunk that ended
    // after row k - 1 leaves in the state). nullptr: Slot::snap is ignored.
    float* snap = nullptr;
    // CoreOptions::gdn16 (Ultra mode): the format of S in the state blocks and in snap: 0 f32, kS16Bf16, kS16F16 (RN
    // on store). The block layout follows it (state_floats, hist_offset); state_stride: a multiple of state_floats(s16).
    int s16 = 0;
    // Optional (window mode; README "Log"): the slots' logs, state index k's at log + k * log_stride, its row r at
    // + r * kLogFloats (as many rows as the host lets Slot::nlog + pkeep grow to). nullptr: nlog and lput are ignored.
    float* log = nullptr;
    size_t log_stride = 0;
    // Optional (window mode; README "Wide prep"): [rows][kReadyFlags] u32, zero before the first launch. prep_wide
    // raises a row's flags as it finishes the row, and the window's producers start a tile of their own rows as soon
    // as its flags are up (instead of waiting for all of prep), then lower them again, so they are zero after every
    // window. A prep_wide launched with it must be followed by this layer's window with it in the same graph, and a
    // window with it must follow its prep_wide (prep() refuses it: cudaErrorInvalidValue). One buffer per layer.
    unsigned* ready = nullptr;
};
// Row handoff flags of one window row: one per (value head h of the window, input it waits for): qs of key head h / 2
// at kReadyQ + h, kn at kReadyK + h, v at kReadyV + h, dec / beta at kReadyGate + h.
inline constexpr int kReadyQ = 0, kReadyK = 32, kReadyV = 64, kReadyGate = 96, kReadyFlags = 128;

// Launches. All kernels are graph-capturable, allocate nothing, use PDL (launch_dependents at the start, wait before
// reading anything produced in the same graph). rows_cap = rows the graph was built for; padded rows cost nothing.
// pdl = launch with the programmatic-stream-serialization attribute.
//
// prep:   per row, conv over (hist, the slot's pending rows, earlier window rows) + SiLU + q/k L2 norm + gates ->
//         stage (buffer Slot::buf), qs.
// window: per slot, loads S once, replays the slot's pending rows (Slot::pkeep, the lazy commit) and writes S and
//         hist for them, then runs the step for its own rows in order, writes r = gated RMS norm of o. Writes S and
//         hist for its own rows only for kInPlace slots. A slot with nrows = 0 and pkeep > 0 only commits (a flush).
//         With Layer::log (README "Log"): the slot's nlog log rows are replayed before the pending rows, and with
//         Slot::lput the pending rows go to the log instead of S being stored (nrows = 0 and nlog > 0 also flushes).
//         Contract: S is read, and the pending rows are replayed and S written, before griddepcontrol.wait, so no
//         kernel that reads or writes this layer's S may be in flight in the same graph launch (true for A10 rounds: S
//         is touched once per round, by the window; prompt sub-graphs touch each layer once).
// commit: per non-in-place slot, replays rows 0..keep-1 from stage into S and shifts hist. keep = 0 is a no-op.
// chunk:  the prompt path (A16): prep fused into an in-place window. Per slot with nrows > 0, every row is kept
//         (flags and keep are not read): conv over (hist, earlier chunk rows), gates, step, r; then S and hist are
//         written. Reads m, z, b, a and the state; never touches stage or qs (they may be null). Bit-identical to
//         prep + window of an in-place slot and so to single-row decoding. Same S-before-wait contract as window.
//         Launched as clusters of 2 CTAs (the two value heads of a key head share hist channels). With Layer::snap
//         and Slot::snap = k it also stores the state after the first k rows there (S from the registers as the
//         scan passes row k - 1, hist at the end); the arithmetic is unchanged.
cudaError_t prep(const Layer& L, int rows_cap, cudaStream_t s, bool pdl = true);
// prep_wide: prep's job and bits in 32 CTAs (README "Wide prep"): a warp per (channel group, run of 4 rows), the runs
//         taken in row order, the conv taps slid in registers from row to row of a slot; max_slots <= 32 (else
//         cudaErrorInvalidValue). With Layer::ready the window takes each row as it lands. For one-slot windows of
//         32-128 rows; for many slots of few rows prep is faster (measured at 64 rows, 16 and 32 slots).
cudaError_t prep_wide(const Layer& L, int rows_cap, cudaStream_t s, bool pdl = true);
cudaError_t window(const Layer& L, cudaStream_t s, bool pdl = true);
cudaError_t commit(const Layer& L, cudaStream_t s, bool pdl = true);
cudaError_t chunk(const Layer& L, cudaStream_t s, bool pdl = true);
// chunk_wy: chunk()'s job (same Layer, Slot, outputs, snapshot, progress words and launch contract) in chunked (WY)
//         form on tensor cores (README "Chunked form on tensor cores"; engine prompt_gdnc, 2026-12-16): runs of 16 rows,
//         f16 operands (the state rounded to one f16 half), f32 sums, the state f32 in registers. NOT bit-identical to
//         chunk() or to decoding: a prompt read with it continues decoding from a state that differs by the f16
//         roundings.
cudaError_t chunk_wy(const Layer& L, cudaStream_t s, bool pdl = true);

// Lanes per state column (a column's 128 rows are split over this many lanes). Part of the arithmetic, together with
// the summation order of README "The step"; every kernel uses the same, so window, commit and chunk stay bit-identical.
int threads_per_column();

}   // namespace fp4::gdn
