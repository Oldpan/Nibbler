// Hyper-connection kernels (spec 01 4.4-4.5, design A5): one kernel per read of the 81 modules. The read folds the
// pending write of the block before it (R += w * y), or builds the four streams from embedding rows, then norms the
// streams, runs the rank-256 gate network on both BF16 matrices itself and returns the block input `mixed` and the
// four injection weights. The writes cost no kernel of their own.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::hc {

inline constexpr int kHidden = 2048;   // N: one stream, every block input and output
inline constexpr int kWidth = 8192;    // 4 streams, flat index c * 2048 + d
inline constexpr int kRank = 256;
inline constexpr int kMaxRows = 8;     // rows per read() call (the M1 interface)
inline constexpr int kMaxWindow = 32;  // rows per read_window() call: the largest decode bucket (design A10)
inline constexpr int kCtas = 48;       // fixed, one per SM: the reduction order depends on it, never on the rows
inline constexpr int kThreads = 512;
inline constexpr int kVocab = 248320;

// Format of a module's down, up and inject matrices (design A6). kBf16: as shipped (stage 1). kE4m3 (stage 2):
// convert_e4m3() rewrote each matrix in its own buffer as E4M3 codes in the shipped element order (byte e = element
// e), then one exponent byte per 32 consecutive elements (byte n + e / 32 for a matrix of n elements): scale 2^(x - 15),
// x in [0, 22]. Code times scale is exact in f16 (at most 4 significant bits, 2^-24 .. 57,344), so the products
// run as f16 x f16 mma on exactly the decoded weights; the activations they meet (xg, lo) are rounded to f16 instead
// of BF16. The norm gains stay BF16.
enum class WFmt : int32_t { kBf16 = 0, kE4m3 = 1 };

// One module as stored in the checkpoint (BF16 bits), device pointers.
struct Module {
    const uint16_t* norm;     // hc_norm.weight [8192], the gain minus 1
    const uint16_t* down;     // input_mix_weight_down.weight [256][8192]
    const uint16_t* up;       // input_mix_weight_up.weight [8192][256]
    const uint16_t* inject;   // block_inject_weight.weight [4][8192]; nullptr for the final mixer
    WFmt fmt = WFmt::kBf16;   // set by convert_e4m3
};

// Stage 2: converts down, up and inject (if any) of `m` in place to E4M3 (see WFmt) and sets m.fmt. Enqueued on
// `stream`, no sync; at load, before any capture. scratch: e4m3_scratch_bytes() of device memory (each matrix is
// copied there first, then quantised back into its own buffer). Per 32 values the smallest exponent with
// max |w| <= 448 * scale (at least 2^-15), codes round to nearest even. The bytes are a function of the BF16 values
// only (host reference: e4m3_quantize_host). The buffers keep their size; the second half of down and up and the
// tail of inject are no longer read (a read takes 4,375,552 instead of 8,470,528 bytes with inject).
size_t e4m3_scratch_bytes();
cudaError_t convert_e4m3(Module& m, void* scratch, cudaStream_t stream);
// Host reference of the conversion of n BF16 values (n % 32 == 0): codes[n], exps[n / 32].
void e4m3_quantize_host(const uint16_t* w, size_t n, uint8_t* codes, uint8_t* exps);
// Bytes one read takes from memory (the byte model of the tests): BF16 8,470,528, E4M3 4,375,552 (with inject).
size_t read_bytes(const Module& m);

// Where the streams R come from before the norm.
enum class Source : int32_t {
    kStreams = 0,   // R as it is (no pending write)
    kFold = 1,      // R[c][d] = fma(w_in[c], y[d], R[c][d]): the write of the block before, stored back into R
    kEmbed = 2,     // R[c][d] = embed_tokens[id][d] for c = 0..3, stored into R (layer 0's attention read)
};

// Ids of kEmbed reads: id < kVocab reads row id of `emb`; a virtual id kVocab + k reads row k of `emb_x` (an image
// row staged by the engine, design vision 2.2). Text ids load exactly what they load without emb_x.

// One read. Row r of every [rows][..] buffer is window row r. y may alias mixed and w_in may alias w_out (they are
// read before any CTA writes the outputs), so one buffer of each serves the whole chain of 81 reads.
struct Read {
    Module m;
    Source src;
    float* R;                 // [rows][8192] f32 streams, updated in place for kFold and kEmbed
    const float* y;           // kFold: [rows][2048] output of the block the previous read fed
    const float* w_in;        // kFold: [rows][4] that read's injection weights
    const uint16_t* emb;      // kEmbed: embed_tokens.weight [248320][2048] BF16 (mapped host memory or device)
    const uint16_t* emb_x = nullptr;   // kEmbed: staged rows [k][2048] BF16 of virtual ids kVocab + k (device memory);
                                       // nullptr where no virtual id can occur (window graphs)
    const int32_t* ids;       // kEmbed: token id of row r at ids[r * ids_stride], < kVocab or virtual (above)
    int32_t ids_stride;
    float* mixed;             // out: [rows][2048] f32 block input (also the DFlash tap of layers 20, 24, .., 36)
    float* w_out;             // out: [rows][4] injection weights for the next read's fold (unused without inject)
    const int32_t* nrows;     // device or mapped: active rows (clamped to the call's cap); read after the PDL wait
    void* work;               // workspace_bytes() of device scratch, zeroed once (holds the grid barrier)
    // read_chunk and read_window (read() ignores them): mixed also as 16-bit rows [rows][2048], each value rounded
    // once (RN) from the f32 value, so they equal prod_round_rows of the f32 rows (the inputs of K0, K3 and K8
    // products, prod.h XFmt::x16): mixed_bf16 for BF16/K8 matrices, mixed_f16 for NVFP4 ones. nullptr: not written.
    // With either of them, `mixed` may be nullptr in read_chunk (the f32 rows are then not written); read_window
    // always writes the f32 rows.
    uint16_t* mixed_bf16 = nullptr;
    uint16_t* mixed_f16 = nullptr;
    // read_chunk only (prompt_r16, 2026-12-16; read() and read_window() ignore it): the streams as BF16 bits
    // [rows][8192] (16-byte aligned) in place of R, which is then not touched. A deliberate change of the numbers, as
    // the PyTorch model keeps R in BF16: the fold is R' = bf16(fma(w_in, bf16(y), R)) (y stays f32 in memory and is
    // rounded where it is read, the bits a BF16 store of y would give), kEmbed stores the embedding values (exact in
    // BF16); every stored stream value is rounded once (RN) and xg, the norms, inject and the mix use the rounded R'.
    uint16_t* R16 = nullptr;
    // read_chunk with R16 only (prompt_hc2, 2026-12-18; README "hc2"): the faster chunk kernels. 0: the R16 path as
    // it was. Level 1: prep folds and stores R' (up only reads it) and the gates take the hardware's approximate exp2
    // and reciprocal. Level 3 (kHc2Level, what the engine's option runs; lever 28): also prep2, one thread per 8 d of
    // all four streams, and tensor copies (up's lo rows; down's operands too for E4M3 modules). R' keeps the R16
    // path's bits; mixed and w differ from it in the last bits (other summation orders, the gates). Level 2 (prep2
    // without the tensor copies, level 3's bits) was removed 2026-12-22: read_chunk refuses any value but 0, 1, 3.
    int32_t hc2 = 0;
    // Optional with R16: already BF16-rounded y [rows][2048], instead of the f32 rows.
    const uint16_t* y16 = nullptr;
};
inline constexpr int kHc2Level = 3;   // Read::hc2 of the engine's prompt_hc2 option

// Scratch of one chain of reads: the grid barrier word and the partial sums. Zero it once at start-up; reads that
// can run at the same time (other streams) need their own.
size_t workspace_bytes();

// Once per process, before capture: allows the kernels' dynamic shared memory and checks that their 48 CTAs fit at
// once (the grid barriers need it).
cudaError_t setup();

// Enqueues one read of up to kMaxRows (8) rows. pdl: launched with programmatic stream serialization (graphs, F3).
cudaError_t read(const Read& r, cudaStream_t stream, bool pdl = true);

// Enqueues one read of up to ncap rows (1..kMaxWindow): one graph per bucket ncap, the live count from r.nrows
// (clamped to ncap). Every row has the same bits as with read() and as alone (design A1, F4).
cudaError_t read_window(const Read& r, int ncap, cudaStream_t stream, bool pdl = true);

// All calls take either format (r.m.fmt); every path gives a row the same bits for a given format.
// The two kernels behind read_window, for tests and measurements: the M1 kernel (at most 8 rows; read() and
// read_window up to 8 rows) and the window kernel (any ncap 1..32; read_window above 8 rows).
cudaError_t read_m1(const Read& r, cudaStream_t stream, bool pdl = true);
cudaError_t window_kernel_launch(const Read& r, int ncap, cudaStream_t stream, bool pdl = true);

// Prompt chunks (design A16): one read of up to ncap rows (any ncap >= 1: the chunk buckets 64 .. 4,096), the live
// count from r.nrows (clamped to ncap), the same bits per row as read_window. r.work: chunk_workspace_bytes(ncap)
// bytes of device scratch (no zeroing needed; one per chunk in flight). A few kernels per call (README). r.R and r.y
// must be 32-byte aligned (the prep kernel reads 8 f32 per load), r.R16 16-byte aligned. With r.R16 the rows have
// the prompt_r16 bits (Read::R16), not those of read_window.
size_t chunk_workspace_bytes(int ncap);
cudaError_t read_chunk(const Read& r, int ncap, cudaStream_t stream, bool pdl = true);

}  // namespace fp4::hc
