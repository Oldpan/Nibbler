// core.h - the engine's forward pass: the model loaded and placed, slot state (GDN states, KV pages, PLE rings, TAIL,
// token history), and the decode round of design A10/A11 for windows of 1..32 rows: one CUDA graph per window bucket
// (1, 2, 4, 8, 16, 32 rows) with PDL in every kernel (F3), the accept on the device (A14: token match, greedy or
// sampled), the commit of the k kept rows of every slot (GDN replay by the slot's next window, the lazy commit; QSA
// TAIL; KV and PLE ring are position-addressed, A11), the result read after a spin wait on a mapped done word. Standard library only in this header, so runners
// and tests need no CUDA headers; the Engine of src/server/engine_api.h (engine.cpp) is built on it.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/engine/memplan.h"
#include "src/engine/mrope.h"
#include "src/model/paths.h"

namespace fp4::engine {

inline constexpr int kLayers = 40;
inline constexpr int kVocab = 248320;
inline constexpr int kTopK = 20;            // candidates per pass from the head (sampler, logprobs)
inline constexpr int kEndOfTurn = 248046;   // <|im_end|>
inline constexpr int kEndOfText = 248044;   // <|endoftext|>

// Windows (design A10): rows of all slots of one round; the graph of the smallest bucket >= rows runs.
inline constexpr int kMaxWindow = 32;
inline constexpr int kMaxWindowSlots = 32;  // slots in one window (design A18; M8: 16, measured to pay over 8; 32 since
                                            // batch-tp: a window of 32 one-row slots, 1 row each, no drafts)
// The drafter block serves up to 16 drafted slots of a window in one draft_round call; its graphs come in tiers of
// 1, 2..4, 5..8 and 9..16 slots (a pass of more than 4 slots runs its products as prod_rows tiles). A window of more
// slots drafts for at most 16 of them (the rows left for drafts are fewer than the slots then).
inline constexpr int kDraftSlotsPerCall = 16;
// A many-row window of several slots (CoreOptions::multi_wide) drafts for up to 32: two draft_round calls of 16
// (README "Many-row windows of several slots").
inline constexpr int kDraftSlotsMany = 32;
inline constexpr int kDraftTiers = 4;
inline constexpr int kDraftTier[kDraftTiers] = {1, 4, 8, 16};
inline constexpr int kBucketCount = 6;
inline constexpr int kBuckets[kBucketCount] = {1, 2, 4, 8, 16, 32};
// Wide copy rounds (CoreOptions::wide; README "Wide copy rounds"): a decode window of ONE slot
// with no leaves may hold up to `wide` rows (64 or 128) when the option is on: anchor + up to wide - 1 prompt-lookup
// drafts. Its graph runs the many-row kernels (hc read_chunk, the products' tile forms, moe_prompt, head2 in 32-row
// slices), whose rows have the bits of the window kernels' (A1), and the window's own GDN / QSA / accept forms, so the
// lazy commit keeps exactly the accepted rows as in every window. Off (0) by default: nothing changes then.
inline constexpr int kMaxWide = 128;
inline constexpr int kWideBucketCount = 2;
inline constexpr int kWideBuckets[kWideBucketCount] = {64, 128};
inline constexpr int kMaxStopIds = 16;      // request stop ids the device accept checks (besides the end tokens)
// The GDN log (CoreOptions::gdn_log; README "GDN log"): its rows per slot, default and largest.
inline constexpr int kGdnLogDefault = 16;
inline constexpr int kGdnLogMax = 64;

// DFlash 2 (design section 7): drafts per block, positions a block reads back (the ring keeps the last 2,047).
inline constexpr int kDraftCount = 7;
inline constexpr int kDraftReach = 2047;
inline constexpr int kDraftAlt = 8;          // the first position's alternatives per drafted slot (WindowOut::alt)

// Prompt chunks (design A16): one graph per bucket; a prompt is read in chunks of at most the largest bucket.
inline constexpr int kChunkBucketCount = 6;
inline constexpr int kChunkBuckets[kChunkBucketCount] = {64, 256, 1024, 4096, 8192, 16384};
// A chunk can also run as sub-graphs ("parts") of a few layers each (design A16 "Interleaving", D8): between two
// parts the host may run a decode round of the other slots, so a part's time is the other slots' wait. Since
// 2026-12-16 (src/engine README "Bigger chunks in thinner parts") a chunk read in parts takes the largest bucket
// whose rows x layers per part stay within kPartRowLayers (today's 4,096 x 4), cut into parts of n layers
// (CoreOptions::part_layers, NIBBLER_PART_LAYERS): 8,192 rows x 2 layers, 16,384 x 1 when that bucket exists. A
// smaller bucket (a read's last chunk) gets parts of up to kPartLayersMax layers in the same row-layer budget. The
// layers of a part are [p n, min(kLayers, (p + 1) n)): any n works, the last part may be shorter.
// n = 0 keeps the layout before: kChunkParts parts of 4 layers, chunks of at most kPartChunk rows.
inline constexpr int kChunkParts = 10;
inline constexpr int kPartRowLayers = 16384;
inline constexpr int kPartLayersMax = 10;
// Single-layer parts whose chunk ends beyond this position fall back to the next smaller bucket (its parts have 2+
// layers): an attention layer's part grows with the context (its scores and selection work per row and key), and at
// ~64K positions one layer of 16,384 rows is estimated to take as long as today's 4-layer part of 4,096 rows.
// NIBBLER_PART_FAR overrides it (0: never fall back).
inline constexpr int kPartFarPos = 65536;
// prompt_k8: reads (a request's uncached rest) shorter than this run NVFP4 chunks (CoreOptions::prompt_k8_min). 4,096:
// the 4K reading test (4,2xx tokens) and longer stay on K8, where it saves 5-8 %; a shorter read loses at most ~10 ms.
inline constexpr int kPromptK8MinDefault = 4096;
inline constexpr int kPartChunk = 4096;

// Stage-2 precision groups (design A6), each switched on or off at start (CoreOptions::stage2). Stage 1 = none.
enum : unsigned {
    kStageGdn = 1,      // GDN in_proj (a, b, qkv, z fused) and out_proj: int8 rows + f32 row scale (K8)
    kStageAttnQ = 2,    // attention q_proj (query + gate rows): K8 (the indexer stays BF16 in every form)
    kStageShared = 4,   // shared expert gate+up and down: K8 in layers 0..19 (src/kern/moe; the gate vector stays BF16)
    kStageHc = 8,       // hyper-connection down/up/inject of the 81 modules: E4M3 + 2^x per 32 (src/kern/hc e4m3.cu)
    kStageHead = 16,    // output head: two int16 planes, screened pass (src/kern/head head2.h)
    kStageAttnK = 32,   // attention k_proj: K8
    kStageAttnV = 64,   // attention v_proj: K8
    kStageAttnO = 128,  // attention o_proj: K8 in layers 3, 7, 23, 27, 31, 35, 39 (11, 15, 19 stay BF16: the gate)
    kStageMoeY = 256,   // the routed experts' outputs y stored as f16 between down product and combine (src/kern/moe)
    kStageKv8 = 512,    // KV pages of the 10 attention layers as int8 codes x a power-of-two scale per 64 values (A19
                        // stage 2, src/kern/qsa qsa.h): 11,680 instead of 21,760 B per token, so ~1.86x the tokens
    kStageMoeA8 = 1024, // routed experts as W4A8 (2026-12-09): x as MXFP8, the NVFP4 gate+up weights transcoded to
                        // E4M3 per 32 values; h and the down weights int8 per 32 values (form H4); mma on the 8-bit
                        // rate (src/kern/moe README "W4A8"), decode and prompt alike
    kStageDenseA8 = 2048,   // W8A8 (2026-12-09, a modifier of the K8 groups gdn and attn_*): the K8 products of the
                            // GDN in/out_proj and attention q/k/v/o take int8 activation rows with a power-of-two
                            // scale per 32 values (one int8 mma per group, f32 sums in k order: src/kern/prod k8.h
                            // prod8g), in prompt chunks and windows alike (the row form, one f32 scale per row, and
                            // its shared-expert path were removed 2026-12-22).
                            // Lossy beyond K8; not in kStageAvailable (NIBBLER_STAGE=2); in kStageServe since
                            // 2026-12-09 (int27: S + D2 + E2 + H4 together pass the gate, tests/gate README).
    kStageDenseW4 = 4096,   // W4 (2026-12-09, a modifier of the K8 groups gdn, attn_q, attn_k, attn_o, shared, and of
                            // the BF16 attn_v, index q/k, o_proj 11/15/19): those matrices stored as NVFP4 instead
                            // (E2M1 codes, an E4M3 scale per 16 values, one f32 scale per matrix: the routed experts'
                            // format), from our own calibrated side file (GPTQ; engine w4_open / convert_w4), run by
                            // K3 (src/kern/prod) on f16 rows in prompt chunks and windows alike: A16, so dense_a8 does
                            // not apply to them. In kStageServe since pr-w4def with the gate's skip list (core.cpp
                            // kW4DefaultSkip); without a valid side file it is switched off (K8 as int29), never RTN.
                            // Since pr-promptk8 (CoreOptions::prompt_k8, default on) prompt chunks run the K8 form
                            // of the matrices that were K8 (kept in place behind the NVFP4 bytes): an A1 exception.
};
// attention q, k, v, o together (the M7 group "attn"); the parts are gated one by one (tests/gate/README.md)
inline constexpr unsigned kStageAttn = kStageAttnQ | kStageAttnK | kStageAttnV | kStageAttnO;
inline constexpr unsigned kStageAvailable = kStageGdn | kStageAttn | kStageShared | kStageHc | kStageHead | kStageMoeY |
                                            kStageKv8 | kStageMoeA8;   // groups converted here
// The groups a Core uses when nothing is chosen: the head only, so the tests that compare against stage-1 golden
// values (ref, golden, drafted copy) keep their exact meaning; the stage-2 runs are measured by the gate (A7).
inline constexpr unsigned kStageDefault = kStageHead;
// The groups the server (RealEngine) uses when nothing is chosen: those that pass the audited gate (forced routing,
// tests/gate/README.md, 2026-12-08), alone and together: gdn, hc, head (M7) and M9's attn_q, attn_k, attn_o (its
// seven layers) and shared (layers 0..19), and moe_y (2026-12-09). attn_v fails (its delta NLL grows with context)
// and stays BF16. Since 2026-12-09 also the 8-bit package dense_a8 (D2) and moe_a8 (H4): +12-14 % prompt speed,
// inside the agreed quality budget (the user's decision). kv8 stays opt-in. Since branch pr-w4def also dense_w4 (the
// calibrated NVFP4 dense matrices, with the default skip list; off when its side file is missing or wrong).
// Desktop app idea (not implemented): toggle these groups and the NIBBLER_* forms from a small UI.
// kv8 in that set: the one line to flip to make kv8 the core's own default too. The server has added it since
// 2026-12-20 (engine.cpp core_options, Settings::kv8, docs/LEVERS.md 40); this stays false so nibbler-run and the
// tests keep their stored forms. NIBBLER_KV8=1 / 0 adds or drops it for one start (serve_stage2).
inline constexpr bool kServeKv8 = false;
inline constexpr unsigned kStageServe = kStageGdn | kStageHc | kStageHead | kStageAttnQ | kStageAttnK | kStageAttnO |
                                        kStageShared | kStageMoeY | kStageDenseA8 | kStageMoeA8 | kStageDenseW4 |
                                        (kServeKv8 ? kStageKv8 : 0u);
// The groups the server and nibbler-run use when NIBBLER_STAGE2 / NIBBLER_STAGE choose none: kStageServe, with kv8
// added by NIBBLER_KV8=1 (any value but 0) or removed by NIBBLER_KV8=0.
unsigned serve_stage2();
// The groups from the environment: NIBBLER_STAGE2=gdn,attn,shared,hc,head,moe_y,kv8,moe_a8,dense_a8,dense_w4 (a list; attn_q, attn_k, attn_v, attn_o
// for the parts of attn) -> those; NIBBLER_STAGE=2 -> kStageAvailable; NIBBLER_STAGE=1 -> none (stage 1); nothing
// set -> kStageDefault.
unsigned stage2_from_env();
// "stage 1" or "stage 2 (gdn, attn)": what tests print as the form they ran.
std::string stage_name(unsigned groups);

// Score mode (design A7): per position the kScoreTop most likely ids with their log-probabilities.
inline constexpr int kScoreTop = 256;
inline constexpr int kScoreBlock = 256;   // head rows per pass of the score graph (logits scratch 254 MB)

struct ScoreRows {
    std::vector<int32_t> top_id;     // [n][kScoreTop] the largest logits, value desc then id asc
    std::vector<float> top_lp;       // [n][kScoreTop] their log-probabilities (logit - lse, f32)
    std::vector<float> rest;         // [n] probability mass of all other ids (summed directly, not 1 - sum)
    std::vector<float> next_lp;      // [n] log p(tokens[i + 1]); NaN at the last position
    std::vector<float> gather_lp;    // [n][kScoreTop] log p of the given gather ids (empty without them)
    std::vector<float> gather_rest;  // [n] mass of all ids not in the gather row
    std::vector<uint8_t> experts;    // [n][kLayers][8] the routed experts every position used, in rank order
};

struct CoreOptions {
    // The programs take these from a models root (src/model/paths.h); the defaults are this machine's folders.
    std::string model_dir = model::dev_model_dir();
    std::string drafter_dir = model::dev_drafter_dir();
    std::string w4_file = model::dev_w4_file();   // the dense_w4 side file (w4_open)
    bool w4_off = false;            // dense_w4 off on purpose (the server's --no-w4): w4_open neither opens nor hashes
                                    // the side file and gives one plain line instead of the missing file's WARNING;
                                    // wins over w4_file
    int slots = 2;                  // sequences with their own state (GDN 66 MB, PLE ring 1 MB, TAIL 20 KB each)
    int max_context = 131072;       // per slot, multiple of 256
    double kv_gib = 4.0;            // KV page pool shared by the slots (21,760 B per token, kv8 11,680; >= 0.45 GiB);
                                    // 0: auto, 4 GiB plus the free share above the block and a reserve, at most 16
                                    // (kKvAuto* in memplan.h; the server's default)
    double kv_auto_max = 0;         // with kv_gib 0: the most the auto pool takes; 0: kKvAutoMaxGiB. The server's
                                    // retry after an out-of-memory start lowers it (src/engine/engine.cpp)
    int snapshots_auto_max = 0;     // with snapshots -1: the most the auto snapshot pool takes; 0: kSnapAutoMax
    int snap_stride = 0;            // the batch's snap_stride (BatchConfig): only sizes the auto snapshot pool here
    bool debug = false;             // also build the debug graph (per-layer taps, forced routing) for ref_match
    bool test_hooks = false;        // save/restore of one slot's state and fingerprints (window identity tests)
    bool head_exact = false;        // stage-2 head: every row runs the full two-plane pass, so whole logits rows are
                                    // exact (identity tests compare them; a screened row holds pass-1 scores there)
    bool drafter = true;            // DFlash 2: load it, taps, ring per slot, ring commits, the drafter block (M5)
    int prompt_chunk = 8192;        // largest prompt chunk (a bucket of kChunkBuckets; 0: no chunk path, M3)
    bool verbose = true;            // start-up lines on stdout
    // M6 (design A17, A18, D8):
    int snapshots = 0;              // entries of the snapshot pool in pinned mapped host memory (~77 MB each);
                                    // -1: auto, 32, or 64 when an auto KV pool grew and the pinned room has space,
                                    // fewer (down to 8) when it is short (memplan.h)
    bool chunk_parts = false;       // also build the chunk-part graphs (prompt reads interleaved with decode rounds)
    int part_layers = -1;           // with chunk_parts: layers per part of a chunk read in parts (see kPartRowLayers);
                                    // 0: 4-layer parts of 4,096-row chunks (before 2026-12-16); -1: NIBBLER_PART_LAYERS,
                                    // else kPartRowLayers / prompt_chunk in 1..kPartLayersMax (8,192: 2, 16,384: 1)
    bool multi_draft = false;       // also build the round graphs whose drafter block serves 2..16 slots (the tiers
                                    // up to min(slots, 16); the drafter scratch is sized for that tier)
    // M7 (design A6, A7):
    int stage2 = -1;                // stage-2 groups (kStage*), converted in place at start; -1: stage2_from_env()
    bool score = false;             // build the score graphs (prompt chunks with the head on every row) + 254 MB
    int k8_loop_rows = 64;          // prompt chunks up to this many rows run K8 as 32-row slices, above: tiles
    int gdn_log = -1;               // the GDN log (src/engine README "GDN log", docs/LEVERS.md 57): a decode slot's kept
                                    // rows go to a per-slot log of this many rows, replayed by its next windows, and S
                                    // is stored only when the log is full (~1 round in 4 instead of every round; 1-row
                                    // decode rounds no longer run in place). 0 off, 2..kGdnLogMax the rows, -1:
                                    // NIBBLER_GDN_LOG, else kGdnLogDefault. Same bits; 30 x rows x 24,832 B per slot
    int prompt_k8 = -1;             // with dense_w4: the dense_w4 matrices that were K8 keep their K8 form too, and
                                    // prompt chunks run it (dense_a8, the int8 rate) while windows run NVFP4. 1 on,
                                    // 0 off (A1 exact), -1: on unless NIBBLER_PROMPT_K8=0. NOT bit-identical between
                                    // prompt chunks and windows (a deliberate exception to A1; src/engine README)
    // Lossy prompt paths, off by default. -1 inherits the environment. Only single-sequence K8 chunks qualify.
    int prompt_fp4 = -1;
    int prompt_fp4_dense = -1;
    int prompt_fp4_moe = -1;
    int prompt_gdn_ba_fp8 = -1;
    int prompt_fp4_bf16 = -1;
    int prompt_k8_min = -1;         // with prompt_k8: a read of fewer tokens than this runs its chunks NVFP4 (the
                                    // windows' bits, as without prompt_k8); K8 pays only on long reads. -1:
                                    // NIBBLER_PROMPT_K8_MIN, else kPromptK8MinDefault; 0: K8 for every read
    int prompt_r16 = -1;            // with prompt_k8: the K8 prompt chunks keep the hyper-connection streams R in
                                    // BF16 (the PyTorch model's dtype) instead of f32 and round the block outputs y to
                                    // BF16 where they are read (2026-12-16, basalt-0.8-hc-dense H1): fewer bytes per
                                    // hc read, slightly other numbers in long prompt reads; windows, the NVFP4 chunks
                                    // and score mode's decode form unchanged. 1 on, 0 off, -1: on only with
                                    // NIBBLER_PROMPT_R16=1 (default off)
    int prompt_hc2 = -1;            // with prompt_r16: the K8 prompt chunks' hyper-connection reads run the faster
                                    // chunk kernels (hc.h Read::hc2 = kHc2Level; src/kern/hc README "hc2",
                                    // 2026-12-18): the fold once, cheaper gates, a row-wise prep. The streams keep
                                    // prompt_r16's bits; block inputs differ in the last bits. 1 on, 0 off, -1: on
                                    // only with NIBBLER_PROMPT_HC2=1 (default off)
    int prompt_a16 = -1;            // with prompt_k8 and kv8: the K8 prompt chunks' selecting rows attend with q and P
                                    // rounded once to bf16 (one mma per k-step) and ex2.approx (qsa::Layer::a16;
                                    // docs/research/basalt-0.8-attention.md R2). 1 on, 0 off, -1: on with
                                    // NIBBLER_PROMPT_A16=1, else off. NOT bit-identical between prompt chunks and windows
    int prompt_gdnc = -1;           // prompt chunks: the GDN scan in chunked (WY) form on tensor cores, 16 rows at a
                                    // time, f16 operands, f32 sums and state (gdn::chunk_wy; docs/research/
                                    // basalt-0.8-gdn.md R1). 1 on, 0 off, -1: on with NIBBLER_PROMPT_GDNC=1, else off.
                                    // NOT bit-identical between prompt chunks and windows (decode keeps the serial
                                    // scan); score mode follows it only with NIBBLER_SCORE_FORM=prompt (gate)
    int prompt_k4x2 = -1;           // with prompt_k8: the K8 prompt chunks run the routed experts' activations x and h
                                    // as two NVFP4 terms each on mxf4nvf4 (src/kern/moe README "k4x2"; MoeLayer::a4)
                                    // instead of moe_a8's W4A8 H4. 1 on, 0 off, -1: off with NIBBLER_PROMPT_K4X2=0, else
                                    // on (the default since 2026-12-17). Decode, windows and the NVFP4 chunks unchanged; score mode follows it only
                                    // with NIBBLER_SCORE_FORM=prompt (gate)
    // Always on since 2026-12-23 (their switches are gone; the same bits as the forms before them): the K8 prompt tiles
    // on TMA (docs/LEVERS.md 23), the GDN scan and the attention writing out_proj's / o_proj's int8 rows in dense_a8
    // prompt chunks (prompt_qfuse, 26; NIBBLER_QFUSE=0 / gdn / attn only for forward_tests prompt qfuse), pick's
    // partitioned pass in deep decode windows (32) and the routed experts' scales as sc5 codes (66).
    // Lossy decode-only expert budget. Always retain each slot's anchor experts.
    int batch_ecap = 0, batch_ecap_outer = 4;
    // Ultra mode (README "Ultra mode", the server's --ultra): lossy speed levers, all 0 = off (the bits of master).
    int ultra_accept_k = 0;         // lossy acceptance (kernels.h AcceptArgs::relax_k): greedy rows keep a refused draft
    double ultra_accept_alpha = 0;  // among their top k whose probability is >= alpha times the best's (0 < alpha <= 1)
    int ultra_accept_sampled_k = 0;         // lossy acceptance of sampled rows (AcceptArgs::relax_s_k, U2): a draft the
    double ultra_accept_sampled_alpha = 0;  // exact test refused is kept among the row's top k with p >= alpha x the best's
    int wide = 0;                   // wide copy rounds (kMaxWide): the most rows of a one-slot decode window, 0 (off),
                                    // 64 or 128 (the server's default). Needs the chunk path (prompt_chunk > 0). On:
                                    // +~0.6 GB device memory (row buffers, GDN staging, PLE rings of 9 + wide rows) and
                                    // larger snapshot entries (the ring)
    int multi_wide = -1;            // with wide and slots > 1: decode windows of several slots may hold up to `wide`
                                    // rows too (README "Many-row windows of several slots", docs/LEVERS.md 20; the
                                    // same forms and bits as a wide copy round, rows of several slots), so 16..32 slots
                                    // get 2..8 rows each. 1 on, 0 off, -1: on unless NIBBLER_MULTI_WIDE=0
    double host_cache_gib = 0;      // the conversation cache's host tier (README "Host tier"): GiB of pinned Windows
                                    // RAM where evicted conversations keep their KV pages and snapshots (one KV page
                                    // per block; kv8 91,929 tokens per GiB, BF16 49,345, plus ~77 MB per snapshot).
                                    // 0: off. Needs the snapshot pool. Same bits (copies only)
    int qsa_key16 = -1;             // Key16 (src/kern/qsa README "Key16"): an f16 copy of the QSA index keys with
                                    // their norms (660 B per token of the KV pool, inside kv_gib: the pool holds 5.3 %
                                    // fewer kv8 tokens), from which decode windows select (a lower bound per group, exact
                                    // scores only where it cannot decide): the same selection and output bits, fewer
                                    // bytes per round at long context. 1 on, 0 off, -1: NIBBLER_QSA_KEY16=1, else off
    // On-demand KV memory (src/engine/README "On-demand KV memory", docs/LEVERS.md 50): the pool's addresses reserved
    // at start, GPU memory mapped under its pages only as conversations need them (and given back when idle), not
    // its whole size from the start. The same bits. A program that fills the GPU after the start can leave the pool
    // smaller than planned (idle conversations then make room; a request that finds none ends as with a full pool),
    // so off by default. NIBBLER_KV_VMM (1 on, 0 off) wins over it (the tests)
    bool kv_on_demand = false;
    bool tables_gpu = false;        // the gather tables (embedding, n-gram table, drafter codebooks: ~20.3 GiB) in the
                                    // device block instead of mapped pinned Windows RAM (README "Tables in the GPU
                                    // share"): for a machine whose GPU can map too little of Windows' RAM (64 GB: about
                                    // half). The block grows by them, the pinned memory shrinks by them; same bits
    // The PLE n-gram table on the SSD (src/engine/README "N-gram table on the SSD"): the 19 GiB table is not loaded into pinned RAM;
    // each window's and chunk's rows are read from the checkpoint files through a page cache and staged for the
    // gather. The same bytes reach the GPU, so the results are bit-identical. Off: the table is pinned as before.
    bool ngram_ssd = false;
    int ngram_cache_mib = 1024;     // the page cache, 64..65536 MiB (plain host memory, not pinned)
    // 16-bit GDN state (Ultra mode, docs/LEVERS.md U10; src/engine/README "16-bit GDN state"): S of the 30 linear
    // attention layers kept in 16 bits in the slots, the snapshots and the staging (the step still runs in f32):
    // -31.5 MB per slot and per snapshot. Lossy (S is rounded once per store). 1 bf16, 2 f16, 0 off, -1:
    // NIBBLER_GDN16 (1 / b bf16, h f16), else off
    int gdn16 = -1;
};

// A conversation's non-positional state saved from a slot (design A17): GDN states + conv history, QSA TAIL, the
// PLE ring, the DFlash 2 ring (cells and tags), position and last two ids. KV cells stay in their pages.
// rope_delta, media_end: the slot's three-axis position state after images (docs/design/vision.md 4): text cells
// sit at cell + rope_delta; a window row's group start must not lie below media_end. Both 0 without media.
struct SnapshotInfo {
    bool valid = false;
    int pos = 0, prev1 = 0, prev2 = 0;
    int rope_delta = 0, media_end = 0;
};

// The image rows of a prompt read (docs/design/vision.md 2, 3): every media span of the slot's sequence, cells from
// 0 in ascending order (also the spans before the read: they decide its positions), and per span its rows in device
// memory, [rows][2048] BF16 in the span's row order (null for a span that no row of the read falls in). The read's
// tokens hold the pad ids (248056 / 248057) at span cells: the rows replace their embeddings; PLE, the n-gram hash,
// the token history and the drafter keep the pad ids. The rows must be complete (no work pending on them) and stay
// until the read is done.
struct MediaPlan {
    std::span<const MediaSpan> spans;
    std::span<const uint16_t* const> rows;
};

// What one pass returns (from the head of that row).
struct StepResult {
    int argmax = -1;                // largest logit, lowest id among equal ones
    float max_logit = 0, lse = 0;
    int top_id[kTopK]{};            // the kTopK largest logits (value desc, id asc)
    float top_logit[kTopK]{};
    float top_logprob[kTopK]{};
};

// What a window does with its rows (design A10, A11).
enum class Mode {
    prompt,     // known tokens: every row kept, no head (the prompt read)
    score,      // known tokens: every row kept, logits and head results for every row (teacher forcing)
    decode,     // row 0 = the anchor, rows 1.. = drafts: head, accept (A14), commit of the k kept rows
};

// Sampling and limits of one slot in a decode window (device accept, kernels.h; same order as sampler.h).
struct DecodeParams {
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;   // temperature <= 0: greedy (argmax)
    int32_t top_k = 20;
    uint64_t seed = 0;
    float presence = 0.0f, frequency = 0.0f, repetition = 1.0f;
    int32_t last_n = 64;
    int32_t budget = 1 << 30;                // tokens this round may emit at most (max_tokens, context end), >= 1
    std::span<const int32_t> stop_ids;       // besides kEndOfTurn / kEndOfText; the first kMaxStopIds are used
};

inline constexpr int kMaxMaskIds = 2048;                // = kern::kHead2MaxCand
inline constexpr int kMaskWords = (kVocab + 31) / 32;   // a bitmask row: bit (id & 31) of word (id >> 5); = grammar::kMaskWords
// The allowed ids of one row: a list (ascending or not, at most kMaxMaskIds ids: the head rescores exactly these), or
// a bitmask of kMaskWords words (any number: the head screens within it, kern::kHead2Bits). Neither: no mask.
struct RowMask {
    std::span<const int32_t> ids;
    const uint32_t* bits = nullptr;
    bool empty() const { return ids.empty() && !bits; }
};

// One slot's piece of a joint prompt chunk (Core::prompt_joint): its tokens at its next positions.
struct JointSeq {
    int slot = 0;
    std::span<const int32_t> tokens;
};

// One slot's part of a window. Rows of a slot sit at its next positions: tokens[0] at position(slot), ...
struct WindowIn {
    int slot = 0;
    std::span<const int32_t> tokens;         // 1 .. kMaxWindow rows; decode: [anchor, d_1, .., d_{W-1}]
    const DecodeParams* decode = nullptr;    // decode mode; null = greedy without limits
    int force_keep = -1;                     // decode mode, tests: keep exactly this many rows (0..W), emit nothing
    bool full_head = false;                  // stage-2 head: the rows need exact lse / logprobs (want_info)
    bool draft = false;                      // decode mode: also run the DFlash 2 block for the slot's new anchor
                                             // -> WindowOut::draft (needs CoreOptions::drafter). The drafted slots
                                             // come first in the window; more than one needs CoreOptions::multi_draft
    std::span<const int32_t> leaves;         // the draft tree (decode, >= 2 rows, no force_keep): up to kMaxLeaves
                                             // other candidates for row 1's position, children of row 0 (README
                                             // "Draft tree"); a window holds at most 2 x min(slots, 16) of them
    int spec = 0;                            // speculative sampling (design A14 "rs", sampled decode slots only):
                                             // kSpecDraw: the drafter block draws this slot's next drafts from its
                                             // distribution q; kSpecAccept: tokens[1..] are the drafts of the slot's
                                             // last kSpecDraw block (a prefix of them), accepted by the rule
    // Masked rows (README "Call names", a forced tool call's name; README "Grammar masks", structured output; decode,
    // Core::masks(), windows of <= kMaxWindow rows): empty, or one RowMask per row, the chain's rows then the leaves. A
    // row's mask restricts its head to the allowed ids, so its choice, top-k and logprobs are those of the distribution
    // renormalised over them. Rows with an empty mask are unchanged.
    std::span<const RowMask> allow;
};
inline constexpr int kSpecDraw = 1, kSpecAccept = 2;
inline constexpr int kMaxLeaves = 2;

inline constexpr int kFinishNone = 0, kFinishStop = 1, kFinishLength = 2;

struct WindowOut {
    int keep = 0;                            // rows committed: the slot advanced by keep positions
    int emitted = 0;                         // decode: t_0 .. t_{emitted-1} (emitted == keep unless forced)
    int finish = kFinishNone;                // decode: a stop token was emitted (last) or the budget is used up
    int taken = 0;                           // decode with leaves: 1 + the leaf kept after row 0 (keep = 2; token[1]
                                             // is that leaf row's choice), 0: the chain as without leaves
    int32_t token[kMaxWide]{};               // (kMaxWide: a wide copy round's rows; other windows use <= kMaxWindow)
    int32_t choice[kMaxWide]{};            // decode: the token every row chose (also beyond the cut; leaves after
                                             // the slot's own rows)
    bool drafted = false;                    // WindowIn::draft: drafts for the anchor token[emitted - 1] at the
    int32_t draft[kDraftCount]{};            // slot's new position, d_1..d_7, and the walk's share q_j of each
    float draft_q[kDraftCount]{};            // (design A13's calibration input)
    int32_t alt[kDraftAlt]{};                // drafted: the selector's 2nd and 3rd candidate for d_1, then the walk
    float alt_q[kDraftAlt]{};                // from the 2nd (d_2'..d_7'), with their shares (src/kern/draft README)
};

// The sampled drafts of a slot's last WindowIn::spec kSpecDraw block (tests; src/kern/draft DraftQ): the anchor
// position they were drawn for, the drafts, and per row e the 16 candidate ids with their probability under q_e.
struct DraftQView {
    int pos = 0, on = 0;
    int32_t draft[kDraftCount]{};
    int32_t pad[7]{};
    int32_t id[kDraftCount][16]{};
    float q[kDraftCount][16]{};
    float v[kDraftCount][16]{};              // the row's scores before the sampler
};

// Fingerprint of one slot's committed state (tests): u64 sums of mixed words, order-sensitive by index.
struct Fingerprint {
    uint64_t gdn = 0;      // 30 layers: S and conv history
    uint64_t tail = 0;     // QSA TAIL entries of positions 4 floor(pos/4) .. pos-1 (the others are stale)
    uint64_t kv = 0;       // K, V cells of positions < pos and the group keys of complete groups, 10 layers
    uint64_t ring = 0;     // PLE ring rows of positions pos-9 .. pos-1
    uint64_t draft = 0;    // DFlash 2 ring cells of positions pos-2047 .. pos-1 (0 without the drafter)
    int pos = 0, prev1 = 0, prev2 = 0;
    bool operator==(const Fingerprint&) const = default;
};

// Debug pass output (ref_match): the streams after every layer as forward_ref dumps them, routing and injection.
struct DebugResult {
    std::vector<float> streams;     // [41][8192]: 0 = the four embedding copies, l + 1 = after layer l
    std::vector<int> experts;       // [40][8]
    std::vector<float> weights;     // [40][8]
    std::vector<float> inject;      // [40][2][4]: attention read, MLP read
    std::vector<float> h;           // [2048] final mixer output
};

// GPU time of one pass and of each kernel family alone (graphs of only that family's launches, same buffers).
struct Profile {
    double pass_ms = 0, body_ms = 0;              // with and without the final mixer + head
    struct Family {
        std::string name;
        int kernels = 0;
        double ms = 0;
        double bytes = 0;                         // weight + state bytes the family reads per pass (byte model)
    };
    std::vector<Family> families;
    int kernels = 0;                              // in the full pass graph
    double bytes = 0;                             // byte model of the whole pass
    double read_gbps = 0;                         // best plain read of 1 GiB in the device block: the measured rate
};

// What Core::open chose for the two pools, also when it failed after the memory plan (planned): the server retries an
// out-of-memory start with smaller auto pools from these.
struct OpenInfo {
    bool planned = false;
    double kv_gib = 0;
    bool kv_auto = false;
    int snapshots = 0;
    bool snapshots_auto = false;
};

// The engine's buffers in the device block, by what sizes them (MemoryReport::engine_parts, --plan's need.engine*):
// rows: the decode window's row buffers and scratch ("engine:" tags; --copy-wide); prompt: the prompt chunk's
// buffers (--prompt-chunk); slots: per-slot state (--slots); drafter: the DFlash 2 drafter's buffers and rings; kv: the
// KV pool's pages (--kv-gib, --kv8, --ctx through the auto pool); key16: Key16's copy (--qsa-key16, inside kv_gib);
// other: the rest (control copies, head tables, logits, debug). The parts sum to the block less the weights and the
// 16 MiB margin.
enum EnginePart : int { kPartRows, kPartPrompt, kPartSlots, kPartDrafter, kPartKv, kPartKey16, kPartOther, kEngineParts };

// What a start with these options would take, from Core::plan (no CUDA context, no weights read).
struct MemoryReport {
    std::array<double, kEngineParts> engine_parts{};   // of device_engine, by EnginePart
    SystemMemory system;
    PoolPlan pool;                  // pool.ok false: pool.error says why the start would fail and what to do;
                                    // pool.advice: the GPU share range that fits
    double device_weights = 0;      // the weights' part of the device block
    double device_tables = 0;       // of it, the gather tables (CoreOptions::tables_gpu; else 0: they are pinned)
    double device_engine = 0;       // the engine's buffers with the KV pool (the rest of the block)
    double device_before = 0;       // as given: what the server takes before the engine (the vision tower)
    double device_graphs = 0;       // the CUDA graphs the start builds after the block (an estimate; memplan.h)
    double pinned_tables = 0, pinned_snapshots = 0, pinned_buffers = 0, pinned_host = 0;
    double host_ngram_cache = 0;    // --ngram-ssd's page cache: plain Windows RAM, not pinned (0 without the option)
    int kv_tokens = 0;              // the KV pool's tokens (all slots together)
    int max_context = 0, slots = 0;
    bool dense_w4 = false;          // dense_w4 would be on (a side file found; its hash is checked only at a start;
                                    // false with CoreOptions::w4_off, without the file or a stage set without it)
};

class Core {
public:
    // Loads the checkpoint (no drafter), verifies placement, re-lays out the experts, builds the graphs. On failure
    // returns nullptr and sets *error. Call on the thread that will launch (the launch thread). `info`, if given,
    // says what the memory plan chose.
    static std::unique_ptr<Core> open(const CoreOptions& options, std::string* error, OpenInfo* info = nullptr);
    // The memory plan of a start with `options` on this machine as it is now, without starting: the options, the load
    // plan (file headers), the block's sizes and memplan.h, no CUDA context (it can run beside a GPU program).
    // `device_before`: the device bytes the caller takes before Core::open (the server's vision tower). `machine`:
    // the machine's memory to plan against (gpu::system_memory(), or as Engine::plan adjusts it for a running server
    // the start would replace). False and *error when it cannot be made (model files unreadable, an option out of
    // range).
    static bool plan(const CoreOptions& options, double device_before, const SystemMemory& machine, MemoryReport* out,
                     std::string* error);
    ~Core();
    Core(const Core&) = delete;
    Core& operator=(const Core&) = delete;

    int slots() const;
    int max_context() const;
    int kv_tokens() const;          // capacity of the KV pool (all slots together)
    // Tokens the slot's sequence holds (its next position).
    int position(int slot) const;
    // The slot's three-axis position state (SnapshotInfo): text cells sit at cell + rope_delta; 0 without media.
    int rope_delta(int slot) const;
    int media_end(int slot) const;
    // Starts an empty sequence in the slot: zero GDN state, KV pages returned to the pool, position 0.
    bool reset(int slot, std::string* error);

    // Prompt chunks (design A16, M3): reads `tokens` at the slot's next positions through the chunk graphs (chunks of
    // at most CoreOptions::prompt_chunk, each in the smallest bucket that holds it), every row kept, no head. Leaves
    // the same state as reading them one by one (GDN, KV, group keys, TAIL, PLE ring, last ids); with the drafter, the
    // ring cells of the last kDraftReach of these positions. progress(tokens read so far) after every chunk; false
    // stops the read (the slot then holds the chunks read so far) and prompt() returns false with an empty error.
    // nv4 (prompt_k8 only): as prompt_start's w4 (-1: by the read's length, prompt_k8_min).
    bool prompt(int slot, std::span<const int32_t> tokens, const std::function<bool(int)>& progress, std::string* error,
                int nv4 = -1);
    bool has_drafter() const;
    bool masks() const;          // WindowIn::allow works: the stage-2 head is in effect (CoreOptions::stage2 kStageHead)
    int leaf_capacity() const;   // leaves (draft tree) one window may hold in all slots together; 0 = no tree
    int wide_rows() const;       // CoreOptions::wide in effect: rows a one-slot decode window may hold (0: kMaxWindow)
    int multi_rows() const;      // rows a decode window of several slots may hold: wide_rows() with multi_wide, else
                                 // kMaxWindow (more than kMaxWindow: no leaves, no masked rows in that window)
    int multi_drafts() const;    // drafted slots a window of more than kMaxWindow rows may hold (kDraftSlotsMany when
                                 // its graphs are built, else kDraftSlotsPerCall); a narrower window kDraftSlotsPerCall
    int prompt_chunk() const;   // 0: no chunk path
    unsigned stage2() const;    // the stage-2 groups in effect (kStage*; unsupported requests are dropped)
    bool prompt_k8() const;     // CoreOptions::prompt_k8 in effect: prompt chunks run K8 where windows run NVFP4
    int prompt_k8_min() const;  // with prompt_k8: reads shorter than this run NVFP4 chunks (0: none)
    bool prompt_r16() const;    // CoreOptions::prompt_r16 in effect: the K8 prompt chunks keep the streams in BF16
    int prompt_hc2() const;     // CoreOptions::prompt_hc2 in effect: the hc::Read::hc2 level of the K8 chunks (0: off)
    bool prompt_qfuse() const;  // prompt_qfuse in effect (dense_a8 groups only; off with NIBBLER_QFUSE=0)
    // --ngram-ssd: true when the table stays on the SSD, and the page-cache counters since open (0 without it).
    bool ngram_on() const;
    void ngram_totals(uint64_t* requested, uint64_t* hit, uint64_t* reads, uint64_t* wait_us) const;
    // dense_w4 calibration (debug; only with NIBBLER_W4_HESS=<dir> at open, else false): writes the input Hessians
    // the prompt chunks accumulated, <dir>/L<ll>_<what>.f32 ([K][K] f32, the 128 x 128 tiles on and above the
    // diagonal; the lower ones 0) and <dir>/hess.json (layer, what, K, rows per matrix).
    bool hess_dump(std::string* error);
    // QSA pruning study (debug; only with NIBBLER_DUMP_QSA=<dir> at open, else false): writes the index queries of
    // every 64th position the prompt chunks read and the slot's group keys, attention layers 0, 4, 8 (core.cpp).
    bool qsa_dump(int slot, std::string* error);

    // Score mode (design A7; needs CoreOptions::score and the chunk path): reads `tokens` like prompt() and returns
    // for every position i the head's distribution over the next token (ScoreRows). gather: empty, or [n][kScoreTop]
    // ids per position (a reference's top ids) whose log-probabilities and outside mass are returned too. The
    // logits are the decode path's bit for bit (same canonical head product, A1).
    bool score(int slot, std::span<const int32_t> tokens, std::span<const int32_t> gather, ScoreRows* out,
               std::string* error);
    // The same with the routed experts given (forced routing, the gate's precise form, tests/gate/README.md): force =
    // [n][kLayers][8] experts in rank order per position (e.g. a reference's ScoreRows::experts); the weights are the
    // row's own router probabilities of these experts. Empty: free routing (forcing a run's own experts gives its
    // bits again).
    bool score(int slot, std::span<const int32_t> tokens, std::span<const int32_t> gather, std::span<const uint8_t> force,
               ScoreRows* out, std::string* error, const MediaPlan* media = nullptr);

    // The same prompt read in steps (design A16 "Interleaving", D8; M6), so decode rounds of other slots can run in
    // between. One read at a time. prompt_start copies the tokens and runs nothing; each prompt_run runs either the
    // whole next chunk (parts <= 0, or the chunk-part graphs were not built) or up to `parts` sub-graphs of it, and
    // after the last chunk the DFlash ring commit. *read = tokens of the read whose chunks are complete; *finished
    // when the read is done (the slot then holds the same state as after prompt()). prompt_abort drops a read; a
    // slot left in the middle of a chunk holds a mixed state and must be reset or resumed before it is used again.
    // w4 (prompt_k8 only): 1 the chunks run NVFP4 (as windows), 0 K8, -1 by the read's length (prompt_k8_min). A read
    // cut into pieces (Batch) decides once for the whole rest and passes it to every piece.
    // media: the read's image rows and the sequence's spans (MediaPlan; null: text only). Every piece of a read with
    // images gets the same plan. Without one, a read must not start within 4 cells after an image (its first group
    // start would be an image row: its position comes only from the plan).
    // snap (README "Snapshot inside the chunk"): a position inside the read, at most snapshot_reach() before its end,
    // whose state the chunk that covers it keeps aside; once the read has finished, snapshot_save_staged saves it
    // (-1: none). The read itself is unchanged.
    bool prompt_start(int slot, std::span<const int32_t> tokens, std::string* error, int w4 = -1,
                      const MediaPlan* media = nullptr, int snap = -1);
    int snapshot_reach() const;   // 0: prompt_start takes no snap (no chunk path or no snapshot pool)
    bool prompt_run(int parts, int* read, bool* finished, std::string* error);
    void prompt_abort();
    int prompt_slot() const;    // -1: no read in progress
    bool prompt_parts() const;  // prompt_run(n > 0) runs parts of a chunk (CoreOptions::chunk_parts, the chunk path)
    bool prompt_mid_chunk() const;
    // Measurement only (forward_tests parallel interleave, docs/LEVERS.md 29): chunks read in parts take this many rows
    // (a bucket up to the part chunk, whose part graphs exist; the far guard off), 0: the layout's own choice. The same
    // bits either way (a part is a cut of the same node sequence, the chunk size changes no bit).
    void set_part_chunk(int rows);
    // Joint prompt chunks (docs/LEVERS.md 21, README "Joint prompt chunks"): the pieces of several slots' reads in one
    // prompt chunk, the NVFP4 form (the windows' bits and those of each piece read alone with w4 = 1), whole, then
    // each slot's DFlash ring commit; every slot then holds what prompt() of its piece would have left. Text only, no
    // read in progress (prompt_slot() == -1), distinct slots, 1 .. joint_slots() of them, each piece 1 .. 2047 tokens,
    // joint_rows() rows in all, and joint_keys(position + piece) summed over the slots at most joint_key_cap().
    // Runs synchronously. joint_rows() 0: the core was opened without them (one slot, no chunk path, score mode, or
    // NIBBLER_JOINT_READ=0).
    bool prompt_joint(std::span<const JointSeq> seqs, std::string* error);
    int joint_rows() const;
    int joint_slots() const;
    int joint_keys(int end) const;   // the f16 group keys a piece ending at `end` takes in the attention's scratch
    int joint_key_cap() const;
    static int joint_keys_of(int end);

    // KV pages (design A17): pages of the shared pool are reference counted; a slot holds one reference on each page
    // of its page table, and the conversation cache holds references on the pages of idle conversations.
    // On-demand memory (README "On-demand KV memory"; NIBBLER_KV_VMM=0: the fixed pool in the block): the pool's
    // addresses are reserved at start and memory is mapped only under the pages that need it. kv_free_pages() counts
    // the free pages with memory under them; kv_room(need) maps more until `need` have it (a batch more) and returns
    // kv_free_pages(): short when the pool's pages are all taken or the GPU has no memory left, and the conversation
    // cache then makes room as with a full fixed pool. Ask it before a read or a round takes pages, so neither runs
    // out halfway. kv_trim() gives back free pages' memory above 1 GiB (down to 256 MiB); the engine calls it when
    // idle. kv_mapped_gib(): the pool's memory now (the fixed pool: all of it). With the fixed pool kv_room is
    // kv_free_pages and kv_trim does nothing.
    int kv_free_pages() const;
    bool kv_on_demand() const;     // the pool's memory is mapped on demand (CoreOptions::kv_on_demand)
    int kv_unused_pages() const;   // every free page, with memory or without (tests: "a full pool", "one eviction")
    int kv_room(int need);
    void kv_trim();
    double kv_mapped_gib() const;
    // Test only (tests/engine/kvvmm_tests): the on-demand pool maps at most `gib` (0: no cap), as if the GPU had no
    // more memory; a map beyond fails as out of memory.
    void set_kv_map_cap(double gib);
    std::span<const int> slot_pages(int slot) const;   // page ids for positions 0, 256, ..
    void retain_pages(std::span<const int> pages);
    void release_pages(std::span<const int> pages);
    int page_refs(int page) const;
    // Up to n free pages out of the pool, one reference each (back with release_pages): tests, and the host tier's
    // restores (the pages the copies fill).
    std::vector<int> take_pages(int n);

    // Host tier (CoreOptions::host_cache_gib; README "Host tier"): blocks of one KV page each in pinned Windows RAM,
    // where the conversation cache keeps conversations it evicts from the KV pool. The copies run on a copy stream
    // of their own beside the rounds, each after the work queued on the main stream so far; host_fence marks the
    // copies queued so far, host_done / host_wait tell when they are complete. A page or snapshot entry that a queued
    // copy reads or writes must not be used otherwise before its fence is done (the caller keeps it aside); blocks
    // need no fence (all copies run on the one copy stream, in order).
    int host_blocks() const;                // 0: off
    size_t host_block_bytes() const;        // one KV page
    int host_snapshot_blocks() const;       // blocks one snapshot entry takes
    bool host_put_pages(std::span<const int> pages, std::span<const int> blocks, std::string* error);
    bool host_get_pages(std::span<const int> blocks, std::span<const int> pages, std::string* error);
    bool host_put_snapshot(int entry, std::span<const int> blocks, std::string* error);
    // The entry takes `info` at once and its bytes once the fence is done.
    bool host_get_snapshot(std::span<const int> blocks, const SnapshotInfo& info, int entry, std::string* error);
    bool host_fence(uint64_t* fence, std::string* error);
    bool host_done(uint64_t fence);         // also true after a copy error (host_wait reports it)
    bool host_wait(uint64_t fence, std::string* error);
    // true: the caller waits for the copies right after queueing them, so a copy may hold the host until it is done
    // (host-to-host copies, the snapshot entries, then run plain: twice the batch call's rate); false: copies never
    // hold the host for long
    void set_host_wait(bool on);
    // The disk store (README "Disk store", cache_disk.cpp) reads and writes blocks in place: block b's page bytes
    // (host_block_bytes(), 4 KiB aligned) and its Key16 copy (host_k16_bytes(); null and 0 without Key16). Only for
    // blocks no queued copy reads or writes (the caller waits for the fences first).
    uint8_t* host_block(int block) const;
    uint8_t* host_block_k16(int block) const;
    size_t host_k16_bytes() const;
    // What a stored KV page and snapshot entry depend on besides the weights: the stage-2 groups (kv8 among them),
    // Key16, the prompt forms and chunk, 16-bit GDN state, the side file's SHA-256 and the byte layout of a page and of
    // a snapshot entry. A conversation stored under one text is resumed only by an engine with the same text.
    std::string cache_fingerprint() const;

    // Snapshots (design A17) in the pinned host pool of CoreOptions::snapshots entries.
    int snapshot_count() const;
    size_t snapshot_bytes() const;     // one entry
    // Saves the slot's state at its position into `entry` (after the copy finishes).
    bool snapshot_save(int slot, int entry, std::string* error);
    // Saves the state at the snap position of the slot's last read (prompt_start) into `entry`; only right after that
    // read finished (before the slot moves, is reset or resumed, or another read starts), else false with *error.
    bool snapshot_save_staged(int slot, int entry, std::string* error);
    // Exact repeats (docs/LEVERS.md 84, README "Exact repeats"): the state a read ended with (the slot at P - 1, the
    // prompt's last token not yet read) into `entry`, in two steps around the slot's first decode window, so its first
    // token waits for none of the copy. end_save_begin right after the read (nothing pending): TAIL, which that window
    // changes. end_save_finish right after that window: the GDN states (it stages its rows and stores none: the lazy
    // commit), the PLE ring (one window never reaches the 9 rows below the point) and the DFlash ring (only kept rows
    // land; a window of more rows than the ring's spare cells has it copied before it runs). The copies are queued on
    // the stream, nothing waits; the entry is valid once end_save_finish says *saved. *saved false (no error): that
    // window ran the slot in place (no GDN log), or it was not the slot's first; the entry stays empty. A reset,
    // resume or read of the slot drops a pending save, as does end_save_drop. *begun false (no error): the slot is not
    // at the end of a read (a chunk job or uncommitted rows), nothing is saved.
    bool end_save_begin(int slot, int entry, bool* begun, std::string* error);
    bool end_save_finish(int slot, bool* saved, std::string* error);
    void end_save_drop(int slot);
    SnapshotInfo snapshot_info(int entry) const;
    // Resumes a conversation in `slot` (any earlier content is dropped): the state of snapshot `entry` at position
    // p = its pos; `history` = the conversation's token ids (at least p; positions < p go into the token history the
    // penalties read); `pages` = the pages holding positions < p (ceil(p / 256)). adopt = true: the caller's
    // references move to the slot; false: the slot takes its own. If the page holding p is not full and someone
    // else holds it too, the slot gets a copy (writes go only to pages the slot alone holds; design A17 "fork").
    bool resume(int slot, int entry, std::span<const int32_t> history, std::span<const int> pages, bool adopt,
                std::string* error);

    // One decode pass of `token` at the slot's next position; the slot advances by one. logits = false skips the
    // final mixer and the head (prompt tokens whose prediction nobody reads). `out` may be null then.
    // (A window of one row: Mode::score or Mode::prompt.)
    bool step(int slot, int token, bool logits, StepResult* out, std::string* error);

    // One round (design A10): the rows of up to kMaxWindowSlots slots, at most kMaxWindow rows in all, in one graph
    // launch. Every slot advances by its out[i].keep. `out` has one entry per `in` entry. With `wide`, a decode window
    // without leaves or masks and any prompt window may hold up to wide_rows() rows of one slot / multi_rows() of
    // several (Mode::prompt: joint prompt reads, src/engine README "Joint prompt windows").
    bool window(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out, std::string* error);
    // Head results of row `row` of the last window that computed logits (rows in window order).
    bool row_result(int row, StepResult* out, std::string* error) const;
    // GPU-side cost of the last window: the bucket it ran in.
    int last_bucket() const;
    // Distinct routed experts of the last window's last MoE layer (layer 39) - the expert union of one layer.
    int last_experts(std::string* error) const;
    // NIBBLER_TRIM_STATS (measurement): every row's routed experts of the last full round, [40][32][8]; else null.
    const int32_t* expert_stats() const;
    // The model view (README "Model view"): every row's routed experts of the last full window (decode, score),
    // [kMaxWindow][kLayers][8] bytes in rank order, row r of the window at r * kLayers * 8 (the leaves after their
    // slot's chain, as row_result). Pinned mapped host memory the top-k kernels write inside the graph: valid after
    // window() returns, until the next window or prompt read. Rows beyond the window's live rows are stale.
    const uint8_t* routes() const;
    // Host clocks of the last step(): the cudaGraphLaunch call and the spin wait for the done word after it (us).
    double last_launch_us() const;
    double last_wait_us() const;

    // The f32 logits row of the last pass that computed logits (kVocab values); read_logits_row: row `row` of it.
    bool read_logits(float* dst, std::string* error) const;
    bool read_logits_row(int row, float* dst, std::string* error) const;

    // Tests (CoreOptions::test_hooks): one saved copy per slot of its GDN state, TAIL, position and last two ids, put
    // back by restore_state (KV cells and ring rows are position-addressed and need no copy, A11).
    bool save_state(int slot, std::string* error);
    bool restore_state(int slot, std::string* error);
    bool fingerprint(int slot, Fingerprint* out, std::string* error);
    // Fingerprint of logits row `row` of the last window with logits.
    bool logits_hash(int row, uint64_t* out, std::string* error);
    // The slot's sampled drafts and their q rows (speculative sampling, WindowIn::spec).
    bool draft_q(int slot, DraftQView* out, std::string* error);
    // The drafter's last round, pass slot `s` (tests, the tree-cut study): row e's 16 candidate ids `cand[7][16]` and
    // the selector's lattice `lattice[7][16][16]` (row e's scores given predecessor candidate pp of row e - 1; row 0's
    // predecessor is the anchor, so its 16 lines are equal).
    bool draft_lattice(int s, int32_t* cand, float* lattice, std::string* error);
    // Rows 0..rows-1 of the last window's tap of layer NIBBLER_CUT_TAP (`mixed` of its attention read, [rows][2048]
    // f32; test_hooks only, the tree-cut study).
    bool cut_taps(int rows, float* out, std::string* error);

    // ref_match: one pass through the debug graph; `force` = [40][8] experts in rank order or null (free routing).
    bool step_debug(int slot, int token, const int* force, StepResult* out, DebugResult* dbg, std::string* error);

    // Times the pass (best and median of `reps` launches) and each kernel family alone. Uses (and resets) `slot`.
    // window: empty = one score row; else a greedy decode window of these tokens (up to wide_rows() rows; the
    // family graphs then include the head, body_ms is 0), timed again and again from the same state.
    bool profile(int slot, int reps, Profile* out, std::string* error, std::span<const int32_t> window = {});

    // Puts the calling thread on an X925 core at THREAD_PRIORITY_HIGHEST (gpu::pin_launch_thread); -1 on failure.
    static int pin_launch_thread();

    std::string startup_report() const;   // device, load time, placement, budget, graph sizes
    double load_seconds() const;

    struct Impl;

private:
    explicit Core(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::engine
