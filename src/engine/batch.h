// batch.h - several requests at once on the Core's slots (design A18, D8, A17; milestone M6): requests wait in a
// queue for a free slot; a request's prompt is matched against the conversation cache (cache.h) and only the rest is
// read; prompt reads run one at a time, the shortest rest first (read_order.h), in chunk parts interleaved with the
// decode rounds of the other slots (short reads of several slots share prompt windows, lever 21); every
// decode round puts the rows of all decoding slots (anchor + drafts each) into one window, so one weight stream
// serves them all, with the drafter block for every slot that wants DFlash drafts. The rows are shared out by the
// rule of design A13 across the slots. Cancellation per request between rounds. Used by the Engine (engine.cpp) and
// by the tests; one thread (the launch thread) calls everything.
#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/engine/cache.h"
#include "src/engine/core.h"
#include "src/engine/corpus.h"
#include "src/engine/generate.h"
#include "src/engine/mrope.h"
#include "src/engine/policy.h"
#include "src/engine/read_order.h"

namespace fp4::server {
class RouteLog;
}

namespace fp4::engine {

struct BatchConfig {
    int slots = 0;                  // slots used (0: all of the core's, at most kMaxWindowSlots)
    double prompt_slice_ms = 0;     // prompt work between two decode rounds while other slots decode (D8; 0: one
                                    // chunk part, the design's "at most one sub-graph": 2 layers of an 8,192-row chunk
                                    // with 8 slots). Larger (--prompt-slice-ms, 2026-12-20): long reads queued behind
                                    // writers finish sooner, the writers get fewer rounds (README "Many readers behind
                                    // writers": 8 agents, 600 ms, first token 18.5 -> 4.5 s; a lone writer beside a
                                    // 64K read stalls 0.7 s at a time)
    double agent_slice_ms = 0;      // lever 22 (README "The automatic slice"): the slice while no decoding slot is
                                    // watched (BatchRequest::watched); the larger of this and prompt_slice_ms applies
                                    // then. So agents get their first token sooner and a chat beside a read never
                                    // waits more than one chunk part. 0: off (the server's default too)
    int window_prompt_max = kMaxWindow;   // prompt pieces up to this many tokens go through 32-row windows
    int interleave_chunk = 0;       // while other slots decode, prompt segments of at most this many tokens (shorter
                                    // chunk parts: shorter gaps for the writers, slower reads; 0: no limit)
    int whole_prompt_max = 256;     // a chunk-path segment of at most this many tokens is read whole even while other
                                    // slots decode (one gap of one short chunk, 60-90 ms, instead of 10 rounds with
                                    // a slot missing; M8); 0: always in chunk parts
    int snapshot_min_gap = 16;      // a snapshot point closer than this to the restart point or another is skipped
    int snapshot_root_min = 256;    // the end of the first turn is a snapshot point only this far into the prompt
    bool slot_costs = true;         // the planner's round cost T(slots, rows) per slot count (M8); false: the one-slot
                                    // table T(rows) with one learnt offset (M6)
    int snap_stride = 0;            // > 0 (2026-12-17, off by default; README "Snapshots along long reads"): a long
                                    // read also takes a snapshot every this many tokens (rounded up to whole prompt
                                    // chunks, at the chunk ends the read has anyway) and one where the prompt leaves
                                    // the longest cached prefix (kForkMin or more past the restart point), so a new
                                    // question about the same long document resumes near its end instead of re-reading it
    int repeat = -1;                // exact repeats (docs/LEVERS.md 84, README "Exact repeats"): a read's end is kept as a
                                    // snapshot entry of its own (ConvCache::end_begin), so the same prompt again reads
                                    // nothing. 1 on, 0 off, -1: on unless NIBBLER_REPEAT=0
    int copy_corpus_mib = 0;        // > 0 (docs/LEVERS.md 12, off by default; README "Copy corpus"): a ring of this many
                                    // MiB (tokens and index) of what earlier requests read new and wrote, from which
                                    // later requests' lookup drafts copy (corpus.h); requests with a salt stay out
    bool read_ahead = false;        // docs/LEVERS.md 54 (README "Read ahead"; the Engine's default, NIBBLER_READ_AHEAD=0
                                    // off): a reply with thinking and no call is read again while the batch idles, in
                                    // the form a client that drops the thinking sends it back, so that client's next
                                    // turn finds it cached (ahead_step). Needs the cache and the chunk parts (slots > 1)
    int read_ahead_min = 64;        // reads ahead shorter than this are not worth a launch (> kMaxWindow: chunks only)
};

inline constexpr int kDoneCancelled = -1, kDoneError = -2;

struct BatchDone {
    int finish = kFinishNone;       // kFinishStop, kFinishLength, kDoneCancelled or kDoneError
    std::string error;
    int slot = -1;
    int prompt_tokens = 0, cached = 0, generated = 0, rounds = 0;
    int64_t drafts_offered = 0, drafts_accepted = 0;
    int64_t prediction_accepted = 0;   // of drafts_accepted: from GenConfig::prediction (Generator::prediction_accepted)
    int64_t edit_accepted = 0;         // ... in rounds that drafted from edit copy's proposals (Generator::edit_accepted)
    int64_t corpus_accepted = 0;       // ... from the copy corpus (Generator::corpus_accepted)
    int64_t edit_learnt = 0;           // replacements edit copy learnt (Generator::edit_learnt)
    double queued_ms = 0, prompt_ms = 0, decode_ms = 0, ttft_ms = -1;   // ttft: from add() to the first tokens
    CacheDivergence divergence;        // lever 47: ConvCache::find's report (ideal -1: none)
};

// One image or video frame group of a request (fp4::MediaRows of src/server/engine_api.h; docs/design/vision.md 5).
struct MediaInput {
    MediaSpan span;                         // its pad cells in the prompt and its merged grid
    uint64_t key = 0;                       // content hash: the conversation cache matches its cells by it
    const uint16_t* rows = nullptr;         // device [rows][2048] BF16
    std::shared_ptr<const void> owner;      // keeps rows alive while the request runs
};

// A request's media against its prompt: spans in order and inside it, grids > 0 (gh 0: the test form of mrope.h),
// rows given, every span cell a pad and one kind of pad per span (any ids for the test form), every pad of the prompt
// in a span, and the last prompt token's group start at or after the last span's end (its window rows need no
// table, design 3.4). False with *why. No media: true.
bool media_check(std::span<const int32_t> prompt, std::span<const MediaInput> media, std::string* why);

struct BatchRequest {
    std::vector<int32_t> prompt;
    std::vector<MediaInput> media;            // images and video groups (ascending cells); empty: text only
    GenConfig cfg;
    bool want_info = false;
    // Called on the batch's thread. progress(read incl. cached, total, cached) while the prompt is read: at its start,
    // after every whole prompt chunk (8K) and at the end of every window and segment.
    std::function<void(int, int, int)> progress;
    std::function<void(const Round&)> tokens;
    std::function<void(const BatchDone&)> done;
    std::function<bool()> cancelled;          // polled before every step
    std::function<void(int slot)> prompt_read;   // tests: the prompt is read (slot holds prompt[0 .. P-2])
    uint64_t route_tag = 0;                   // the model view: RouteRecord::request of this request's routes
    std::string salt;                         // cache_salt: the cache matches only conversations with the same salt
    // cache_prompt: false bypasses the conversation cache as if it were off (a cold read, no snapshots, nothing kept
    // at the end); only make_room may still evict idle conversations when the KV pool has no pages for the read
    bool cache = true;
    // Someone watches its tokens arrive (a chat; RequestSpec::watched): while it writes, other requests' prompt reads
    // take one chunk part per decode round, never BatchConfig::agent_slice_ms. False: an agent or a client that waits
    // for the whole answer, whose rounds may wait for a longer slice. Only when the slice is taken, never the tokens.
    bool watched = true;
};

class Batch {
public:
    Batch(Core& core, ConvCache* cache, const BatchConfig& cfg);
    ~Batch();

    uint64_t add(BatchRequest r);
    // One step: retire cancelled requests, admit queued ones, then one decode round and/or one prompt slice.
    // false: a GPU error the batch could not attribute to one request (the core is then unusable).
    bool step(std::string* error);
    // The model view (src/server/routes.h): while the log is watched, every decode round appends a record per kept
    // row (route_rows.h) with the row's routed experts (Core::routes). Null (the default): nothing.
    void set_routes(server::RouteLog* log) { routes_ = log; }
    bool busy() const;
    int queued() const { return static_cast<int>(queue_.size()); }
    int running() const;
    // Read ahead (BatchConfig::read_ahead): while the batch is not busy, its caller runs ahead_step as long as
    // ahead_pending says so, checking for new requests between the calls. Each call runs at most one chunk part; the
    // next step() stops a read in flight at once (the request goes first; the read starts over when the batch idles).
    bool ahead_pending() const { return !ahead_.empty(); }
    bool ahead_step(std::string* error);   // false: a GPU error
    // the time the kept reads ahead took (from their start to their end, requests' rounds never come between) and the
    // longest chunk part one ran: the longest a request that came during a read ahead can have waited for it
    double ahead_ms() const { return ahead_ms_; }
    double ahead_part_max_ms() const { return ahead_part_max_ms_; }

    enum class State : uint8_t { idle, waiting, reading, decoding };
    struct SlotView {
        uint64_t id = 0;
        State state = State::idle;
        int prompt = 0, read = 0, cached = 0, generated = 0, max_tokens = 0, pos = 0;
        double tok_s = 0, ttft_ms = -1, prompt_ms = -1;
        double read_ms = 0;          // reading time up to `read` (the last step that moved it)
        float tokens_per_round = 0;
        int64_t drafts_offered = 0, drafts_accepted = 0;
    };
    SlotView view(int slot) const;
    int slots() const { return static_cast<int>(slots_.size()); }
    uint64_t rounds() const { return rounds_; }
    const CopyCorpus* corpus() const { return corpus_.get(); }
    double last_round_ms() const { return last_round_ms_; }
    int last_round_rows() const { return last_round_rows_; }
    // Lever 21: prompt windows that read several slots at once, and their rows; the same for joint prompt chunks
    uint64_t joint_windows() const { return joint_windows_; }
    int64_t joint_rows() const { return joint_rows_; }
    uint64_t joint_chunks() const { return joint_chunks_; }
    int64_t joint_chunk_rows() const { return joint_chunk_rows_; }

private:
    struct Running;
    void admit();
    bool start_read(int s, std::string* error);
    bool prepare_read(int s, bool wait, std::string* error);
    bool open_read(int s, std::string* error);
    bool prompt_slice(bool alone, std::string* error);
    double slice_ms() const;
    bool read_piece(Running& r, bool alone, std::string* error);
    bool joint_read(bool* done, std::string* error);
    bool joint_room(const int (*part)[2], int n);
    bool joint_window(bool* done, std::string* error);
    bool joint_chunk(bool* done, std::string* error);
    bool joinable(int s, int cap) const;
    bool chunk_joinable(int s) const;
    int join_rows(int s, int room) const;
    bool piece_read(int s, bool chunk, std::string* error);
    bool decode_round(std::string* error);
    int next_read();
    int next_joinable(int cap);
    void complete(int s, int finish, const std::string& error);
    void fail_all(const std::string& error);
    void queue_ahead(const Running& r, int finish);
    void stop_ahead();

    Core& core_;
    ConvCache* cache_;
    BatchConfig cfg_;
    std::deque<std::unique_ptr<Running>> queue_;
    std::vector<std::unique_ptr<Running>> slots_;
    std::deque<int> read_order_;    // slots waiting to read, in admission order (next_read picks from it)
    std::vector<ReadWait> read_wait_;   // next_read's ranks, kept to allocate nothing per pick
    int64_t read_total_ = 0;        // prompt tokens read since the start (lever 55: the waiting reads' ageing)
    bool read_fifo_ = false;        // NIBBLER_READ_ORDER=fifo: reads in admission order, as before lever 55
    bool repeat_ = true;            // BatchConfig::repeat resolved
    int reading_ = -1;              // the slot whose prompt is being read
    // Lever 21 (README "Joint prompt windows", "Joint prompt chunks"): reads opened to share the reading slot's prompt
    // windows or chunks, in the order they take over as reading_ (each is open: its conversation, pages and Generator;
    // no chunk of it in progress)
    std::vector<int> joined_;
    bool joint_ = true;             // NIBBLER_JOINT_READ=0: one read per window or chunk, as before lever 21
    bool last_was_decode_ = false;
    RoundCost cost_;                // T(R) of multi-slot rounds
    uint64_t next_id_ = 1, rounds_ = 0, joint_windows_ = 0, joint_chunks_ = 0;
    int64_t joint_rows_ = 0, joint_chunk_rows_ = 0;
    double last_round_ms_ = 0;
    int last_round_rows_ = 0;
    server::RouteLog* routes_ = nullptr;
    std::unique_ptr<CopyCorpus> corpus_;   // BatchConfig::copy_corpus_mib (null: off)
    // read ahead: the replies waiting, oldest first; the front's read is in flight while ahead_slot_ >= 0
    struct Ahead {
        std::vector<int32_t> ids;   // the conversation as the next prompt of a client that drops the thinking starts
        std::string salt;
        int prompt = 0;             // the reply's prompt length: the read resumes at its last turn header
    };
    std::deque<Ahead> ahead_;
    int ahead_slot_ = -1, ahead_conv_ = -1;
    int ahead_pos_ = 0;                               // the next position the read in flight starts a piece at
    std::chrono::steady_clock::time_point ahead_start_;
    double ahead_ms_ = 0, ahead_part_max_ms_ = 0;     // ahead_ms(), ahead_part_max_ms()
};

}  // namespace fp4::engine
