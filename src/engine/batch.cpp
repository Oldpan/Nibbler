// batch.cpp - several requests on the Core's slots: queue, cache match, interleaved prompt reads, joint decode
// rounds (see batch.h).
#include "src/engine/batch.h"

#include "src/engine/route_rows.h"
#include "src/server/routes.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string_view>

namespace fp4::engine {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int32_t kImStart = 248045;   // <|im_start|>
constexpr int32_t kThinkOpen = 248068;     // <think>
constexpr int32_t kThinkClose = 248069;    // </think>
constexpr int32_t kToolCallOpen = 248058;  // <tool_call>
constexpr int32_t kToolCallEnd = 248059;   // </tool_call>
constexpr int32_t kNewline = 198;          // "\n", after <|im_end|> in the chat format
// Read ahead: tokens per piece (one chunk in the 256-row bucket, whose parts are 10 layers; README "Read ahead")
constexpr int kAheadPiece = 256;
constexpr int kMinDraftRows = 3;       // rows left for drafts below which a round runs no drafter block (batch-tp)
// snap_stride: the fork point (4) is taken only this far past the restart point (a cut costs a ring commit and a
// snapshot entry; a shorter rest is cheap to read again)
constexpr int kForkMin = 1024;
// Lever 21's joint chunks (README "Joint prompt chunks"): another read's piece joins the reading slot's only up to this
// many times its length (or 256 rows): a short read waits for the whole chunk, so a long piece would cost it more than
// the weight pass it shares
constexpr int kJointSpread = 4;
// The copy corpus (README "Copy corpus") takes at most this many of a request's new prompt tokens (a long first read
// would push everything else out of the ring; the reply and the newest tool results are what a later request copies)
constexpr size_t kCorpusPromptMax = 65536;

int common_prefix(std::span<const int32_t> a, std::span<const int32_t> b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<int>(i);
}

// The ids the cache matches for a request: its prompt, with media keys in the image and video cells (empty: text
// only, the prompt itself)
void keyed_ids(const BatchRequest& q, std::vector<int32_t>& out) {
    out.clear();
    if (q.media.empty()) return;
    out.assign(q.prompt.begin(), q.prompt.end());
    for (const MediaInput& m : q.media) {
        const bool video = q.prompt[static_cast<size_t>(m.span.cell)] == kVideoPad;
        for (int j = 0; j < span_rows(m.span); ++j) out[static_cast<size_t>(m.span.cell + j)] = media_key(video, m.key, j);
    }
}

// Read ahead: did the client send its last reply's thinking back? The turn header the prompt ends with (from its last
// <|im_start|>: "assistant\n<think>") also opens the previous reply; a thinking there that is not empty says yes, and
// such a client's next turn continues the conversation as written. No earlier reply, or an empty thinking (dropped,
// or the model wrote none): no.
bool keeps_thinking(std::span<const int32_t> p) {
    size_t h = p.size();
    while (h > 0 && p[h - 1] != kImStart) --h;
    if (h == 0) return false;
    const std::span<const int32_t> head = p.subspan(h - 1);
    for (size_t i = h - 1; i-- > 0;)
        if (p[i] == kImStart && i + head.size() < h - 1 && std::equal(head.begin(), head.end(), p.begin() + static_cast<ptrdiff_t>(i)))
            return p[i + head.size()] != kThinkClose;
    return false;
}

}  // namespace

bool media_check(std::span<const int32_t> prompt, std::span<const MediaInput> media, std::string* why) {
    if (media.empty()) return true;
    auto fail = [&](std::string s) {
        if (why) *why = std::move(s);
        return false;
    };
    const int P = static_cast<int>(prompt.size());
    std::vector<MediaSpan> spans;
    spans.reserve(media.size());
    for (const MediaInput& m : media) spans.push_back(m.span);
    std::string err;
    if (!spans_valid(spans, P, &err)) return fail("media: " + err);
    size_t k = 0;   // the first span that ends after cell c
    for (int c = 0; c < P; ++c) {
        while (k < spans.size() && span_end(spans[k]) <= c) ++k;
        const bool in = k < spans.size() && spans[k].cell <= c;
        const int32_t t = prompt[static_cast<size_t>(c)];
        const bool pad = t == kImagePad || t == kVideoPad;
        if (!in) {
            if (pad) return fail(std::format("media: prompt cell {} holds a pad id outside every image", c));
            continue;
        }
        if (spans[k].gh == 0) continue;   // the test form: any ids
        if (!pad) return fail(std::format("media: cell {} of the image at {} holds id {}, not a pad", c, spans[k].cell, t));
        if (t != prompt[static_cast<size_t>(spans[k].cell)])
            return fail(std::format("media: the image at {} mixes image and video pads", spans[k].cell));
    }
    for (size_t i = 0; i < media.size(); ++i)
        if (!media[i].rows) return fail(std::format("media: the image at {} has no rows", spans[i].cell));
    // the last prompt token is read by the first decode window: its group start must lie after every image
    if (((P - 1) & ~3) < span_end(spans.back()))
        return fail(std::format("media: the prompt ends at {}, within 4 cells of an image ending at {}", P,
                                span_end(spans.back())));
    return true;
}

struct Batch::Running {
    uint64_t id = 0;
    BatchRequest req;
    State state = State::waiting;
    std::unique_ptr<Generator> gen;
    int conv = -2;                  // conversation in the cache (-2: none)
    int cached = 0;                 // prompt tokens taken from the cache
    CacheDivergence divergence;     // lever 47: where the prompt left the conversation it continues (ConvCache::find)
    std::vector<int> points;        // snapshot positions inside the read, ascending
    int staged = -1;                // the point the running chunk read takes inside its chunks (-1: none), read_piece
    bool windows = false;           // the whole read goes through 32-row windows (else the chunk path), see start_read
    bool w4 = false;                // prompt_k8: the read is shorter than prompt_k8_min: NVFP4 chunks, see start_read
    bool preparing = false;         // host tier: the cache's copies for this request are in flight (prepare_read)
    bool end_armed = false;         // lever 84: its read's end entry waits for its first round (decode_round)
    // images (docs/design/vision.md 2-4): the prompt with media keys in its image cells (what the cache matches; the
    // Core reads the pad ids), and req.media's spans and rows (the MediaPlan of every chunk of the read). Empty: text.
    std::vector<int32_t> match;
    std::vector<MediaSpan> spans;
    std::vector<const uint16_t*> rows;
    Clock::time_point added, read_start, decode_start;
    double queued_ms = 0, prompt_ms = -1, ttft_ms = -1;
    int64_t wait_from = 0;          // Batch::read_total_ when it began waiting to read (next_read's ageing)
    int64_t counted = 0;            // the tokens its read added to Batch::read_total_ (open_read)
    // From read_start to the last step that moved the position: /slots' read_ms, so that a reading speed taken from
    // its changes and prefill_done's always pairs tokens with the time they took (a chunk part moves neither).
    double read_ms = 0;
};

Batch::Batch(Core& core, ConvCache* cache, const BatchConfig& cfg) : core_(core), cache_(cache), cfg_(cfg) {
    int n = cfg_.slots > 0 ? std::min(cfg_.slots, core_.slots()) : core_.slots();
    n = std::clamp(n, 1, kMaxWindowSlots);
    slots_.resize(static_cast<size_t>(n));
    if (cache_ && !cache_->enabled()) cache_ = nullptr;
    // without part graphs (one slot) a request that comes would wait for a whole chunk of the read ahead
    if (!cache_ || core_.prompt_chunk() == 0 || !core_.prompt_parts()) cfg_.read_ahead = false;
    cfg_.read_ahead_min = std::max(cfg_.read_ahead_min, kMaxWindow + 1);   // a request's rest this short may be windows
    if (cfg_.copy_corpus_mib > 0) corpus_ = std::make_unique<CopyCorpus>(static_cast<int64_t>(cfg_.copy_corpus_mib) << 20);
    const char* e = std::getenv("NIBBLER_READ_ORDER");
    read_fifo_ = e && std::string_view(e) == "fifo";
    const char* j = std::getenv("NIBBLER_JOINT_READ");
    joint_ = !(j && j[0] == '0');
    const char* rp = std::getenv("NIBBLER_REPEAT");
    repeat_ = cfg_.repeat >= 0 ? cfg_.repeat != 0 : !(rp && rp[0] == '0');
}

Batch::~Batch() { stop_ahead(); }   // a read ahead between two parts: its slot and conversation go with it

uint64_t Batch::add(BatchRequest r) {
    auto run = std::make_unique<Running>();
    run->id = next_id_++;
    run->req = std::move(r);
    run->added = Clock::now();
    const uint64_t id = run->id;
    queue_.push_back(std::move(run));
    return id;
}

bool Batch::busy() const { return !queue_.empty() || running() > 0; }

int Batch::running() const {
    int n = 0;
    for (const auto& r : slots_) n += r != nullptr;
    return n;
}

Batch::SlotView Batch::view(int s) const {
    SlotView v;
    if (s < 0 || s >= slots() || !slots_[static_cast<size_t>(s)]) return v;
    const Running& r = *slots_[static_cast<size_t>(s)];
    v.id = r.id;
    v.state = r.state;
    v.prompt = static_cast<int>(r.req.prompt.size());
    v.cached = r.cached;
    v.max_tokens = r.req.cfg.max_tokens;
    v.pos = r.state == State::waiting ? 0 : core_.position(s);
    v.read = r.state == State::decoding ? v.prompt : std::min(v.pos, v.prompt);
    v.ttft_ms = r.ttft_ms;
    v.prompt_ms = r.prompt_ms;
    v.read_ms = r.state == State::waiting ? 0.0 : r.state == State::decoding ? r.prompt_ms : r.read_ms;
    if (r.gen) {
        v.generated = r.gen->generated();
        v.drafts_offered = r.gen->drafts_offered(), v.drafts_accepted = r.gen->drafts_accepted();
        if (r.gen->rounds()) v.tokens_per_round = static_cast<float>(v.generated) / static_cast<float>(r.gen->rounds());
        if (r.state == State::decoding) {
            const double ms = ms_since(r.decode_start);
            v.tok_s = ms > 0 ? v.generated * 1000.0 / ms : 0;
        }
    }
    return v;
}

void Batch::admit() {
    for (size_t s = 0; s < slots_.size() && !queue_.empty(); ++s) {
        if (slots_[s]) continue;
        slots_[s] = std::move(queue_.front());
        queue_.pop_front();
        Running& r = *slots_[s];
        r.state = State::waiting;
        r.queued_ms = ms_since(r.added);
        r.wait_from = read_total_;
        read_order_.push_back(static_cast<int>(s));
    }
}

// Lever 55 (read_order.h, README "Read order"): the waiting read with the fewest tokens left after the cache match it
// would get now, aged by the tokens read for others since it began waiting. Each pick looks at the cache again, so a
// request whose shared prefix another one just read (its sibling, the leader) ranks by its short rest then.
int Batch::next_read() {
    size_t k = 0;
    if (!read_fifo_ && read_order_.size() > 1) {
        read_wait_.clear();
        std::vector<int32_t> keyed;
        for (const int s : read_order_) {
            const Running* r = slots_[static_cast<size_t>(s)].get();
            if (!r) {   // gone: step() skips it
                read_wait_.push_back({INT64_MIN, 0, 0});
                continue;
            }
            const int P = static_cast<int>(r->req.prompt.size());
            int restart = 0;
            if (cache_ && r->req.cache) {
                keyed_ids(r->req, keyed);
                restart = cache_->restart_estimate(keyed.empty() ? std::span<const int32_t>(r->req.prompt) : keyed, P - 1,
                                                   r->req.salt);
            }
            read_wait_.push_back({std::max(0, P - 1 - restart), read_total_ - r->wait_from, r->id});
        }
        k = pick_read(read_wait_);
    }
    const int s = read_order_[k];
    read_order_.erase(read_order_.begin() + static_cast<std::ptrdiff_t>(k));
    return s;
}

// Lever 21: the waiting read next_read would rank first among those that look short enough to join a prompt window
// (text only, at most `cap` tokens left after the cache match it would get now), taken out of read_order_; -1: none.
// A sibling that waits for the reading slot's prefix ranks by its long rest here and stays waiting (next_read).
int Batch::next_joinable(int cap) {
    size_t best = read_order_.size();
    ReadWait bw{};
    for (size_t k = 0; k < read_order_.size(); ++k) {
        const Running* r = slots_[static_cast<size_t>(read_order_[k])].get();
        if (!r || !r->req.media.empty()) continue;
        const int P = static_cast<int>(r->req.prompt.size());
        const int restart = cache_ && r->req.cache ? cache_->restart_estimate(r->req.prompt, P - 1, r->req.salt) : 0;
        const ReadWait w{std::max(0, P - 1 - restart), read_total_ - r->wait_from, r->id};
        if (w.left > cap) continue;
        const ReadWait two[2] = {bw, w};   // fifo: the first in admission order
        if (best == read_order_.size() || (!read_fifo_ && pick_read(two) == 1)) best = k, bw = w;
    }
    if (best == read_order_.size()) return -1;
    const int s = read_order_[best];
    read_order_.erase(read_order_.begin() + static_cast<std::ptrdiff_t>(best));
    return s;
}

// The request's conversation: a cache match (A17) or a fresh slot, the snapshot points of its read, the Generator.
bool Batch::start_read(int s, std::string* error) {
    Running& r = *slots_[static_cast<size_t>(s)];
    const std::span<const int32_t> ids = r.req.prompt;
    r.read_start = Clock::now();
    r.gen = std::make_unique<Generator>(core_, s);
    // the copy corpus (README "Copy corpus"): not for requests with a cache_salt (it would let them time each other)
    r.req.cfg.corpus = corpus_ && r.req.salt.empty() ? corpus_.get() : nullptr;
    std::string err;
    if (!r.gen->begin(ids, r.req.cfg, &err)) {
        complete(s, kDoneError, err);
        return true;
    }
    // images: the cache matches their cells by content key and row (design 4), the chunks read their rows
    r.spans.clear(), r.rows.clear();
    keyed_ids(r.req, r.match);
    for (const MediaInput& m : r.req.media) r.spans.push_back(m.span), r.rows.push_back(m.rows);
    // host tier: copies back or out first (prepare_read), waited for at once (they would share the memory with the
    // rounds: README "Host tier") or with NIBBLER_HOST_WAIT=0 beside them; none for cache_prompt false (open_read
    // bypasses the cache; make_room may still copy idle conversations out)
    if (cache_ && cache_->host_enabled() && r.req.cache) {
        r.preparing = true;
        r.state = State::reading;
        reading_ = s;
        return prepare_read(s, cache_->host_waits(), error);
    }
    return open_read(s, error);
}

// Host tier (README "Host tier"): the cache's copies for this request, until it says ready; then the read opens.
// wait: nothing else runs (no decoding slot), so the host waits for the copies instead of returning.
bool Batch::prepare_read(int s, bool wait, std::string* error) {
    Running& r = *slots_[static_cast<size_t>(s)];
    const std::span<const int32_t> ids = r.req.prompt;
    const std::span<const int32_t> mids = r.match.empty() ? ids : std::span<const int32_t>(r.match);
    const int P = static_cast<int>(ids.size());
    const int read_pages = (std::min(P + kMaxWindow, r.gen->config().n_ctx) + 255) / 256;
    std::string err;
    for (;;) {
        bool ready = false;
        if (!cache_->prepare(mids, P - 1, read_pages, &ready, &err, r.req.salt)) {
            *error = err;   // a failed copy: the GPU is in trouble
            return false;
        }
        if (ready) break;
        if (!wait) return true;
        if (!cache_->wait_copies(&err)) {
            *error = err;
            return false;
        }
    }
    r.preparing = false;
    if (!open_read(s, error)) return false;
    // everything came from the cache: the slot decodes from here (as in step()); open_read may have ended the request
    if (reading_ == s && slots_[static_cast<size_t>(s)] && core_.position(s) >= P - 1) {
        Running& q = *slots_[static_cast<size_t>(s)];
        q.state = State::decoding;
        q.prompt_ms = q.read_ms = ms_since(q.read_start);
        q.decode_start = Clock::now();
        if (q.req.prompt_read) q.req.prompt_read(s);
        reading_ = -1;
    }
    return true;
}

// The cache match (or a fresh slot), the KV pages, the snapshot points and the form of the read.
bool Batch::open_read(int s, std::string* error) {
    Running& r = *slots_[static_cast<size_t>(s)];
    const std::span<const int32_t> ids = r.req.prompt;
    const int P = static_cast<int>(ids.size());
    const int n_ctx = r.gen->config().n_ctx;
    std::string err;
    const std::span<const int32_t> mids = r.match.empty() ? ids : std::span<const int32_t>(r.match);
    int common = 0;   // where the prompt leaves the longest prefix the cache has seen (snap_stride's fork point)
    // cache_prompt false (BatchRequest::cache): as without a cache, a reset slot and no conversation (conv -2), so no
    // match, no snapshot points (below) and nothing to close at the end; the other slots' conversations are untouched
    if (cache_ && r.req.cache) {
        const ConvCache::Match m = cache_->find(mids, P - 1, r.req.salt, &r.divergence);
        common = m.common;
        r.conv = cache_->open(s, mids, m, &err, r.req.salt);
        if (r.conv == -1) {
            complete(s, kDoneError, "resuming the conversation failed: " + err);
            return true;
        }
        r.cached = m.conv >= 0 ? m.pos : 0;
    } else {
        if (!core_.reset(s, error)) return false;
    }
    // KV pages for the prompt and the first rounds (A17: idle conversations make room)
    const int need = (std::min(P + kMaxWindow, n_ctx) + 255) / 256 - static_cast<int>(core_.slot_pages(s).size());
    if (need > core_.kv_room(need) && !(cache_ && cache_->make_room(need))) {
        complete(s, kDoneError, "the KV pool is full");
        return true;
    }
    // snapshot points (design A17): (1) the end of the first turn (the system prompt), (2) the start of the last turn
    // header (the end of the last user/tool turn); (3) the end of the reply comes with close()
    r.points.clear();
    if (cache_ && r.conv >= 0) {
        std::vector<int> pts;
        for (int i = 0; i < P - 1; ++i)
            if (ids[static_cast<size_t>(i)] == kEndOfTurn) {
                if (i + 1 >= cfg_.snapshot_root_min) pts.push_back(i + 1);
                break;
            }
        for (int i = P - 2; i > 0; --i)
            if (ids[static_cast<size_t>(i)] == kImStart) {
                pts.push_back(i);
                break;
            }
        // snap_stride (README "Snapshots along long reads"): (4) where the prompt leaves the longest prefix the cache
        // has seen, when that lies well past the restart point: the next prompt that shares it (another question
        // about the same document) resumes right there
        const bool stride = cfg_.snap_stride > 0 && core_.prompt_chunk() > 0;
        if (stride && common - r.cached >= kForkMin) pts.push_back(common);
        // (6) lever 55, the leader: where a request still waiting to read (same salt, text only) leaves this prompt,
        // when that lies as far past the restart point: it reads after this one and resumes right there (next_read
        // ranks it by its rest then); the same cut as (4)
        if (stride) {
            int sib = 0;
            for (const int q : read_order_) {
                const Running* o = slots_[static_cast<size_t>(q)].get();
                if (!o || q == s || !o->req.cache || !o->req.media.empty() || o->req.salt != r.req.salt) continue;
                sib = std::max(sib, std::min(common_prefix(mids, o->req.prompt), P - 1));
            }
            if (sib - r.cached >= kForkMin && sib != common) pts.push_back(sib);
        }
        std::sort(pts.begin(), pts.end());
        int last = r.cached;
        for (int p : pts)
            if (p - last >= cfg_.snapshot_min_gap && p < P - 1) r.points.push_back(p), last = p;
        // (5) every `step` tokens after each cut (the restart point and every point): the ends of whole chunks of a
        // read that starts at that cut, so the chunks are the ones the read cuts anyway (the same rows, the same bits)
        if (stride) {
            const int c = core_.prompt_chunk();
            const int step = (cfg_.snap_stride + c - 1) / c * c;
            std::vector<int> cuts{r.cached};
            cuts.insert(cuts.end(), r.points.begin(), r.points.end());
            cuts.push_back(P - 1);
            for (size_t k = 0; k + 1 < cuts.size(); ++k)
                for (int q = cuts[k] + step; cuts[k + 1] - q >= cfg_.snapshot_min_gap; q += step) r.points.push_back(q);
            std::sort(r.points.begin(), r.points.end());
        }
    }
    // Chunk path or windows: one choice for the whole read, from the request alone (its prompt and cached prefix,
    // as Generator::start). With prompt_k8 the two forms give different bits (src/engine README "prompt_k8"), so the
    // choice must not follow the pieces the read is cut into (snapshot points, interleave_chunk, other slots).
    // Without prompt_k8 both forms are the same bits and the pieces decide, as before (a short piece is faster as a
    // window).
    // prompt_k8_min: a rest shorter than it reads NVFP4 chunks, the windows' bits: then, as without prompt_k8, the
    // pieces may choose windows or chunks.
    const int left = P - 1 - core_.position(s);
    r.w4 = core_.prompt_k8() && left < core_.prompt_k8_min();
    const bool k8 = core_.prompt_k8() && !r.w4;
    r.windows = core_.prompt_chunk() == 0 || !r.req.cfg.prompt_chunks || (k8 && left <= cfg_.window_prompt_max);
    // images (docs/design/vision.md 3.4): rows whose own or group-start cell lies in an image have three-axis
    // positions only the chunk table gives; such a read goes through chunks (its pieces after the images may still
    // be windows as above, with the slot's delta)
    if (media_touches(r.spans, core_.position(s), P - 1)) {
        if (core_.prompt_chunk() == 0) {
            complete(s, kDoneError, "images need the prompt chunk path (prompt_chunk is 0)");
            return true;
        }
        r.windows = false;
    }
    r.state = State::reading;
    reading_ = s;
    r.counted = std::max(0, P - 1 - core_.position(s));
    read_total_ += r.counted;
    if (r.req.progress) r.req.progress(r.cached, P, r.cached);
    return true;
}

// One piece of the reading slot's prompt: a window of up to 32 rows, or a whole chunk (alone) / one chunk part.
bool Batch::read_piece(Running& r, bool alone, std::string* error) {
    const int s = reading_;
    if (r.preparing) {   // host tier copies first
        if (!prepare_read(s, alone, error)) return false;
        // the copies are done and the read is open: its first piece now, as after a resume from the GPU pool, not
        // one decode round later (open_read may have ended the request, or found everything cached)
        if (reading_ != s || !slots_[static_cast<size_t>(s)] || r.preparing) return true;
    }
    const std::span<const int32_t> ids = r.req.prompt;
    const int P = static_cast<int>(ids.size());
    const int body = P - 1;
    std::string err;
    if (core_.prompt_slot() == s) {
        int read = 0;
        bool fin = false;
        if (!core_.prompt_run(alone ? 0 : 1, &read, &fin, &err)) {
            *error = err;
            return false;
        }
    } else {
        const int pos = core_.position(s);
        // windows or the chunk path for the piece [pos, b): only chunks read image rows (start_read)
        const auto windows = [&](int b) {
            return !media_touches(r.spans, pos, b) &&
                   (r.windows || ((!core_.prompt_k8() || r.w4) && b - pos <= cfg_.window_prompt_max));
        };
        const int cap = !alone && cfg_.interleave_chunk > 0 ? pos + cfg_.interleave_chunk : body;
        const auto next = std::upper_bound(r.points.begin(), r.points.end(), pos);
        int seg = next != r.points.end() ? *next : body, snap = -1;
        // The last point, when it lies near the end (the end of the user turn, ~3 tokens before it), is taken inside
        // the chunk that reads it instead of ending a piece there (README "Snapshot inside the chunk"): the tail
        // after it cost a whole 64-row chunk graph. Same rows, same arithmetic; only chunk-path pieces.
        if (next != r.points.end() && next + 1 == r.points.end() && body - *next <= core_.snapshot_reach()) {
            const int wide = std::min(body, cap);
            if (wide > *next && !windows(wide)) snap = *next, seg = wide;
        }
        seg = std::min(seg, cap);
        const int len = seg - pos;
        // Other slots can consume pages between open_read and this piece, including after a joint read falls back.
        const int need = (seg + 255) / 256 - static_cast<int>(core_.slot_pages(s).size());
        if (len > 0 && need > core_.kv_room(need) && !(cache_ && cache_->make_room(need))) {
            complete(s, kDoneError, "the KV pool is full");
            return true;
        }
        if (len > 0 && windows(seg)) {
            const int n = std::min({len, kMaxWindow, r.req.cfg.prompt_window > 0 ? r.req.cfg.prompt_window : kMaxWindow});
            const WindowIn wi{s, ids.subspan(static_cast<size_t>(pos), static_cast<size_t>(n))};
            WindowOut wo[1];
            if (!core_.window(std::span(&wi, 1), Mode::prompt, wo, &err)) {
                *error = err;
                return false;
            }
        } else if (len > 0) {
            const MediaPlan plan{r.spans, r.rows};
            if (!core_.prompt_start(s, ids.subspan(static_cast<size_t>(pos), static_cast<size_t>(len)), &err, r.w4 ? 1 : 0,
                                    r.spans.empty() ? nullptr : &plan, snap)) {
                complete(s, kDoneError, err);
                return true;
            }
            r.staged = snap;
            int read = 0;
            bool fin = false;
            if (!core_.prompt_run(alone || len <= cfg_.whole_prompt_max ? 0 : 1, &read, &fin, &err)) {
                *error = err;
                return false;
            }
        }
    }
    if (core_.prompt_slot() == s) {   // inside a segment
        // A segment is often the whole prompt (32K: four 8K chunks): without this, return_progress clients and the
        // agents view saw 0 % until the read was over. After every whole chunk the position is how far the read is.
        if (!core_.prompt_mid_chunk()) {
            r.read_ms = ms_since(r.read_start);
            if (r.req.progress) r.req.progress(core_.position(s), P, r.cached);
        }
        return true;
    }
    const int pos = core_.position(s);
    r.read_ms = ms_since(r.read_start);
    if (r.staged >= 0) {   // the point the read took inside its chunks (before any later snapshot: ascending)
        const int p = r.staged;
        r.staged = -1;
        if (!cache_->snapshot_staged(r.conv, p, &err)) {
            *error = err;
            return false;
        }
    }
    if (std::find(r.points.begin(), r.points.end(), pos) != r.points.end())
        if (!cache_->snapshot(r.conv, &err)) {
            *error = err;
            return false;
        }
    if (r.req.progress) r.req.progress(pos, P, r.cached);
    if (pos >= body) {
        // lever 84 (README "Exact repeats"): the state the read ended with becomes an entry of its own, so the same
        // prompt again resumes here and reads nothing; the copy is finished after the slot's first round (decode_round)
        if (repeat_ && cache_ && r.conv >= 0 && r.cached < body) {
            if (!cache_->end_begin(r.conv, &err)) {
                *error = err;
                return false;
            }
            r.end_armed = true;
        }
        r.state = State::decoding;
        r.prompt_ms = r.read_ms = ms_since(r.read_start);
        r.decode_start = Clock::now();
        reading_ = -1;
        if (r.req.prompt_read) r.req.prompt_read(s);
    }
    return true;
}

// Lever 21 (README "Joint prompt windows"): may slot s's rest share a prompt window? Open, no chunk of it in progress,
// text only, at most `cap` tokens left, and rows whose window form has the bits its chunks have (no K8 chunk form).
bool Batch::joinable(int s, int cap) const {
    const Running* r = slots_[static_cast<size_t>(s)].get();
    if (!r || r->state != State::reading || r->preparing || !r->req.media.empty() || core_.prompt_slot() == s) return false;
    const int left = static_cast<int>(r->req.prompt.size()) - 1 - core_.position(s);
    return left > 0 && left <= cap && (r->windows || !core_.prompt_k8() || r->w4);
}

// The rows of slot s's piece in a joint window with `room` rows left: up to its next snapshot point (taken after the
// window, as read_piece does) or the end of its read.
int Batch::join_rows(int s, int room) const {
    const Running& r = *slots_[static_cast<size_t>(s)];
    const int pos = core_.position(s), body = static_cast<int>(r.req.prompt.size()) - 1;
    const auto next = std::upper_bound(r.points.begin(), r.points.end(), pos);
    int n = std::min(next != r.points.end() ? *next : body, body) - pos;
    if (r.req.cfg.prompt_window > 0) n = std::min(n, r.req.cfg.prompt_window);
    return std::clamp(n, 0, room);
}

// After slot s's piece of a joint window or chunk: the snapshot at its point, progress, and its decode once the prompt
// is read (read_piece's end). After a chunk (no rows kept back) also lever 84's end entry, as read_piece takes it.
bool Batch::piece_read(int s, bool chunk, std::string* error) {
    Running& r = *slots_[static_cast<size_t>(s)];
    const int P = static_cast<int>(r.req.prompt.size()), pos = core_.position(s);
    std::string err;
    r.read_ms = ms_since(r.read_start);
    if (std::find(r.points.begin(), r.points.end(), pos) != r.points.end())
        if (!cache_->snapshot(r.conv, &err)) {
            *error = err;
            return false;
        }
    if (r.req.progress) r.req.progress(pos, P, r.cached);
    if (pos >= P - 1) {
        if (chunk && repeat_ && cache_ && r.conv >= 0 && r.cached < P - 1) {
            if (!cache_->end_begin(r.conv, &err)) {
                *error = err;
                return false;
            }
            r.end_armed = true;
        }
        r.state = State::decoding;
        r.prompt_ms = r.read_ms;
        r.decode_start = Clock::now();
        if (reading_ == s) reading_ = -1;
        std::erase(joined_, s);
        if (r.req.prompt_read) r.req.prompt_read(s);
    }
    return true;
}

// Lever 21: the reading slot's next piece with those of other reads, in a joint prompt chunk when the core has them
// (README "Joint prompt chunks": a chunk costs what one read's chunk of the same rows costs, less than a window of
// several slots), else in a prompt window. *done: one of them ran; false: nobody could join, the caller reads as before.
bool Batch::joint_read(bool* done, std::string* error) {
    *done = false;
    if (core_.joint_rows() > 0) {
        if (!joint_chunk(done, error)) return false;
        if (*done) return true;
    }
    return joint_window(done, error);
}

// Opening another member can itself use pages (a restored prefix or copy-on-write).
// Check the sum once all slots are open, before any member advances. If it doesn't
// fit, read the leading slot alone and leave the others queued.
bool Batch::joint_room(const int (*part)[2], int n) {
    int need = 0;
    for (int i = 0; i < n; ++i) {
        const int s = part[i][0], end = core_.position(s) + part[i][1];
        need += std::max(0, (end + 255) / 256 - static_cast<int>(core_.slot_pages(s).size()));
    }
    return core_.kv_room(need) >= need || (cache_ && cache_->make_room(need));
}

// Lever 21 (README "Joint prompt windows"): the reading slot's next piece and those of other short reads in one prompt
// window - reads joined before, then waiting ones that look short, opened here in next_read's order - so they pay one
// weight pass instead of one each and none waits for the others' reads and the decode rounds between them. Every row
// has the bits it gets read alone (a prompt window's rows are those of the NVFP4 chunks and of narrower windows, A1).
bool Batch::joint_window(bool* done, std::string* error) {
    const int cap = core_.multi_rows();   // 32, or `wide` with many-row windows of several slots
    const int s0 = reading_;
    if (!joinable(s0, cap)) return true;
    int part[kMaxWindowSlots][2];         // slot, rows
    int n = 0, used = 0;
    // the reading slot as much as fits, the others only whole pieces (each then ends its read or reaches its point;
    // a cut rest would cost a window of its own later)
    auto add = [&](int s, bool whole) {
        const int k = join_rows(s, cap);
        if (k > 0 && n < kMaxWindowSlots && (!whole || k <= cap - used))
            part[n][0] = s, part[n][1] = std::min(k, cap - used), used += part[n][1], ++n;
    };
    add(s0, false);
    for (size_t k = 0; k < joined_.size() && used < cap; ++k)
        if (joinable(joined_[k], cap)) add(joined_[k], true);
    while (used < cap && n < kMaxWindowSlots) {
        const int c = next_joinable(cap - used);
        if (c < 0) break;
        // opened as step() opens a read: start_read makes it reading_ while its read is open
        reading_ = -1;
        const bool ok = start_read(c, error);
        const int opened = reading_;
        reading_ = s0;
        if (!ok) return false;
        if (opened != c) continue;   // ended, or all of it came from the host tier's copies (it decodes)
        Running& q = *slots_[static_cast<size_t>(c)];
        if (!q.preparing && core_.position(c) >= static_cast<int>(q.req.prompt.size()) - 1) {   // all cached
            q.state = State::decoding;
            q.prompt_ms = q.read_ms = ms_since(q.read_start);
            q.decode_start = Clock::now();
            if (q.req.prompt_read) q.req.prompt_read(c);
            continue;
        }
        joined_.push_back(c);   // a read longer than it looked waits there for its turn as reading_
        if (joinable(c, cap)) add(c, true);
    }
    if (n < 2 || !joint_room(part, n)) return true;
    WindowIn in[kMaxWindowSlots];
    WindowOut out[kMaxWindowSlots];
    for (int i = 0; i < n; ++i) {
        const int s = part[i][0];
        in[i] = WindowIn{s, std::span<const int32_t>(slots_[static_cast<size_t>(s)]->req.prompt)
                                .subspan(static_cast<size_t>(core_.position(s)), static_cast<size_t>(part[i][1]))};
    }
    std::string err;
    if (!core_.window(std::span(in, static_cast<size_t>(n)), Mode::prompt, std::span(out, static_cast<size_t>(n)), &err)) {
        *error = err;
        return false;
    }
    ++joint_windows_, joint_rows_ += used;
    for (int i = 0; i < n; ++i)
        if (!piece_read(part[i][0], false, error)) return false;
    *done = true;
    return true;
}

// Lever 21 (README "Joint prompt chunks"): may slot s's next piece go into a joint prompt chunk? Open, text only, no
// prompt read in progress (a joint chunk runs whole, between the chunks of none), a read that may take chunks, and
// rows whose NVFP4 chunk form has the bits its read gets alone (windows, NVFP4 chunks: no K8 chunk form).
bool Batch::chunk_joinable(int s) const {
    const Running* r = slots_[static_cast<size_t>(s)].get();
    if (!r || r->state != State::reading || r->preparing || !r->req.media.empty() || core_.prompt_slot() >= 0) return false;
    if (!r->req.cfg.prompt_chunks) return false;   // the request asked for windows only
    const int left = static_cast<int>(r->req.prompt.size()) - 1 - core_.position(s);
    return left > 0 && (r->windows || !core_.prompt_k8() || r->w4);
}

// Lever 21 (README "Joint prompt chunks"): the reading slot's next piece and the whole next pieces of other reads (joined
// before, then waiting ones opened here in next_read's order) in one prompt chunk of up to Core::joint_rows() rows, the
// NVFP4 form: one weight pass for all of them, each row with the bits its read gets alone. While other slots decode
// the chunk holds at most whole_prompt_max rows (it runs whole, their rounds wait for it, as for a segment that
// short). A piece joins only if it is at most kJointSpread times the reading slot's (or 256 rows): the shorter
// reads, read first, would otherwise wait for a long one.
bool Batch::joint_chunk(bool* done, std::string* error) {
    *done = false;
    const int s0 = reading_;
    if (!chunk_joinable(s0)) return true;
    int decoders = 0;
    for (const auto& r : slots_) decoders += r && r->state == State::decoding;
    const int cap = decoders > 0 ? std::min(core_.joint_rows(), cfg_.whole_prompt_max) : core_.joint_rows();
    const int nmax = std::min(core_.joint_slots(), kMaxWindowSlots);
    if (cap < 2 || nmax < 2) return true;
    // a slot's piece: up to its next snapshot point (taken after the chunk, as read_piece does) or the end of its read
    auto piece = [&](int s) {
        const Running& r = *slots_[static_cast<size_t>(s)];
        const int pos = core_.position(s), body = static_cast<int>(r.req.prompt.size()) - 1;
        const auto next = std::upper_bound(r.points.begin(), r.points.end(), pos);
        return std::min({next != r.points.end() ? *next : body, body, pos + kDraftReach}) - pos;
    };
    int part[kMaxWindowSlots][2];   // slot, rows
    int n = 0, used = 0, keys = 0, limit = 0;
    // A member's rows and attention keys must fit the core's scratch. Check pages jointly below.
    auto add = [&](int s) {
        const int k = piece(s);
        if (k <= 0 || n >= nmax || k > cap - used || (n > 0 && k > limit)) return false;
        const int end = core_.position(s) + k, kk = core_.joint_keys(end);
        if (keys + kk > core_.joint_key_cap()) return false;
        part[n][0] = s, part[n][1] = k, used += k, keys += kk, ++n;
        if (n == 1) limit = std::max(kJointSpread * k, 256);
        return true;
    };
    if (!add(s0)) return true;
    for (size_t k = 0; k < joined_.size() && used < cap; ++k)
        if (chunk_joinable(joined_[k])) add(joined_[k]);
    while (used < cap && n < nmax) {
        const int c = next_joinable(std::min(cap - used, limit));
        if (c < 0) break;
        // opened as step() opens a read: start_read makes it reading_ while its read is open
        reading_ = -1;
        const bool ok = start_read(c, error);
        const int opened = reading_;
        reading_ = s0;
        if (!ok) return false;
        if (opened != c) continue;   // ended, or all of it came from the host tier's copies (it decodes)
        Running& q = *slots_[static_cast<size_t>(c)];
        if (!q.preparing && core_.position(c) >= static_cast<int>(q.req.prompt.size()) - 1) {   // all cached
            q.state = State::decoding;
            q.prompt_ms = q.read_ms = ms_since(q.read_start);
            q.decode_start = Clock::now();
            if (q.req.prompt_read) q.req.prompt_read(c);
            continue;
        }
        joined_.push_back(c);   // a read longer than it looked waits there for its turn as reading_
        if (chunk_joinable(c)) add(c);
    }
    if (n < 2 || !joint_room(part, n)) return true;
    JointSeq seq[kMaxWindowSlots];
    for (int i = 0; i < n; ++i) {
        const int s = part[i][0];
        seq[i] = JointSeq{s, std::span<const int32_t>(slots_[static_cast<size_t>(s)]->req.prompt)
                                 .subspan(static_cast<size_t>(core_.position(s)), static_cast<size_t>(part[i][1]))};
    }
    std::string err;
    if (!core_.prompt_joint(std::span(seq, static_cast<size_t>(n)), &err)) {
        *error = err;
        return false;
    }
    ++joint_chunks_, joint_chunk_rows_ += used;
    for (int i = 0; i < n; ++i)
        if (!piece_read(part[i][0], true, error)) return false;
    *done = true;
    return true;
}

// How long a prompt slice beside writers may go on (lever 22, README "The automatic slice"): the longer agent slice
// only while no decoding slot is watched, so a chat's rounds never wait more than one chunk part for a read.
double Batch::slice_ms() const {
    if (cfg_.agent_slice_ms <= cfg_.prompt_slice_ms) return cfg_.prompt_slice_ms;
    for (const auto& r : slots_)
        if (r && r->state == State::decoding && r->req.watched) return cfg_.prompt_slice_ms;
    return cfg_.agent_slice_ms;
}

bool Batch::prompt_slice(bool alone, std::string* error) {
    const auto t0 = Clock::now();
    const double limit = alone ? 0 : slice_ms();
    do {
        bool joint = false;
        if (joint_ && !joint_read(&joint, error)) return false;
        if (!joint && !read_piece(*slots_[static_cast<size_t>(reading_)], alone, error)) return false;
    } while (!alone && reading_ >= 0 && slots_[static_cast<size_t>(reading_)] && ms_since(t0) < limit);
    return true;
}

// One decode round over every decoding slot (design A18): the rows of all of them in one window.
bool Batch::decode_round(std::string* error) {
    std::vector<int> ds;
    for (size_t s = 0; s < slots_.size(); ++s)
        if (slots_[s] && slots_[s]->state == State::decoding) ds.push_back(static_cast<int>(s));
    const int n = static_cast<int>(ds.size());
    cost_.set_slots(cfg_.slot_costs ? n : 1);   // T(n, R) per slot count (M8), or the one-slot table + offset (M6)
    std::vector<Generator::Proposal> prop(static_cast<size_t>(n));
    std::vector<int> drafts(static_cast<size_t>(n), 0), leaves(static_cast<size_t>(n), 0);
    // wide copy rounds (core.h kMaxWide): one decoding slot and no prompt being read (a read's chunk shares the wide
    // window's scratch, and its slices alternate with these rounds); several slots: many-row windows (multi_rows)
    const int max_rows = reading_ >= 0 ? kMaxWindow
                         : n == 1      ? (core_.wide_rows() > 0 ? core_.wide_rows() : kMaxWindow)
                                       : core_.multi_rows();
    for (int i = 0; i < n; ++i) {
        prop[static_cast<size_t>(i)] = slots_[static_cast<size_t>(ds[static_cast<size_t>(i)])]->gen->propose(max_rows, n > 1 ? &cost_ : nullptr);
        if (prop[static_cast<size_t>(i)].budget <= 0) {
            complete(ds[static_cast<size_t>(i)], kFinishLength, "");
            return true;
        }
    }
    // forced rows (ThinkControl, generate.h) come before any draft; the last slots give way when the window is full
    int forced = 0;
    for (const auto& p : prop) forced += p.forced;
    for (int i = n - 1; i >= 0 && n + forced > kMaxWindow; --i) {
        Generator::Proposal& p = prop[static_cast<size_t>(i)];
        const int cut = std::min(p.forced, n + forced - kMaxWindow);
        p.forced -= cut, forced -= cut;
        if (cut > 0) p.drafter = false;   // its last choice will be replaced by a forced id
    }
    // Many-row windows of several slots (README "Many-row windows of several slots", docs/LEVERS.md 20): up to
    // Core::multi_rows() rows, as the wide copy round only while no prompt is being read (a read's chunk shares their
    // scratch), not when a slot's rows may carry masks (the many-row graphs pass none to the head) and not in a round
    // with forced rows (rare, and trimmed for 32 rows above)
    int multi_cap = n > 1 && forced == 0 ? max_rows : kMaxWindow;
    for (const auto& p : prop)
        if (p.masks) multi_cap = kMaxWindow;
    if (n == 1) {
        drafts[0] = prop[0].drafts;
        leaves[0] = std::min(prop[0].leaves, core_.leaf_capacity());
    } else {
        // design A13 joint: add rows by the largest chance while  c * T(R) >= E(R) * (T(R + 1) - T(R)), 32 in all.
        // The draft tree: a slot's next leaf (with >= 1 draft) competes by its chance, core_.leaf_capacity() in all.
        bool drafter = false;
        for (const auto& p : prop) drafter |= p.drafter;
        struct Share {
            int R = 0, free_leaves = 0;
            double E = 0;
        };
        // rows by the largest chance up to `cap` rows; marginal: stop by the rule above, else take `upto` rows
        auto share = [&](int cap, int leaf_room, bool marginal, int upto, std::vector<int>& d_out, std::vector<int>& l_out,
                         std::vector<double>* e_at) {
            std::fill(d_out.begin(), d_out.end(), 0), std::fill(l_out.begin(), l_out.end(), 0);
            Share sh{n + forced, leaf_room, static_cast<double>(n)};
            for (;;) {
                if (e_at) e_at->push_back(sh.E);   // E of sh.R rows: (*e_at)[R - n - forced]
                int best = -1;
                bool leaf = false;
                double c = 0;
                for (int i = 0; i < n; ++i) {
                    const auto& p = prop[static_cast<size_t>(i)];
                    const int d = d_out[static_cast<size_t>(i)], l = l_out[static_cast<size_t>(i)];
                    if (d < p.drafts && p.chance[d] > c) c = p.chance[d], best = i, leaf = false;
                    if (d >= 1 && l < kMaxLeaves && sh.free_leaves > 0 && p.leaf_chance[l] > c)
                        c = p.leaf_chance[l], best = i, leaf = true;
                }
                if (best < 0 || sh.R + 1 > cap || (!marginal && sh.R >= upto)) break;
                if (marginal) {
                    const double t = cost_.ms(sh.R, drafter), t1 = cost_.ms(sh.R + 1, drafter);
                    if (c * t < sh.E * (t1 - t)) break;
                }
                ++(leaf ? l_out : d_out)[static_cast<size_t>(best)];
                sh.free_leaves -= leaf;
                ++sh.R;
                sh.E += c;
            }
            return sh;
        };
        Share sh = share(kMaxWindow, core_.leaf_capacity(), true, 0, drafts, leaves, nullptr);
        // Many-row windows: the same order of rows, no leaves, the R in 33..multi_cap with the most tokens per ms
        // (the step from the 32-row graph to the 64-row one would stop the marginal rule at 32); kept when its E / T
        // beats the 32-row plan's.
        if (multi_cap > kMaxWindow) {
            std::vector<int> d2(static_cast<size_t>(n)), l2(static_cast<size_t>(n));
            std::vector<double> e_at;
            const Share all = share(multi_cap, 0, false, multi_cap, d2, l2, &e_at);
            int best_r = 0;
            double best_v = sh.E / cost_.ms(sh.R, drafter);
            for (int r = kMaxWindow + 1; r <= all.R; ++r) {
                const double v = e_at[static_cast<size_t>(r - n - forced)] / cost_.ms(r, drafter);
                if (v > best_v) best_v = v, best_r = r;
            }
            if (best_r > 0) sh = share(multi_cap, 0, false, best_r, d2, l2, nullptr), drafts = std::move(d2), leaves = std::move(l2);
        }
        for (int i = 0; i < n && sh.R <= kMaxWindow; ++i) {   // tree = 2 (tests): both leaves for every drafted slot while they fit
            int& l = leaves[static_cast<size_t>(i)];
            while (prop[static_cast<size_t>(i)].leaves_always && drafts[static_cast<size_t>(i)] >= 1 && l < kMaxLeaves &&
                   sh.free_leaves > 0 && sh.R + 1 <= kMaxWindow)
                ++l, --sh.free_leaves, ++sh.R;
        }
    }
    // The drafter block drafts for the next round, whose window has multi_cap - n rows for drafts: it serves at most
    // that many slots (and at most kDraftSlotsPerCall, in a window of more than 32 rows Core::multi_drafts()), none
    // when fewer than kMinDraftRows rows are left (a block for one or two slots costs more than the drafts it could
    // add to a round of ~30 slots). Up to 16 slots this keeps every slot's block, with many-row windows up to 32. The
    // first slots in window order keep theirs.
    {
        int R = n + forced;
        for (int i = 0; i < n; ++i) R += drafts[static_cast<size_t>(i)] + leaves[static_cast<size_t>(i)];
        const int spare = multi_cap - n;
        int allow = spare >= kMinDraftRows ? std::min(R > kMaxWindow ? core_.multi_drafts() : kDraftSlotsPerCall, spare) : 0;
        for (auto& p : prop)
            if (p.drafter) {
                if (allow > 0) --allow;
                else p.drafter = false;
            }
    }
    // KV pages for the rows of this round (a slot crosses at most one page boundary per round)
    int need = 0;
    for (int i = 0; i < n; ++i) {
        const int s = ds[static_cast<size_t>(i)];
        const int upto = core_.position(s) + 1 + drafts[static_cast<size_t>(i)] + prop[static_cast<size_t>(i)].forced;
        need += std::max(0, (upto + 255) / 256 - static_cast<int>(core_.slot_pages(s).size()));
    }
    if (need > core_.kv_room(need) && !(cache_ && cache_->make_room(need))) {
        // the pool is full of running conversations: the newest one ends (context full)
        complete(ds.back(), kFinishLength, "");
        return true;
    }
    // drafted slots first (the drafter block serves the window's first slots)
    std::vector<int> order(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;
    std::stable_partition(order.begin(), order.end(), [&](int i) { return prop[static_cast<size_t>(i)].drafter; });
    std::vector<WindowIn> in;
    std::vector<int> row0(static_cast<size_t>(n));
    int rows = 0;
    bool any_drafter = false;
    for (int i : order) {
        Generator& g = *slots_[static_cast<size_t>(ds[static_cast<size_t>(i)])]->gen;
        in.push_back(g.plan(prop[static_cast<size_t>(i)], drafts[static_cast<size_t>(i)], leaves[static_cast<size_t>(i)]));
        in.back().full_head = slots_[static_cast<size_t>(ds[static_cast<size_t>(i)])]->req.want_info;
        row0[static_cast<size_t>(i)] = rows;
        rows += static_cast<int>(in.back().tokens.size() + in.back().leaves.size());   // a slot's leaves follow its chain
    }
    for (size_t k = 0; k < in.size(); ++k) {   // a window that plan() left narrower than the rule: 16 drafted at most
        if (rows <= kMaxWindow && k >= static_cast<size_t>(kDraftSlotsPerCall)) in[k].draft = false;
        any_drafter |= in[k].draft;
    }
    std::vector<WindowOut> out(in.size());
    std::string err;
    const auto t0 = Clock::now();
    if (!core_.window(in, Mode::decode, out, &err)) {
        *error = err;
        return false;
    }
    const double ms = ms_since(t0);
    // lever 84: a slot whose first round this was finishes its end entry before anything else touches its state
    for (const int i : order) {
        Running& r = *slots_[static_cast<size_t>(ds[static_cast<size_t>(i)])];
        if (!r.end_armed) continue;
        r.end_armed = false;
        if (!cache_->end_finish(r.conv, &err)) {
            *error = err;
            return false;
        }
    }
    ++rounds_;
    last_round_ms_ = ms, last_round_rows_ = rows;
    if (n > 1) cost_.observe(rows, any_drafter, ms);
    // the model view: the kept rows of every slot with the tokens they processed, taken before finish() (which
    // overwrites the leaves the spans point at); recorded after it, cut to the tokens it delivered
    // (a wide round, more than 32 rows, records no routes: its MoE runs the prompt kernels)
    const uint8_t* route = routes_ && routes_->watched() && rows <= kMaxWindow ? core_.routes() : nullptr;
    int route_row[kMaxWindow], route_n[kMaxWindowSlots]{}, route_off[kMaxWindowSlots]{};
    int32_t route_tok[kMaxWindow];
    if (route)
        for (size_t k = 0, at = 0; k < order.size() && k < static_cast<size_t>(kMaxWindowSlots); ++k) {
            route_n[k] = route_rows(in[k], out[k], row0[static_cast<size_t>(order[k])], kMaxWindow, route_row + at,
                                    route_tok + at);
            route_n[k] = std::min(route_n[k], kMaxWindow - static_cast<int>(at));
            route_off[k] = static_cast<int>(at);
            at += static_cast<size_t>(route_n[k]);
        }
    for (size_t k = 0; k < order.size(); ++k) {
        const int i = order[k];
        const int s = ds[static_cast<size_t>(i)];
        Running& r = *slots_[static_cast<size_t>(s)];
        Round rd;
        if (!r.gen->finish(out[k], row0[static_cast<size_t>(i)], ms, n == 1, r.req.want_info, &rd, &err)) {
            complete(s, kDoneError, err);
            continue;
        }
        if (r.ttft_ms < 0) r.ttft_ms = ms_since(r.added);
        if (route && k < static_cast<size_t>(kMaxWindowSlots)) {
            const int nr = std::min(route_n[k], static_cast<int>(rd.tokens.size()) + 1);
            for (int j = route_off[k]; j < route_off[k] + nr; ++j)
                routes_->push(r.req.route_tag, s, route_tok[j], route + static_cast<size_t>(route_row[j]) * kLayers * 8);
        }
        if (r.req.tokens) r.req.tokens(rd);
        if (rd.finish != kFinishNone) complete(s, rd.finish, "");
    }
    return true;
}

void Batch::complete(int s, int finish, const std::string& error) {
    std::unique_ptr<Running> run = std::move(slots_[static_cast<size_t>(s)]);
    if (!run) return;
    Running& r = *run;
    BatchDone d;
    d.finish = finish;
    d.error = error;
    d.slot = s;
    d.prompt_tokens = static_cast<int>(r.req.prompt.size());
    d.cached = r.cached;
    d.divergence = r.divergence;
    d.queued_ms = r.queued_ms;
    d.prompt_ms = r.prompt_ms;
    d.ttft_ms = r.ttft_ms;
    if (r.gen) {
        d.generated = r.gen->generated(), d.rounds = r.gen->rounds();
        d.drafts_offered = r.gen->drafts_offered(), d.drafts_accepted = r.gen->drafts_accepted();
        d.prediction_accepted = r.gen->prediction_accepted();
        d.edit_accepted = r.gen->edit_accepted(), d.corpus_accepted = r.gen->corpus_accepted();
        d.edit_learnt = r.gen->edit_learnt();
    }
    // The copy corpus takes what this request read new (the prompt past its cached part, at most kCorpusPromptMax
    // tokens; nothing of a prompt with images, whose pads repeat thousands of times) and all it wrote, also when it
    // was cancelled (a client that stops a reply and asks again is the retry the corpus is for). Not with a salt or
    // cache_prompt false (which keep nothing), not after an error.
    if (corpus_ && r.gen && r.req.salt.empty() && r.req.cache && finish != kDoneError && r.state == State::decoding) {
        const std::span<const int32_t> seq = r.gen->sequence();
        const size_t P = r.req.prompt.size();
        size_t from = P;
        if (r.req.media.empty()) from = std::max(static_cast<size_t>(r.cached), P > kCorpusPromptMax ? P - kCorpusPromptMax : 0);
        from = std::min(from, seq.size());
        corpus_->add(seq.subspan(from));
    }
    if (r.state == State::decoding) d.decode_ms = ms_since(r.decode_start);
    const bool open = reading_ == s || std::find(joined_.begin(), joined_.end(), s) != joined_.end();
    if (open && r.counted > 0)   // a read cut short: its unread rest was never read for anyone (next_read)
        read_total_ -= std::min<int64_t>(r.counted, std::max(0, d.prompt_tokens - 1 - core_.position(s)));
    const bool mid = core_.prompt_slot() == s && core_.prompt_mid_chunk();
    if (core_.prompt_slot() == s) core_.prompt_abort();
    if (cache_ && r.conv >= 0) {
        std::string err;
        if (finish == kDoneError || r.state == State::waiting) {
            cache_->drop(r.conv);
        } else {
            std::span<const int32_t> seq = r.gen ? r.gen->sequence() : std::span<const int32_t>(r.req.prompt);
            std::vector<int32_t> keyed;   // images: the cache keeps their cells' keys (start_read)
            if (!r.match.empty()) {
                keyed.assign(seq.begin(), seq.end());
                std::copy_n(r.match.begin(), std::min(keyed.size(), r.match.size()), keyed.begin());
                seq = keyed;
            }
            if (!cache_->close(r.conv, seq, !mid, &err)) std::fprintf(stderr, "engine: cache: %s\n", err.c_str());
        }
    }
    queue_ahead(r, finish);
    std::string err;
    if (r.state != State::waiting) core_.reset(s, &err);
    if (reading_ == s) reading_ = -1;
    std::erase(read_order_, s);
    std::erase(joined_, s);
    if (r.req.done) r.req.done(d);
}

void Batch::fail_all(const std::string& error) {
    for (size_t s = 0; s < slots_.size(); ++s)
        if (slots_[s]) complete(static_cast<int>(s), kDoneError, error);
}

// Read ahead (docs/LEVERS.md 54, README "Read ahead"): a reply without a call that ended by itself after a thinking,
// as a client that drops the thinking sends it back: the chat format's rule for an earlier reply, "<think></think>" +
// the answer + "<|im_end|>\n" (the format strips the answer's outer white space, so the ids after the model's </think>
// are the format's own, as the cache's divergence check found for clients that send replies back whole, docs/LEVERS.md
// 47). Its read waits until the batch idles.
void Batch::queue_ahead(const Running& r, int finish) {
    if (!cfg_.read_ahead) return;
    const std::span<const int32_t> p = r.req.prompt;
    // a job of the conversation this request went on with (or a retry of that turn) is moot: one per conversation
    std::erase_if(ahead_, [&](const Ahead& o) { return o.salt == r.req.salt && common_prefix(o.ids, p) >= o.prompt - 8; });
    if (r.conv < 0 || !r.req.cache || !r.req.media.empty() || finish != kFinishStop || !r.gen) return;
    const std::span<const int32_t> seq = r.gen->sequence();
    const size_t P = p.size();
    if (P < 8 || p[P - 1] != kThinkOpen || seq.size() < P + 2) return;
    // the reply's own end (a one-call stop's </tool_call> ends a call: not read ahead, below); another stop id is not
    // the format's end
    const int32_t last = seq.back();
    if (last != kEndOfTurn && last != kEndOfText) return;
    size_t k = P;
    while (k < seq.size() && seq[k] != kThinkClose) ++k;
    if (k == P || k + 1 >= seq.size()) return;   // no thinking (both forms are one) or it never closed
    // A reply with a call: the tool's result comes back within the tool's run time, mostly before a read ahead of the
    // call could end (a request stops it, and waits for its part). Only a turn's end without a call is read ahead,
    // where a person reads and types next.
    if (std::find_if(seq.begin() + static_cast<ptrdiff_t>(k), seq.end(),
                     [](int32_t t) { return t == kToolCallOpen || t == kToolCallEnd; }) != seq.end())
        return;
    if (keeps_thinking(p)) return;                // that client's next turn continues the reply as written
    const size_t end = seq.size() - 1;
    if (static_cast<int>(end - k) + 2 < cfg_.read_ahead_min) return;
    Ahead a;
    a.ids.reserve(P + (end - k) + 2);
    a.ids.assign(p.begin(), p.end());
    a.ids.insert(a.ids.end(), seq.begin() + static_cast<ptrdiff_t>(k), seq.begin() + static_cast<ptrdiff_t>(end));
    a.ids.push_back(kEndOfTurn);
    a.ids.push_back(kNewline);
    a.salt = r.req.salt;
    a.prompt = static_cast<int>(P);
    ahead_.push_back(std::move(a));
    while (ahead_.size() > slots_.size()) ahead_.pop_front();
}

void Batch::stop_ahead() {
    if (ahead_slot_ < 0) return;
    if (core_.prompt_slot() == ahead_slot_) core_.prompt_abort();
    cache_->drop(ahead_conv_);
    cache_->ahead_cancelled();
    std::string err;
    if (!core_.reset(ahead_slot_, &err)) std::fprintf(stderr, "engine: read ahead: %s\n", err.c_str());
    ahead_slot_ = ahead_conv_ = -1;   // the job stays: it starts over when the batch idles, unless a newer reply replaces it
}

bool Batch::ahead_step(std::string* error) {
    if (ahead_.empty() || busy()) return true;
    std::string err;
    const Ahead& a = ahead_.front();
    const std::span<const int32_t> ids = a.ids;
    const int len = static_cast<int>(ids.size());
    if (ahead_slot_ < 0) {
        // first the read aheads this reply goes past (older turns of its conversation): never wanted again, and never
        // the source of this one
        cache_->drop_stale_ahead(ids, a.salt, static_cast<int>(slots_.size()) - 1);
        const ConvCache::Match m = cache_->find_ahead(ids, len - 1, a.salt);
        const int n = len - (m.conv >= 0 ? m.pos : 0);
        // The reply's conversation, resumed at its last turn header (a few tokens before its prompt's end): an earlier
        // point means it was evicted or thinned, and the read would be long and likely for nothing. Only free pages
        // and a free snapshot entry: a read ahead never makes a request's conversation go. With prompt_k8 a read of
        // prompt_k8_min tokens or more would run on K8 (a request's rule, start_read) in chunks whose parts are too
        // long to wait for: such a reply is left as it is.
        const int pages = (len + 255) / 256 - (m.conv >= 0 ? m.pos / 256 : 0);
        if (m.conv < 0 || m.pos < a.prompt - 8 || n < cfg_.read_ahead_min || (core_.prompt_k8() && n >= core_.prompt_k8_min()) ||
            pages > core_.kv_free_pages() || !cache_->entry_free()) {
            ahead_.pop_front();
            return true;
        }
        const int slot = 0;   // the batch idles: every slot is free
        const int c = cache_->open_ahead(slot, ids, m, &err, a.salt);
        if (c < 0) {
            ahead_.pop_front();
            if (err.empty()) return true;
            *error = "read ahead: " + err;
            ahead_.clear();
            return false;
        }
        ahead_slot_ = slot, ahead_conv_ = c, ahead_pos_ = m.pos;
        ahead_start_ = Clock::now();
        return true;   // the caller looks for requests before the first part runs
    }
    // In pieces of kAheadPiece tokens: the parts of a small chunk are short (a request that comes waits for the one in
    // flight), and the 4-bit chunks give the same bits however a read is cut (F4). On the windows' bits, as a request's
    // rest under prompt_k8_min.
    if (core_.prompt_slot() != ahead_slot_) {
        const int b = std::min(len, ahead_pos_ + kAheadPiece);
        if (!core_.prompt_start(ahead_slot_, ids.subspan(static_cast<size_t>(ahead_pos_), static_cast<size_t>(b - ahead_pos_)),
                                &err, core_.prompt_k8() ? 1 : 0)) {
            std::fprintf(stderr, "engine: read ahead: %s\n", err.c_str());
            cache_->drop(ahead_conv_);
            const int slot = ahead_slot_;
            ahead_slot_ = ahead_conv_ = -1;
            ahead_.pop_front();
            if (!core_.reset(slot, &err)) {
                *error = "read ahead: " + err;
                ahead_.clear();
                return false;
            }
            return true;
        }
        ahead_pos_ = b;
    }
    int read = 0;
    bool fin = false;
    const auto t0 = Clock::now();
    if (!core_.prompt_run(1, &read, &fin, &err)) {   // the GPU is in trouble: no more reads ahead
        *error = "read ahead: " + err;
        cache_->drop(ahead_conv_);
        ahead_slot_ = ahead_conv_ = -1;
        ahead_.clear();
        return false;
    }
    ahead_part_max_ms_ = std::max(ahead_part_max_ms_, ms_since(t0));
    if (!fin || ahead_pos_ < len) return true;
    // the slot holds the whole form: the conversation keeps it with a snapshot at its end (its next turn resumes there)
    if (!cache_->close(ahead_conv_, ids, true, &err)) std::fprintf(stderr, "engine: read ahead: %s\n", err.c_str());
    ahead_ms_ += ms_since(ahead_start_);
    const int slot = ahead_slot_;
    ahead_slot_ = ahead_conv_ = -1;
    ahead_.pop_front();
    if (!core_.reset(slot, &err)) {
        *error = "read ahead: " + err;
        ahead_.clear();
        return false;
    }
    return true;
}

bool Batch::step(std::string* error) {
    stop_ahead();   // a request came: it goes first, on a slot of its own
    // cancellation per request (A12: between rounds; a round in flight completes, its tokens are dropped)
    for (auto it = queue_.begin(); it != queue_.end();) {
        if ((*it)->req.cancelled && (*it)->req.cancelled()) {
            std::unique_ptr<Running> r = std::move(*it);
            it = queue_.erase(it);
            BatchDone d;
            d.finish = kDoneCancelled;
            d.prompt_tokens = static_cast<int>(r->req.prompt.size());
            if (r->req.done) r->req.done(d);
        } else {
            ++it;
        }
    }
    for (size_t s = 0; s < slots_.size(); ++s)
        if (slots_[s] && slots_[s]->req.cancelled && slots_[s]->req.cancelled()) complete(static_cast<int>(s), kDoneCancelled, "");
    admit();
    std::string err;
    while (reading_ < 0 && (!joined_.empty() || !read_order_.empty())) {
        if (!joined_.empty()) {   // lever 21: a read opened beside the last one goes on (it is open already)
            reading_ = joined_.front();
            joined_.erase(joined_.begin());
            continue;
        }
        const int s = next_read();
        if (!slots_[static_cast<size_t>(s)]) continue;
        if (!start_read(s, &err)) {
            fail_all(err);
            *error = err;
            return false;
        }
        if (reading_ >= 0) {
            Running& r = *slots_[static_cast<size_t>(reading_)];
            if (!r.preparing && core_.position(reading_) >= static_cast<int>(r.req.prompt.size()) - 1) {   // all cached
                r.state = State::decoding;
                r.prompt_ms = r.read_ms = ms_since(r.read_start);
                r.decode_start = Clock::now();
                if (r.req.prompt_read) r.req.prompt_read(reading_);
                reading_ = -1;
            }
        }
    }
    int decoders = 0;
    for (const auto& r : slots_) decoders += r && r->state == State::decoding;
    bool ok = true;
    if (reading_ >= 0 && decoders > 0) {
        if (last_was_decode_) ok = prompt_slice(false, &err);
        else ok = decode_round(&err);
        last_was_decode_ = !last_was_decode_;
    } else if (reading_ >= 0) {
        ok = prompt_slice(true, &err);
    } else if (decoders > 0) {
        ok = decode_round(&err);
        last_was_decode_ = true;
    }
    if (!ok) {
        fail_all(err);
        *error = err;
    }
    return ok;
}

}  // namespace fp4::engine
