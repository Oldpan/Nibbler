// engine.cpp - fp4::Engine (src/server/engine_api.h) on the core: one launch thread owns the GPU and runs a Batch
// (batch.h, design A18/D8/A17): up to 8 requests at once, more wait in the queue; prompts are matched against the
// conversation cache and only the rest is read, in chunk parts interleaved with the decode rounds of the others; every
// round decodes all running requests in one window with DFlash 2 / prompt-lookup drafts and the device accept
// (generate.h, A10/A14). Each request talks to its Sink. Cancel is honoured between rounds (A12). The thinking's ends
// (ThinkControl: wrap-up at the budget, close at a loop or an end token, a forced call's opening after </think>) are
// written by the Generator as forced rows of the next round (M8), in the same pass.
#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <future>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

#include "src/engine/batch.h"
#include "src/engine/cache.h"
#include "src/engine/core.h"
#include "src/engine/disk_store.h"
#include "src/engine/generate.h"
#include "src/gpu/gpu.h"
#include "src/json/writer.h"
#include "src/server/engine_api.h"
#include "src/server/routes.h"

namespace fp4 {
namespace {

using Clock = std::chrono::steady_clock;

// Snapshot pool entries (design A17; ~77 MB of pinned host memory each): -1 lets the core choose (32, or 64 with an auto
// KV pool that grew and pinned room to spare, fewer when it is short; memplan.h kSnapAuto*). NIBBLER_SNAPSHOTS
// overrides it, and the server's --snapshots (Settings::snapshots) both.
constexpr int kDefaultSnapshots = -1;

// Snapshots along long reads at the server's default (2026-12-20): one per 8,192-token prompt chunk; a new question on
// a 104K document then reads 6K tokens instead of all of it (README "Snapshots along long reads").
constexpr int kDefaultSnapStride = 8192;

// The automatic slice's server default (lever 22, README "The automatic slice"): off, as every new speed option (the
// user's rule): an agent's stream a person watches would pause beside a long read. `--agent-slice-ms 600`, the slice
// that took 8 agents' first token from 18.5 to 4.0 s (README "Many readers behind writers"), turns it on.
constexpr double kAgentSliceMs = 0;

// Ultra mode's defaults (README "Ultra mode", docs/LEVERS.md U1): lossy acceptance of a greedy row's draft in its
// top 3 with at least a tenth of the best's probability (the Nibbler-Ultra fork's setting; +5.6 % one request, +11-13 %
// four and eight, 2026-12-22).
constexpr int kUltraAcceptK = 3;
constexpr double kUltraAcceptAlpha = 0.1;
// U2: the same rule for sampled rows' drafts the exact test refused (README "Ultra mode", "U2"), on the row's own
// (temperature, top-p) distribution.
constexpr int kUltraAcceptSampledK = 3;
constexpr double kUltraAcceptSampledAlpha = 0.1;

// A start that runs out of memory with auto pools tries again with smaller ones, at most this many times: the memory
// plan works from what Windows says, and a machine can still have less than it says (2026-12-18: a 128 GB machine
// with an 80 GiB share failed at the first kernel after the pinned allocations with 64 snapshots and ran with 32).
constexpr int kMemoryRetries = 2;

// The disk store (README "Disk store") reads and writes through the host tier's blocks. Without --host-cache-gib it
// takes this much: a 128K-token kv8 conversation with its 4 snapshots (1.82 GiB) fits, and so do the stop's copies.
constexpr double kDiskHostTierGib = 2;

// The core's options for the server's settings (Engine::open and Engine::plan).
engine::CoreOptions core_options(const Settings& s) {
    engine::CoreOptions o;
    if (!s.model_dir.empty()) o.model_dir = s.model_dir;
    if (!s.drafter_dir.empty()) o.drafter_dir = s.drafter_dir;
    if (!s.w4_file.empty()) o.w4_file = s.w4_file;
    o.w4_off = !s.w4;   // --no-w4
    o.slots = std::clamp(s.slots, 1, engine::kMaxWindowSlots);
    o.max_context = std::max(256, s.max_context / 256 * 256);
    o.kv_gib = s.kv_gib > 0 ? s.kv_gib : 0.0;   // 0: auto (memplan.h kKvAuto*)
    if (s.prompt_chunk > 0) o.prompt_chunk = s.prompt_chunk;   // Core::open refuses a non-bucket
    // The server's defaults since 2026-12-20 (docs/LEVERS.md 39, 41, 42; the core's own stay off, so the tests that
    // open a Core keep their forms): a setting of -1 is `on` unless its variable is set, which the core then reads.
    auto server_default = [](int32_t setting, const char* var, int on) {
        if (setting >= 0) return static_cast<int>(setting);
        const char* e = std::getenv(var);
        return e && *e ? -1 : on;
    };
    // --tables-gpu is the 64 GB machines' start (docs/memory.md): there the share has well under 1 GiB to spare, so the
    // two defaults that cost room, wide copy rounds (+0.49 GiB at one slot) and Key16 (5.3 % of the pool's tokens),
    // stay off unless asked for.
    const bool tight = s.tables_gpu;
    // The 8-bit prompt path's gated forms (docs/LEVERS.md 39): always on in the server, a NIBBLER_PROMPT_* variable
    // that is set decides its form instead (the tests, nibbler-run and the quality gate select them so); a16 acts
    // only with kv8, and without dense_w4 (--no-w4) the path and its forms are off (core.cpp configure)
    o.prompt_r16 = server_default(-1, "NIBBLER_PROMPT_R16", 1);
    o.prompt_hc2 = server_default(-1, "NIBBLER_PROMPT_HC2", 1);
    o.prompt_gdnc = server_default(-1, "NIBBLER_PROMPT_GDNC", 1);
    // prompt_k4x2 stays -1: the core's own default is on (NIBBLER_PROMPT_K4X2=0 off)
    o.prompt_a16 = server_default(-1, "NIBBLER_PROMPT_A16", 1);   // acts only with kv8
    o.wide = s.copy_wide >= 0 ? s.copy_wide : tight ? 0 : 128;
    o.host_cache_gib = std::max(0.0, s.host_cache_gib);
    if (!s.kv_disk_dir.empty() && o.host_cache_gib <= 0) o.host_cache_gib = kDiskHostTierGib;
    o.qsa_key16 = server_default(s.qsa_key16, "NIBBLER_QSA_KEY16", tight ? 0 : 1);
    o.tables_gpu = s.tables_gpu;
    o.kv_on_demand = s.kv_on_demand;      // the KV pool's memory on demand (off by default)
    o.ngram_ssd = s.ngram_ssd;            // the n-gram table on the SSD (off by default)
    o.ngram_cache_mib = s.ngram_cache_mib;
    o.gdn16 = s.gdn16;                    // 16-bit GDN state (Ultra mode, off by default)
    o.prompt_fp4 = s.prompt_fp4;
    o.batch_ecap = s.batch_ecap;
    o.batch_ecap_outer = s.batch_ecap_outer;
    o.prompt_fp4_dense = s.prompt_fp4_dense;
    o.prompt_fp4_moe = s.prompt_fp4_moe;
    o.prompt_gdn_ba_fp8 = s.prompt_gdn_ba_fp8;
    o.prompt_fp4_bf16 = s.prompt_fp4_bf16;
    if (s.prompt_k8_min >= 0) o.prompt_k8_min = s.prompt_k8_min;   // else NIBBLER_PROMPT_K8_MIN / 4,096
    // stage-2 groups: the gated set (core.h kStageServe) with kv8, the server's default since 2026-12-20 (docs/LEVERS.md
    // 40; serve_stage2() applies NIBBLER_KV8 when the setting leaves it to the variable), unless NIBBLER_STAGE2 /
    // NIBBLER_STAGE choose
    const int kv8 = server_default(s.kv8, "NIBBLER_KV8", 1);
    unsigned groups = engine::serve_stage2();
    if (kv8 == 1) groups |= engine::kStageKv8;
    else if (kv8 == 0) groups &= ~engine::kStageKv8;
    o.stage2 = (std::getenv("NIBBLER_STAGE2") || std::getenv("NIBBLER_STAGE")) ? -1 : static_cast<int>(groups);
    o.snapshots = kDefaultSnapshots;
    if (const char* e = std::getenv("NIBBLER_SNAPSHOTS")) o.snapshots = std::clamp(std::atoi(e), 0, 4096);
    if (s.snapshots >= 0) o.snapshots = std::min(s.snapshots, 4096);   // --snapshots wins over NIBBLER_SNAPSHOTS
    // snapshots along long reads (README "Snapshots along long reads"): the setting, else NIBBLER_SNAP_STRIDE, else
    // 8,192 (the server's default since 2026-12-20); the core sizes the auto snapshot pool by it, the batch takes it
    // from here
    o.snap_stride = s.snap_stride;
    if (o.snap_stride < 0) {
        const char* e = std::getenv("NIBBLER_SNAP_STRIDE");
        o.snap_stride = e && *e ? std::max(0, std::atoi(e)) : kDefaultSnapStride;
    }
    o.chunk_parts = o.slots > 1;
    o.multi_draft = o.slots > 1;
    // Ultra mode (README "Ultra mode"): the master switch with its defaults, each tuning -1 = default, 0 = off
    if (s.ultra) {
        o.ultra_accept_k = s.ultra_accept_k >= 0 ? s.ultra_accept_k : kUltraAcceptK;
        o.ultra_accept_alpha = s.ultra_accept_alpha > 0 ? s.ultra_accept_alpha : kUltraAcceptAlpha;
        o.ultra_accept_sampled_k = s.ultra_accept_sampled_k >= 0 ? s.ultra_accept_sampled_k : kUltraAcceptSampledK;
        o.ultra_accept_sampled_alpha =
            s.ultra_accept_sampled_alpha > 0 ? s.ultra_accept_sampled_alpha : kUltraAcceptSampledAlpha;
        // 16-bit GDN state (U10): within the KLD runs' error bars, -31.5 MB per slot and snapshot, rounds -2 to -7 %
        // with several requests; --no-gdn16 (0) keeps the 32-bit state
        if (s.gdn16 < 0) o.gdn16 = 1;
    }
    return o;
}

// NIBBLER_TRACE=<file> (measurement only, off by default): one line per launch-thread iteration, appended to the
// file whenever the batch falls idle, so no round waits for the file. It shows the host time of a round besides
// the GPU's (src/engine/README.md, engine.cpp).
class LoopTrace {
public:
    void open() {
        const char* p = std::getenv("NIBBLER_TRACE");
        if (!p || !*p) return;
        path_ = p;
        on_ = true;
        rows_.reserve(1 << 16);
        origin_ = last_end_ = Clock::now();
    }
    bool on() const { return on_; }
    // The start of an iteration; woke: after waiting for work (the idle time is not counted).
    void top(bool woke) {
        if (!on_) return;
        t0_ = Clock::now();
        if (woke) last_end_ = t0_;
    }
    void before_step(uint64_t rounds) {
        if (!on_) return;
        t1_ = Clock::now();
        rounds0_ = rounds;
        sink_us_ = 0;
        tokens_ = 0;
    }
    void after_step() {
        if (on_) t2_ = Clock::now();
    }
    // One line per finished request, written with the rows (the request's prompt read and rounds, for the M8
    // thinking measurement: a further pass shows as a second request with its re-read tokens).
    void request(const engine::BatchDone& d) {
        if (!on_) return;
        notes_.push_back({rows_.size(), std::format("# request prompt {} cached {} read {} generated {} rounds {} prompt_ms {:.1f} "
                                                    "decode_ms {:.1f} finish {} drafts {} kept {} edit_kept {} "
                                                    "edit_learnt {} corpus_kept {}",
                                                    d.prompt_tokens, d.cached, d.prompt_tokens - d.cached, d.generated,
                                                    d.rounds, d.prompt_ms, d.decode_ms, d.finish, d.drafts_offered,
                                                    d.drafts_accepted, d.edit_accepted, d.edit_learnt, d.corpus_accepted)});
    }
    void sink(Clock::time_point since, int tokens) {
        if (!on_) return;
        sink_us_ += us(since, Clock::now());
        tokens_ += tokens;
    }
    void end(const engine::Core& core, const engine::Batch& batch) {
        if (!on_) return;
        const auto t3 = Clock::now();
        const bool decode = batch.rounds() != rounds0_;
        rows_.push_back({us(origin_, t1_) / 1000.0, us(last_end_, t0_), us(t0_, t1_), us(t1_, t2_),
                         decode ? core.last_launch_us() : 0.0, decode ? core.last_wait_us() : 0.0, sink_us_,
                         us(t2_, t3), decode ? batch.last_round_rows() : 0, tokens_});
        last_end_ = t3;
        if (!batch.busy()) dump();
    }

private:
    struct Row {
        double t_ms, between_us, take_us, step_us, launch_us, wait_us, sink_us, publish_us;
        int rows, tokens;
    };
    static double us(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::micro>(b - a).count();
    }
    void dump() {
        if (FILE* f = std::fopen(path_.c_str(), "ab")) {
            // between: from the end of the last iteration to the start of this one; take: new requests into the
            // batch; step: Batch::step, of which launch + wait are the round's graph launch and spin wait (rows 0:
            // no decode round); sink: the Sink::tokens calls inside the step; publish: the status snapshot.
            std::fprintf(f, "# t_ms rows tokens between_us take_us step_us launch_us wait_us sink_us publish_us\n");
            size_t k = 0;
            for (size_t i = 0; i <= rows_.size(); ++i) {
                for (; k < notes_.size() && notes_[k].first <= i; ++k) std::fprintf(f, "%s\n", notes_[k].second.c_str());
                if (i == rows_.size()) break;
                const Row& r = rows_[i];
                std::fprintf(f, "%.3f %d %d %.1f %.1f %.1f %.1f %.1f %.1f %.1f\n", r.t_ms, r.rows, r.tokens,
                             r.between_us, r.take_us, r.step_us, r.launch_us, r.wait_us, r.sink_us, r.publish_us);
            }
            std::fclose(f);
        }
        rows_.clear();
        notes_.clear();
    }

    bool on_ = false;
    std::string path_;
    std::vector<Row> rows_;
    std::vector<std::pair<size_t, std::string>> notes_;   // (rows before it, text)
    Clock::time_point origin_, last_end_, t0_, t1_, t2_;
    uint64_t rounds0_ = 0;
    double sink_us_ = 0;
    int tokens_ = 0;
};

struct Request {
    SlotId id = 0;
    std::vector<int32_t> ids;
    std::vector<engine::MediaInput> media;   // images (RequestSpec::media), checked by submit()
    Sampling sampling;
    int32_t max_tokens = 0;
    std::vector<int32_t> stop_ids;
    int32_t top_logprobs = -1;
    engine::ThinkConfig think;
    std::string salt;                        // RequestSpec::cache_salt
    bool cache = true;                       // RequestSpec::cache_prompt
    std::vector<int32_t> prediction;         // RequestSpec::prediction, at most the context's length
    std::vector<int32_t> unnumbered;         // RequestSpec::unnumbered
    std::vector<int32_t> views;              // RequestSpec::views
    std::shared_ptr<const chat::CallNames> names;   // RequestSpec::call_names
    bool names_now = false;
    RequestSpec::GrammarSpec grammar;               // RequestSpec::grammar (README "Grammar masks")
    bool think_open = false;                        // RequestSpec::think.thinking, also without ThinkControl
    bool one_call = false;                          // RequestSpec::one_call, where the Generator can follow it
    bool watched = true;                            // RequestSpec::watched (lever 22: the automatic slice)
    Sink* sink = nullptr;
    std::atomic<bool> cancel{false};
    Clock::time_point submitted;
    uint64_t batch_id = 0;
    Finish fin;
};

class RealEngine final : public Engine {
public:
    explicit RealEngine(const Settings& s) : settings_(s) {}
    ~RealEngine() override {
        {
            std::lock_guard lock(mu_);
            quit_ = true;
            for (auto& r : live_) r->cancel = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    Result<void> start() {
        std::promise<std::string> ready;
        auto fut = ready.get_future();
        thread_ = std::thread([this, &ready] { run(ready); });
        std::string err = fut.get();
        if (!err.empty()) {
            if (thread_.joinable()) thread_.join();
            return std::unexpected(Error{err});
        }
        return {};
    }

    Result<SlotId> submit(const RequestSpec& spec, Sink* sink) override {
        if (!sink) return std::unexpected(Error{"no sink"});
        if (spec.ids.empty()) return std::unexpected(Error{"empty prompt"});
        auto r = std::make_shared<Request>();
        r->id = next_id_.fetch_add(1);
        r->ids.assign(spec.ids.begin(), spec.ids.end());
        r->media.reserve(spec.media.size());
        for (const MediaRows& m : spec.media)
            r->media.push_back(engine::MediaInput{engine::MediaSpan{m.cell, m.gh, m.gw}, m.key, m.rows, m.owner});
        if (std::string why; !engine::media_check(r->ids, r->media, &why)) return std::unexpected(Error{why});
        r->sampling = spec.sampling;
        r->max_tokens = spec.max_tokens;
        r->stop_ids.assign(spec.stop_ids.begin(), spec.stop_ids.end());
        r->top_logprobs = std::min(spec.top_logprobs, kMaxTopLogprobs);
        r->salt.assign(spec.cache_salt);
        r->cache = spec.cache_prompt;
        // the prediction (lookup drafts copy from it): more than the context holds could never be written
        r->prediction.assign(spec.prediction.begin(),
                             spec.prediction.begin() + std::min<ptrdiff_t>(std::ssize(spec.prediction), settings_.max_context));
        r->unnumbered.assign(spec.unnumbered.begin(), spec.unnumbered.end());   // drawn from the prompt, so it fits
        r->views.assign(spec.views.begin(), spec.views.end());
        r->names = spec.call_names, r->names_now = spec.call_names_now;
        // structured output: the device masks rows only with the stage-2 head; a request the engine cannot keep inside
        // its grammar is refused rather than answered unconstrained
        if (spec.grammar.program) {
            if (!masks_) return std::unexpected(Error{"structured output needs the stage-2 head (masked rows); this engine runs without it"});
            if (spec.grammar.start == RequestSpec::GrammarSpec::Start::on_trigger &&
                (spec.grammar.trigger < 0 || spec.grammar.trigger >= engine::kVocab))
                return std::unexpected(Error{"structured output: the grammar's trigger id is out of range"});
            r->grammar = spec.grammar;
            r->think_open = spec.think.thinking;
        }
        if (think_control_ && spec.think.thinking) {
            engine::ThinkConfig& t = r->think;
            t.thinking = true;
            t.budget = std::max(0, spec.think.budget);
            t.loop_tokens = std::max(0, spec.think.loop_tokens);
            t.wrap.assign(spec.think.wrap.begin(), spec.think.wrap.end());
            t.close.assign(spec.think.close.begin(), spec.think.close.end());
            t.after.assign(spec.think.after.begin(), spec.think.after.end());
        }
        // the Generator knows where the thinking ends only through ThinkControl; without it a </tool_call> inside
        // an open thinking would end the request
        r->one_call = spec.one_call && (!spec.think.thinking || r->think.thinking);
        r->watched = spec.watched;
        r->sink = sink;
        r->submitted = Clock::now();
        {
            std::lock_guard lock(mu_);
            if (quit_) return std::unexpected(Error{"the engine is stopping"});
            incoming_.push_back(r);
            live_.push_back(r);
        }
        cv_.notify_one();
        return r->id;
    }

    void cancel(SlotId id) override {
        std::lock_guard lock(mu_);
        for (auto& r : live_)
            if (r->id == id) r->cancel = true;
    }

    StatusSnapshot status() const override {
        std::lock_guard lock(snap_mu_);
        return snap_;
    }

    bool think_control() const override { return think_control_; }

    size_t routes(uint64_t since, std::span<RouteRecord> out, RouteRead* read) const override {
        return routes_.read(since, out, read);
    }

private:
    void run(std::promise<std::string>& ready) {
        engine::Core::pin_launch_thread();
        engine::CoreOptions o = core_options(settings_);
        std::string err, first_err;
        for (int attempt = 0;; ++attempt) {
            engine::OpenInfo info;
            core_ = engine::Core::open(o, &err, &info);
            if (core_) break;
            // Out of memory with an auto pool: the same start with smaller auto pools (half the KV pool, half the
            // snapshots, never below memplan's floor and minimum); anything else, or nothing left to shrink, fails.
            const double kv_next = std::max(engine::kKvAutoFloorGiB, std::floor(info.kv_gib / 2));
            const int snap_next = std::max(engine::kSnapAutoMin, info.snapshots / 2);
            const bool shrinks = (info.kv_auto && kv_next < info.kv_gib) || (info.snapshots_auto && snap_next < info.snapshots);
            if (attempt >= kMemoryRetries || !info.planned || !engine::memory_failure(err) || !shrinks) {
                // A retry that failed otherwise (seen 2026-12-20, issue #4: after a 19 GiB cudaHostAlloc failed for
                // want of RAM, the same call in the retry said "resource already mapped (208)"; a clean
                // out-of-memory from the driver leaves no such trace, so the half-pinned first try is the suspect):
                // the first failure is the cause, the second one only follows from it.
                if (!first_err.empty() && !engine::memory_failure(err))
                    err = std::format("{}; the start with a smaller conversation cache then failed too ({}). Free some "
                                      "memory (close other programs) and start again, or start with less: a smaller "
                                      "kvGib, snapshots or ctx (--plan shows what a start needs)",
                                      first_err, err);
                ready.set_value(err.empty() ? std::string("the engine did not start") : err);
                return;
            }
            if (first_err.empty()) first_err = err;
            if (info.kv_auto) o.kv_auto_max = kv_next;
            if (info.snapshots_auto) o.snapshots_auto_max = snap_next;
            std::fprintf(stderr, "engine: the start ran out of memory (%s); starting again with a smaller conversation "
                                 "cache: at most %.0f GiB of KV pool (was %.2f) and %d snapshots (was %d)\n",
                         err.c_str(), info.kv_auto ? kv_next : info.kv_gib, info.kv_gib,
                         info.snapshots_auto ? snap_next : info.snapshots, info.snapshots);
            std::fflush(stderr);
        }
        n_ctx_ = std::min(core_->max_context(), core_->kv_tokens());
        dense_w4_ = (core_->stage2() & engine::kStageDenseW4) != 0;
        masks_ = core_->masks();
        cache_ = std::make_unique<engine::ConvCache>(*core_);
        if (!settings_.kv_disk_dir.empty()) open_disk(o);
        const bool ultra_gdn16 = settings_.ultra && o.gdn16 > 0;
        if (o.ultra_accept_k > 0 || o.ultra_accept_sampled_k > 0 || ultra_gdn16) {
            std::string u;
            if (o.ultra_accept_k > 0)
                u += std::format("lossy acceptance (greedy rows keep a draft in their top {} with p >= {:g} x the best's)",
                                 o.ultra_accept_k, o.ultra_accept_alpha);
            if (o.ultra_accept_sampled_k > 0)
                u += std::format("{}lossy acceptance of sampled rows (top {}, p >= {:g} x the best's)",
                                 u.empty() ? "" : ", ", o.ultra_accept_sampled_k, o.ultra_accept_sampled_alpha);
            if (ultra_gdn16) u += std::format("{}16-bit GDN state", u.empty() ? "" : ", ");
            std::printf("engine: ultra mode: %s\n", u.c_str());
        } else if (settings_.ultra) {
            std::printf("engine: ultra mode on with every Ultra lever off\n");
        }
        engine::BatchConfig bc;
        bc.snap_stride = o.snap_stride;   // core_options: the setting, else NIBBLER_SNAP_STRIDE, else 8,192
        if (bc.snap_stride > 0 && core_->prompt_chunk() > 0)
            std::printf("engine: snap_stride %d (snapshots every %d tokens of a long read, and at the cached prefix's end)\n",
                        bc.snap_stride, (bc.snap_stride + core_->prompt_chunk() - 1) / core_->prompt_chunk() * core_->prompt_chunk());
        // prompt work between two decode rounds (README "Many readers behind writers"); 0: one chunk part per round
        bc.prompt_slice_ms = std::clamp(settings_.prompt_slice_ms, 0.0, 60000.0);
        if (bc.prompt_slice_ms > 0)
            std::printf("engine: prompt_slice_ms %.0f (while others write, a prompt read goes on for up to %.0f ms "
                        "between two decode rounds)\n",
                        bc.prompt_slice_ms, bc.prompt_slice_ms);
        // the automatic slice (lever 22, README "The automatic slice"): the same, only while no writer is watched
        bc.agent_slice_ms = std::clamp(settings_.agent_slice_ms < 0 ? kAgentSliceMs : settings_.agent_slice_ms, 0.0, 60000.0);
        if (bc.agent_slice_ms > bc.prompt_slice_ms)
            std::printf("engine: agent_slice_ms %.0f (while no writing request is watched, a prompt read goes on for up "
                        "to %.0f ms between two decode rounds; a chat's rounds never wait for it)\n",
                        bc.agent_slice_ms, bc.agent_slice_ms);
        // the cross-request copy corpus (README "Copy corpus"; off by default)
        bc.copy_corpus_mib = std::clamp(settings_.copy_corpus_mib, 0, 4096);
        // read ahead (docs/LEVERS.md 54, README "Read ahead"): on by default, NIBBLER_READ_AHEAD=0 off
        const char* ra = std::getenv("NIBBLER_READ_AHEAD");
        bc.read_ahead = !(ra && ra[0] == '0');
        batch_ = std::make_unique<engine::Batch>(*core_, cache_.get(), bc);
        if (const engine::CopyCorpus* c = batch_->corpus())
            std::printf("engine: copy corpus %.0f MiB (%lld tokens of earlier requests' new prompt text and replies as "
                        "lookup drafts for later ones; not for requests with a cache_salt)\n",
                        static_cast<double>(c->memory()) / 1048576.0, static_cast<long long>(c->capacity()));
        batch_->set_routes(&routes_);
        trace_.open();
        ready.set_value(std::string());
        bool ahead_ran = false;   // read ahead since the last request: the trace counts that time as idle
        for (;;) {
            std::vector<std::shared_ptr<Request>> fresh;
            bool woke = false;
            trace_.top(false);
            {
                std::unique_lock lock(mu_);
                if (incoming_.empty() && !quit_ && !batch_->busy() && batch_->ahead_pending()) {
                    // nothing to do but read ahead (README "Read ahead"): one chunk part, then look for requests again
                    lock.unlock();
                    std::string e;
                    if (!batch_->ahead_step(&e)) std::fprintf(stderr, "engine: %s\n", e.c_str());
                    ahead_ran = true;
                    continue;
                }
                if (incoming_.empty() && !batch_->busy()) {
                    lock.unlock();
                    core_->kv_trim();   // on-demand KV memory: free pages' memory goes back while nothing runs
                    publish();
                    lock.lock();
                    if (quit_ && incoming_.empty()) break;
                    cv_.wait(lock, [&] { return quit_ || !incoming_.empty(); });
                    woke = true;
                }
                fresh.assign(incoming_.begin(), incoming_.end());
                incoming_.clear();
            }
            if (woke || ahead_ran) trace_.top(true);
            ahead_ran = false;
            for (auto& r : fresh) add(r);
            trace_.before_step(batch_->rounds());
            if (batch_->busy()) {
                std::string e;
                if (!batch_->step(&e)) std::fprintf(stderr, "engine: %s\n", e.c_str());
                ++round_;
            }
            trace_.after_step();
            publish();
            trace_.end(*core_, *batch_);
        }
        if (disk_) {   // the stop: the cached conversations to the disk store, after the last request
            const auto t0 = Clock::now();
            std::string note;
            cache_->disk_save(&note);
            std::printf("engine: disk store: %s in %.2f s\n", note.c_str(),
                        std::chrono::duration<double>(Clock::now() - t0).count());
            std::fflush(stdout);
        }
        batch_.reset();
        cache_.reset();
        disk_.reset();
        core_.reset();
    }

    // The disk store (README "Disk store"): its folder's index; the fingerprint names everything a stored KV page and
    // snapshot depend on, so a file made by another model, side file, form or server version is deleted here.
    void open_disk(const engine::CoreOptions& o) {
        if (!cache_->host_enabled()) {
            std::printf("engine: disk store off: it needs the snapshot pool and the host tier\n");
            return;
        }
        const auto t0 = Clock::now();
        const std::string fp = std::format("nibbler {}; format {}; checkpoint {}; drafter {}; {}", settings_.version,
                                           engine::kDiskVersion, engine::model_identity(o.model_dir),
                                           core_->has_drafter() ? engine::model_identity(o.drafter_dir) : std::string("none"),
                                           core_->cache_fingerprint());
        const engine::DiskLayout layout{core_->host_block_bytes(), core_->host_k16_bytes(), core_->snapshot_bytes()};
        const double gib = std::clamp(settings_.kv_disk_gib, 0.0, 65536.0);
        std::string err;
        disk_ = engine::DiskStore::open(settings_.kv_disk_dir, fp, layout,
                                        static_cast<uint64_t>(gib * 1024.0 * 1024.0 * 1024.0), &err);
        if (!disk_) {
            std::printf("engine: disk store off: %s\n", err.c_str());
            return;
        }
        cache_->set_disk(disk_.get());
        std::printf("engine: disk store %s: %s, up to %.1f GiB (%.2f s)\n", settings_.kv_disk_dir.c_str(),
                    disk_->note().c_str(), gib, std::chrono::duration<double>(Clock::now() - t0).count());
    }

    void add(const std::shared_ptr<Request>& r) {
        engine::BatchRequest b;
        b.prompt = r->ids;
        b.media = std::move(r->media);
        engine::GenConfig& cfg = b.cfg;
        cfg.sampling.temperature = r->sampling.temperature, cfg.sampling.top_p = r->sampling.top_p;
        cfg.sampling.min_p = r->sampling.min_p, cfg.sampling.top_k = r->sampling.top_k, cfg.sampling.seed = r->sampling.seed;
        cfg.sampling.presence = r->sampling.pen.presence, cfg.sampling.frequency = r->sampling.pen.frequency;
        cfg.sampling.repetition = r->sampling.pen.repetition, cfg.sampling.last_n = r->sampling.pen.last_n;
        cfg.stop_ids = r->stop_ids;
        cfg.max_tokens = r->max_tokens;
        cfg.n_ctx = n_ctx_;
        cfg.think = r->think;
        cfg.one_call = r->one_call;
        cfg.prediction = std::move(r->prediction);
        cfg.unnumbered = std::move(r->unnumbered);
        cfg.views = std::move(r->views);
        // a forced call's name (README "Call names"): the device's masked rows need the stage-2 head
        if (r->names && !r->names->empty() && core_->masks()) cfg.names = r->names, cfg.names_now = r->names_now;
        // structured output (README "Grammar masks"): the program and where it starts
        if (r->grammar.program) {
            using S = RequestSpec::GrammarSpec::Start;
            cfg.grammar = r->grammar.program;
            cfg.grammar_start = r->grammar.start == S::after_think  ? engine::GrammarStart::after_think
                                : r->grammar.start == S::on_trigger ? engine::GrammarStart::on_trigger
                                                                    : engine::GrammarStart::now;
            cfg.grammar_trigger = r->grammar.trigger;
            cfg.grammar_think = r->think_open;
        }
        // the server samples with speculative sampling (design A14, the user's choice 2026-12-08: about +7 % in think
        // mode, a seed no longer repeats the text); NIBBLER_SPEC=match brings back seed-exact output
        cfg.spec = std::getenv("NIBBLER_SPEC") ? -1 : 1;
        b.want_info = r->top_logprobs >= 0;
        b.route_tag = r->id;
        b.salt = r->salt;
        b.cache = r->cache;
        b.watched = r->watched;
        r->fin.prompt_tokens = static_cast<int32_t>(r->ids.size());
        const auto t0 = Clock::now();
        b.cancelled = [r] { return r->cancel.load(std::memory_order_relaxed); };
        b.progress = [r, t0, last = std::make_shared<int>(-1000)](int done, int total, int cached) {
            if (done - *last < 256 && done < total - 1) return;
            *last = done;
            Progress pg{total, cached, done, std::chrono::duration<double, std::milli>(Clock::now() - t0).count()};
            r->sink->progress(pg);
        };
        b.tokens = [this, r](const engine::Round& rd) {
            infos_.clear();
            if (r->top_logprobs >= 0)
                for (size_t j = 0; j < rd.tokens.size(); ++j) {
                    if (!rd.forced.empty() && rd.forced[j]) {   // written by the engine itself: no logprobs
                        infos_.push_back(TokenInfo{});
                        continue;
                    }
                    const engine::StepResult& res = rd.info[j];
                    TokenInfo info;
                    info.logprob = -INFINITY;
                    for (int i = 0; i < engine::kTopK; ++i)
                        if (res.top_id[i] == rd.tokens[j]) info.logprob = res.top_logprob[i];
                    // a masked row (README "Call names") may list fewer ids than asked for: its ranks past them are id -1
                    info.n_top = 0;
                    for (int i = 0; i < r->top_logprobs && res.top_id[i] >= 0; ++i, ++info.n_top)
                        info.top_ids[i] = res.top_id[i], info.top_logprobs[i] = res.top_logprob[i];
                    infos_.push_back(info);
                }
            const auto sent = trace_.on() ? Clock::now() : Clock::time_point();
            r->sink->tokens(rd.tokens, infos_);
            const int n = static_cast<int>(rd.tokens.size());
            trace_.sink(sent, n);
            r->fin.predicted_n += n, r->fin.decoded_n += n;
        };
        b.done = [this, r](const engine::BatchDone& d) {
            Finish f = r->fin;
            f.slot = d.slot;
            f.cached_tokens = d.cached;
            f.prompt_ms = std::max(0.0, d.prompt_ms);
            f.predicted_ms = d.decode_ms;
            f.draft_n = static_cast<int32_t>(d.drafts_offered), f.draft_accepted = static_cast<int32_t>(d.drafts_accepted);
            f.prediction_accepted = static_cast<int32_t>(d.prediction_accepted);
            f.edit_accepted = static_cast<int32_t>(d.edit_accepted);
            f.corpus_accepted = static_cast<int32_t>(d.corpus_accepted);
            f.divergence = d.divergence;
            switch (d.finish) {
            case engine::kFinishStop: f.reason = FinishReason::stop; break;
            case engine::kFinishLength: f.reason = FinishReason::length; break;
            case engine::kDoneCancelled: f.reason = FinishReason::cancelled; break;
            default:
                f.reason = FinishReason::error;
                f.error = "the engine failed (see its log)";
                if (!d.error.empty())
                    std::fprintf(stderr, "engine: request %llu: %s\n", static_cast<unsigned long long>(r->id), d.error.c_str());
            }
            if (d.slot < 0) f.clocks = false;
            {
                std::lock_guard lock(mu_);
                std::erase(live_, r);
            }
            std::erase(running_, r);
            trace_.request(d);
            r->sink->done(f);
        };
        r->batch_id = batch_->add(std::move(b));
        running_.push_back(r);
    }

    void publish() {
        StatusSnapshot s;
        s.round = round_;
        s.n_ctx = n_ctx_;
        s.total_slots = batch_ ? batch_->slots() : 0;
        if (core_ && core_->ngram_on()) {
            s.ngram_ssd = true;
            core_->ngram_totals(&s.ngram_pages, &s.ngram_hits, &s.ngram_reads, &s.ngram_us);
        }
        {
            std::lock_guard lock(mu_);
            s.queued = static_cast<int32_t>(incoming_.size()) + (batch_ ? batch_->queued() : 0);
        }
        for (int i = 0; batch_ && i < batch_->slots() && i < kMaxSlots; ++i) {
            const engine::Batch::SlotView v = batch_->view(i);
            if (v.id == 0) continue;
            SlotStatus& st = s.slots[static_cast<size_t>(i)];
            for (const auto& r : running_)
                if (r->batch_id == v.id) st.request = r->id;
            st.state = v.state == engine::Batch::State::decoding ? SlotState::decoding : SlotState::prefill;
            st.prompt_tokens = v.prompt;
            st.prefill_done = v.read;
            st.reused = v.cached;
            st.generated = v.generated;
            st.max_tokens = v.max_tokens;
            st.ctx_used = v.pos;
            st.tok_s = static_cast<float>(v.tok_s);
            st.draft_len = v.tokens_per_round;
            st.drafts_offered = v.drafts_offered, st.drafts_accepted = v.drafts_accepted;
            st.ttft_s = v.ttft_ms >= 0 ? v.ttft_ms / 1000.0 : -1.0;
            st.prompt_ms = v.prompt_ms;
            st.read_ms = v.read_ms;
        }
        if (cache_) {   // a walk over the cache's conversations and snapshot entries (a few hundred), no allocation
            const engine::ConvCache::Stats c = cache_->stats();
            s.cache.conversations = c.conversations, s.cache.idle = c.idle;
            s.cache.snapshots_used = c.snapshots_used, s.cache.snapshots = c.snapshots;
            s.cache.lookups = c.lookups, s.cache.hits = c.hits, s.cache.tokens_reused = c.tokens_reused;
            s.cache.evictions = c.evictions, s.cache.snapshots_taken = c.snapshots_taken;
            s.cache.takeovers = c.takeovers, s.cache.forks = c.forks, s.cache.evictions_snapshots = c.evictions_snapshots;
            s.cache.evictions_pages = c.evictions_pages, s.cache.evictions_branched = c.evictions_branched;
            s.cache.snapshots_thinned = c.snapshots_thinned, s.cache.snapshots_dropped = c.snapshots_dropped;
            s.cache.host_conversations = c.host_conversations, s.cache.host_saves = c.host_saves;
            s.cache.host_restores = c.host_restores;
            s.cache.divergences = c.divergences, s.cache.divergence_tokens_lost = c.divergence_tokens_lost;
            s.cache.divergence_last_at = c.divergence_last_at, s.cache.divergence_last_ideal = c.divergence_last_ideal;
            s.cache.ahead_reads = c.ahead_reads, s.cache.ahead_tokens = c.ahead_tokens, s.cache.ahead_hits = c.ahead_hits;
            s.cache.ahead_used = c.ahead_used, s.cache.ahead_cancelled = c.ahead_cancelled;
            s.cache.ahead_dropped = c.ahead_dropped;
            if (batch_) s.cache.ahead_ms = batch_->ahead_ms(), s.cache.ahead_part_max_ms = batch_->ahead_part_max_ms();
        }
        s.dense_w4 = dense_w4_;
        std::lock_guard lock(snap_mu_);
        snap_ = s;
    }

    Settings settings_;
    // NIBBLER_THINK_CONTROL=0 (measurement only): the server ends the thinking with further passes, as before M8
    const bool think_control_ = [] {
        const char* e = std::getenv("NIBBLER_THINK_CONTROL");
        return !(e && e[0] == '0');
    }();
    LoopTrace trace_;
    server::RouteLog routes_;   // the model view (GET /api/routes): filled by the batch while someone reads it
    std::unique_ptr<engine::Core> core_;
    std::unique_ptr<engine::ConvCache> cache_;
    std::unique_ptr<engine::DiskStore> disk_;   // --kv-disk-dir (null: off)
    std::unique_ptr<engine::Batch> batch_;
    int n_ctx_ = 0;
    uint64_t round_ = 0;
    std::vector<TokenInfo> infos_;
    std::vector<std::shared_ptr<Request>> running_;   // in the batch (launch thread only)
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Request>> incoming_;
    std::vector<std::shared_ptr<Request>> live_;      // submitted and not done (cancel)
    bool quit_ = false;
    std::atomic<uint64_t> next_id_{1};
    mutable std::mutex snap_mu_;
    StatusSnapshot snap_;
    bool dense_w4_ = true;   // the side file in use (set once after Core::open): StatusSnapshot::dense_w4
    bool masks_ = false;     // Core::masks() (set once after Core::open, before submit can run): structured output works
};

}  // namespace

std::string Engine::plan(const Settings& s, double device_before, int port) {
    engine::MemoryReport r;
    std::string err;
    // The driver first: a start on a driver older than this build's CUDA fails before the memory matters (issue #6:
    // a stock DGX Spark's plan said "would start", the start refused). No context either way.
    const auto driver = gpu::check_driver();
    auto machine = gpu::system_memory();
    // A nibbler server on the port: the start would replace it, so the plan is made as if it had stopped (its memory
    // free again). Otherwise its memory would count as used, and the plan would refuse options that fit once it is
    // gone, or advise a larger share. Linux counts it by the server's own report (gpu.h server_on_port); an older
    // server does not report it, and its memory stays used there.
    const std::optional<gpu::ServerProcess> running = gpu::server_on_port(port);
    if (machine && running && running->counted)
        *machine = engine::without_server(*machine, running->memory.dedicated, running->memory.shared, running->ram);
    bool made = false;
    if (!driver) err = driver.error().message;
    else if (!machine) err = machine.error().message;
    else made = engine::Core::plan(core_options(s), device_before, *machine, &r, &err);
    std::string out(16384, '\0');
    json::Writer w(out.data(), out.size());
    auto sys = [&](const SystemMemory& m) {
        w.key("system").begin_object();
        w.key("gpuShare").unsigned_integer(m.share).key("gpuShareUsed").unsigned_integer(m.share_used);
        w.key("sharedGpuMemory").unsigned_integer(m.shared_segment).key("sharedGpuMemoryUsed").unsigned_integer(m.shared_used);
        w.key("ramTotal").unsigned_integer(m.ram_total).key("ramFree").unsigned_integer(m.ram_free);
        w.key("ramInstalled").unsigned_integer(m.ram_installed);
#ifndef _WIN32
        // Linux only (Windows' plan stays as it was, byte for byte): which of the two cases gpu::system_memory took.
        // true: one pool for the GPU and the RAM (the DGX Spark); false: the GPU's memory apart (WSL).
        w.key("unified").boolean(m.unified);
#endif
        // Only when a server listens on the port: the figures above are then as if it had stopped (counted), its
        // device bytes and Windows RAM given back; not counted (Linux, a server older than its /health "memory"),
        // they still hold its memory.
        if (running) {
            w.key("runningServer").begin_object();
            w.key("pid").unsigned_integer(running->pid).key("port").integer(port);
            w.key("counted").boolean(running->counted);
            if (running->counted) {
                w.key("device").unsigned_integer(running->memory.dedicated);
                w.key("pinned").unsigned_integer(running->memory.shared).key("ram").unsigned_integer(running->ram);
            }
            w.end_object();
        }
        w.end_object();
    };
    w.begin_object().key("format").integer(1);
    if (!made) {
        w.key("ok").boolean(false).key("error").string(err);
        if (machine) sys(*machine);
    } else {
        const engine::PoolPlan& p = r.pool;
        w.key("ok").boolean(p.ok).key("error").string(p.error);
        sys(r.system);
        w.key("need").begin_object();
        w.key("device").number(p.device_bytes + r.device_before).key("deviceWeights").number(r.device_weights);
        w.key("deviceTables").number(r.device_tables);   // of deviceWeights: the tables with --tables-gpu, else 0
        w.key("deviceEngine").number(r.device_engine).key("deviceVision").number(r.device_before);
        // not in "device": the share must have these free above it too (the CUDA graphs, the driver's headroom; the
        // plan's ok and advice count them, memplan.h)
        w.key("deviceGraphs").number(r.device_graphs).key("deviceHeadroom").number(engine::kKvAutoHeadroomGiB * 1073741824.0);
        // deviceEngine by what sizes it (core.h EnginePart; docs/memory.md "Which field belongs to which option")
        w.key("engineRows").number(r.engine_parts[engine::kPartRows]);
        w.key("enginePrompt").number(r.engine_parts[engine::kPartPrompt]);
        w.key("engineSlots").number(r.engine_parts[engine::kPartSlots]);
        w.key("engineDrafter").number(r.engine_parts[engine::kPartDrafter]);
        w.key("engineKvPool").number(r.engine_parts[engine::kPartKv]);
        w.key("engineKey16").number(r.engine_parts[engine::kPartKey16]);
        w.key("engineOther").number(r.engine_parts[engine::kPartOther]);
        w.key("pinned").number(p.pinned_bytes).key("pinnedTables").number(r.pinned_tables);
        w.key("pinnedSnapshots").number(r.pinned_snapshots).key("pinnedHostTier").number(r.pinned_host);
        w.key("pinnedBuffers").number(r.pinned_buffers).key("hostNgramCache").number(r.host_ngram_cache);
        w.key("freeShare").number(p.free_share).key("pinnedRoom").number(std::isfinite(p.pinned_room) ? p.pinned_room : -1.0);
        w.end_object();
        w.key("plan").begin_object();
        w.key("kvGib").number(p.kv_gib).key("kvAuto").boolean(p.kv_auto).key("kvTokens").integer(r.kv_tokens);
        w.key("snapshots").integer(p.snapshots).key("snapshotsAuto").boolean(p.snapshots_auto);
        w.key("context").integer(r.max_context).key("slots").integer(r.slots);
        w.key("w4").boolean(r.dense_w4);   // dense_w4 on: --no-w4 and a missing side file turn it off
        w.key("why").string(p.why);
        w.end_object();
        w.key("advice").begin_object();
        w.key("minShareGb").integer(p.advice.min_gb).key("maxShareGb").integer(p.advice.max_gb);
        w.key("installedGib").number(p.advice.installed_gib).key("text").string(p.advice_text);
        w.end_object();
    }
    w.end_object();
    if (!w.ok()) return "{\"format\":1,\"ok\":false,\"error\":\"the plan did not fit its buffer\"}";
    out.resize(w.size());
    return out;
}

Result<std::unique_ptr<Engine>> Engine::open(const Settings& s) {
    auto e = std::make_unique<RealEngine>(s);
    if (auto r = e->start(); !r) return std::unexpected(r.error());
    return std::unique_ptr<Engine>(std::move(e));
}

}  // namespace fp4
