// kvvmm_tests.cpp - on-demand KV memory (src/engine/README "On-demand KV memory", docs/LEVERS.md 50): the pool's
// addresses reserved at start, memory mapped only under pages that need it. One run, the model loaded twice:
//   1. on demand (CoreOptions::kv_on_demand): no pool memory after the start; requests through engine::Batch and
//      the conversation cache (two cold reads of ~3K and ~5K tokens, the first one's second turn resumed from the
//      cache, then a ~20K-token read while the pool may map only a little more than that read needs:
//      Core::set_kv_map_cap plays a GPU without more memory, so the cache must evict idle conversations, and the read
//      must finish); memory grows with the pages, kv_trim gives it back, the whole pool can be taken and given back
//      again; then C's prompt once more, cold, into the memory kv_trim left and memory mapped anew.
//   2. the fixed pool (the default): the same five requests give the same tokens, the same cached counts and the
//      same state after each prompt read (fingerprints: GDN states, KV cells, TAIL, PLE and drafter rings) bit for bit.
// NIBBLER_KV_VMM is cleared: the options decide. Loads the model: run through tools\gpu.ps1 (NIBBLER_MODELS set).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "src/engine/batch.h"
#include "src/engine/cache.h"
#include "src/engine/core.h"
#include "src/kern/qsa/qsa.h"
#include "src/model/devdirs.h"
#include "src/text/tokenizer.h"
#include "tests/forward/common.h"

using namespace fp4;
using namespace fp4::ftest;

namespace {

using Clock = std::chrono::steady_clock;
double s_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

struct Outcome {
    std::vector<int32_t> tokens;
    engine::BatchDone done;
    engine::Fingerprint fp;
    bool have_fp = false;
};

// One greedy request through a Batch on the given cache; false on an engine error.
bool run_one(engine::Core& core, engine::ConvCache& cache, const std::vector<int32_t>& prompt, int max_tokens, Outcome& o) {
    engine::BatchConfig bc;
    engine::Batch batch(core, &cache, bc);
    bool finished = false;
    engine::BatchRequest r;
    r.prompt = prompt;
    r.cfg.max_tokens = max_tokens;
    r.cfg.sampling.temperature = 0.0f;
    r.tokens = [&](const engine::Round& rd) { o.tokens.insert(o.tokens.end(), rd.tokens.begin(), rd.tokens.end()); };
    r.done = [&](const engine::BatchDone& d) { o.done = d, finished = true; };
    r.prompt_read = [&](int slot) {
        std::string e;
        o.have_fp = core.fingerprint(slot, &o.fp, &e);
        if (!o.have_fp) std::printf("ERROR: fingerprint: %s\n", e.c_str());
    };
    batch.add(std::move(r));
    while (!finished) {
        std::string err;
        if (!batch.step(&err)) return std::printf("ERROR: batch: %s\n", err.c_str()), false;
    }
    if (o.done.finish == engine::kDoneError) return std::printf("ERROR: request: %s\n", o.done.error.c_str()), false;
    return true;
}

std::unique_ptr<engine::Core> open_core(bool on_demand) {
    engine::CoreOptions o;
    o.kv_on_demand = on_demand;
    o.slots = 2;
    o.max_context = 32768;
    o.kv_gib = 2.0;          // 95K BF16 tokens: room for all requests, so the fixed pool never evicts; and more than
                             // kv_trim keeps free (1 GiB), so a trim shows
    o.snapshots = 16;
    o.qsa_key16 = 1;         // the Key16 copy lies in the reserved range too (and its leaves' block)
    o.test_hooks = true;     // fingerprints
    o.chunk_parts = true;
    o.multi_draft = true;
    o.verbose = false;
    std::string err;
    engine::Core::pin_launch_thread();
    const auto t = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (!core) {
        std::printf("ERROR: %s\n", err.c_str());
        return core;
    }
    std::printf("engine ready in %.1f s: KV pool %d tokens, %d free pages with memory, %.3f GiB of pool memory\n", s_since(t),
                core->kv_tokens(), core->kv_free_pages(), core->kv_mapped_gib());
    return core;
}

// "<user>Here is a C++ file:" + the first `n` tokens of a source file + a question
bool file_prompt(const text::Tokenizer& tok, const char* rel, size_t n, std::vector<int32_t>& ids) {
    std::string src;
    if (!read_file(std::string(FP4_REPO_DIR) + "/" + rel, src)) return false;
    std::vector<int32_t> body, tail;
    ids.clear();
    tok.encode_with_special("<|im_start|>user\nHere is a C++ file:\n\n", ids);
    tok.encode_with_special(src, body);
    if (body.size() > n) body.resize(n);
    ids.insert(ids.end(), body.begin(), body.end());
    tok.encode_with_special("\n\nWhat does it do? Answer in two sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                            tail);
    ids.insert(ids.end(), tail.begin(), tail.end());
    return true;
}

std::vector<int32_t> next_turn(const text::Tokenizer& tok, std::vector<int32_t> prompt, std::vector<int32_t> reply) {
    if (!reply.empty() && reply.back() == engine::kEndOfTurn) reply.pop_back();
    prompt.insert(prompt.end(), reply.begin(), reply.end());
    std::vector<int32_t> tail;
    tok.encode_with_special("<|im_end|>\n<|im_start|>user\nThanks. Name one function in it.<|im_end|>\n<|im_start|>assistant\n",
                            tail);
    prompt.insert(prompt.end(), tail.begin(), tail.end());
    return prompt;
}

constexpr int kRequests = 5;
struct Run {
    Outcome o[kRequests];
    bool ok = false;
};

// Two cold pieces each need a page. With only one left, the leading read must
// advance alone. Returning the held pages then lets both requests finish.
bool last_page(engine::Core& core, bool chunks, Checks& ck) {
    auto held = core.take_pages(core.kv_tokens() / 256 - 1);
    ck.expect(core.kv_free_pages() == 1, "expected one page before joint admission");
    engine::Batch batch(core, nullptr, {});
    int finished = 0;
    for (int i = 0; i < 2; ++i) {
        engine::BatchRequest req;
        req.prompt.assign(chunks ? 96 : 12, 846 + i);
        req.cfg.prompt_chunks = chunks;
        req.cfg.max_tokens = 1;
        req.done = [&](const engine::BatchDone& d) { finished += d.finish != engine::kDoneError; };
        batch.add(std::move(req));
    }
    std::string err;
    const bool advanced = batch.step(&err);
    core.release_pages(held);
    if (!advanced) return std::printf("ERROR: last page: %s\n", err.c_str()), false;
    ck.expect(core.position(0) > 0 && core.position(1) == 0 && !batch.joint_windows() && !batch.joint_chunks(),
              "the last page should go to the first read alone");
    while (batch.busy())
        if (!batch.step(&err)) return std::printf("ERROR: last page: %s\n", err.c_str()), false;
    ck.expect(finished == 2, "expected both reads to finish after returning pages");
    std::printf("  last page (%s): %d requests completed\n", chunks ? "chunk" : "window", finished);
    return true;
}

// The five requests. on_demand: the memory checks of part 1 too.
Run run_all(const text::Tokenizer& tok, bool on_demand, Checks& ck) {
    Run run;
    auto core = open_core(on_demand);
    if (!core) return run;
    const double pool_gib =   // its pages (host_block_bytes: one KV page) and their Key16 blocks
        core->kv_tokens() / 256.0 * (static_cast<double>(core->host_block_bytes()) + qsa::kK16Page) / (1ull << 30);
    const double start_gib = core->kv_mapped_gib(), page_gib = pool_gib / (core->kv_tokens() / 256.0);
    if (on_demand) {
        ck.expect(core->kv_mapped_gib() < 0.01, "%.3f GiB of pool memory after the start, expected only the leaves' block",
                  core->kv_mapped_gib());
        ck.expect(core->kv_free_pages() == 0, "%d free pages with memory after the start, expected 0", core->kv_free_pages());
    } else {
        ck.expect(core->kv_mapped_gib() > 0.9 * pool_gib, "the fixed pool: %.3f GiB of pool memory, expected %.3f",
                  core->kv_mapped_gib(), pool_gib);
    }
    std::vector<int32_t> pa, pb, pc, pc2;
    if (!file_prompt(tok, "src/engine/cache.cpp", 3000, pa) || !file_prompt(tok, "src/engine/batch.cpp", 5000, pb) ||
        !file_prompt(tok, "src/engine/core.cpp", 20000, pc))
        return std::printf("ERROR: cannot read the source files\n"), run;
    engine::ConvCache cache(*core);
    const char* names[4] = {"A turn 1 (cold)", "B turn 1 (cold)", "A turn 2 (cached)", "C (cold, the pool capped)"};
    for (int i = 0; i < 4; ++i) {
        const std::vector<int32_t>& p = i == 0 ? pa : i == 1 ? pb : i == 2 ? next_turn(tok, pa, run.o[0].tokens) : pc;
        const double before = core->kv_mapped_gib();
        // C may map memory for its own pages and a few more (+ the Key16 blocks' chunks and rounding), not for A's and
        // B's beside them (~34 BF16 pages): idle conversations must make room
        const double cap = start_gib + ((static_cast<int>(pc.size()) + 64 + 255) / 256 + 8) * page_gib + 24.0 / 1024;
        if (i == 3 && on_demand) core->set_kv_map_cap(cap);
        const int64_t ev0 = cache.stats().evictions;
        if (!run_one(*core, cache, p, 24, run.o[i])) return run;
        std::printf("  %-34s prompt %5d, cached %5d, %2zu tokens; pool memory %.3f -> %.3f GiB, %d free pages with memory, "
                    "%lld evictions\n",
                    names[i], run.o[i].done.prompt_tokens, run.o[i].done.cached, run.o[i].tokens.size(), before,
                    core->kv_mapped_gib(), core->kv_free_pages(), static_cast<long long>(cache.stats().evictions - ev0));
        if (on_demand && i < 3)
            ck.expect(core->kv_mapped_gib() >= before, "%s: the pool's memory shrank during a request", names[i]);
        if (on_demand && i == 3) {
            ck.expect(cache.stats().evictions > ev0, "C: the pool could not grow, yet no idle conversation was evicted");
            ck.expect(core->kv_mapped_gib() <= cap + 1e-9, "C: the pool grew past its cap (%.3f > %.3f GiB)",
                      core->kv_mapped_gib(), cap);
        }
    }
    if (on_demand) {
        core->set_kv_map_cap(0);
        cache.make_room(1 << 30);   // every idle conversation goes (and kv_room maps every page, as asked)
        const double full = core->kv_mapped_gib();
        core->kv_trim();
        std::printf("  every conversation dropped: %.3f GiB, after kv_trim %.3f GiB (%d free pages with memory)\n", full,
                    core->kv_mapped_gib(), core->kv_free_pages());
        ck.expect(core->kv_mapped_gib() < 0.30, "kv_trim kept %.3f GiB, expected at most 256 MiB and a chunk",
                  core->kv_mapped_gib());
        // the whole pool, then back
        const int pages = core->kv_tokens() / 256;
        std::vector<int> all = core->take_pages(pages);
        std::printf("  the whole pool taken: %zu of %d pages, %.3f GiB of pool memory (%.3f expected)\n", all.size(), pages,
                    core->kv_mapped_gib(), pool_gib);
        ck.expect(static_cast<int>(all.size()) == pages, "took %zu of the pool's %d pages", all.size(), pages);
        ck.expect(core->kv_mapped_gib() >= pool_gib - 1e-6 && core->kv_mapped_gib() <= pool_gib + 0.02,
                  "the whole pool maps %.3f GiB, expected %.3f", core->kv_mapped_gib(), pool_gib);
        core->release_pages(all);
        core->kv_trim();
        std::printf("  released, after kv_trim %.3f GiB\n", core->kv_mapped_gib());
        ck.expect(core->kv_mapped_gib() < 0.30, "kv_trim kept %.3f GiB after the whole pool", core->kv_mapped_gib());
    }
    // E: C's prompt again, cold in both runs (every conversation dropped first: on demand that was done above, and
    // make_room would map the whole pool again); on demand after kv_trim gave the memory back, so the read maps
    // memory anew while the slots' page tables still name pages without memory
    if (!on_demand) cache.make_room(1 << 30);
    const double before = core->kv_mapped_gib();
    if (!run_one(*core, cache, pc, 24, run.o[4])) return run;
    std::printf("  %-34s prompt %5d, cached %5d, %2zu tokens; pool memory %.3f -> %.3f GiB\n", "E = C again (cold)",
                run.o[4].done.prompt_tokens, run.o[4].done.cached, run.o[4].tokens.size(), before, core->kv_mapped_gib());
    if (on_demand) ck.expect(core->kv_mapped_gib() > before, "E: no memory was mapped anew after kv_trim");
    cache.make_room(1 << 30);
    ck.expect(core->joint_rows() > 0, "no joint chunks captured");
    if (!last_page(*core, true, ck) || !last_page(*core, false, ck)) return run;
    run.ok = true;
    return run;
}

}  // namespace

int main() {
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(::fp4::model::dev_model_dir(), &err)) return std::printf("ERROR: tokenizer: %s\n", err.c_str()), 1;
    Checks ck;
    set_env("NIBBLER_KV_VMM", "");   // the options decide
    std::printf("on demand (CoreOptions::kv_on_demand):\n");
    const Run a = run_all(tok, true, ck);
    if (!a.ok) return 1;
    std::printf("fixed pool (the default):\n");
    const Run b = run_all(tok, false, ck);
    if (!b.ok) return 1;
    const char* names[kRequests] = {"A turn 1", "B turn 1", "A turn 2", "C", "E"};
    for (int i = 0; i < kRequests; ++i) {
        const Outcome &x = a.o[i], &y = b.o[i];
        const bool tok_ok = x.tokens == y.tokens, fp_ok = x.have_fp && y.have_fp && x.fp == y.fp;
        std::printf("  %-9s tokens %s, cached %d / %d, state after the read %s\n", names[i], tok_ok ? "equal" : "DIFFER",
                    x.done.cached, y.done.cached, fp_ok ? "equal" : "DIFFERS");
        ck.expect(tok_ok, "%s: tokens differ between the on-demand and the fixed pool", names[i]);
        ck.expect(fp_ok, "%s: the state after the prompt read differs between the on-demand and the fixed pool", names[i]);
        ck.expect(x.done.cached == y.done.cached, "%s: %d tokens cached on demand, %d with the fixed pool", names[i],
                  x.done.cached, y.done.cached);
    }
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}
