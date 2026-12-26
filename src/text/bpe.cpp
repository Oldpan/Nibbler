// Byte-pair merging of one pre-split piece, tiktoken's rule: a piece that is a token is that token; otherwise start
// from single bytes and repeatedly join the adjacent pair whose joined bytes have the lowest rank (the leftmost such
// pair if the same bytes occur twice) until no adjacent pair joins to a token.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "src/text/hash.h"
#include "src/text/split.h"
#include "src/text/tokenizer.h"

namespace fp4::text {

namespace {

constexpr std::uint32_t kNone = 0xFFFFFFFFu;  // "these bytes are not a token": above every rank
constexpr std::size_t kShort = 64;            // pieces up to this many bytes merge on the stack, longer ones on a heap
constexpr std::uint32_t kArity = 4;           // children per heap node: 4 measured 1.3x to 2x faster than 2 on 1 MiB pieces

// Scratch for long pieces, kept per thread so that encoding allocates only when a piece is longer than any before.
struct LongScratch {
    std::vector<std::uint32_t> next, prev, pos;
    std::vector<std::uint64_t> heap;
};
thread_local LongScratch t_long;

// Expanded thread-local direct-mapped piece memoization table (keyed per Tokenizer instance).
constexpr std::size_t kCacheBytes = 48;    // longer pieces are not kept
constexpr std::size_t kCacheIds = 12;      // nor pieces of more tokens
constexpr std::size_t kCacheEntries = 32768;
struct CacheEntry {
    std::uint64_t hash;
    const Tokenizer* owner;
    std::uint8_t len;    // 0 = empty
    std::uint8_t count;
    TokenId ids[kCacheIds];
    std::uint8_t bytes[kCacheBytes];
};
thread_local std::unique_ptr<CacheEntry[]> t_cache;

// Persistent lock-free work-stealing tokenizer worker pool (try_to_lock avoids oversubscription when
// multiple HTTP threads tokenize concurrently).
class TokWorkerPool {
public:
    using TaskFn = void (*)(const void* ctx, std::size_t idx);

    explicit TokWorkerPool(std::size_t n_workers) : n_workers_(n_workers) {
        workers_.reserve(n_workers_);
        for (std::size_t w = 0; w < n_workers_; ++w) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }
    ~TokWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    std::size_t concurrency() const { return n_workers_ + 1; }

    void run(std::size_t n_tasks, TaskFn fn, const void* ctx) {
        if (n_tasks == 0) return;
        if (n_tasks == 1 || n_workers_ == 0) {
            for (std::size_t i = 0; i < n_tasks; ++i) fn(ctx, i);
            return;
        }
        std::unique_lock<std::mutex> dlk(dispatch_mtx_, std::try_to_lock);
        if (!dlk.owns_lock()) {
            for (std::size_t i = 0; i < n_tasks; ++i) fn(ctx, i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            fn_ = fn;
            ctx_ = ctx;
            n_tasks_ = n_tasks;
            next_idx_.store(0, std::memory_order_relaxed);
            active_workers_ = n_workers_;
            ++epoch_;
        }
        cv_work_.notify_all();
        while (true) {
            const std::size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_tasks) break;
            fn(ctx, idx);
        }
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [this]() { return active_workers_ == 0; });
        }
    }

private:
    void worker_loop() {
        std::uint64_t seen_epoch = 0;
        while (true) {
            TaskFn fn = nullptr;
            const void* ctx = nullptr;
            std::size_t n_tasks = 0;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_work_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                fn = fn_;
                ctx = ctx_;
                n_tasks = n_tasks_;
            }
            while (true) {
                const std::size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_tasks) break;
                fn(ctx, idx);
            }
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (--active_workers_ == 0) cv_done_.notify_one();
            }
        }
    }

    std::size_t n_workers_ = 0;
    std::vector<std::thread> workers_;
    std::mutex dispatch_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::uint64_t epoch_ = 0;
    std::size_t active_workers_ = 0;
    bool stop_ = false;
    TaskFn fn_ = nullptr;
    const void* ctx_ = nullptr;
    std::size_t n_tasks_ = 0;
    std::atomic<std::size_t> next_idx_{0};
};

TokWorkerPool& tok_pool() {
    static TokWorkerPool pool([]() -> std::size_t {
        if (const char* e = std::getenv("NIBBLER_TOK_THREADS"); e && *e) {
            const int v = std::atoi(e);
            if (v <= 1) return 0;
            return static_cast<std::size_t>(std::min(v - 1, 16));
        }
        const unsigned hw = std::thread::hardware_concurrency();
        if (hw <= 1) return 0;
        return static_cast<std::size_t>(std::min<unsigned>(hw - 1, 8));
    }());
    return pool;
}

bool prefix_cache_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("NIBBLER_TOK_PREFIX_CACHE");
        return !(e && std::string_view(e) == "0");
    }();
    return on;
}

// Exact Qwen4 BPE invariant cut: immediately after '\n' when next byte is printable non-space ASCII (0x21..0x7E).
// No Qwen4 piece in split.h can cross such a boundary or depend on lookahead past it.
inline bool is_exact_cut(const std::uint8_t* s, std::size_t cut, std::size_t n) {
    if (cut == 0 || cut >= n) return false;
    if (s[cut - 1] != '\n') return false;
    const std::uint8_t nxt = s[cut];
    return nxt > 0x20 && nxt < 0x7F;
}

struct ChunkSpan {
    std::size_t start;
    std::size_t len;
};

void build_exact_chunks(const std::uint8_t* s, std::size_t n, std::size_t target_bytes,
                        std::vector<ChunkSpan>& chunks) {
    std::size_t pos = 0;
    while (pos < n) {
        if (n - pos <= target_bytes + (target_bytes >> 2)) {
            chunks.push_back({pos, n - pos});
            break;
        }
        std::size_t k = pos + target_bytes;
        std::size_t found = 0;
        while (k < n) {
            const void* nl = std::memchr(s + k - 1, '\n', n - (k - 1));
            if (!nl) break;
            const std::size_t cut = static_cast<std::size_t>(static_cast<const std::uint8_t*>(nl) - s) + 1;
            if (cut >= n) break;
            if (is_exact_cut(s, cut, n)) {
                found = cut;
                break;
            }
            k = cut + 1;
        }
        if (found == 0) {
            chunks.push_back({pos, n - pos});
            break;
        }
        chunks.push_back({pos, found - pos});
        pos = found;
    }
}

std::size_t longest_common_prefix(const std::uint8_t* a, const std::uint8_t* b, std::size_t n) {
    std::size_t i = 0;
    constexpr std::size_t kBlock = 4096;
    while (i + kBlock <= n && std::memcmp(a + i, b + i, kBlock) == 0) i += kBlock;
    while (i + 64 <= n && std::memcmp(a + i, b + i, 64) == 0) i += 64;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

}  // namespace

struct Tokenizer::PrefixCache {
    static constexpr std::size_t kMinBytes = 4096;
    static constexpr std::size_t kMaxBytes = 4u << 20;   // 4 MiB max cached prompt per slot (~1M tokens)
    static constexpr std::size_t kSlots = 16;

    struct Checkpoint {
        std::size_t byte_off;
        std::size_t tok_off;
    };
    struct Entry {
        std::uint64_t h4k = 0;
        std::uint64_t stamp = 0;
        std::string text;
        std::vector<TokenId> ids;
        std::vector<Checkpoint> cuts;   // sorted ascending by byte_off, all exact invariant cuts
    };

    std::mutex mtx;
    std::uint64_t clock = 0;
    Entry entries[kSlots];
};

std::shared_ptr<Tokenizer::PrefixCache> Tokenizer::make_prefix_cache() {
    return std::make_shared<Tokenizer::PrefixCache>();
}

TokenId Tokenizer::lookup(const std::uint8_t* p, std::size_t n) const {
    return lookup_hashed(p, n, detail::hash_bytes(p, n));
}

TokenId Tokenizer::lookup_hashed(const std::uint8_t* p, std::size_t n, std::uint64_t h) const {
    const auto tag = static_cast<std::uint32_t>(h);
    for (std::uint32_t i = static_cast<std::uint32_t>(h >> 32) & slot_mask_;; i = (i + 1) & slot_mask_) {
        const Slot s = slots_[i];
        if (s.info == 0) return -1;
        if (s.tag == tag && (s.info >> 24) == n) {
            const std::uint32_t id = s.info & 0xFFFFFF;
            if (std::memcmp(blob_.data() + offset_[id], p, n) == 0) return static_cast<TokenId>(id);
        }
    }
}

void Tokenizer::encode_valid_serial(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const {
    std::size_t p = 0;
    while (p < n) {
        const std::size_t e = detail::piece_end(s, p, n);
        encode_piece(s + p, e - p, out);
        p = e;
    }
}

void Tokenizer::encode_valid_uncached(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const {
    TokWorkerPool& pool = tok_pool();
    if (n < 196608 || pool.concurrency() <= 1) {
        encode_valid_serial(s, n, out);
        return;
    }
    const std::size_t target = std::max<std::size_t>(8192, n / (pool.concurrency() * 2));
    std::vector<ChunkSpan> chunks;
    chunks.reserve(pool.concurrency() * 3);
    build_exact_chunks(s, n, target, chunks);
    if (chunks.size() <= 1) {
        encode_valid_serial(s, n, out);
        return;
    }
    std::vector<std::vector<TokenId>> partial(chunks.size());
    struct Ctx {
        const Tokenizer* tok;
        const std::uint8_t* s;
        const std::vector<ChunkSpan>* chunks;
        std::vector<std::vector<TokenId>>* partial;
    } ctx{this, s, &chunks, &partial};

    pool.run(
        chunks.size(),
        [](const void* p, std::size_t idx) {
            const auto* c = static_cast<const Ctx*>(p);
            const ChunkSpan sp = (*c->chunks)[idx];
            auto& dst = (*c->partial)[idx];
            dst.reserve(sp.len / 3 + 16);
            c->tok->encode_valid_serial(c->s + sp.start, sp.len, dst);
        },
        &ctx);

    std::size_t add = 0;
    for (const auto& v : partial) add += v.size();
    out.reserve(out.size() + add);
    for (const auto& v : partial) out.insert(out.end(), v.begin(), v.end());
}

void Tokenizer::encode_valid(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const {
    if (!prefix_cache_ || !prefix_cache_enabled() || n < PrefixCache::kMinBytes || n > PrefixCache::kMaxBytes) {
        encode_valid_uncached(s, n, out);
        return;
    }
    const std::uint64_t h4k = detail::hash_bytes(s, PrefixCache::kMinBytes);
    std::size_t hit_byte = 0;
    std::size_t hit_slot = PrefixCache::kSlots;
    std::vector<TokenId> reused;
    std::vector<PrefixCache::Checkpoint> reused_cuts;
    bool exact_full = false;
    {
        std::lock_guard<std::mutex> lk(prefix_cache_->mtx);
        std::size_t best_byte = 0;
        for (std::size_t i = 0; i < PrefixCache::kSlots; ++i) {
            const auto& e = prefix_cache_->entries[i];
            if (e.text.empty() || e.h4k != h4k) continue;
            if (std::memcmp(e.text.data(), s, PrefixCache::kMinBytes) != 0) continue;
            const std::size_t cmp_n = std::min(e.text.size(), n);
            const std::size_t lcp = PrefixCache::kMinBytes +
                longest_common_prefix(reinterpret_cast<const std::uint8_t*>(e.text.data()) + PrefixCache::kMinBytes,
                                      s + PrefixCache::kMinBytes, cmp_n - PrefixCache::kMinBytes);
            if (lcp == n && e.text.size() == n) {
                out.insert(out.end(), e.ids.begin(), e.ids.end());
                prefix_cache_->entries[i].stamp = ++prefix_cache_->clock;
                exact_full = true;
                break;
            }
            // Find deepest exact invariant cut strictly inside lcp that is also an exact cut in s.
            for (std::size_t k = e.cuts.size(); k-- > 0;) {
                const std::size_t cb = e.cuts[k].byte_off;
                if (cb <= lcp && cb > best_byte && is_exact_cut(s, cb, n)) {
                    best_byte = cb;
                    hit_slot = i;
                    break;
                }
            }
        }
        if (!exact_full && best_byte > 0 && hit_slot < PrefixCache::kSlots) {
            auto& e = prefix_cache_->entries[hit_slot];
            e.stamp = ++prefix_cache_->clock;
            for (const auto& ck : e.cuts) {
                if (ck.byte_off <= best_byte) {
                    reused_cuts.push_back(ck);
                    if (ck.byte_off == best_byte) {
                        reused.assign(e.ids.begin(), e.ids.begin() + static_cast<std::ptrdiff_t>(ck.tok_off));
                        hit_byte = best_byte;
                        break;
                    }
                }
            }
        }
    }
    if (exact_full) return;

    const std::size_t before = out.size();
    if (hit_byte > 0) {
        out.insert(out.end(), reused.begin(), reused.end());
    }

    // Encode suffix [hit_byte, n) while recording exact invariant checkpoints for future turns.
    const std::size_t rem = n - hit_byte;
    std::vector<ChunkSpan> chunks;
    const std::size_t target = std::max<std::size_t>(16384, rem / std::max<std::size_t>(1, tok_pool().concurrency() * 2));
    build_exact_chunks(s + hit_byte, rem, target, chunks);

    std::vector<PrefixCache::Checkpoint> new_cuts = std::move(reused_cuts);
    if (chunks.size() <= 1 || rem < 196608) {
        std::size_t tok_acc = out.size() - before;
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            const std::size_t c_before = out.size();
            encode_valid_serial(s + hit_byte + chunks[i].start, chunks[i].len, out);
            tok_acc += out.size() - c_before;
            const std::size_t end_byte = hit_byte + chunks[i].start + chunks[i].len;
            if (end_byte < n && is_exact_cut(s, end_byte, n)) {
                new_cuts.push_back({end_byte, tok_acc});
            }
        }
    } else {
        std::vector<std::vector<TokenId>> partial(chunks.size());
        struct Ctx {
            const Tokenizer* tok;
            const std::uint8_t* base;
            const std::vector<ChunkSpan>* chunks;
            std::vector<std::vector<TokenId>>* partial;
        } ctx{this, s + hit_byte, &chunks, &partial};

        tok_pool().run(
            chunks.size(),
            [](const void* p, std::size_t idx) {
                const auto* c = static_cast<const Ctx*>(p);
                const ChunkSpan sp = (*c->chunks)[idx];
                auto& dst = (*c->partial)[idx];
                dst.reserve(sp.len / 3 + 16);
                c->tok->encode_valid_serial(c->base + sp.start, sp.len, dst);
            },
            &ctx);

        std::size_t add = 0;
        for (const auto& v : partial) add += v.size();
        out.reserve(out.size() + add);
        std::size_t tok_acc = out.size() - before;
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            out.insert(out.end(), partial[i].begin(), partial[i].end());
            tok_acc += partial[i].size();
            const std::size_t end_byte = hit_byte + chunks[i].start + chunks[i].len;
            if (end_byte < n && is_exact_cut(s, end_byte, n)) {
                new_cuts.push_back({end_byte, tok_acc});
            }
        }
    }

    // Store/update in LRU slot (overwrite hit_slot if extending an existing prefix, else evict oldest).
    {
        std::lock_guard<std::mutex> lk(prefix_cache_->mtx);
        std::size_t dst_slot = hit_slot;
        if (dst_slot >= PrefixCache::kSlots) {
            dst_slot = 0;
            std::uint64_t best_stamp = prefix_cache_->entries[0].stamp;
            for (std::size_t i = 1; i < PrefixCache::kSlots; ++i) {
                if (prefix_cache_->entries[i].stamp < best_stamp) {
                    best_stamp = prefix_cache_->entries[i].stamp;
                    dst_slot = i;
                }
            }
        }
        auto& e = prefix_cache_->entries[dst_slot];
        e.h4k = h4k;
        e.stamp = ++prefix_cache_->clock;
        e.text.assign(reinterpret_cast<const char*>(s), n);
        e.ids.assign(out.begin() + static_cast<std::ptrdiff_t>(before), out.end());
        e.cuts = std::move(new_cuts);
    }
}

void Tokenizer::encode_piece(const std::uint8_t* p, std::size_t n, std::vector<TokenId>& out) const {
    if (n == 1) {
        out.push_back(byte_rank_[p[0]]);
        return;
    }
    const std::uint64_t h = detail::hash_bytes(p, n);
    if (n <= max_len_) {
        const TokenId r = lookup_hashed(p, n, h);
        if (r >= 0) {
            out.push_back(r);
            return;
        }
    }
    if (n > kShort) {
        merge_long(p, n, out);
        return;
    }
    if (n > kCacheBytes) {
        merge_short(p, n, out);
        return;
    }
    if (!t_cache) t_cache = std::make_unique<CacheEntry[]>(kCacheEntries);
    CacheEntry& e = t_cache[(h >> 17) & (kCacheEntries - 1)];
    if (e.owner == this && e.hash == h && e.len == n && std::memcmp(e.bytes, p, n) == 0) {
        out.insert(out.end(), e.ids, e.ids + e.count);
        return;
    }
    const std::size_t before = out.size();
    merge_short(p, n, out);
    const std::size_t count = out.size() - before;
    if (count <= kCacheIds) {
        e.owner = this;
        e.hash = h;
        e.len = static_cast<std::uint8_t>(n);
        e.count = static_cast<std::uint8_t>(count);
        std::memcpy(e.ids, out.data() + before, count * sizeof(TokenId));
        std::memcpy(e.bytes, p, n);
    }
}

// tiktoken's own loop: parts as start offsets, the rank of each adjacent pair cached, a linear scan for the lowest.
void Tokenizer::merge_short(const std::uint8_t* p, std::size_t n, std::vector<TokenId>& out) const {
    std::uint32_t start[kShort + 1];  // start[i] = first byte of part i; start[count] = n
    std::uint32_t pair[kShort];       // pair[i] = rank of parts i and i + 1 joined, or kNone
    std::uint32_t part[kShort];       // part[i] = rank of part i
    const auto rank_of = [&](std::uint32_t a, std::uint32_t b) -> std::uint32_t {
        if (b - a > max_len_) return kNone;
        const TokenId r = lookup(p + a, b - a);
        return r < 0 ? kNone : static_cast<std::uint32_t>(r);
    };
    std::size_t count = n;
    for (std::size_t i = 0; i <= n; ++i) start[i] = static_cast<std::uint32_t>(i);
    for (std::size_t i = 0; i < n; ++i) part[i] = static_cast<std::uint32_t>(byte_rank_[p[i]]);
    for (std::size_t i = 0; i + 1 < n; ++i) pair[i] = rank_of(start[i], start[i + 2]);
    while (count > 1) {
        std::uint32_t best = kNone;
        std::size_t at = 0;
        for (std::size_t i = 0; i + 1 < count; ++i) {
            if (pair[i] < best) {
                best = pair[i];
                at = i;
            }
        }
        if (best == kNone) break;
        // join parts at and at + 1
        part[at] = best;
        std::memmove(start + at + 1, start + at + 2, (count - at - 1) * sizeof(std::uint32_t));
        std::memmove(part + at + 1, part + at + 2, (count - at - 2) * sizeof(std::uint32_t));
        if (count >= at + 3) std::memmove(pair + at + 1, pair + at + 2, (count - at - 3) * sizeof(std::uint32_t));
        --count;
        if (at + 1 < count) pair[at] = rank_of(start[at], start[at + 2]);
        if (at > 0) pair[at - 1] = rank_of(start[at - 1], start[at + 1]);
    }
    for (std::size_t i = 0; i < count; ++i) out.push_back(static_cast<TokenId>(part[i]));
}

// The same rule in O(n log n) for long pieces (a run of 100,000 letters is one piece): parts in a linked list, the
// adjacent pairs in a min-heap ordered by (rank, start offset), which picks the same pair as the linear scan. Part i
// is the part that starts at byte i, so node index = start offset and ties go to the leftmost pair.
void Tokenizer::merge_long(const std::uint8_t* p, std::size_t n, std::vector<TokenId>& out) const {
    if (n >= kNone) {  // offsets are 32-bit; a single piece of 4 GiB is cut (not reachable through the server)
        merge_long(p, kNone - 1, out);
        encode_valid(p + (kNone - 1), n - (kNone - 1), out);
        return;
    }
    LongScratch& sc = t_long;
    sc.next.resize(n);
    sc.prev.resize(n);
    sc.heap.resize(n);
    sc.pos.resize(n);
    std::uint32_t* next = sc.next.data();
    std::uint32_t* prev = sc.prev.data();
    // heap entries are keys rank << 32 | node, so a comparison reads only the heap; rank kNone never enters it
    std::uint64_t* heap = sc.heap.data();
    std::uint32_t* pos = sc.pos.data();  // place of node i in the heap, kNone if not there
    const auto n32 = static_cast<std::uint32_t>(n);
    const auto end_of = [&](std::uint32_t i) { return next[i] == kNone ? n32 : next[i]; };
    const auto key_of = [&](std::uint32_t a) -> std::uint64_t {  // key of the pair (a, next[a]); kNone rank if none
        const std::uint32_t b = next[a];
        std::uint32_t r = kNone;
        if (b != kNone && end_of(b) - a <= max_len_) {
            const TokenId t = lookup(p + a, end_of(b) - a);
            if (t >= 0) r = static_cast<std::uint32_t>(t);
        }
        return static_cast<std::uint64_t>(r) << 32 | a;
    };
    std::uint32_t size = 0;
    const auto sift_up = [&](std::uint32_t at, std::uint64_t key) {
        while (at > 0) {
            const std::uint32_t up = (at - 1) / kArity;
            if (heap[up] <= key) break;
            heap[at] = heap[up];
            pos[static_cast<std::uint32_t>(heap[at])] = at;
            at = up;
        }
        heap[at] = key;
        pos[static_cast<std::uint32_t>(key)] = at;
    };
    const auto sift_down = [&](std::uint32_t at, std::uint64_t key) {
        for (;;) {
            const std::uint32_t first = kArity * at + 1;
            if (first >= size) break;
            const std::uint32_t last = std::min(first + kArity, size);
            std::uint32_t c = first;
            for (std::uint32_t k = first + 1; k < last; ++k)
                if (heap[k] < heap[c]) c = k;
            if (heap[c] >= key) break;
            heap[at] = heap[c];
            pos[static_cast<std::uint32_t>(heap[at])] = at;
            at = c;
        }
        heap[at] = key;
        pos[static_cast<std::uint32_t>(key)] = at;
    };
    // put a node's new key in place: move it, add it or drop it
    const auto set_key = [&](std::uint32_t node, std::uint64_t key) {
        const std::uint32_t at = pos[node];
        if ((key >> 32) == kNone) {
            if (at == kNone) return;
            pos[node] = kNone;
            const std::uint64_t last = heap[--size];
            if (at == size) return;
            if (last < heap[at]) sift_up(at, last);
            else sift_down(at, last);
        } else if (at == kNone) {
            sift_up(size++, key);
        } else if (key < heap[at]) {
            sift_up(at, key);
        } else {
            sift_down(at, key);
        }
    };

    for (std::uint32_t i = 0; i < n32; ++i) {
        next[i] = i + 1 < n32 ? i + 1 : kNone;
        prev[i] = i > 0 ? i - 1 : kNone;
        pos[i] = kNone;
    }
    for (std::uint32_t i = 0; i + 1 < n32; ++i) {
        const std::uint64_t key = key_of(i);
        if ((key >> 32) != kNone) heap[size++] = key;
    }
    for (std::uint32_t at = size / kArity + 1; at-- > 0;)
        if (at < size) sift_down(at, heap[at]);
    for (std::uint32_t at = 0; at < size; ++at) pos[static_cast<std::uint32_t>(heap[at])] = at;

    while (size > 0) {
        const auto i = static_cast<std::uint32_t>(heap[0]);
        const std::uint32_t j = next[i];
        // join i and j: j leaves the list and the heap; the pairs of i and of its left neighbour change
        set_key(j, static_cast<std::uint64_t>(kNone) << 32 | j);
        next[i] = next[j];
        if (next[j] != kNone) prev[next[j]] = i;
        set_key(i, key_of(i));
        if (prev[i] != kNone) set_key(prev[i], key_of(prev[i]));
    }
    for (std::uint32_t i = 0; i != kNone; i = next[i]) out.push_back(lookup(p + i, end_of(i) - i));

    // a very long piece must not pin its scratch for the life of the thread
    if (n > (1u << 20)) t_long = LongScratch{};
}

}  // namespace fp4::text
