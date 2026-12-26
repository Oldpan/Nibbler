// Loading the Qwen4 vocabulary, the encode variants with and without special tokens, decoding and the UTF-8 stream.
// The pre-split scanner is split.h, the merging bpe.cpp.
#include "src/text/tokenizer.h"

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "src/text/hash.h"
#include "src/text/split.h"
#include "src/text/utf8.h"

namespace fp4::text {

namespace {

// tokenization_qwen4.py: 248044 base tokens + 276 special/reserved slots = the model's vocabulary.
constexpr TokenId kSpecialSlots = 276;
constexpr TokenId kExpectedVocab = 248320;

#ifdef _WIN32
bool read_file(const std::string& path, std::vector<char>& out, std::string* error) {
    const int wn = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(), static_cast<int>(path.size()), nullptr, 0);
    std::wstring wpath(static_cast<std::size_t>(wn > 0 ? wn : 0), L'\0');
    if (wn <= 0 || MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), wpath.data(), wn) != wn) {
        *error = "bad path " + path;
        return false;
    }
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        *error = "cannot open " + path;
        return false;
    }
    LARGE_INTEGER size{};
    bool ok = GetFileSizeEx(h, &size) && size.QuadPart >= 0 && size.QuadPart < (1ll << 30);
    if (ok) {
        out.resize(static_cast<std::size_t>(size.QuadPart));
        DWORD got = 0;
        ok = ReadFile(h, out.data(), static_cast<DWORD>(out.size()), &got, nullptr) && got == out.size();
    }
    CloseHandle(h);
    if (!ok) *error = "cannot read " + path;
    return ok;
}
#else
// Linux: the path is bytes as they are (no "bad path"); open, the size from fstat, read until all of it is there.
bool read_file(const std::string& path, std::vector<char>& out, std::string* error) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        *error = "cannot open " + path;
        return false;
    }
    struct stat st{};
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 && st.st_size < (1ll << 30);
    if (ok) {
        out.resize(static_cast<std::size_t>(st.st_size));
        std::size_t got = 0;
        while (got < out.size()) {  // read may return less than asked for, or stop for a signal
            const ssize_t n = read(fd, out.data() + got, out.size() - got);
            if (n > 0) got += static_cast<std::size_t>(n);
            else if (n == 0 || errno != EINTR) break;
        }
        ok = got == out.size();
    }
    close(fd);
    if (!ok) *error = "cannot read " + path;
    return ok;
}
#endif

struct Base64Table {
    std::int8_t v[256];
};
constexpr Base64Table make_base64() {
    Base64Table t{};
    for (int i = 0; i < 256; ++i) t.v[i] = -1;
    const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) t.v[static_cast<unsigned char>(a[i])] = static_cast<std::int8_t>(i);
    return t;
}
constexpr Base64Table kBase64 = make_base64();

// Just enough JSON to read tokenizer_config.json's "added_tokens_decoder": {"<id>": {"content": "<text>", ...}, ...}.
class JsonReader {
public:
    JsonReader(const char* p, const char* end) : p_(p), end_(end) {}

    void ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }
    bool eat(char c) {
        ws();
        if (p_ < end_ && *p_ == c) {
            ++p_;
            return true;
        }
        return false;
    }
    bool peek(char c) {
        ws();
        return p_ < end_ && *p_ == c;
    }
    bool string(std::string& out) {
        out.clear();
        if (!eat('"')) return false;
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) return false;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p_ >= end_) return false;
            const char e = *p_++;
            switch (e) {
                case '"': case '\\': case '/': out.push_back(e); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    std::uint32_t cp;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00) {
                        std::uint32_t lo;
                        if (end_ - p_ < 2 || p_[0] != '\\' || p_[1] != 'u') return false;
                        p_ += 2;
                        if (!hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp < 0xE000) {
                        return false;
                    }
                    append_utf8(cp, out);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }
    bool skip(int depth) {
        if (depth > 64) return false;
        ws();
        if (p_ >= end_) return false;
        std::string tmp;
        switch (*p_) {
            case '"': return string(tmp);
            case '{':
                ++p_;
                if (eat('}')) return true;
                do {
                    if (!string(tmp) || !eat(':') || !skip(depth + 1)) return false;
                } while (eat(','));
                return eat('}');
            case '[':
                ++p_;
                if (eat(']')) return true;
                do {
                    if (!skip(depth + 1)) return false;
                } while (eat(','));
                return eat(']');
            default: {
                const char* s = p_;
                while (p_ < end_ && (std::strchr("+-.0123456789eEtruefalsn", *p_) != nullptr)) ++p_;
                return p_ > s;
            }
        }
    }

private:
    bool hex4(std::uint32_t& v) {
        if (end_ - p_ < 4) return false;
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<std::uint32_t>(c - 'A' + 10);
            else return false;
        }
        return true;
    }
    static void append_utf8(std::uint32_t cp, std::string& out) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | cp >> 6));
            out.push_back(static_cast<char>(0x80 | (cp & 63)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | cp >> 12));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
            out.push_back(static_cast<char>(0x80 | (cp & 63)));
        } else {
            out.push_back(static_cast<char>(0xF0 | cp >> 18));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 63)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
            out.push_back(static_cast<char>(0x80 | (cp & 63)));
        }
    }

    const char* p_;
    const char* end_;
};

// The names of the special tokens by id, from "added_tokens_decoder".
bool read_special_names(const std::vector<char>& file, std::vector<std::pair<long long, std::string>>& names,
                        std::string* error) {
    JsonReader r(file.data(), file.data() + file.size());
    std::string key, content;
    if (!r.eat('{')) return *error = "tokenizer_config.json: not a JSON object", false;
    bool found = false;
    if (!r.peek('}')) {
        do {
            if (!r.string(key) || !r.eat(':')) return *error = "tokenizer_config.json: bad JSON", false;
            if (key != "added_tokens_decoder") {
                if (!r.skip(1)) return *error = "tokenizer_config.json: bad JSON", false;
                continue;
            }
            found = true;
            if (!r.eat('{')) return *error = "tokenizer_config.json: added_tokens_decoder is not an object", false;
            if (r.eat('}')) continue;
            do {
                if (!r.string(key) || !r.eat(':') || !r.eat('{'))
                    return *error = "tokenizer_config.json: bad added_tokens_decoder entry", false;
                long long id = 0;
                if (key.empty() || key.size() > 9) return *error = "tokenizer_config.json: bad token id " + key, false;
                for (const char c : key) {
                    if (c < '0' || c > '9') return *error = "tokenizer_config.json: bad token id " + key, false;
                    id = id * 10 + (c - '0');
                }
                bool has_content = false;
                if (!r.peek('}')) {
                    do {
                        if (!r.string(key) || !r.eat(':')) return *error = "tokenizer_config.json: bad JSON", false;
                        if (key == "content") {
                            if (!r.string(content)) return *error = "tokenizer_config.json: content is not a string", false;
                            has_content = true;
                        } else if (!r.skip(2)) {
                            return *error = "tokenizer_config.json: bad JSON", false;
                        }
                    } while (r.eat(','));
                }
                if (!r.eat('}') || !has_content)
                    return *error = "tokenizer_config.json: added token " + std::to_string(id) + " without content", false;
                names.emplace_back(id, content);
            } while (r.eat(','));
            if (!r.eat('}')) return *error = "tokenizer_config.json: bad JSON", false;
        } while (r.eat(','));
    }
    if (!r.eat('}')) return *error = "tokenizer_config.json: bad JSON", false;
    if (!found) return *error = "tokenizer_config.json: no added_tokens_decoder", false;
    return true;
}

}  // namespace

bool Tokenizer::load(std::string_view model_dir, std::string* error) {
    std::string dummy;
    if (error == nullptr) error = &dummy;
    std::string dir(model_dir);
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir.push_back('/');

    std::vector<char> file;
    if (!read_file(dir + "tiktoken.model", file, error)) return false;

    // tiktoken.model: one "base64(token bytes) rank" line per token; the ranks are 0, 1, 2, ... in order and are
    // the token ids. Lines end with \n or \r\n; empty lines are skipped (tiktoken's loader does both).
    std::vector<char> blob(file.size());  // the decoded bytes are fewer than the file's
    std::vector<std::uint32_t> offset;
    offset.reserve(kExpectedVocab + 1);
    offset.push_back(0);
    auto* out = reinterpret_cast<std::uint8_t*>(blob.data());
    std::uint32_t used = 0;
    std::size_t max_len = 0;
    const char* p = file.data();
    const char* const end = p + file.size();
    long long line = 0;
    while (p < end) {
        ++line;
        if (*p == '\n') {
            ++p;
            continue;
        }
        if (*p == '\r' && p + 1 < end && p[1] == '\n') {
            p += 2;
            continue;
        }
        // strict base64 (standard alphabet, '=' padding only in the last group of four), up to the space
        const std::uint32_t before = used;
        bool ok = true;
        for (;;) {
            if (end - p < 5) {  // four characters and at least the space after them
                ok = false;
                break;
            }
            const auto* q = reinterpret_cast<const unsigned char*>(p);
            const int a = kBase64.v[q[0]], b = kBase64.v[q[1]], c = kBase64.v[q[2]], d = kBase64.v[q[3]];
            p += 4;
            if ((a | b | c | d) >= 0) {
                out[used] = static_cast<std::uint8_t>(a << 2 | b >> 4);
                out[used + 1] = static_cast<std::uint8_t>((b & 15) << 4 | c >> 2);
                out[used + 2] = static_cast<std::uint8_t>((c & 3) << 6 | d);
                used += 3;
                if (*p == ' ') break;
                continue;
            }
            if (a < 0 || b < 0 || *p != ' ') ok = false;
            else if (q[2] == '=' && q[3] == '=') out[used++] = static_cast<std::uint8_t>(a << 2 | b >> 4);
            else if (c >= 0 && q[3] == '=') {
                out[used] = static_cast<std::uint8_t>(a << 2 | b >> 4);
                out[used + 1] = static_cast<std::uint8_t>((b & 15) << 4 | c >> 2);
                used += 2;
            } else ok = false;
            break;
        }
        if (!ok) {
            *error = "tiktoken.model line " + std::to_string(line) + ": not \"base64 rank\"";
            return false;
        }
        ++p;  // the space
        long long rank = 0;
        const char* digits = p;
        while (p < end && *p >= '0' && *p <= '9' && p - digits < 10) rank = rank * 10 + (*p++ - '0');
        const bool has_digits = p != digits;
        if (p < end && *p == '\r') ++p;
        if (!has_digits || (p < end && *p != '\n')) {
            *error = "tiktoken.model line " + std::to_string(line) + ": bad rank";
            return false;
        }
        if (p < end) ++p;
        const std::size_t len = used - before;
        if (rank != static_cast<long long>(offset.size()) - 1 || len > 255) {
            *error = "tiktoken.model line " + std::to_string(line) + ": rank out of order or token too long";
            return false;
        }
        if (len > max_len) max_len = len;
        offset.push_back(used);
    }
    blob.resize(used);
    const auto base = static_cast<TokenId>(offset.size() - 1);
    if (base + kSpecialSlots != kExpectedVocab) {
        *error = "tiktoken.model: " + std::to_string(base) + " tokens, expected " +
                 std::to_string(kExpectedVocab - kSpecialSlots);
        return false;
    }

    // bytes -> rank: open addressing at load factor below one half
    std::uint32_t size = 1;
    while (size < 2u * static_cast<std::uint32_t>(base)) size <<= 1;
    std::vector<Slot> slots(size, Slot{0, 0});
    const std::uint32_t mask = size - 1;
    // hashes first, then the inserts with the slot of a later token prefetched: the table is larger than the caches
    std::vector<std::uint64_t> hashes(static_cast<std::size_t>(base));
    for (TokenId id = 0; id < base; ++id)
        hashes[id] = detail::hash_bytes(reinterpret_cast<const std::uint8_t*>(blob.data() + offset[id]),
                                        offset[id + 1] - offset[id]);
    constexpr TokenId kAhead = 16;
    for (TokenId id = 0; id < base; ++id) {
#ifdef _MSC_VER
        if (id + kAhead < base) __prefetch(&slots[static_cast<std::uint32_t>(hashes[id + kAhead] >> 32) & mask]);
#else   // GCC's name for the same instruction (prfm pldl1keep)
        if (id + kAhead < base) __builtin_prefetch(&slots[static_cast<std::uint32_t>(hashes[id + kAhead] >> 32) & mask]);
#endif
        const auto* b = reinterpret_cast<const std::uint8_t*>(blob.data() + offset[id]);
        const std::size_t n = offset[id + 1] - offset[id];
        const std::uint64_t h = hashes[id];
        const auto tag = static_cast<std::uint32_t>(h);
        for (std::uint32_t i = static_cast<std::uint32_t>(h >> 32) & mask;; i = (i + 1) & mask) {
            Slot& s = slots[i];
            if (s.info == 0) {
                s = {tag, static_cast<std::uint32_t>(id) | static_cast<std::uint32_t>(n) << 24};
                break;
            }
            if (s.tag == tag && (s.info >> 24) == n &&
                std::memcmp(blob.data() + offset[s.info & 0xFFFFFF], b, n) == 0) {
                *error = "tiktoken.model: token " + std::to_string(id) + " repeats token " +
                         std::to_string(s.info & 0xFFFFFF);
                return false;
            }
        }
    }

    // special tokens: the names tokenizer_config.json gives, <|reserved_token_ID|> for the others
    if (!read_file(dir + "tokenizer_config.json", file, error)) return false;
    std::vector<std::pair<long long, std::string>> names;
    if (!read_special_names(file, names, error)) return false;
    std::vector<std::string> special(kSpecialSlots);
    for (auto& [id, name] : names) {
        if (id < base || id >= kExpectedVocab) {
            *error = "tokenizer_config.json: added token " + std::to_string(id) + " outside the special range";
            return false;
        }
        special[static_cast<std::size_t>(id - base)] = std::move(name);
    }
    std::vector<TokenId> special_slots(1024, -1);
    std::size_t smin = SIZE_MAX, smax = 0;
    for (TokenId k = 0; k < kSpecialSlots; ++k) {
        std::string& name = special[static_cast<std::size_t>(k)];
        if (name.empty()) name = "<|reserved_token_" + std::to_string(base + k) + "|>";
        // encode_with_special finds a special token from its '<' to the first '>' after it, so every name must be
        // '<' ... '>' with no other '>' in it (true for all 276).
        if (name.size() < 2 || name.size() > 64 || name.front() != '<' || name.find('>') != name.size() - 1) {
            *error = "special token " + std::to_string(base + k) + " is not <...> with one '>'";
            return false;
        }
        smin = std::min(smin, name.size());
        smax = std::max(smax, name.size());
        blob.insert(blob.end(), name.begin(), name.end());
        offset.push_back(static_cast<std::uint32_t>(blob.size()));
        const std::uint64_t h = detail::hash_bytes(reinterpret_cast<const std::uint8_t*>(name.data()), name.size());
        for (std::size_t i = h & 1023;; i = (i + 1) & 1023) {
            if (special_slots[i] < 0) {
                special_slots[i] = base + k;
                break;
            }
            const TokenId o = special_slots[i];
            if (std::string_view(blob.data() + offset[o], offset[o + 1] - offset[o]) == name) {
                *error = "two special tokens are named " + name;
                return false;
            }
        }
    }

    blob_ = std::move(blob);
    offset_ = std::move(offset);
    slots_ = std::move(slots);
    slot_mask_ = mask;
    special_slots_ = std::move(special_slots);
    base_tokens_ = base;
    vocab_size_ = kExpectedVocab;
    max_len_ = max_len;
    special_min_ = smin;
    special_max_ = smax;
    prefix_cache_ = make_prefix_cache();
    for (int b = 0; b < 256; ++b) {
        const auto byte = static_cast<std::uint8_t>(b);
        byte_rank_[b] = lookup(&byte, 1);
        if (byte_rank_[b] < 0) {
            *error = "tiktoken.model: byte " + std::to_string(b) + " is not a token";
            vocab_size_ = 0;
            return false;
        }
    }
    return true;
}

TokenId Tokenizer::special_id(std::string_view name) const {
    if (special_slots_.empty() || name.size() < special_min_ || name.size() > special_max_) return -1;
    const std::uint64_t h = detail::hash_bytes(reinterpret_cast<const std::uint8_t*>(name.data()), name.size());
    for (std::size_t i = h & 1023;; i = (i + 1) & 1023) {
        const TokenId id = special_slots_[i];
        if (id < 0) return -1;
        if (token_bytes(id) == name) return id;
    }
}

void Tokenizer::encode(std::string_view text, std::vector<TokenId>& out) const {
    if (vocab_size_ == 0) return;
    if (utf8_valid(text)) {
        encode_valid(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), out);
        return;
    }
    std::string clean;
    clean.reserve(text.size() + text.size() / 2);
    utf8_sanitize(text, clean);
    encode_valid(reinterpret_cast<const std::uint8_t*>(clean.data()), clean.size(), out);
}

void Tokenizer::encode_with_special(std::string_view text, std::vector<TokenId>& out) const {
    if (vocab_size_ == 0) return;
    if (utf8_valid(text)) {
        encode_specials(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), out);
        return;
    }
    // the replacement touches only bytes >= 0x80, so it cannot make or break the (ASCII) text of a special token
    std::string clean;
    clean.reserve(text.size() + text.size() / 2);
    utf8_sanitize(text, clean);
    encode_specials(reinterpret_cast<const std::uint8_t*>(clean.data()), clean.size(), out);
}

void Tokenizer::encode_specials(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const {
    std::size_t seg = 0, i = 0;
    while (i < n) {
        const void* lt = std::memchr(s + i, '<', n - i);
        if (lt == nullptr) break;
        i = static_cast<std::size_t>(static_cast<const std::uint8_t*>(lt) - s);
        const std::size_t limit = std::min(n, i + special_max_);
        const void* gt = i + 1 < limit ? std::memchr(s + i + 1, '>', limit - i - 1) : nullptr;
        if (gt != nullptr) {
            const std::size_t j = static_cast<std::size_t>(static_cast<const std::uint8_t*>(gt) - s) + 1;
            const TokenId id = special_id({reinterpret_cast<const char*>(s + i), j - i});
            if (id >= 0) {
                encode_valid(s + seg, i - seg, out);
                out.push_back(id);
                seg = i = j;
                continue;
            }
        }
        ++i;
    }
    encode_valid(s + seg, n - seg, out);
}

bool Tokenizer::decode(std::span<const TokenId> ids, std::string& out) const {
    bool ok = true;
    for (const TokenId id : ids) {
        if (static_cast<std::uint32_t>(id) >= static_cast<std::uint32_t>(vocab_size_)) {
            ok = false;
            continue;
        }
        out.append(blob_.data() + offset_[id], offset_[id + 1] - offset_[id]);
    }
    return ok;
}

void Utf8Stream::push_bytes(std::string_view bytes, std::string& out) {
    const auto* s = reinterpret_cast<const std::uint8_t*>(bytes.data());
    const std::size_t n = bytes.size();
    std::size_t i = 0;
    // finish the held-back character first: the held bytes are a valid start, so the sequence covers all of them
    while (pending_len_ > 0 && i < n) {
        std::uint8_t tmp[4];
        std::memcpy(tmp, pending_, pending_len_);
        const std::size_t take = std::min<std::size_t>(4 - pending_len_, n - i);
        std::memcpy(tmp + pending_len_, s + i, take);
        std::size_t len;
        const detail::Seq k = detail::utf8_sequence(tmp, pending_len_ + take, &len);
        if (k == detail::Seq::kIncomplete) {
            std::memcpy(pending_ + pending_len_, s + i, take);
            pending_len_ += take;
            return;
        }
        if (k == detail::Seq::kChar) out.append(reinterpret_cast<const char*>(tmp), len);
        else out.append("\xEF\xBF\xBD", 3);
        i += len - pending_len_;
        pending_len_ = 0;
    }
    std::size_t run = i;  // start of bytes that are valid so far and not yet appended
    while (i < n) {
        if (s[i] < 0x80) {
            ++i;
            continue;
        }
        std::size_t len;
        const detail::Seq k = detail::utf8_sequence(s + i, n - i, &len);
        if (k == detail::Seq::kChar) {
            i += len;
            continue;
        }
        out.append(bytes.data() + run, i - run);
        if (k == detail::Seq::kIncomplete) {
            std::memcpy(pending_, s + i, n - i);
            pending_len_ = n - i;
            return;
        }
        out.append("\xEF\xBF\xBD", 3);
        i += len;
        run = i;
    }
    out.append(bytes.data() + run, n - run);
}

void Utf8Stream::finish(std::string& out) {
    if (pending_len_ > 0) out.append("\xEF\xBF\xBD", 3);
    pending_len_ = 0;
}

}  // namespace fp4::text
