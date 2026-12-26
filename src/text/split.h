// The Qwen4 pre-split scanner: cuts valid UTF-8 text into the pieces that the pattern of tokenization_qwen4.py finds,
// by hand instead of with a regular expression. Internal to fp4_text (the tests include it to time it on its own).
// The rule it implements is written out in src/text/README.md, "How it works".
#pragma once

#include <cstddef>
#include <cstdint>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace fp4::text::detail {

enum Class : std::uint8_t { kOther = 0, kLetter = 1, kMark = 2, kNumber = 3, kSpace = 4 };

#include "src/text/unicode_tables.inc"

// ASCII by table: the class and, for the contraction letters (s t r e v m l d in either case), the lower-case letter.
struct AsciiInfo {
    Class cls[128];
};
inline constexpr AsciiInfo make_ascii_info() {
    AsciiInfo a{};
    for (int c = 0; c < 128; ++c) {
        Class k = kOther;
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) k = kLetter;
        else if (c >= '0' && c <= '9') k = kNumber;
        else if (c == ' ' || (c >= 0x09 && c <= 0x0D)) k = kSpace;
        a.cls[c] = k;
    }
    return a;
}
inline constexpr AsciiInfo kAscii = make_ascii_info();

inline Class class_of(std::uint32_t cp) {
    return static_cast<Class>(kStage2[kStage1[cp >> 7] * 128u + (cp & 127u)]);
}

// One code point of valid UTF-8 at s (the caller guarantees validity and that the whole sequence is inside the text).
struct Char {
    std::uint32_t cp;
    std::uint32_t len;
};
inline Char decode(const std::uint8_t* s) {
    const std::uint32_t b = s[0];
    if (b < 0x80) return {b, 1};
    if (b < 0xE0) return {((b & 0x1F) << 6) | (s[1] & 0x3Fu), 2};
    if (b < 0xF0) return {((b & 0x0F) << 12) | ((s[1] & 0x3Fu) << 6) | (s[2] & 0x3Fu), 3};
    return {((b & 0x07) << 18) | ((s[1] & 0x3Fu) << 12) | ((s[2] & 0x3Fu) << 6) | (s[3] & 0x3Fu), 4};
}

// Class and length of the character at s[p] (p < n).
struct Cls {
    Class cls;
    std::uint32_t len;
};
inline Cls class_at(const std::uint8_t* s, std::size_t p) {
    if (s[p] < 0x80) return {kAscii.cls[s[p]], 1};
    const Char c = decode(s + p);
    return {class_of(c.cp), c.len};
}

inline bool letter_or_mark(Class k) { return k == kLetter || k == kMark; }

// End of the maximal run of characters of class a or b starting at p.
inline std::size_t run_end(const std::uint8_t* s, std::size_t p, std::size_t n, Class a, Class b) {
#if defined(__aarch64__)
    // Fast scalar peel for short pieces (mean piece is ~3.5 bytes); engage 16-byte NEON on long ASCII runs.
    int streak = 0;
    while (p < n) {
        const std::uint8_t c = s[p];
        if (c < 0x80) {
            const Class k = kAscii.cls[c];
            if (k != a && k != b) return p;
            ++p;
            if (++streak == 8 && p + 16 <= n) {
                if (a == kLetter && b == kMark) {
                    const uint8x16_t v20 = vdupq_n_u8(0x20), va = vdupq_n_u8('a'), vz = vdupq_n_u8('z');
                    while (p + 16 <= n) {
                        const uint8x16_t lo = vorrq_u8(vld1q_u8(s + p), v20);
                        if (vminvq_u8(vandq_u8(vcgeq_u8(lo, va), vcleq_u8(lo, vz))) != 0xFF) break;
                        p += 16;
                    }
                } else if (a == kOther && b == kOther) {
                    const uint8x16_t v20 = vdupq_n_u8(0x20), va = vdupq_n_u8('a'), vz = vdupq_n_u8('z');
                    const uint8x16_t v0 = vdupq_n_u8('0'), v9 = vdupq_n_u8('9'), vsp = vdupq_n_u8(' ');
                    const uint8x16_t v09 = vdupq_n_u8(0x09), v0d = vdupq_n_u8(0x0D), v80 = vdupq_n_u8(0x80);
                    while (p + 16 <= n) {
                        const uint8x16_t v = vld1q_u8(s + p);
                        const uint8x16_t lo = vorrq_u8(v, v20);
                        const uint8x16_t is_alpha = vandq_u8(vcgeq_u8(lo, va), vcleq_u8(lo, vz));
                        const uint8x16_t is_digit = vandq_u8(vcgeq_u8(v, v0), vcleq_u8(v, v9));
                        const uint8x16_t is_space = vorrq_u8(vceqq_u8(v, vsp), vandq_u8(vcgeq_u8(v, v09), vcleq_u8(v, v0d)));
                        if (vmaxvq_u8(vorrq_u8(vorrq_u8(is_alpha, is_digit), vorrq_u8(is_space, vcgeq_u8(v, v80)))) != 0) break;
                        p += 16;
                    }
                }
            }
        } else {
            const Char ch = decode(s + p);
            const Class k = class_of(ch.cp);
            if (k != a && k != b) return p;
            p += ch.len;
            streak = 0;
        }
    }
    return p;
#else
    while (p < n) {
        const std::uint8_t c = s[p];
        if (c < 0x80) {
            const Class k = kAscii.cls[c];
            if (k != a && k != b) break;
            ++p;
        } else {
            const Char ch = decode(s + p);
            const Class k = class_of(ch.cp);
            if (k != a && k != b) break;
            p += ch.len;
        }
    }
    return p;
#endif
}

// The lower-case contraction letter a character stands for under the pattern's (?i), or 0. U+017F (long s) folds to s.
inline std::uint32_t contraction_letter(const std::uint8_t* s, std::size_t q, std::size_t n, std::uint32_t* len) {
    if (q >= n) return 0;
    const std::uint8_t c = s[q];
    if (c < 0x80) {
        *len = 1;
        return (c >= 'A' && c <= 'Z') ? c | 0x20u : c;
    }
    if (c == 0xC5 && q + 1 < n && s[q + 1] == 0xBF) {  // U+017F
        *len = 2;
        return 's';
    }
    return 0;
}

// End of the piece that starts at p (p < n). n is the end of the text as the pattern sees it: the lookahead of
// \s+(?!\S) succeeds there.
inline std::size_t piece_end(const std::uint8_t* s, std::size_t p, std::size_t n) {
    const std::uint8_t b = s[p];
    Cls c;
    std::uint32_t cp;
    if (b < 0x80) {
        c = {kAscii.cls[b], 1};
        cp = b;
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (b == '\'') {
            std::uint32_t len = 0;
            switch (contraction_letter(s, p + 1, n, &len)) {
                case 's': case 't': case 'm': case 'd':
                    return p + 1 + len;
                case 'r': case 'v':
                    if (p + 2 < n && (s[p + 2] | 0x20) == 'e') return p + 3;
                    break;
                case 'l':
                    if (p + 2 < n && (s[p + 2] | 0x20) == 'l') return p + 3;
                    break;
                default:
                    break;
            }
        }
    } else {
        const Char ch = decode(s + p);
        c = {class_of(ch.cp), ch.len};
        cp = ch.cp;
    }
    const std::size_t q = p + c.len;
    // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (letter_or_mark(c.cls)) return run_end(s, q, n, kLetter, kMark);
    if (c.cls != kNumber && cp != '\r' && cp != '\n' && q < n && letter_or_mark(class_at(s, q).cls))
        return run_end(s, q, n, kLetter, kMark);
    // \p{N}
    if (c.cls == kNumber) return q;
    // ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*' (the optional space is U+0020 only)
    std::size_t e = 0;
    if (c.cls == kOther || (cp == ' ' && q < n && class_at(s, q).cls == kOther)) e = run_end(s, q, n, kOther, kOther);
    if (e != 0) {
        while (e < n && (s[e] == '\r' || s[e] == '\n')) ++e;
        return e;
    }
    // White space: \s*[\r\n]+ ends after the last \r or \n of the run; else \s+(?!\S) leaves the run's last character
    // for the next piece unless the run ends the text; else \s+ (a single character).
    std::size_t r = p, last_newline = SIZE_MAX, last_start = p;
    while (r < n) {
        const std::uint8_t w = s[r];
        if (w < 0x80) {
            if (kAscii.cls[w] != kSpace) break;
            if (w == '\r' || w == '\n') last_newline = r;
            last_start = r;
            ++r;
        } else {
            const Char ch = decode(s + r);
            if (class_of(ch.cp) != kSpace) break;
            last_start = r;
            r += ch.len;
        }
    }
    if (last_newline != SIZE_MAX) return last_newline + 1;
    if (r == n || last_start == p) return r;
    return last_start;
}

}  // namespace fp4::text::detail
