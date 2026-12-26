// hc_tests - the hyper-connection reads (src/kern/hc) on real checkpoint modules: the M1 kernel (read, 8 rows), the
// window kernel (read_window, up to 32 rows) and the prompt-chunk path (read_chunk, thousands of rows) against the
// float64 reference of gen_hc.py (embed, fold, plain, final mixer), and row identity: a row alone, in any window and
// in any chunk gives the same bits. Speed per read against the byte model (8,470,528 B per read).
// Exit 1 on any mismatch. Run through tools\gpu.ps1.
//   kern_hc_tests [quick] [nochunk] everything (nochunk: without the prompt-chunk path)
//   kern_hc_tests prof <rows> [m1] three plain reads of the fold case (for Nsight Compute)
//   kern_hc_tests nocheck          only the speeds (no checks)
//   kern_hc_tests chunkspeed [r16] [rows=N] [plain] [hc2=A] [ab=B]   only the speed of the prompt-chunk path (no
//                                   checks; for Nsight Systems); r16: with BF16 streams (Read::R16) and the engine's
//                                   outputs (bf16 + f16 rows, no f32 rows); rows: rows per read (default 4,096); plain:
//                                   only the graph without PDL; hc2=A: the read with Read::hc2 = A (0, 1 or 3; r16
//                                   only), ab=B: also the hc2 = B read, timed in turn (A B B A)
//   kern_hc_tests embspeed          only the speed of layer 0's embedding read (kEmbed), without and with Read::emb_x
//   kern_hc_tests dump <file> / cmpdump <file>   every case's outputs on the three paths, written by one build and
//                                   compared byte for byte by another (cmpdump also with Read::emb_x set)
//   add e4m3 to any of them: the stage-2 weight format (hc.h WFmt): the conversion against its host reference, the
//   same identity checks on E4M3 modules, the error against float64 and against the stage-1 (BF16) kernels, speed
//   add --model-dir <checkpoint folder> where the checkpoint is not at fixture.h's default path
// The checks include virtual ids (hc.h): rows reading staged rows Read::emb_x against the same content in the table,
// and prompt_r16 (hc.h Read::R16): 640 rows in one chunk equal the same rows shuffled in 128-row chunks, R' equals the
// host's BF16 fold, embed and plain equal the f32 chunk path, fold and final are compared with it (dump: R16 too);
// prompt_hc2 (hc.h Read::hc2, levels 1 and 3): the same row and 16-bit checks, R' equal to the R16 read's, mixed and w
// within README "hc2"'s bounds of it.
#include <algorithm>
#include <cstdlib>
#include <random>

#include "src/kern/hc/common.cuh"
#include "src/kern/hc/hc.h"
#include "tests/kern/fixture.h"

using namespace fp4;

namespace {

constexpr int W8 = hc::kMaxRows;
constexpr int W32 = hc::kMaxWindow;
const std::string P = "model.language_model.";

struct DevModule {
    hc::Module m{};
    uint8_t* base = nullptr;
};

// One module's tensors, copied into one allocation (layout: norm, down, up, inject).
DevModule load_module(const std::string& prefix, bool inject) {
    auto norm = fix::read_tensor(prefix + ".hc_norm.weight");
    auto down = fix::read_tensor(prefix + ".input_mix_weight_down.weight");
    auto up = fix::read_tensor(prefix + ".input_mix_weight_up.weight");
    std::vector<uint8_t> inj = inject ? fix::read_tensor(prefix + ".block_inject_weight.weight") : std::vector<uint8_t>();
    DevModule d;
    const size_t total = norm.size() + down.size() + up.size() + inj.size();
    CK(cudaMalloc(&d.base, total));
    size_t o = 0;
    auto put = [&](const std::vector<uint8_t>& v) {
        CK(cudaMemcpy(d.base + o, v.data(), v.size(), cudaMemcpyHostToDevice));
        const uint16_t* p = reinterpret_cast<const uint16_t*>(d.base + o);
        o += v.size();
        return p;
    };
    d.m.norm = put(norm);
    d.m.down = put(down);
    d.m.up = put(up);
    d.m.inject = inject ? put(inj) : nullptr;
    return d;
}

// Inputs of up to `cap` rows for one case: R0 [cap][8192], y [cap][2048], w [cap][4], ids [cap].
struct Inputs {
    std::vector<float> R0, y, w;
    std::vector<int32_t> ids;
    bool hasR = false, hasY = false;
};

struct Bufs {
    int cap = 0;
    float *R, *yx, *w;   // yx: block output in, mixed out (aliased on purpose); w: injection weights in and out
    int32_t *nrows, *ids;
    void* work;
    void* cwork;          // read_chunk scratch
    uint16_t *xb, *xh;    // read_chunk: mixed as bf16 and f16 rows
};

struct Out {
    std::vector<float> R, mixed, w;
    std::vector<uint16_t> xb, xh;   // chunk path, and window / api with Call::x16
};

enum class Path { m1, window, chunk, api };   // api: read_window (M1 up to 8 rows, else the window kernel)
struct Call {
    Path path;
    int ncap;
    bool x16only = false;   // chunk path: mixed only as 16-bit rows (Read::mixed = nullptr)
    bool x16 = false;       // window / api path: also the 16-bit rows (Read::mixed_bf16 / mixed_f16; f32 rows too)
};

// Changes the arguments of every read run() launches (A B variants across builds); nullptr: none.
void (*g_read_hook)(hc::Read&) = nullptr;
// Staged rows of virtual ids (hc.h Read::emb_x), set by hook_emb_x.
const uint16_t* g_emb_x = nullptr;
void hook_emb_x(hc::Read& r) { r.emb_x = g_emb_x; }

// Runs one read on rows `rows` of `in` (window row j = input row rows[j]).
Out run(const Bufs& b, const hc::Module& m, hc::Source src, const uint16_t* emb, const std::vector<int>& rows,
        const Inputs& in, Call call) {
    const int n = (int)rows.size();
    const int cap = b.cap;
    std::vector<float> hR((size_t)cap * hc::kWidth, 0.f), hy((size_t)cap * hc::kHidden, 0.f), hw(cap * 4, 0.f);
    std::vector<int32_t> hid(cap, 0);
    for (int j = 0; j < n; ++j) {
        const int r = rows[j];
        if (in.hasR) std::memcpy(&hR[(size_t)j * hc::kWidth], &in.R0[(size_t)r * hc::kWidth], hc::kWidth * 4);
        if (in.hasY) std::memcpy(&hy[(size_t)j * hc::kHidden], &in.y[(size_t)r * hc::kHidden], hc::kHidden * 4);
        if (in.hasY) std::memcpy(&hw[j * 4], &in.w[r * 4], 16);
        if (!in.ids.empty()) hid[j] = in.ids[r];
    }
    CK(cudaMemcpy(b.R, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.yx, hy.data(), hy.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.ids, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.nrows, &n, 4, cudaMemcpyHostToDevice));
    hc::Read rd{};
    rd.m = m;
    rd.src = src;
    rd.R = b.R;
    rd.y = b.yx;
    rd.w_in = b.w;
    rd.emb = emb;
    rd.ids = b.ids;
    rd.ids_stride = 1;
    rd.mixed = b.yx;
    rd.w_out = b.w;
    rd.nrows = b.nrows;
    rd.work = b.work;
    const bool x16 = call.path == Path::chunk || call.x16;
    if (x16) {
        CK(cudaMemset(b.xb, 0xFF, (size_t)cap * hc::kHidden * 2));
        CK(cudaMemset(b.xh, 0xFF, (size_t)cap * hc::kHidden * 2));
    }
    if (call.x16) rd.mixed_bf16 = b.xb, rd.mixed_f16 = b.xh;
    if (g_read_hook) g_read_hook(rd);
    if (call.path == Path::m1) CK(hc::read_m1(rd, nullptr, true));
    if (call.path == Path::window) CK(hc::window_kernel_launch(rd, call.ncap, nullptr, true));
    if (call.path == Path::api) CK(hc::read_window(rd, call.ncap, nullptr, true));
    if (call.path == Path::chunk) {
        rd.work = b.cwork;
        rd.mixed_bf16 = b.xb, rd.mixed_f16 = b.xh;
        if (call.x16only) rd.mixed = nullptr;
        CK(hc::read_chunk(rd, call.ncap, nullptr, true));
    }
    CK(cudaDeviceSynchronize());
    Out o;
    o.R = fix::to_host(b.R, (size_t)n * hc::kWidth);
    o.mixed = fix::to_host(b.yx, (size_t)n * hc::kHidden);
    o.w = fix::to_host(b.w, (size_t)n * 4);
    if (x16) {
        o.xb.resize((size_t)cap * hc::kHidden), o.xh.resize((size_t)cap * hc::kHidden);
        CK(cudaMemcpy(o.xb.data(), b.xb, o.xb.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o.xh.data(), b.xh, o.xh.size() * 2, cudaMemcpyDeviceToHost));
    }
    return o;
}

bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * 4) == 0; }

// Values of the chunk or window path's 16-bit rows (rows 0..n-1 of o) that are not the RN rounding of the f32 rows `mixed`
// (rows mixed_rows[j] of it), plus values beyond row n that were written.
int x16_differ(const Out& o, int n, const std::vector<float>& mixed, const std::vector<int>& mixed_rows) {
    int bad = 0;
    for (int j = 0; j < n; ++j)
        for (int d = 0; d < hc::kHidden; ++d) {
            const float v = mixed[(size_t)mixed_rows[j] * hc::kHidden + d];
            const size_t i = (size_t)j * hc::kHidden + d;
            const __nv_bfloat16 hb = __float2bfloat16_rn(v);
            const __half hh = __float2half_rn(v);
            bad += o.xb[i] != *reinterpret_cast<const uint16_t*>(&hb) || o.xh[i] != *reinterpret_cast<const uint16_t*>(&hh);
        }
    for (size_t i = (size_t)n * hc::kHidden; i < o.xb.size(); ++i) bad += o.xb[i] != 0xFFFFu || o.xh[i] != 0xFFFFu;
    return bad;
}

// Rows of o (window rows 0..n-1) that differ from rows `ref_rows` of ref, over R, mixed and (with inject) w.
int differ(const Out& o, int n, const Out& ref, const std::vector<int>& ref_rows, bool inject) {
    int bad = 0;
    for (int j = 0; j < n; ++j) {
        const int r = ref_rows[j];
        bool ok = same_bits(&o.mixed[(size_t)j * hc::kHidden], &ref.mixed[(size_t)r * hc::kHidden], hc::kHidden) &&
                  same_bits(&o.R[(size_t)j * hc::kWidth], &ref.R[(size_t)r * hc::kWidth], hc::kWidth);
        if (inject) ok = ok && same_bits(&o.w[j * 4], &ref.w[r * 4], 4);
        bad += !ok;
    }
    return bad;
}

// Largest |gpu - ref| over a row, relative to the row's RMS of ref.
double rel_err(const float* g, const double* r, size_t n) {
    double ss = 0, worst = 0;
    for (size_t i = 0; i < n; ++i) ss += r[i] * r[i];
    const double rms = std::sqrt(ss / n);
    for (size_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(g[i] - r[i]) / rms);
    return worst;
}

// E4M3: every 16-code group of a converted matrix decoded on the device by the kernels' own e4_dec16, as f16 bits.
__global__ void decode_kernel(const uint8_t* m, size_t n, uint16_t* out) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 16 >= n) return;
    uint4 w0, w1;
    hc::detail::e4_dec16(*reinterpret_cast<const uint4*>(m + 16 * i), m[n + i / 2], w0, w1);
    uint4* o = reinterpret_cast<uint4*>(out + 16 * i);
    o[0] = w0, o[1] = w1;
}
float host_e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
    return (c & 0x80) ? -v : v;
}
float host_f16(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e ? std::ldexp(1.0f + m / 1024.0f, e - 15) : std::ldexp(m / 1024.0f, -14);
    return (h & 0x8000) ? -v : v;
}

// Round to the nearest f16 (ties to even; normal and subnormal range), on the host.
double round_f16(double v) {
    if (v == 0) return v;
    int e;
    std::frexp(v, &e);   // |v| in [2^(e-1), 2^e): 11 significant bits, the step at least 2^-24
    const double u = std::ldexp(1.0, std::max(e - 11, -24));
    return std::nearbyint(v / u) * u;
}

// RMS of (gpu - ref) over the RMS of ref, one row.
double rms_rel(const float* g, const double* r, size_t n) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < n; ++i) se += (g[i] - r[i]) * (g[i] - r[i]), sr += r[i] * r[i];
    return std::sqrt(se / sr);
}

std::vector<int> iota(int n, int from = 0) {
    std::vector<int> v(n);
    for (int i = 0; i < n; ++i) v[i] = from + i;
    return v;
}

// ---- A B across builds (dump <file> / cmpdump <file>): the outputs of every case on the three paths, as named
// sections, written by one build and compared byte for byte by another.
struct Section {
    std::string name;
    std::vector<uint8_t> bytes;
};
template <class T> void put(std::vector<Section>& s, const std::string& name, const std::vector<T>& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
    s.push_back({name, std::vector<uint8_t>(p, p + v.size() * sizeof(T))});
}
void put_out(std::vector<Section>& s, const std::string& name, const Out& o) {
    put(s, name + " R", o.R), put(s, name + " mixed", o.mixed), put(s, name + " w", o.w);
    put(s, name + " bf16", o.xb), put(s, name + " f16", o.xh);
}
bool write_sections(const char* path, const std::vector<Section>& s) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    for (const Section& x : s) {
        const uint32_t nl = (uint32_t)x.name.size();
        const uint64_t nb = x.bytes.size();
        std::fwrite(&nl, 4, 1, f), std::fwrite(x.name.data(), 1, nl, f), std::fwrite(&nb, 8, 1, f);
        std::fwrite(x.bytes.data(), 1, nb, f);
    }
    std::fclose(f);
    return true;
}
std::vector<Section> read_sections(const char* path) {
    std::vector<Section> s;
    FILE* f = std::fopen(path, "rb");
    if (!f) return s;
    for (;;) {
        uint32_t nl = 0;
        uint64_t nb = 0;
        if (std::fread(&nl, 4, 1, f) != 1) break;
        Section x;
        x.name.resize(nl);
        if (std::fread(x.name.data(), 1, nl, f) != nl || std::fread(&nb, 8, 1, f) != 1) break;
        x.bytes.resize(nb);
        if (std::fread(x.bytes.data(), 1, nb, f) != nb) break;
        s.push_back(std::move(x));
    }
    std::fclose(f);
    return s;
}
// Sections of got that differ from want (name, size or any byte); prints each.
int compare_sections(const std::vector<Section>& got, const std::vector<Section>& want, size_t& bytes, size_t& diff) {
    int bad = 0;
    for (size_t i = 0; i < std::max(got.size(), want.size()); ++i) {
        if (i >= got.size() || i >= want.size() || got[i].name != want[i].name || got[i].bytes.size() != want[i].bytes.size()) {
            ++bad;
            continue;
        }
        size_t d = 0;
        for (size_t k = 0; k < got[i].bytes.size(); ++k) d += got[i].bytes[k] != want[i].bytes[k];
        if (d) std::printf("  section %-28s %zu of %zu bytes differ\n", got[i].name.c_str(), d, got[i].bytes.size());
        bad += d != 0, bytes += got[i].bytes.size(), diff += d;
    }
    return bad;
}

// ---- prompt_r16 (hc.h Read::R16): read_chunk with BF16 streams. Logical row r takes input row r % kInRows of a case,
// its streams rounded to BF16 (rows from kInRows on: R and y scaled by 0.75, so they differ from the first copy).
constexpr int kR16Rows = 640;   // more than one sub-chunk of 256 and of 512 rows
constexpr int kHc2Levels[] = {1, hc::kHc2Level};   // Read::hc2 levels checked (hc.h; level 2 removed 2026-12-22)
uint16_t host_bf16(float v) {
    const __nv_bfloat16 h = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&h);
}
float host_bf(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
struct R16Bufs {
    uint16_t *R, *xb, *xh;
    float *y, *w, *mixed;
    int32_t *nrows, *ids;
    void* cwork;
};
struct Out16 {
    std::vector<uint16_t> R, xb, xh;
    std::vector<float> mixed, w;
};
struct In16 {   // host inputs of the kR16Rows logical rows
    std::vector<uint16_t> R;
    std::vector<float> y, w;
    std::vector<int32_t> ids;
};
In16 make_in16(const Inputs& in, int in_rows) {
    In16 h;
    h.R.assign((size_t)kR16Rows * hc::kWidth, 0), h.y.assign((size_t)kR16Rows * hc::kHidden, 0.f), h.w.assign(kR16Rows * 4, 0.f);
    h.ids.assign(kR16Rows, 0);
    for (int r = 0; r < kR16Rows; ++r) {
        const int f = r % in_rows;
        const float k = r < in_rows ? 1.f : 0.75f;
        if (in.hasR)
            for (int i = 0; i < hc::kWidth; ++i) h.R[(size_t)r * hc::kWidth + i] = host_bf16(in.R0[(size_t)f * hc::kWidth + i] * k);
        if (in.hasY) {
            for (int i = 0; i < hc::kHidden; ++i) h.y[(size_t)r * hc::kHidden + i] = in.y[(size_t)f * hc::kHidden + i] * k;
            for (int i = 0; i < 4; ++i) h.w[r * 4 + i] = in.w[f * 4 + i];
        }
        if (!in.ids.empty()) h.ids[r] = in.ids[f];
    }
    return h;
}
// Logical rows `rows` (buffer row j = rows[j]) in calls of `per_call` rows, each call read_chunk(ncap) on its own
// slice of the buffers. w_in aliases w_out (as in the engine); y and mixed are apart (the engine's cY and cX).
Out16 run16(const R16Bufs& b, const hc::Module& m, hc::Source src, const uint16_t* emb, const In16& h,
            const std::vector<int>& rows, int per_call, int ncap, int hc2 = 0, bool compact = false) {
    const int n = (int)rows.size();
    std::vector<uint16_t> hR((size_t)n * hc::kWidth);
    std::vector<float> hy((size_t)n * hc::kHidden), hw(n * 4);
    std::vector<int32_t> hid(n);
    for (int j = 0; j < n; ++j) {
        const int r = rows[j];
        std::memcpy(&hR[(size_t)j * hc::kWidth], &h.R[(size_t)r * hc::kWidth], hc::kWidth * 2);
        std::memcpy(&hy[(size_t)j * hc::kHidden], &h.y[(size_t)r * hc::kHidden], hc::kHidden * 4);
        std::memcpy(&hw[j * 4], &h.w[r * 4], 16);
        hid[j] = h.ids[r];
    }
    CK(cudaMemcpy(b.R, hR.data(), hR.size() * 2, cudaMemcpyHostToDevice));
    if (compact) {
        std::vector<uint16_t> y(hy.size());
        std::transform(hy.begin(), hy.end(), y.begin(), host_bf16);
        CK(cudaMemcpy(b.y, y.data(), y.size() * 2, cudaMemcpyHostToDevice));
    } else CK(cudaMemcpy(b.y, hy.data(), hy.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.ids, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(b.mixed, 0xFF, (size_t)kR16Rows * hc::kHidden * 4));
    CK(cudaMemset(b.xb, 0xFF, (size_t)kR16Rows * hc::kHidden * 2));
    CK(cudaMemset(b.xh, 0xFF, (size_t)kR16Rows * hc::kHidden * 2));
    std::vector<int32_t> counts;
    for (int j0 = 0; j0 < n; j0 += per_call) counts.push_back(std::min(per_call, n - j0));
    CK(cudaMemcpy(b.nrows, counts.data(), counts.size() * 4, cudaMemcpyHostToDevice));
    for (size_t k = 0; k < counts.size(); ++k) {
        const size_t j0 = k * (size_t)per_call;
        hc::Read rd{};
        rd.m = m, rd.src = src, rd.R = nullptr, rd.R16 = b.R + j0 * hc::kWidth, rd.y = b.y + j0 * hc::kHidden;
        rd.w_in = b.w + j0 * 4, rd.w_out = b.w + j0 * 4, rd.emb = emb, rd.ids = b.ids + j0, rd.ids_stride = 1;
        rd.mixed = b.mixed + j0 * hc::kHidden, rd.mixed_bf16 = b.xb + j0 * hc::kHidden, rd.mixed_f16 = b.xh + j0 * hc::kHidden;
        rd.nrows = b.nrows + k, rd.work = b.cwork, rd.hc2 = hc2;
        if (compact) rd.y16 = reinterpret_cast<uint16_t*>(b.y) + j0 * hc::kHidden, rd.y = nullptr;
        CK(hc::read_chunk(rd, ncap, nullptr, true));
    }
    CK(cudaDeviceSynchronize());
    Out16 o;
    o.R = fix::to_host(b.R, (size_t)n * hc::kWidth);
    o.mixed = fix::to_host(b.mixed, (size_t)n * hc::kHidden);
    o.xb = fix::to_host(b.xb, (size_t)n * hc::kHidden);
    o.xh = fix::to_host(b.xh, (size_t)n * hc::kHidden);
    o.w = fix::to_host(b.w, (size_t)n * 4);
    return o;
}
// Rows of o (rows 0..n-1) whose R16, mixed, bf16, f16 or (with inject) w bits differ from rows ref_rows of ref.
int differ16(const Out16& o, int n, const Out16& ref, const std::vector<int>& ref_rows, bool inject) {
    int bad = 0;
    for (int j = 0; j < n; ++j) {
        const size_t r = (size_t)ref_rows[j], H = hc::kHidden, W = hc::kWidth;
        bool ok = std::memcmp(&o.R[j * W], &ref.R[r * W], W * 2) == 0 && same_bits(&o.mixed[j * H], &ref.mixed[r * H], H) &&
                  std::memcmp(&o.xb[j * H], &ref.xb[r * H], H * 2) == 0 && std::memcmp(&o.xh[j * H], &ref.xh[r * H], H * 2) == 0;
        if (inject) ok = ok && same_bits(&o.w[j * 4], &ref.w[r * 4], 4);
        bad += !ok;
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    const bool prof = argc > 2 && std::strcmp(argv[1], "prof") == 0;
    bool quick = false, chunks = true, cspeed = false, e4 = false, nocheck = false, embspeed = false, r16 = false, plain = false;
    int cs_rows = 4096;                // chunkspeed rows=N
    int hc2_a = 0, hc2_b = -1;         // chunkspeed r16 hc2=N (the read with Read::hc2 = N), ab=N (both, in turn)
    const char* dump_path = nullptr;   // dump <file> / cmpdump <file>
    bool cmpdump = false;
    for (int i = 1; i < argc; ++i) {
        quick |= std::strcmp(argv[i], "quick") == 0, chunks &= std::strcmp(argv[i], "nochunk") != 0,
            cspeed |= std::strcmp(argv[i], "chunkspeed") == 0, e4 |= std::strcmp(argv[i], "e4m3") == 0,
            nocheck |= std::strcmp(argv[i], "nocheck") == 0, embspeed |= std::strcmp(argv[i], "embspeed") == 0,
            r16 |= std::strcmp(argv[i], "r16") == 0, plain |= std::strcmp(argv[i], "plain") == 0;
        if (std::strncmp(argv[i], "rows=", 5) == 0) cs_rows = std::max(1, std::atoi(argv[i] + 5));
        if (std::strncmp(argv[i], "hc2=", 4) == 0) hc2_a = std::atoi(argv[i] + 4);
        if (std::strncmp(argv[i], "ab=", 3) == 0) hc2_b = std::atoi(argv[i] + 3);
        if (i + 1 < argc && (std::strcmp(argv[i], "dump") == 0 || std::strcmp(argv[i], "cmpdump") == 0))
            dump_path = argv[i + 1], cmpdump = argv[i][0] == 'c';
    }
    nocheck |= embspeed;
    // --model-dir <checkpoint folder>: where the modules are read from (fixture.h's default path may not exist)
    static std::string model_dir;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--model-dir") == 0) {
            model_dir = argv[i + 1];
            if (!model_dir.empty() && model_dir.back() != '/' && model_dir.back() != '\\') model_dir += '/';
            fix::kCheckpoint = model_dir.c_str();
        }
    fix::Checks ck;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s, %d SMs, %zu B shared per block (opt-in)\n", prop.name, prop.multiProcessorCount,
                prop.sharedMemPerBlockOptin);
    CK(hc::setup());

    fix::Fixture fx;
    if (!fx.load(FP4_REPO_DIR "/tests/kern/hc/data/hc_cases.bin")) {
        std::fprintf(stderr, "missing fixture: run tests/kern/hc/gen_hc.py\n");
        return 1;
    }
    DevModule mod_a0 = load_module(P + "layers.0.attn_hyper_connection", true);
    DevModule mod_m5 = load_module(P + "layers.5.mlp_hyper_connection", true);
    DevModule mod_m0 = load_module(P + "layers.0.mlp_hyper_connection", true);
    DevModule mod_fin = load_module(P + "hyper_connection_mixer", false);

    // Chunk tests use up to kChunkRows rows; every buffer is sized for that.
    const int kChunkRows = 320;
    Bufs b{};
    b.cap = kChunkRows;
    CK(cudaMalloc(&b.R, (size_t)b.cap * hc::kWidth * 4));
    CK(cudaMalloc(&b.yx, (size_t)b.cap * hc::kHidden * 4));
    CK(cudaMalloc(&b.w, b.cap * 4 * 4));
    CK(cudaMalloc(&b.nrows, 4));
    CK(cudaMalloc(&b.ids, b.cap * 4));
    CK(cudaMalloc(&b.work, hc::workspace_bytes()));
    CK(cudaMemset(b.work, 0, hc::workspace_bytes()));
    CK(cudaMalloc(&b.cwork, hc::chunk_workspace_bytes(kChunkRows)));
    CK(cudaMemset(b.cwork, 0, hc::chunk_workspace_bytes(kChunkRows)));
    CK(cudaMalloc(&b.xb, (size_t)b.cap * hc::kHidden * 2));
    CK(cudaMalloc(&b.xh, (size_t)b.cap * hc::kHidden * 2));
    R16Bufs b16{};   // prompt_r16 checks and dump
    CK(cudaMalloc(&b16.R, (size_t)kR16Rows * hc::kWidth * 2));
    CK(cudaMalloc(&b16.xb, (size_t)kR16Rows * hc::kHidden * 2));
    CK(cudaMalloc(&b16.xh, (size_t)kR16Rows * hc::kHidden * 2));
    CK(cudaMalloc(&b16.y, (size_t)kR16Rows * hc::kHidden * 4));
    CK(cudaMalloc(&b16.mixed, (size_t)kR16Rows * hc::kHidden * 4));
    CK(cudaMalloc(&b16.w, kR16Rows * 16));
    CK(cudaMalloc(&b16.nrows, kR16Rows * 4));
    CK(cudaMalloc(&b16.ids, kR16Rows * 4));
    CK(cudaMalloc(&b16.cwork, hc::chunk_workspace_bytes(kR16Rows)));

    // Embedding table in mapped host memory, as the engine keeps it (A9); only the rows the tests use are filled.
    const size_t emb_bytes = (size_t)hc::kVocab * hc::kHidden * 2;
    uint16_t* emb_h = nullptr;
    CK(cudaHostAlloc(&emb_h, emb_bytes, cudaHostAllocMapped));
    uint16_t* emb_d = nullptr;
    CK(cudaHostGetDevicePointer(&emb_d, emb_h, 0));

    // Inputs per case: rows 0..7 are the fixture's (with float64 references); rows 8..kChunkRows-1 are copies with
    // other values (scaled streams and block outputs, other weights, other embedding rows), for the identity checks.
    struct Case {
        const char* name;
        const hc::Module* m;
        hc::Source src;
        const char *R0, *y, *w, *Rref, *mref, *wref;
    };
    const Case cases[] = {
        {"embed", &mod_a0.m, hc::Source::kEmbed, nullptr, nullptr, nullptr, "embed.R", "embed.mixed", "embed.w"},
        {"fold", &mod_m5.m, hc::Source::kFold, "fold.R0", "fold.y", "fold.w", "fold.R1", "fold.mixed", "fold.wout"},
        {"plain", &mod_m0.m, hc::Source::kStreams, "plain.R0", nullptr, nullptr, nullptr, "plain.mixed", "plain.wout"},
        {"final", &mod_fin.m, hc::Source::kFold, "final.R0", "final.y", "final.w", "final.R1", "final.mixed", nullptr},
    };
    std::mt19937 rng(20261208);
    std::uniform_real_distribution<float> uni(0.5f, 1.5f);
    std::vector<Inputs> inputs(4);
    {
        const auto& fid = fx.get("embed.ids");
        const auto& frows = fx.get("embed.rows");
        for (int c = 0; c < 4; ++c) {
            Inputs& in = inputs[c];
            const Case& cs = cases[c];
            in.hasR = cs.R0 != nullptr, in.hasY = cs.y != nullptr;
            if (in.hasR) in.R0.resize((size_t)kChunkRows * hc::kWidth);
            if (in.hasY) in.y.resize((size_t)kChunkRows * hc::kHidden), in.w.resize(kChunkRows * 4);
            if (cs.src == hc::Source::kEmbed) in.ids.resize(kChunkRows);
            for (int r = 0; r < kChunkRows; ++r) {
                const int f = r % W8;
                const float k = r < W8 ? 1.f : uni(rng);
                if (in.hasR)
                    for (int i = 0; i < hc::kWidth; ++i)
                        in.R0[(size_t)r * hc::kWidth + i] = fx.get(cs.R0).as<float>()[(size_t)f * hc::kWidth + i] * (i % 3 ? k : 1.f / k);
                if (in.hasY) {
                    for (int i = 0; i < hc::kHidden; ++i)
                        in.y[(size_t)r * hc::kHidden + i] = fx.get(cs.y).as<float>()[(size_t)f * hc::kHidden + i] * k;
                    for (int i = 0; i < 4; ++i) in.w[r * 4 + i] = fx.get(cs.w).as<float>()[f * 4 + i] * (r < W8 ? 1.f : uni(rng));
                }
                if (!in.ids.empty()) {
                    const int32_t id = r < W8 ? fid.as<int32_t>()[f] : (int32_t)((fid.as<int32_t>()[f] + 7919 * r) % hc::kVocab);
                    in.ids[r] = id;
                    for (int i = 0; i < hc::kHidden; ++i) {   // fixture row, other rows with flipped low bits
                        const uint16_t v = frows.as<uint16_t>()[(size_t)f * hc::kHidden + i];
                        emb_h[(size_t)id * hc::kHidden + i] = r < W8 ? v : (uint16_t)(v ^ ((i * 31 + r) & 3));
                    }
                }
            }
        }
        // the fixture's own rows win where a copy's id collides with one of them
        for (int f = 0; f < W8; ++f)
            std::memcpy(emb_h + (size_t)fid.as<int32_t>()[f] * hc::kHidden, frows.as<uint16_t>() + (size_t)f * hc::kHidden, hc::kHidden * 2);
    }

    // Stage 2: the stage-1 results of the four cases (M1 kernel, 8 rows), then every module converted to E4M3 in
    // place and compared byte for byte with the host reference of the conversion.
    std::vector<Out> s1(4);
    std::vector<double> plain_e4;   // float64 forward of the plain case's 8 rows with the E4M3 weights
    if (e4) {
        const hc::Module* ms[4] = {&mod_a0.m, &mod_m5.m, &mod_m0.m, &mod_fin.m};
        const hc::Source srcs[4] = {hc::Source::kEmbed, hc::Source::kFold, hc::Source::kStreams, hc::Source::kFold};
        if (!cspeed)
            for (int c = 0; c < 4; ++c) s1[c] = run(b, *ms[c], srcs[c], emb_d, iota(W8), inputs[c], {Path::m1, W8});
        void* scratch = nullptr;
        CK(cudaMalloc(&scratch, hc::e4m3_scratch_bytes()));
        size_t bad = 0, total = 0, decbad = 0;
        double werr = 0;
        std::vector<float> pw[2][2];   // plain case's module: [down, up][bf16, e4m3] as f32, for the host check below
        for (DevModule* d : {&mod_a0, &mod_m5, &mod_m0, &mod_fin}) {
            const hc::Module m0 = d->m;
            const size_t nm = (size_t)hc::kRank * hc::kWidth, ni = (size_t)4 * hc::kWidth;
            std::vector<std::vector<uint16_t>> orig;
            std::vector<std::pair<const uint16_t*, size_t>> mats = {{m0.down, nm}, {m0.up, nm}};
            if (m0.inject) mats.push_back({m0.inject, ni});
            for (auto& [p, n] : mats) {
                std::vector<uint16_t> h(n);
                CK(cudaMemcpy(h.data(), p, n * 2, cudaMemcpyDeviceToHost));
                orig.push_back(std::move(h));
            }
            CK(hc::convert_e4m3(d->m, scratch, nullptr));
            CK(cudaDeviceSynchronize());
            for (size_t i = 0; i < mats.size(); ++i) {
                const size_t n = mats[i].second;
                std::vector<uint8_t> ref(n + n / 32), got(n + n / 32);
                hc::e4m3_quantize_host(orig[i].data(), n, ref.data(), ref.data() + n);
                CK(cudaMemcpy(got.data(), mats[i].first, got.size(), cudaMemcpyDeviceToHost));
                for (size_t k = 0; k < got.size(); ++k) bad += got[k] != ref[k];
                total += got.size();
                // decode on the device must give code * 2^(x - 15) exactly; weight error per matrix (relative RMS)
                uint16_t* dd = nullptr;
                CK(cudaMalloc(&dd, n * 2));
                decode_kernel<<<(unsigned)((n / 16 + 255) / 256), 256>>>(reinterpret_cast<const uint8_t*>(mats[i].first), n, dd);
                std::vector<uint16_t> dec(n);
                CK(cudaMemcpy(dec.data(), dd, n * 2, cudaMemcpyDeviceToHost));
                CK(cudaFree(dd));
                double se = 0, sw = 0;
                for (size_t k = 0; k < n; ++k) {
                    const float q = host_e4m3(ref[k]) * std::ldexp(1.0f, (int)ref[n + k / 32] - 15);
                    decbad += host_f16(dec[k]) != q;
                    uint32_t bits = (uint32_t)orig[i][k] << 16;
                    float w;
                    std::memcpy(&w, &bits, 4);
                    if (d == &mod_m0 && i < 2) {
                        if (k == 0) pw[i][0].resize(n), pw[i][1].resize(n);
                        pw[i][0][k] = w, pw[i][1][k] = q;
                    }
                    se += (double)(q - w) * (q - w), sw += (double)w * w;
                }
                werr = std::max(werr, std::sqrt(se / sw));
            }
        }
        CK(cudaFree(scratch));
        ck.check(bad == 0 && mod_a0.m.fmt == hc::WFmt::kE4m3, "E4M3 conversion in place of 4 modules (11 matrices): %zu of %zu "
                 "bytes differ from the host reference", bad, total);
        // Host float64 forward of the plain case (rows 0..7) with BF16 weights and with E4M3 weights (the second with xg and
        // lo rounded to f16 as in the kernels): the format's own error, and a reference for the E4M3 kernels.
        {
            std::vector<uint16_t> nb(hc::kWidth);
            CK(cudaMemcpy(nb.data(), mod_m0.m.norm, hc::kWidth * 2, cudaMemcpyDeviceToHost));
            double e_fmt = 0, r_fmt = 0;
            for (int j = 0; j < W8; ++j) {
                std::vector<double> mix[2];
                for (int f = 0; f < 2; ++f) {
                    const float* x = &inputs[2].R0[(size_t)j * hc::kWidth];
                    std::vector<double> xg(hc::kWidth), gn(hc::kWidth), z(hc::kRank), lo(hc::kRank);
                    double sc[4];
                    for (int c = 0; c < 4; ++c) {
                        double ss = 0;
                        for (int dd = 0; dd < hc::kHidden; ++dd) ss += (double)x[c * hc::kHidden + dd] * x[c * hc::kHidden + dd];
                        sc[c] = 1.0 / std::sqrt(ss / hc::kHidden + 1e-6);
                    }
                    for (int i = 0; i < hc::kWidth; ++i) {
                        uint32_t bits = (uint32_t)nb[i] << 16;
                        float g;
                        std::memcpy(&g, &bits, 4);
                        gn[i] = 1.0 + g, xg[i] = x[i] * gn[i];
                        if (f == 1) xg[i] = round_f16((double)(x[i] * (1.0f + g)));   // as the kernels: f32 product, f16
                    }
                    for (int k = 0; k < hc::kRank; ++k) {
                        double acc = 0;
                        for (int i = 0; i < hc::kWidth; ++i) acc += sc[i / hc::kHidden] * pw[0][f][(size_t)k * hc::kWidth + i] * xg[i];
                        z[k] = acc, lo[k] = (acc / 4) / (1 + std::exp(-acc / 4));
                        if (f == 1) lo[k] = round_f16(lo[k]);
                    }
                    mix[f].assign(hc::kHidden, 0.0);
                    for (int i = 0; i < hc::kWidth; ++i) {
                        double dsum = 0;
                        for (int k = 0; k < hc::kRank; ++k) dsum += pw[1][f][(size_t)i * hc::kRank + k] * lo[k];
                        mix[f][i % hc::kHidden] += 0.25 / (1 + std::exp(-dsum)) * x[i] * sc[i / hc::kHidden] * gn[i];
                    }
                }
                std::vector<float> m1(hc::kHidden);
                for (int i = 0; i < hc::kHidden; ++i) m1[i] = (float)mix[1][i];
                plain_e4.insert(plain_e4.end(), mix[1].begin(), mix[1].end());
                e_fmt = std::max(e_fmt, rel_err(m1.data(), mix[0].data(), hc::kHidden));
                r_fmt = std::max(r_fmt, rms_rel(m1.data(), mix[0].data(), hc::kHidden));
            }
            std::printf("INFO  plain: float64 forward with E4M3 weights vs with BF16 weights: mixed differs by at most %.2e of the "
                        "row RMS, RMS of the difference %.2e of it (the format's own error)\n", e_fmt, r_fmt);
        }
        ck.check(decbad == 0, "E4M3 decode in registers (e4_dec16) equals code * 2^(x - 15) exactly: %zu weights differ; "
                 "weight error per matrix (relative RMS) at most %.3g", decbad, werr);
    }

    if (prof) {   // for Nsight Compute: 3 plain reads of the fold case
        const int rows = std::atoi(argv[2]);
        const bool m1 = argc > 3 && std::strcmp(argv[3], "m1") == 0;
        for (int k = 0; k < 3; ++k)
            run(b, mod_m5.m, hc::Source::kFold, emb_d, iota(rows), inputs[1], {m1 ? Path::m1 : Path::window, rows});
        return 0;
    }

    // A B across builds: every case on the M1 kernel (8 rows), the window kernel (32 rows, with 16-bit rows) and a
    // 320-row chunk; dump writes the outputs, cmpdump compares them with another build's file byte for byte.
    auto ab_run = [&] {
        std::vector<Section> s;
        for (int c = 0; c < 4; ++c) {
            const std::string nm = cases[c].name;
            put_out(s, nm + " M1", run(b, *cases[c].m, cases[c].src, emb_d, iota(W8), inputs[c], {Path::m1, W8}));
            put_out(s, nm + " window",
                    run(b, *cases[c].m, cases[c].src, emb_d, iota(W32), inputs[c], {Path::window, W32, false, true}));
            put_out(s, nm + " chunk",
                    run(b, *cases[c].m, cases[c].src, emb_d, iota(kChunkRows), inputs[c], {Path::chunk, kChunkRows}));
            const Out16 o16 = run16(b16, *cases[c].m, cases[c].src, emb_d, make_in16(inputs[c], kChunkRows), iota(kR16Rows),
                                    kR16Rows, kR16Rows);
            put(s, nm + " r16 R", o16.R), put(s, nm + " r16 mixed", o16.mixed), put(s, nm + " r16 w", o16.w);
            put(s, nm + " r16 bf16", o16.xb), put(s, nm + " r16 f16", o16.xh);
        }
        return s;
    };
    if (dump_path && !cmpdump) {
        const bool ok = write_sections(dump_path, ab_run());
        std::printf("%s %s\n", ok ? "wrote" : "cannot write", dump_path);
        return ok ? 0 : 1;
    }
    if (dump_path) {   // without staged rows, and with junk staged rows (text ids never read them)
        const std::vector<Section> want = read_sections(dump_path);
        uint16_t* junk = nullptr;
        CK(cudaMalloc(&junk, (size_t)b.cap * hc::kHidden * 2));
        CK(cudaMemset(junk, 0x5A, (size_t)b.cap * hc::kHidden * 2));
        for (const bool hook : {false, true}) {
            g_emb_x = junk, g_read_hook = hook ? hook_emb_x : nullptr;
            size_t bytes = 0, diff = 0;
            const int bad = compare_sections(ab_run(), want, bytes, diff);
            ck.check(!want.empty() && bad == 0, "%-28s vs the other build's file (%s): %zu sections, %zu of %zu bytes differ",
                     hook ? "text ids, emb_x set" : "text ids, emb_x nullptr", e4 ? "E4M3" : "BF16", want.size(), diff,
                     bytes);
        }
        g_read_hook = nullptr;
        CK(cudaFree(junk));
        std::printf("%d checks, %d failed\n", ck.run, ck.failed);
        return ck.failed ? 1 : 0;
    }

    for (int ci = 0; ci < (cspeed || nocheck ? 0 : 4); ++ci) {
        const Case& c = cases[ci];
        const Inputs& in = inputs[ci];
        const bool inj = c.wref != nullptr;
        const Out o8 = run(b, *c.m, c.src, emb_d, iota(W8), in, {Path::m1, W8});

        // Against the float64 reference.
        if (c.Rref) {
            const float* Rr = fx.get(c.Rref).as<float>();
            size_t diff = 0;
            for (size_t i = 0; i < o8.R.size(); ++i) diff += o8.R[i] != Rr[i];
            ck.check(diff == 0, "%-5s streams R after %s: %zu of %zu values differ from the f32 reference", c.name,
                     c.src == hc::Source::kEmbed ? "embed" : "fold", diff, o8.R.size());
        } else {
            ck.check(same_bits(o8.R.data(), in.R0.data(), o8.R.size()), "%-5s streams R untouched", c.name);
        }
        // The fixture holds kAlt equally valid references per row (BF16 inputs on a rounding boundary may round
        // either way); a row passes if it matches one of them (the same one for mixed and w).
        const auto& ma = fx.get(c.mref);
        const int kAlt = (int)ma.dims[0];
        const double* mr = ma.as<double>();
        const double* wr = c.wref ? fx.get(c.wref).as<double>() : nullptr;
        double worst = 0, wworst = 0;
        for (int j = 0; j < W8; ++j) {
            double best = 1e30, bestw = 0;
            for (int k = 0; k < kAlt; ++k) {
                const double e = rel_err(&o8.mixed[(size_t)j * hc::kHidden], mr + ((size_t)k * W8 + j) * hc::kHidden, hc::kHidden);
                double ew = 0;
                if (wr)
                    for (int i = 0; i < 4; ++i) {
                        const double r = wr[((size_t)k * W8 + j) * 4 + i];
                        ew = std::max(ew, std::fabs(o8.w[j * 4 + i] - r) / (std::fabs(r) + 1e-30));
                    }
                if (e < best) best = e, bestw = ew;
            }
            worst = std::max(worst, best);
            wworst = std::max(wworst, bestw);
        }
        if (!e4) {
            ck.check(worst < 5e-5, "%-5s mixed vs float64: largest error %.2e of the row RMS (bound 5e-5)", c.name, worst);
            if (wr) ck.check(wworst < 5e-5, "%-5s injection weights vs float64: largest relative error %.2e (bound 5e-5)", c.name, wworst);
        } else {
            // E4M3 weights: an error of the format, not of the kernels (bounds: 10x the measured values of 2026-12-08)
            double ws1 = 0, ww1 = 0, rs1 = 0;
            for (int j = 0; j < W8; ++j) {
                std::vector<double> r(s1[ci].mixed.begin() + (size_t)j * hc::kHidden, s1[ci].mixed.begin() + (size_t)(j + 1) * hc::kHidden);
                ws1 = std::max(ws1, rel_err(&o8.mixed[(size_t)j * hc::kHidden], r.data(), hc::kHidden));
                rs1 = std::max(rs1, rms_rel(&o8.mixed[(size_t)j * hc::kHidden], r.data(), hc::kHidden));
                if (inj)
                    for (int i = 0; i < 4; ++i)
                        ww1 = std::max(ww1, (double)std::fabs(o8.w[j * 4 + i] - s1[ci].w[j * 4 + i]));
            }
            std::printf("INFO  %-5s E4M3: mixed vs float64 at most %.2e of the row RMS, vs the stage-1 kernel at most %.2e, "
                        "RMS of the difference %.2e of the row RMS; injection weights (0..2) vs stage 1: largest difference %.2e\n", c.name,
                        worst, ws1, rs1, ww1);
            if (ci == 2) {   // the kernels against float64 with the same E4M3 weights: only the f16 activations differ
                double e = 0;
                for (int j = 0; j < W8; ++j)
                    e = std::max(e, rel_err(&o8.mixed[(size_t)j * hc::kHidden], &plain_e4[(size_t)j * hc::kHidden], hc::kHidden));
                ck.check(e < 5e-5, "plain E4M3 kernels vs float64 with the same E4M3 weights: largest error %.2e of the row RMS "
                         "(bound 5e-5, as stage 1 against its reference)", e);
            }
        }

        // M1 row identity: each row alone, and a shuffled 5-row window, give the 8-row window's bits.
        int bad = 0;
        for (int r = 0; r < W8; ++r) bad += differ(run(b, *c.m, c.src, emb_d, {r}, in, {Path::m1, W8}), 1, o8, {r}, inj);
        const std::vector<int> sh = {7, 2, 5, 0, 3};
        bad += differ(run(b, *c.m, c.src, emb_d, sh, in, {Path::m1, W8}), 5, o8, sh, inj);
        ck.check(bad == 0, "%-5s M1 kernel: rows alone and in a shuffled 5-row window equal the 8-row window (%d rows differ)",
                 c.name, bad);

        // Window kernel: 32 distinct rows. Reference = the M1 kernel on the same rows in groups of 8.
        Out ref;
        for (int g0 = 0; g0 < W32; g0 += W8) {
            const Out o = run(b, *c.m, c.src, emb_d, iota(W8, g0), in, {Path::m1, W8});
            ref.R.insert(ref.R.end(), o.R.begin(), o.R.end());
            ref.mixed.insert(ref.mixed.end(), o.mixed.begin(), o.mixed.end());
            ref.w.insert(ref.w.end(), o.w.begin(), o.w.end());
        }
        bad = differ(run(b, *c.m, c.src, emb_d, iota(W32), in, {Path::window, W32}), W32, ref, iota(W32), inj);
        int alone = 0;
        for (int r = 0; r < W32; r += 3) alone += differ(run(b, *c.m, c.src, emb_d, {r}, in, {Path::window, 1}), 1, ref, {r}, inj);
        std::vector<int> sh11 = iota(W32);
        std::shuffle(sh11.begin(), sh11.end(), rng);
        sh11.resize(11);
        int part = differ(run(b, *c.m, c.src, emb_d, sh11, in, {Path::window, 16}), 11, ref, sh11, inj);
        std::vector<int> sh17 = iota(W32);
        std::shuffle(sh17.begin(), sh17.end(), rng);
        sh17.resize(17);
        part += differ(run(b, *c.m, c.src, emb_d, sh17, in, {Path::window, 24}), 17, ref, sh17, inj);
        part += differ(run(b, *c.m, c.src, emb_d, iota(8), in, {Path::window, 8}), 8, ref, iota(8), inj);
        part += differ(run(b, *c.m, c.src, emb_d, iota(5, 3), in, {Path::api, 6}), 5, ref, iota(5, 3), inj);
        part += differ(run(b, *c.m, c.src, emb_d, iota(13, 9), in, {Path::api, 13}), 13, ref, iota(13, 9), inj);
        ck.check(bad + alone + part == 0,
                 "%-5s window kernel: 32 rows equal the M1 kernel (%d differ); rows alone (%d of 11 differ); "
                 "shuffled 11 of 16, 17 of 24, 8 of 8, read_window 5 of 6 and 13 of 13 (%d of 54 differ)", c.name, bad,
                 alone, part);

        // 16-bit rows of the window kernel (engine rounds of 16 and 32 rows): f32 rows unchanged, bf16 / f16 the RN
        // rounding of them; through read_window also at 6 and 13 rows (the 16-bit form always takes the window kernel).
        {
            int fbad = 0, xbad = 0;
            const Out o32 = run(b, *c.m, c.src, emb_d, iota(W32), in, {Path::window, W32, false, true});
            fbad += differ(o32, W32, ref, iota(W32), inj);
            xbad += x16_differ(o32, W32, ref.mixed, iota(W32));
            const Out o17 = run(b, *c.m, c.src, emb_d, sh17, in, {Path::window, 24, false, true});
            fbad += differ(o17, 17, ref, sh17, inj);
            xbad += x16_differ(o17, 17, ref.mixed, sh17);
            const Out o5 = run(b, *c.m, c.src, emb_d, iota(5, 3), in, {Path::api, 6, false, true});
            fbad += differ(o5, 5, ref, iota(5, 3), inj);
            xbad += x16_differ(o5, 5, ref.mixed, iota(5, 3));
            const Out o13 = run(b, *c.m, c.src, emb_d, iota(13, 9), in, {Path::api, 13, false, true});
            fbad += differ(o13, 13, ref, iota(13, 9), inj);
            xbad += x16_differ(o13, 13, ref.mixed, iota(13, 9));
            ck.check(fbad + xbad == 0,
                     "%-5s window kernel 16-bit rows (32, shuffled 17 of 24, read_window 5 of 6, 13 of 13): rows equal "
                     "the M1 kernel (%d differ), bf16 and f16 the RN rounding of the f32 rows (%d values differ)",
                     c.name, fbad, xbad);
        }

        // Prompt chunks: kChunkRows rows in one chunk, and a chunk of 77 shuffled rows, equal the window kernel.
        if (!chunks) continue;
        Out wref;
        for (int g0 = 0; g0 < kChunkRows; g0 += W32) {
            const int n = std::min(W32, kChunkRows - g0);
            const Out o = run(b, *c.m, c.src, emb_d, iota(n, g0), in, {Path::window, W32});
            wref.R.insert(wref.R.end(), o.R.begin(), o.R.end());
            wref.mixed.insert(wref.mixed.end(), o.mixed.begin(), o.mixed.end());
            wref.w.insert(wref.w.end(), o.w.begin(), o.w.end());
        }
        const Out full = run(b, *c.m, c.src, emb_d, iota(kChunkRows), in, {Path::chunk, kChunkRows});
        bad = differ(full, kChunkRows, wref, iota(kChunkRows), inj);
        std::vector<int> sh77 = iota(kChunkRows);
        std::shuffle(sh77.begin(), sh77.end(), rng);
        sh77.resize(77);
        const Out o77 = run(b, *c.m, c.src, emb_d, sh77, in, {Path::chunk, 128});
        part = differ(o77, 77, wref, sh77, inj);
        ck.check(bad + part == 0, "%-5s prompt chunk: %d rows (%d differ) and 77 shuffled rows in a 128-row chunk (%d differ) "
                 "equal the window kernel bit for bit", c.name, kChunkRows, bad, part);
        // Chunks of at most 64 rows take down's chain quarters (chunk.cu "down"):
        // 40 shuffled rows in a 64-row chunk, 21 in a 32-row chunk.
        {
            std::vector<int> sh40(sh77.begin(), sh77.begin() + 40), sh21(sh77.begin() + 40, sh77.begin() + 61);
            const Out o40 = run(b, *c.m, c.src, emb_d, sh40, in, {Path::chunk, 64});
            const Out o21 = run(b, *c.m, c.src, emb_d, sh21, in, {Path::chunk, 32});
            const int b40 = differ(o40, 40, wref, sh40, inj), b21 = differ(o21, 21, wref, sh21, inj);
            ck.check(b40 + b21 == 0, "%-5s prompt chunk, chain quarters: 40 shuffled rows in a 64-row chunk (%d differ), 21 in "
                     "a 32-row chunk (%d differ) equal the window kernel bit for bit", c.name, b40, b21);
        }
        // 16-bit rows (Read::mixed_bf16 / mixed_f16): the RN rounding of the window kernel's f32 rows, also without
        // the f32 rows (mixed = nullptr: R and w unchanged, the f32 buffer not written).
        int xbad = x16_differ(full, kChunkRows, wref.mixed, iota(kChunkRows)) + x16_differ(o77, 77, wref.mixed, sh77);
        const Out only = run(b, *c.m, c.src, emb_d, sh77, in, {Path::chunk, 128, true});
        xbad += x16_differ(only, 77, wref.mixed, sh77);
        int rbad = 0;
        for (int j = 0; j < 77; ++j) {
            rbad += !same_bits(&only.R[(size_t)j * hc::kWidth], &wref.R[(size_t)sh77[j] * hc::kWidth], hc::kWidth);
            if (inj) rbad += !same_bits(&only.w[j * 4], &wref.w[sh77[j] * 4], 4);
            // y aliases mixed in these buffers: without f32 rows the input y (fold) or zeros are left
            const float* yin = c.src == hc::Source::kFold ? &in.y[(size_t)sh77[j] * hc::kHidden] : nullptr;
            for (int d = 0; d < hc::kHidden; ++d) {
                const float want = yin ? yin[d] : 0.f;
                rbad += std::memcmp(&only.mixed[(size_t)j * hc::kHidden + d], &want, 4) != 0;
            }
        }
        ck.check(xbad + rbad == 0, "%-5s prompt chunk 16-bit rows: bf16 and f16 equal the RN rounding of the f32 rows "
                 "(320 rows, 77 shuffled, 77 without f32 rows: %d values differ; R, w, f32 rows untouched: %d differ)",
                 c.name, xbad, rbad);
    }
    // prompt_r16 (hc.h Read::R16): 640 rows in one chunk (sub-chunks of either size and a partial one) against the same
    // rows shuffled, 80 per call in 128-row chunks: every bit of R', mixed, the 16-bit rows and w equal. R' against
    // the host's fold16 (bf16(fma(w, bf16(y), R))), the embedding bits or the input; the 16-bit rows the RN rounding of
    // the f32 rows. Embed and plain take the same stream values as the f32 path, so their outputs equal the f32 chunk
    // path's bit for bit; fold and final differ by the BF16 roundings of y and R' (printed, loose bound).
    for (int ci = 0; ci < (chunks && !nocheck && !cspeed ? 4 : 0); ++ci) {
        const Case& c = cases[ci];
        const bool inj = c.wref != nullptr;
        const In16 h = make_in16(inputs[ci], kChunkRows);
        const Out16 all = run16(b16, *c.m, c.src, emb_d, h, iota(kR16Rows), kR16Rows, kR16Rows);
        std::vector<int> sh = iota(kR16Rows);
        std::shuffle(sh.begin(), sh.end(), rng);
        const int bad = differ16(run16(b16, *c.m, c.src, emb_d, h, sh, 80, 128), kR16Rows, all, sh, inj);
        if (c.src == hc::Source::kFold) {
            for (int level : {0, 1, hc::kHc2Level}) {
                const Out16 ref = run16(b16, *c.m, c.src, emb_d, h, iota(kR16Rows), kR16Rows, kR16Rows, level);
                const Out16 compact = run16(b16, *c.m, c.src, emb_d, h, iota(kR16Rows), kR16Rows, kR16Rows, level, true);
                const int diffs = differ16(compact, kR16Rows, ref, iota(kR16Rows), inj);
                ck.check(!diffs, "%s hc2=%d BF16 y vs f32 y: %d rows differ", c.name, level, diffs);
            }
        }
        size_t rbad = 0, xbad = 0;
        for (int r = 0; r < kR16Rows; ++r) {
            for (int i = 0; i < hc::kWidth; ++i) {
                const size_t k = (size_t)r * hc::kWidth + i;
                uint16_t want = h.R[k];
                if (c.src == hc::Source::kFold)
                    want = host_bf16(std::fmaf(h.w[r * 4 + i / hc::kHidden], host_bf(host_bf16(h.y[(size_t)r * hc::kHidden + i % hc::kHidden])),
                                               host_bf(h.R[k])));
                if (c.src == hc::Source::kEmbed) want = emb_h[(size_t)h.ids[r] * hc::kHidden + i % hc::kHidden];
                rbad += all.R[k] != want;
            }
            for (int d = 0; d < hc::kHidden; ++d) {
                const size_t k = (size_t)r * hc::kHidden + d;
                const __half hh = __float2half_rn(all.mixed[k]);
                xbad += all.xb[k] != host_bf16(all.mixed[k]) || all.xh[k] != *reinterpret_cast<const uint16_t*>(&hh);
            }
        }
        // The f32 chunk path on the first kChunkRows rows with the BF16 stream values as f32 input.
        Inputs in32 = inputs[ci];
        if (in32.hasR)
            for (size_t k = 0; k < (size_t)kChunkRows * hc::kWidth; ++k) in32.R0[k] = host_bf(h.R[k]);
        const Out o32 = run(b, *c.m, c.src, emb_d, iota(kChunkRows), in32, {Path::chunk, kChunkRows});
        double worst = 0, wworst = 0;
        int fdiff = 0;
        for (int r = 0; r < kChunkRows; ++r) {
            std::vector<double> ref(o32.mixed.begin() + (size_t)r * hc::kHidden, o32.mixed.begin() + (size_t)(r + 1) * hc::kHidden);
            worst = std::max(worst, rms_rel(&all.mixed[(size_t)r * hc::kHidden], ref.data(), hc::kHidden));
            if (inj)
                for (int i = 0; i < 4; ++i) wworst = std::max(wworst, (double)std::fabs(all.w[r * 4 + i] - o32.w[r * 4 + i]));
            fdiff += !same_bits(&all.mixed[(size_t)r * hc::kHidden], &o32.mixed[(size_t)r * hc::kHidden], hc::kHidden) ||
                     (inj && !same_bits(&all.w[r * 4], &o32.w[r * 4], 4));
        }
        const bool exact = c.src != hc::Source::kFold;
        ck.check(bad == 0 && rbad == 0 && xbad == 0 && (exact ? fdiff == 0 : worst < 5e-2),
                 "%-5s prompt_r16: %d rows in one chunk vs shuffled in 128-row chunks (%d rows differ); R' vs host (%zu "
                 "differ); 16-bit rows vs RN of f32 (%zu differ); vs the f32 chunk path on %d rows: %d rows differ, mixed RMS "
                 "of the difference at most %.2e of the row RMS, w at most %.2e apart (%s)", c.name, kR16Rows, bad, rbad,
                 xbad, kChunkRows, fdiff, worst, wworst, exact ? "must be equal" : "bound 5e-2");
        // hc2 (hc.h Read::hc2, kHc2Levels: level 1 and kHc2Level, what the engine runs): the faster kernels of the R16
        // read, against the R16 read just checked (the exact form: its R' is the host's fold16, its embed and plain rows
        // are the f32 chunk path's). Bit for bit: a row's outputs do not depend on its chunk (one chunk vs shuffled in
        // 128-row chunks of 80 rows and in 64-row chunks of 7), R' equals the R16 read's (the same fold16), the 16-bit
        // rows are the RN rounding of the f32 rows. mixed and w within README "hc2"'s bounds of the R16 read (other
        // summation orders, approximate exp2 and reciprocal in the gates: 1e-3 of the row RMS and 1e-5; a scale one ulp
        // apart moves a few lo values across an f16 rounding step). Until 2026-12-22 level 3 was also compared bit for
        // bit with level 2 (the same arithmetic in slower kernels, removed).
        for (const int lv : kHc2Levels) {
            const Out16 a2 = run16(b16, *c.m, c.src, emb_d, h, iota(kR16Rows), kR16Rows, kR16Rows, lv);
            const int bad2 = differ16(run16(b16, *c.m, c.src, emb_d, h, sh, 80, 128, lv), kR16Rows, a2, sh, inj) +
                             differ16(run16(b16, *c.m, c.src, emb_d, h, sh, 7, 64, lv), kR16Rows, a2, sh, inj);
            size_t rbad2 = 0, xbad2 = 0;
            double worst2 = 0, wworst2 = 0;
            for (size_t k = 0; k < a2.R.size(); ++k) rbad2 += a2.R[k] != all.R[k];
            for (int r = 0; r < kR16Rows; ++r) {
                for (int d = 0; d < hc::kHidden; ++d) {
                    const size_t k = (size_t)r * hc::kHidden + d;
                    const __half hh = __float2half_rn(a2.mixed[k]);
                    xbad2 += a2.xb[k] != host_bf16(a2.mixed[k]) || a2.xh[k] != *reinterpret_cast<const uint16_t*>(&hh);
                }
                std::vector<double> ref(all.mixed.begin() + (size_t)r * hc::kHidden, all.mixed.begin() + (size_t)(r + 1) * hc::kHidden);
                worst2 = std::max(worst2, rms_rel(&a2.mixed[(size_t)r * hc::kHidden], ref.data(), hc::kHidden));
                if (inj)
                    for (int i = 0; i < 4; ++i) wworst2 = std::max(wworst2, (double)std::fabs(a2.w[r * 4 + i] - all.w[r * 4 + i]));
            }
            ck.check(bad2 == 0 && rbad2 == 0 && xbad2 == 0 && worst2 < 1e-3 && wworst2 < 1e-5,
                     "%-5s hc2=%d: %d rows in one chunk vs shuffled in 128-row and 64-row chunks (%d rows differ); R' vs the R16 read (%zu "
                     "differ); 16-bit rows vs RN of f32 (%zu differ); mixed vs the R16 read: RMS of the difference at most %.2e "
                     "of the row RMS (bound 1e-3), w at most %.2e apart (bound 1e-5)", c.name, lv, kR16Rows, bad2, rbad2, xbad2,
                     worst2, wworst2);
        }
    }
    // Virtual ids (hc.h, design vision 2.2): a read whose rows carry ids kVocab + k (k: a staged row of Read::emb_x,
    // device memory, in a shuffled order) must equal bit for bit the same read with those rows' content placed at
    // free ids of the embedding table; its text rows must equal the text-only read's, and staged rows that no id
    // points to change nothing. The M1 kernel (source1 in its epilogue), the window kernel and a 320-row chunk whose
    // virtual rows also cross the 256-row sub-chunk border.
    if (!nocheck) {
        const Inputs& in0 = inputs[0];
        const auto& frows = fx.get("embed.rows");
        std::vector<uint16_t> stg((size_t)kChunkRows * hc::kHidden);   // staged rows: other content than any text row
        for (int k = 0; k < kChunkRows; ++k)
            for (int i = 0; i < hc::kHidden; ++i)
                stg[(size_t)k * hc::kHidden + i] =
                    (uint16_t)(frows.as<uint16_t>()[(size_t)((k + 3) % W8) * hc::kHidden + (i * 7 + k) % hc::kHidden] ^ ((i + k) & 15));
        uint16_t* d_stg = fix::to_device(stg);
        Inputs virt = in0, real = in0;
        std::vector<char> is_virt(kChunkRows, 0);
        int32_t free_id = 1000;
        for (int r = 0; r < kChunkRows; ++r) {
            if (!(r % 3 == 1 || (r >= 240 && r < 280))) continue;
            is_virt[r] = 1;
            const int k = (r * 37 + 5) % kChunkRows;   // a permutation of the staged rows
            virt.ids[r] = hc::kVocab + k;
            while (std::find(in0.ids.begin(), in0.ids.end(), free_id) != in0.ids.end()) ++free_id;
            real.ids[r] = free_id;
            std::memcpy(emb_h + (size_t)free_id * hc::kHidden, &stg[(size_t)k * hc::kHidden], hc::kHidden * 2);
            ++free_id;
        }
        g_emb_x = d_stg;
        int bad = 0, xbad = 0, text_bad = 0, text_hook = 0, nvirt = 0, virt_same = 0;
        for (const Call call : {Call{Path::m1, W8}, Call{Path::window, W32, false, true}, Call{Path::chunk, kChunkRows}}) {
            if (call.path == Path::chunk && !chunks) continue;
            const int n = call.ncap;
            g_read_hook = hook_emb_x;
            const Out ov = run(b, mod_a0.m, hc::Source::kEmbed, emb_d, iota(n), virt, call);
            const Out ot = run(b, mod_a0.m, hc::Source::kEmbed, emb_d, iota(n), in0, call);   // text ids, staged rows set
            g_read_hook = nullptr;
            const Out orr = run(b, mod_a0.m, hc::Source::kEmbed, emb_d, iota(n), real, call);
            const Out o0 = run(b, mod_a0.m, hc::Source::kEmbed, emb_d, iota(n), in0, call);
            bad += differ(ov, n, orr, iota(n), true);
            xbad += ov.xb != orr.xb || ov.xh != orr.xh;
            text_hook += differ(ot, n, o0, iota(n), true) + (ot.xb != o0.xb || ot.xh != o0.xh);
            for (int j = 0; j < n; ++j) {
                const size_t m = (size_t)j * hc::kHidden, rr = (size_t)j * hc::kWidth;
                const bool same = same_bits(&ov.mixed[m], &o0.mixed[m], hc::kHidden) &&
                                  same_bits(&ov.R[rr], &o0.R[rr], hc::kWidth) && same_bits(&ov.w[j * 4], &o0.w[j * 4], 4);
                if (is_virt[j]) ++nvirt, virt_same += same;
                else text_bad += !same;
            }
        }
        g_read_hook = nullptr, g_emb_x = nullptr;
        CK(cudaFree(d_stg));
        ck.check(bad == 0 && xbad == 0 && text_bad == 0 && text_hook == 0 && virt_same == 0 && nvirt > 0,
                 "embed with virtual ids (M1 8, window 32, chunk 320 rows; %d rows virtual): rows that differ from the read "
                 "with the staged rows in the table: %d (16-bit rows: %d); its text rows that differ from the text-only "
                 "read: %d; text-only read with emb_x set: %d differ; virtual rows equal to the text read's (must differ): %d",
                 nvirt, bad, xbad, text_bad, text_hook, virt_same);
    }
    // nrows = 0: nothing is written, on every path.
    if (!nocheck) {
        int bad = 0;
        for (Call call : {Call{Path::m1, W8}, Call{Path::window, W32}, Call{Path::chunk, kChunkRows}}) {
            if (call.path == Path::chunk && !chunks) continue;
            std::vector<float> marker((size_t)b.cap * hc::kHidden, 1234.5f);
            CK(cudaMemcpy(b.yx, marker.data(), marker.size() * 4, cudaMemcpyHostToDevice));
            std::vector<float> rmark = fix::to_host(b.R, (size_t)b.cap * hc::kWidth);
            const int zero = 0;
            CK(cudaMemcpy(b.nrows, &zero, 4, cudaMemcpyHostToDevice));
            hc::Read rd{};
            rd.m = mod_m5.m, rd.src = hc::Source::kFold, rd.R = b.R, rd.y = b.yx, rd.w_in = b.w, rd.mixed = b.yx;
            rd.w_out = b.w, rd.nrows = b.nrows, rd.work = b.work;
            if (call.path == Path::m1) CK(hc::read_m1(rd, nullptr, true));
            if (call.path == Path::window) CK(hc::window_kernel_launch(rd, call.ncap, nullptr, true));
            if (call.path == Path::chunk) {
                rd.work = b.cwork;
                CK(hc::read_chunk(rd, call.ncap, nullptr, true));
            }
            CK(cudaDeviceSynchronize());
            bad += !same_bits(fix::to_host(b.yx, marker.size()).data(), marker.data(), marker.size());
            bad += !same_bits(fix::to_host(b.R, rmark.size()).data(), rmark.data(), rmark.size());
        }
        ck.check(bad == 0, "nrows = 0 writes nothing (M1, window, chunk)");
    }
    if (ck.failed) {
        std::printf("%d checks, %d failed\n", ck.run, ck.failed);
        return 1;
    }

    // ---- Speed: chains of reads over 16 module copies (135 MB, far past the 24 MiB L2), in one graph. ----------
    const int kCopies = 16, kChain = quick ? 32 : 96;
    const size_t mod_bytes = 16384 + 2 * 4194304 + 65536;   // 8,470,528 per copy (the buffers keep their size)
    const size_t read_b = hc::read_bytes(mod_m5.m);         // bytes one read takes: 8,470,528 or E4M3 4,375,552
    uint8_t* pool = nullptr;
    CK(cudaMalloc(&pool, kCopies * mod_bytes));
    std::vector<hc::Module> mods(kCopies);
    const DevModule* src4[4] = {&mod_a0, &mod_m5, &mod_m0, &mod_m5};
    for (int k = 0; k < kCopies; ++k) {
        uint8_t* p = pool + k * mod_bytes;
        const hc::Module& s = src4[k % 4]->m;
        CK(cudaMemcpy(p, s.norm, 16384, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(p + 16384, s.down, 4194304, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(p + 16384 + 4194304, s.up, 4194304, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(p + 16384 + 2 * 4194304, s.inject, 65536, cudaMemcpyDeviceToDevice));
        mods[k] = {reinterpret_cast<const uint16_t*>(p), reinterpret_cast<const uint16_t*>(p + 16384),
                   reinterpret_cast<const uint16_t*>(p + 16384 + 4194304),
                   reinterpret_cast<const uint16_t*>(p + 16384 + 2 * 4194304), s.fmt};
    }
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::printf("speed (%s): %d reads per graph, %zu B per read, byte model at 280 GB/s: %.2f us per read\n",
                e4 ? "E4M3" : "BF16", kChain, read_b, read_b / 280e3);
    struct Speed {
        Path path;
        int rows;
        bool pdl;
    };
    const Speed speeds[] = {{Path::m1, 1, true},     {Path::m1, 4, true},      {Path::m1, 8, true},
                            {Path::window, 1, true}, {Path::window, 8, true}, {Path::window, 16, true}, {Path::window, 32, true},
                            {Path::window, 1, false}, {Path::window, 32, false}};
    for (const Speed& sp : speeds) {
        if (cspeed || embspeed) break;
        run(b, mod_m5.m, hc::Source::kFold, emb_d, iota(sp.rows), inputs[1], {Path::m1, W8});   // sets nrows, inputs
        cudaGraph_t gr;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < kChain; ++i) {
            hc::Read rd{};
            rd.m = mods[i % kCopies], rd.src = hc::Source::kFold, rd.R = b.R, rd.y = b.yx, rd.w_in = b.w;
            rd.mixed = b.yx, rd.w_out = b.w, rd.nrows = b.nrows, rd.work = b.work;
            if (sp.path == Path::m1) CK(hc::read_m1(rd, st, sp.pdl));
            else CK(hc::window_kernel_launch(rd, sp.rows, st, sp.pdl));
        }
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        auto t = fix::time_ms([&] { CK(cudaGraphLaunch(ge, st)); }, 10, st);
        const double us = t.first * 1e3 / kChain, um = t.second * 1e3 / kChain;
        std::printf("RESULT hc %-6s rows %2d  %-5s  best %6.2f us  median %6.2f us per read  %5.1f GB/s (best)\n",
                    sp.path == Path::m1 ? "M1" : "window", sp.rows, sp.pdl ? "PDL" : "graph", us, um, read_b / us / 1e3);
        if (std::getenv("HC_WTIME") && sp.path == Path::window) {   // phase stamps of the graph's last read (HC_WIN_TIMER)
            std::vector<uint64_t> ts((size_t)hc::kCtas * 16);
            CK(cudaMemcpy(ts.data(), static_cast<uint8_t*>(b.work) + hc::detail::window_timer_offset(), ts.size() * 8,
                          cudaMemcpyDeviceToHost));
            uint64_t t1 = ~0ull;
            for (int c = 0; c < hc::kCtas; ++c) t1 = std::min(t1, ts[c * 16 + 1]);
            std::printf("  stamps (us from the first CTA past its PDL wait): median / max over CTAs\n ");
            for (int i = 0; i < 16; ++i) {
                std::vector<double> v;
                for (int c = 0; c < hc::kCtas; ++c) v.push_back(((double)(int64_t)(ts[c * 16 + i] - t1)) * 1e-3);
                std::sort(v.begin(), v.end());
                std::printf(" %d:%.1f/%.1f", i, v[v.size() / 2], v.back());
            }
            std::printf("\n");
        }
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(gr));
    }
    // Layer 0's attention read (Source::kEmbed, the embedding rows from the mapped table): the M1 kernel at 1 and 8
    // rows, the window kernel at 32, a 4,096-row chunk; graphs of 32 reads (chunk: 4), best and median per read.
    if (embspeed) {
        const int kRows = 4096;
        std::vector<int32_t> hid(kRows);
        const auto& frows = fx.get("embed.rows");
        for (int r = 0; r < kRows; ++r) {
            hid[r] = (int32_t)(((int64_t)r * 7919 + 13) % hc::kVocab);
            std::memcpy(emb_h + (size_t)hid[r] * hc::kHidden, frows.as<uint16_t>() + (size_t)(r % W8) * hc::kHidden, hc::kHidden * 2);
        }
        int32_t* ids = fix::to_device(hid);
        float *R, *yx, *w;
        int32_t* nr;
        void* cw;
        CK(cudaMalloc(&R, (size_t)kRows * hc::kWidth * 4));
        CK(cudaMalloc(&yx, (size_t)kRows * hc::kHidden * 4));
        CK(cudaMalloc(&w, (size_t)kRows * 16));
        CK(cudaMalloc(&nr, 4));
        CK(cudaMalloc(&cw, hc::chunk_workspace_bytes(kRows)));
        struct Emb {
            Path path;
            int rows;
        };
        uint16_t* stg = nullptr;   // staged rows the text ids never read: the chunk graphs' form (Read::emb_x set)
        CK(cudaMalloc(&stg, (size_t)kRows * hc::kHidden * 2));
        CK(cudaMemset(stg, 0, (size_t)kRows * hc::kHidden * 2));
        g_emb_x = stg;
        for (const bool hook : {false, true})
        for (const Emb& e : {Emb{Path::m1, 1}, Emb{Path::m1, 8}, Emb{Path::window, 32}, Emb{Path::chunk, kRows}}) {
            g_read_hook = hook ? hook_emb_x : nullptr;
            CK(cudaMemcpy(nr, &e.rows, 4, cudaMemcpyHostToDevice));
            const int reads = e.path == Path::chunk ? 4 : 32;
            cudaGraph_t gr;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            for (int i = 0; i < reads; ++i) {
                hc::Read rd{};
                rd.m = mods[i % kCopies], rd.src = hc::Source::kEmbed, rd.R = R, rd.y = yx, rd.w_in = w;
                rd.emb = emb_d, rd.ids = ids, rd.ids_stride = 1;
                rd.mixed = yx, rd.w_out = w, rd.nrows = nr, rd.work = e.path == Path::chunk ? cw : b.work;
                if (g_read_hook) g_read_hook(rd);
                if (e.path == Path::m1) CK(hc::read_m1(rd, st, true));
                else if (e.path == Path::window) CK(hc::window_kernel_launch(rd, e.rows, st, true));
                else CK(hc::read_chunk(rd, e.rows, st, true));
            }
            CK(cudaStreamEndCapture(st, &gr));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            auto t = fix::time_ms([&] { CK(cudaGraphLaunch(ge, st)); }, e.path == Path::chunk ? 9 : 21, st);
            std::printf("RESULT hc embed %-6s rows %4d  %s  best %8.2f us  median %8.2f us per read\n",
                        e.path == Path::m1 ? "M1" : e.path == Path::window ? "window" : "chunk", e.rows,
                        g_read_hook ? "(emb_x)" : "       ", t.first * 1e3 / reads, t.second * 1e3 / reads);
            CK(cudaGraphExecDestroy(ge));
            CK(cudaGraphDestroy(gr));
        }
        g_read_hook = nullptr, g_emb_x = nullptr;
        CK(cudaFree(stg));
        CK(cudaFree(ids));
        CK(cudaFree(R));
        CK(cudaFree(yx));
        CK(cudaFree(w));
        CK(cudaFree(nr));
        CK(cudaFree(cw));
    }
    // Prompt chunks: 4,096 rows of the fold case (the test rows repeated), one module per read, several reads.
    if (chunks && !embspeed) {
        const int kRows = cs_rows;
        float *R, *yx, *w;
        int32_t* nr;
        void* cw;
        CK(cudaMalloc(&R, (size_t)kRows * hc::kWidth * 4));
        CK(cudaMalloc(&yx, (size_t)kRows * hc::kHidden * 4));
        CK(cudaMalloc(&w, (size_t)kRows * 16));
        CK(cudaMalloc(&nr, 4));
        CK(cudaMalloc(&cw, hc::chunk_workspace_bytes(kRows)));
        // r16: BF16 streams (the f32 rows rounded) and the engine's outputs, bf16 + f16 rows without f32 rows
        uint16_t *R16 = nullptr, *xb = nullptr, *xh = nullptr;
        std::vector<uint16_t> r16h;
        if (r16) {
            CK(cudaMalloc(&R16, (size_t)kRows * hc::kWidth * 2));
            CK(cudaMalloc(&xb, (size_t)kRows * hc::kHidden * 2));
            CK(cudaMalloc(&xh, (size_t)kRows * hc::kHidden * 2));
            const std::vector<float> rf = fix::to_host(b.R, (size_t)b.cap * hc::kWidth);
            r16h.resize(rf.size());
            for (size_t k = 0; k < rf.size(); ++k) r16h[k] = host_bf16(rf[k]);
        }
        for (int r0 = 0; r0 < kRows; r0 += b.cap) {
            const int n = std::min(b.cap, kRows - r0);
            CK(cudaMemcpy(R + (size_t)r0 * hc::kWidth, b.R, (size_t)n * hc::kWidth * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(yx + (size_t)r0 * hc::kHidden, b.yx, (size_t)n * hc::kHidden * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(w + (size_t)r0 * 4, b.w, (size_t)n * 16, cudaMemcpyDeviceToDevice));
            if (r16) CK(cudaMemcpy(R16 + (size_t)r0 * hc::kWidth, r16h.data(), (size_t)n * hc::kWidth * 2, cudaMemcpyHostToDevice));
        }
        CK(cudaMemcpy(nr, &kRows, 4, cudaMemcpyHostToDevice));
        const int kReads = 4;
        // ab=N (with r16): the hc2 = N read too (Read::hc2), timed in turn with the R16 read (A B B A, several rounds: the
        // GPU's clock moves with heat and with the other jobs of the day)
        std::vector<int> variants{r16 ? hc2_a : 0};
        if (r16 && hc2_b >= 0) variants.push_back(hc2_b);
        for (const bool pdl : {true, false}) {
            if (pdl && plain) continue;   // plain: only the graph without PDL (per-kernel times in Nsight Systems)
            std::vector<cudaGraph_t> gr(variants.size());
            std::vector<cudaGraphExec_t> ge(variants.size());
            for (size_t v = 0; v < variants.size(); ++v) {
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                for (int i = 0; i < kReads; ++i) {
                    hc::Read rd{};
                    rd.m = mods[i % kCopies], rd.src = hc::Source::kFold, rd.R = R, rd.y = yx, rd.w_in = w;
                    rd.mixed = yx, rd.w_out = w, rd.nrows = nr, rd.work = cw;
                    if (r16) rd.R = nullptr, rd.R16 = R16, rd.mixed = nullptr, rd.mixed_bf16 = xb, rd.mixed_f16 = xh;
                    rd.hc2 = variants[v];
                    CK(hc::read_chunk(rd, kRows, st, pdl));
                }
                CK(cudaStreamEndCapture(st, &gr[v]));
                CK(cudaGraphInstantiate(&ge[v], gr[v], 0));
            }
            std::vector<std::vector<double>> best(variants.size()), med(variants.size());
            const int rounds = variants.size() > 1 ? 4 : 1;
            for (int rnd = 0; rnd < rounds; ++rnd)
                for (int k = 0; k < (variants.size() > 1 ? 4 : 1); ++k) {
                    const size_t v = variants.size() > 1 ? (size_t)((k == 1 || k == 2) ? 1 : 0) : 0;
                    auto t = fix::time_ms([&] { CK(cudaGraphLaunch(ge[v], st)); }, variants.size() > 1 ? 3 : 5, st);
                    best[v].push_back(t.first * 1e3 / kReads), med[v].push_back(t.second * 1e3 / kReads);
                }
            std::vector<double> m(variants.size());
            for (size_t v = 0; v < variants.size(); ++v) {
                std::sort(best[v].begin(), best[v].end());
                std::sort(med[v].begin(), med[v].end());
                const double us = best[v].front();
                m[v] = med[v][med[v].size() / 2];
                std::printf("RESULT hc chunk%s%s rows %d  %-5s  best %8.1f us per read (%.3f us per row)  median %8.1f us\n",
                            r16 ? " r16" : "", variants[v] ? (" hc2=" + std::to_string(variants[v])).c_str() : "", kRows,
                            pdl ? "PDL" : "graph", us, us / kRows, m[v]);
            }
            if (variants.size() > 1)
                std::printf("RESULT hc chunk hc2=%d / hc2=%d  %-5s  median %.3f  best %.3f\n", variants[1], variants[0],
                            pdl ? "PDL" : "graph", m[1] / m[0], best[1].front() / best[0].front());
            // HC_CTIME=1 with a build that defines HC_CHUNK_TIMER (chunk.cu): where thread 0 of the CTAs spends its time
            if (std::getenv("HC_CTIME") && hc::detail::chunk_timer_offset())
                for (size_t v = 0; v < variants.size(); ++v) {
                    uint8_t* tp = static_cast<uint8_t*>(cw) + hc::detail::chunk_timer_offset();
                    CK(cudaMemset(tp, 0, 4 * 16 * 8));
                    CK(cudaGraphLaunch(ge[v], st));
                    CK(cudaStreamSynchronize(st));
                    std::vector<uint64_t> ts(4 * 16);
                    CK(cudaMemcpy(ts.data(), tp, ts.size() * 8, cudaMemcpyDeviceToHost));
                    static const char* kn[4] = {"prep", "down", "lo", "up"};
                    const double subs = (double)kReads * ((kRows + 255) / 256);
                    for (int k = 0; k < 4; ++k) {
                        const double n = (double)ts[k * 16 + 15];
                        double sum = 0;
                        std::printf("  CTIME hc2=%d %-4s %5.1f CTAs per sub-chunk, us per CTA by phase:", variants[v], kn[k], n / subs);
                        for (int i = 0; i < 12; ++i) {
                            if (ts[k * 16 + i]) std::printf(" %d:%.2f", i, ts[k * 16 + i] * 1e-3 / n);
                            sum += ts[k * 16 + i] * 1e-3 / n;
                        }
                        std::printf("  sum %.2f\n", sum);
                    }
                }
            for (size_t v = 0; v < variants.size(); ++v) {
                CK(cudaGraphExecDestroy(ge[v]));
                CK(cudaGraphDestroy(gr[v]));
            }
        }
        if (r16) {
            CK(cudaFree(R16));
            CK(cudaFree(xb));
            CK(cudaFree(xh));
        }
        CK(cudaFree(R));
        CK(cudaFree(yx));
        CK(cudaFree(w));
        CK(cudaFree(nr));
        CK(cudaFree(cw));
    }
    CK(cudaGetLastError());
    std::printf("%d checks, %d failed\n", ck.run, ck.failed);
    return ck.failed ? 1 : 0;
}
