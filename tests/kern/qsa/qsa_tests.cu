// kern_qsa_tests - proves the QSA kernels (src/kern/qsa) before timing them: against the numpy values of spec 03 4.14
// (fixture.bin), against float64 references and exact CPU twins at contexts of 1 to 100,000 tokens with real norm
// weights and projections built from real layers, with planted ties; checks that every window row and the commit
// are bit-identical to the same rows run one at a time; then times one layer (us per layer, N = 1 and 8 rows).
//
// Prompt chunks (prompt()): sampled rows of chunks up to 4,096 rows against float64 and against the same rows run
// alone; timed per chunk.
//
// Three-axis positions and the slot delta (rope3; spec 16, design vision 3.2): prep against a host twin of its
// arithmetic with the axes per frequency (bits), slot deltas on the window path, and the table with t = h = w or with
// the flag 0 against today's path (bits). dump / cmpdump: every output of a fixed window and prompt chunk, written by
// one build and compared byte for byte by another; tprep: prep's time per layer (A B across builds).
//
// usage: kern_qsa_tests [check|prompt|prompt16|rope3|time [ctx]|tprompt [ctx [tile]]|tsel [ctx ...]|tprep|dump <file>|
//        cmpdump <file>|all]
//        (default all; exit 1 on any mismatch)
#include "src/kern/qsa/qsa.h"
#include "src/kern/prod/w17_fp4.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <climits>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace fp4;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace {

int g_fail = 0;
// The KV format under test: int8 pages (qsa.h kv8) when NIBBLER_STAGE2 lists kv8, as the engine reads it.
bool g_kv8 = false;
// prompt16: prompt chunks with Layer::a16 (kv8 rows that select in the A16 form). Their u is checked against
// float64 within g_u_bound instead of bit for bit against the single rows.
bool g_a16 = false;
// u against float64, relative to the row's largest |u|: 1e-4 for the exact forms (q and P as hi + lo); A16 rounds q
// and P once to bf16 (2^-9 relative each), so 2^-7 (two bf16 half-ulps per operand plus the f32 softmax)
double g_u_bound = 1e-4;

void check(bool ok, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::printf("CHECK %-4s ", ok ? "ok" : "FAIL");
    std::vprintf(fmt, ap);
    std::printf("\n");
    std::fflush(stdout);
    va_end(ap);
    if (!ok) ++g_fail;
}

// ---- fixture.bin (make_fixture.py) ----------------------------------------------------------------------------
struct Arr {
    int dtype = 0;
    std::vector<int> dims;
    std::vector<uint8_t> data;
    template <class T>
    const T* p() const { return reinterpret_cast<const T*>(data.data()); }
};

std::map<std::string, Arr> load_fixture(const char* path) {
    std::map<std::string, Arr> m;
    FILE* f = std::fopen(path, "rb");
    if (!f) {
        std::fprintf(stderr, "cannot open %s (run make_fixture.py)\n", path);
        std::exit(1);
    }
    char magic[4];
    uint32_t n = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "QSAF", 4) || std::fread(&n, 4, 1, f) != 1) std::exit(1);
    for (uint32_t i = 0; i < n; ++i) {
        char name[49] = {};
        uint32_t h[6];
        if (std::fread(name, 1, 48, f) != 48 || std::fread(h, 4, 6, f) != 6) std::exit(1);
        Arr a;
        a.dtype = (int)h[0];
        size_t count = 1;
        for (uint32_t d = 0; d < h[1]; ++d) a.dims.push_back((int)h[2 + d]), count *= h[2 + d];
        a.data.resize(count * (a.dtype == 0 ? 4 : a.dtype == 1 ? 2 : 8));
        if (std::fread(a.data.data(), 1, a.data.size(), f) != a.data.size()) std::exit(1);
        m[name] = std::move(a);
    }
    std::fclose(f);
    return m;
}

// ---- numbers ------------------------------------------------------------------------------------------------------
float bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f2bf(float f) {   // round to nearest even (finite values)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
uint16_t f2h(float f) {   // IEEE half, round to nearest even
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u, ax = x & 0x7FFFFFFFu;
    if (ax >= 0x7F800000u) return (uint16_t)(sign | (ax > 0x7F800000u ? 0x7E00u : 0x7C00u));
    if (ax >= 0x477FF000u) return (uint16_t)(sign | 0x7C00u);   // >= 65520: infinity
    if (ax <= 0x33000000u) return (uint16_t)sign;                // <= 2^-25: zero (the tie goes to even 0)
    const int e = (int)(ax >> 23);
    const uint32_t m = (ax & 0x7FFFFFu) | 0x800000u;
    uint32_t r, rem, half;
    if (e < 113) {   // subnormal half: m 2^(e - 126) units of 2^-24
        const int sh = 126 - e;
        r = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
    } else {
        r = ((uint32_t)(e - 112) << 10) | ((m >> 13) & 0x3FFu), rem = m & 0x1FFFu, half = 0x1000u;
    }
    if (rem > half || (rem == half && (r & 1u))) ++r;
    return (uint16_t)(sign | r);
}
uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

constexpr uint32_t kInvFreqBits[32] = {
    0x3f800000, 0x3f1ab32b, 0x3ebaf81a, 0x3e61f836, 0x3e088d77, 0x3da50957, 0x3d47763f, 0x3cf11176,
    0x3c91ad39, 0x3c301052, 0x3bd4ca14, 0x3b80967d, 0x3b1b690d, 0x3abbd3ec, 0x3a6301e2, 0x3a092e02,
    0x39a5cb5f, 0x394860c1, 0x38f22ce3, 0x3892587f, 0x3830df51, 0x37d5c442, 0x37812dac, 0x371c1fc4,
    0x36bcb0c1, 0x36640cc6, 0x3609cf4b, 0x35a68e4c, 0x35494c56, 0x34f3499c, 0x3493048e, 0x3431af44};

// kv8 twin (qsa.h): the exponent and codes of a group, and the value code 2^e.
int kv8_exp_host(float a) {
    int e0 = 0;
    if (a > 0.f) e0 = std::ilogb(a);
    if (!(a > 0.f) || e0 - 6 < -100) return -100;
    int e = e0 - 6;
    if (a > std::ldexp(127.f, e)) ++e;
    return e;
}
// A row of 256 f32 values as kv8 values (groups of qsa::kKv8Group), RN even.
void kv8_row_host(const float* x, float* out) {
    for (int g = 0; g < 256; g += qsa::kKv8Group) {
        float a = 0.f;
        for (int i = g; i < g + qsa::kKv8Group; ++i) a = std::max(a, std::fabs(x[i]));
        const int e = kv8_exp_host(a);
        for (int i = g; i < g + qsa::kKv8Group; ++i) out[i] = std::ldexp((float)(int)std::nearbyint(std::ldexp(x[i], -e)), e);   // a zero code is +0
    }
}

// Bound of |kv8 value - x| for a cell of f64 values x (the kernels' K differs from x by ~1e-7 relative first): half a
// step of the group's scale, at most amax / 127, plus slack.
double kv8_tol(const double* x) {
    double a = 0;
    for (int d = 0; d < 256; ++d) a = std::max(a, std::fabs(x[d]));
    return a / 127.0 + 1e-6 * a + 1e-12;
}

// ---- token generator: projections of token t = sum_b coef(seed, t, b) * basis[b], an FMA chain in b order, the same
// on GPU and CPU. The basis rows are 32 random inputs through the real layer's q/k/v/index projections (fixture).
constexpr int kNB = 32, kProj = qsa::kQg + 2 * qsa::kKv + qsa::kIk;   // 9,856: q | k | v | ik
constexpr int kOffK = qsa::kQg, kOffV = kOffK + qsa::kKv, kOffIk = kOffV + qsa::kKv;

__host__ __device__ inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
}
__host__ __device__ inline float coef(uint64_t seed, int t, int b) {
    const uint64_t h = mix64(seed * 0x9E3779B97F4A7C15ull + (uint64_t)t * kNB + (uint64_t)b);
    const float u = (float)(uint32_t)(h >> 40) * (1.0f / 16777216.0f);   // exact: 24 bits
    const float c = u * 2.0f - 1.0f;                                       // exact
    return c * 0.30618622f;   // input RMS about 1 (32 terms of variance 1/3 * 0.0937)
}

__global__ void gen_kernel(const float* basis, uint64_t seed, int pos0, int col0, int ncols, float* out, int ld) {
    __shared__ float c[kNB];
    const int r = blockIdx.x;
    if (threadIdx.x < kNB) c[threadIdx.x] = coef(seed, pos0 + r, threadIdx.x);
    __syncthreads();
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) {
        float acc = 0.f;
        for (int b = 0; b < kNB; ++b) acc = __fmaf_rn(c[b], basis[(size_t)b * kProj + col0 + i], acc);
        out[(size_t)r * ld + i] = acc;
    }
}

struct LayerData {   // fixture data of one real layer
    std::vector<float> basis;   // [32][9856]
    std::vector<uint16_t> norm[4];
    float* d_basis = nullptr;
    uint16_t* d_norm[4] = {};
};

void gen_host(const LayerData& D, uint64_t seed, int t, int col0, int ncols, float* out) {
    float c[kNB];
    for (int b = 0; b < kNB; ++b) c[b] = coef(seed, t, b);
    for (int i = 0; i < ncols; ++i) {
        float acc = 0.f;
        for (int b = 0; b < kNB; ++b) acc = std::fmaf(c[b], D.basis[(size_t)b * kProj + col0 + i], acc);
        out[i] = acc;
    }
}

// ---- float64 reference of spec 03 4.1-4.11 (angles as the engine defines them: float32 angle) ------------------
void rope_ref(int p, double* c, double* s) {
    for (int i = 0; i < 32; ++i) {
        float inv;
        std::memcpy(&inv, &kInvFreqBits[i], 4);
        const float ang = (float)p * inv;
        c[i] = std::cos((double)ang);
        s[i] = std::sin((double)ang);
    }
}
void norm_rot_ref(const float* x, int n, const uint16_t* w, int p, double* out) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    const double inv = 1.0 / std::sqrt(ss / n + 1e-6);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * (1.0 + bf2f(w[i]));
    double c[32], s[32];
    rope_ref(p, c, s);
    for (int i = 0; i < 32; ++i) {
        const double a = out[i], b = out[i + 32];
        out[i] = a * c[i] - b * s[i];
        out[i + 32] = b * c[i] + a * s[i];
    }
}

struct TokRef {
    std::vector<float> proj;   // f32 projections (the kernels' input)
    double q[16][256], k[2][256], iq[4][128];
};
void token_ref(const LayerData& D, const float* proj, int p, TokRef& t) {
    t.proj.assign(proj, proj + kProj);
    for (int h = 0; h < 16; ++h) norm_rot_ref(proj + 512 * h, 256, D.norm[0].data(), p, t.q[h]);
    for (int j = 0; j < 2; ++j) norm_rot_ref(proj + kOffK + 256 * j, 256, D.norm[1].data(), p, t.k[j]);
    for (int h = 0; h < 4; ++h) norm_rot_ref(proj + kOffIk + 128 * h, 128, D.norm[2].data(), p, t.iq[h]);
}
void group_key_ref(const LayerData& D, const float* r0, const float* r1, const float* r2, const float* r3, int g,
                   double* out) {
    double md[128], ss = 0;
    for (int i = 0; i < 128; ++i) md[i] = ((double)r0[i] + r1[i] + r2[i] + r3[i]) / 4.0, ss += md[i] * md[i];
    const double inv = 1.0 / std::sqrt(ss / 128 + 1e-6);
    for (int i = 0; i < 128; ++i) out[i] = md[i] * inv * (1.0 + bf2f(D.norm[3][i]));
    double c[32], s[32];
    rope_ref(4 * g, c, s);
    for (int i = 0; i < 32; ++i) {
        const double a = out[i], b = out[i + 32];
        out[i] = a * c[i] - b * s[i];
        out[i + 32] = b * c[i] + a * s[i];
    }
}

// The kernel's score arithmetic on the CPU: per lane 4 products as an FMA chain, butterfly 16, 8, 4, 2, 1, ReLU, heads
// summed in order. Must equal the GPU bit for bit.
float score_twin(const float* iq /*[4][128]*/, const float* kg) {
    float hs[4];
    for (int h = 0; h < 4; ++h) {
        float p[32];
        for (int l = 0; l < 32; ++l) {
            float a = iq[h * 128 + 4 * l] * kg[4 * l];
            a = std::fmaf(iq[h * 128 + 4 * l + 1], kg[4 * l + 1], a);
            a = std::fmaf(iq[h * 128 + 4 * l + 2], kg[4 * l + 2], a);
            p[l] = std::fmaf(iq[h * 128 + 4 * l + 3], kg[4 * l + 3], a);
        }
        for (int o = 16; o > 0; o >>= 1) {
            float q[32];
            for (int l = 0; l < 32; ++l) q[l] = p[l] + p[l ^ o];
            std::memcpy(p, q, sizeof p);
        }
        hs[h] = p[0] > 0.f ? p[0] : 0.f;
    }
    return ((hs[0] + hs[1]) + hs[2]) + hs[3];
}

// Stands in for accept: lets its dependents start at once, waits, then writes keep of every slot (~1 ms later). A commit
// launched after it with PDL that read keep before its wait would see the old value.
__global__ void late_keep_kernel(qsa::Slot* slots, int n, int keep) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const long long t0 = clock64();
    while (clock64() - t0 < 2000000) {
    }
    if (threadIdx.x < n) slots[threadIdx.x].keep = keep < slots[threadIdx.x].nrows ? keep : slots[threadIdx.x].nrows;
}

// ---- GPU state ----------------------------------------------------------------------------------------------------
// Window rows: 32, as the engine's windows; tdecode 128, as its wide copy rounds (several passes of bound16)
int g_rows_cap = 32;
constexpr int kMaxSlots = 8, kMaxStates = 8;
constexpr int kHistRows = 4094;   // history batches not a multiple of 4: groups straddle them
// Pool pages (= page table stride) and the score scratch stride: tprompt beyond 131,072 positions raises them (main).
int g_pool_pages = 520, g_ld_scores = 32768;
// tdecode (Key16): the pool gets the f16 copy of the group keys (block g_pool_pages: the leaves'), every Layer of the
// test writes it (prep), and a leaf_kv buffer for the draft tree's leaves
bool g_key16 = false;
constexpr int kHistCols = 2 * qsa::kKv + qsa::kIk;    // k | v | ik

struct Gpu {
    uint8_t* pool = nullptr;
    int32_t* pages = nullptr;
    std::vector<int32_t> h_pages = std::vector<int32_t>((size_t)kMaxStates * g_pool_pages, -1);
    std::vector<int> free_pages;
    float* tail = nullptr;
    float *proj = nullptr, *hist = nullptr;
    float *qn = nullptr, *iq = nullptr, *scores = nullptr, *part_o = nullptr, *part_ml = nullptr, *rwin = nullptr,
          *out = nullptr, *rwin_hist = nullptr;
    int32_t* sel = nullptr;
    uint32_t* hist_d = nullptr;
    qsa::Slot* slots = nullptr;
    qsa::Slot* slots_hist = nullptr;
    uint8_t* ikey16 = nullptr;     // Key16 copy (g_key16), (g_pool_pages + 1) blocks
    uint8_t* leaf_kv = nullptr;  // [10][kLeafKvBytes] (g_key16)
    cudaStream_t s = nullptr;
    LayerData* data[2] = {};
    std::mt19937 rng{12345};

    void init(LayerData* L3, LayerData* L23) {
        data[0] = L3, data[1] = L23;
        CK(cudaMalloc(&pool, (size_t)g_pool_pages * qsa::page_bytes(g_kv8)));
        CK(cudaMalloc(&pages, h_pages.size() * 4));
        CK(cudaMalloc(&tail, (size_t)kMaxStates * qsa::kTailFloats * 4));
        CK(cudaMalloc(&proj, (size_t)g_rows_cap * kProj * 4));
        CK(cudaMalloc(&hist, (size_t)kHistRows * kHistCols * 4));
        CK(cudaMalloc(&qn, qsa::scratch_qn(g_rows_cap) * 4));
        CK(cudaMalloc(&iq, qsa::scratch_iq(g_rows_cap) * 4));
        CK(cudaMalloc(&scores, (size_t)g_rows_cap * g_ld_scores * 4));
        CK(cudaMalloc(&sel, (size_t)g_rows_cap * qsa::kBudget * 4));
        CK(cudaMalloc(&hist_d, qsa::scratch_hist(kHistRows) * 4));
        CK(cudaMalloc(&part_o, qsa::scratch_part_o(g_rows_cap) * 4));
        CK(cudaMalloc(&part_ml, qsa::scratch_part_ml(g_rows_cap) * 4));
        CK(cudaMalloc(&rwin, (size_t)qsa::kLayers * qsa::scratch_rwin(g_rows_cap) * 4));
        CK(cudaMalloc(&rwin_hist, (size_t)qsa::kLayers * qsa::scratch_rwin(kHistRows) * 4));
        CK(cudaMalloc(&out, (size_t)g_rows_cap * qsa::kOut * 4));
        CK(cudaMalloc(&slots, kMaxSlots * sizeof(qsa::Slot)));
        CK(cudaMalloc(&slots_hist, sizeof(qsa::Slot)));
        CK(cudaStreamCreate(&s));   // blocking: orders the plain cudaMemcpy calls of the test with the kernels
        CK(cudaMemset(scores, 0xFF, (size_t)g_rows_cap * g_ld_scores * 4));
        if (g_key16) {
            CK(cudaMalloc(&ikey16, (size_t)(g_pool_pages + 1) * qsa::kK16Page));
            CK(cudaMalloc(&leaf_kv, (size_t)qsa::kLayers * qsa::kLeafKvBytes));
        }
        reset();
    }
    // Forget all states; pages are handed out again in a fresh random order (the kernels must follow the table).
    void reset() {
        free_pages.resize(g_pool_pages);
        std::iota(free_pages.begin(), free_pages.end(), 0);
        std::shuffle(free_pages.begin(), free_pages.end(), rng);
        std::fill(h_pages.begin(), h_pages.end(), -1);
        CK(cudaMemset(tail, 0, (size_t)kMaxStates * qsa::kTailFloats * 4));
    }
    void assign(int state, int ntokens) {
        const int np = (ntokens + qsa::kPageTokens - 1) / qsa::kPageTokens;
        if (np > (int)free_pages.size()) {
            std::fprintf(stderr, "pool too small\n");
            std::exit(1);
        }
        for (int i = 0; i < np; ++i) {
            h_pages[(size_t)state * g_pool_pages + i] = free_pages.back();
            free_pages.pop_back();
        }
        CK(cudaMemcpy(pages, h_pages.data(), h_pages.size() * 4, cudaMemcpyHostToDevice));
    }
    static uint64_t seed(int seq, int layer) { return (uint64_t)seq * 1000 + layer; }
    const LayerData& data_of(int layer) const { return *data[layer & 1]; }

    qsa::Layer layer(int l, int budget) const {
        qsa::Layer L{};
        L.layer = l;
        L.budget = budget;
        L.keep_cand_list = true;
        const LayerData& D = data_of(l);
        L.w = {D.d_norm[0], D.d_norm[1], D.d_norm[2], D.d_norm[3]};
        L.q = proj, L.ld_q = kProj;
        L.k = proj + kOffK, L.ld_k = kProj;
        L.v = proj + kOffV, L.ld_v = kProj;
        L.ik = proj + kOffIk, L.ld_ik = kProj;
        L.pool = pool, L.pages = pages, L.ld_pages = g_pool_pages, L.tail = tail;
        L.qn = qn, L.iq = iq, L.scores = scores, L.ld_scores = g_ld_scores, L.sel = sel, L.hist = hist_d;
        L.part_o = part_o, L.part_ml = part_ml;
        L.rwin = rwin + (size_t)l * qsa::scratch_rwin(g_rows_cap);
        L.out = out, L.ld_out = qsa::kOut;
        L.slots = slots, L.max_slots = kMaxSlots;
        L.kv8 = g_kv8;
        if (ikey16) L.ikey16 = ikey16, L.ikey16_leaf = g_pool_pages, L.leaf_kv = leaf_kv + (size_t)l * qsa::kLeafKvBytes;
        return L;
    }
    qsa::Commit commit_args(const qsa::Slot* sl, int max_slots, const float* rw, size_t stride) const {
        qsa::Commit c{sl, max_slots, tail, rw, stride};
        c.kv8 = g_kv8;
        return c;
    }

    // Positions [from, to) of sequence `seq` in state `state`, all 10 layers, read like a prompt (KV only) and
    // committed batch by batch.
    void build_history(int state, int seq, int from, int to) {
        for (int b = from; b < to; b += kHistRows) {
            const int m = std::min(kHistRows, to - b);
            const qsa::Slot sl{0, m, b, m, state, {}};
            CK(cudaMemcpyAsync(slots_hist, &sl, sizeof sl, cudaMemcpyHostToDevice, s));
            for (int l = 0; l < qsa::kLayers; ++l) {
                gen_kernel<<<m, 256, 0, s>>>(data_of(l).d_basis, seed(seq, l), b, kOffK, kHistCols, hist, kHistCols);
                CK(cudaGetLastError());
                qsa::Layer L = layer(l, qsa::kBudget);
                L.k = hist, L.ld_k = kHistCols;
                L.v = hist + qsa::kKv, L.ld_v = kHistCols;
                L.ik = hist + 2 * qsa::kKv, L.ld_ik = kHistCols;
                L.q = nullptr, L.qn = nullptr, L.iq = nullptr;
                L.rwin = rwin_hist + (size_t)l * qsa::scratch_rwin(kHistRows);
                L.slots = slots_hist, L.max_slots = 1;
                CK(qsa::prep(L, m, s, false));
            }
            CK(qsa::commit(commit_args(slots_hist, 1, rwin_hist, qsa::scratch_rwin(kHistRows)), s, false));
        }
        CK(cudaStreamSynchronize(s));
    }
    // Window rows' projections for layer l (row r of slot i: position pos0 + r - row0 of sequence seqs[i]).
    void gen_window(int l, const std::vector<qsa::Slot>& sl, const std::vector<int>& seqs) {
        for (size_t i = 0; i < sl.size(); ++i)
            if (sl[i].nrows > 0) {
                gen_kernel<<<sl[i].nrows, 256, 0, s>>>(data_of(l).d_basis, seed(seqs[i], l), sl[i].pos0, 0, kProj,
                                                       proj + (size_t)sl[i].row0 * kProj, kProj);
                CK(cudaGetLastError());
            }
    }
    void upload_slots(std::vector<qsa::Slot> sl) {
        sl.resize(kMaxSlots, qsa::Slot{0, 0, 0, 0, 0, {}});
        CK(cudaMemcpyAsync(slots, sl.data(), kMaxSlots * sizeof(qsa::Slot), cudaMemcpyHostToDevice, s));
        CK(cudaStreamSynchronize(s));
    }
    // One layer block of every pool page, as the host sees it: [page][layer_bytes].
    std::vector<uint8_t> read_layer(int l) const {
        const size_t lb = qsa::layer_bytes(g_kv8);
        std::vector<uint8_t> h((size_t)g_pool_pages * lb);
        CK(cudaMemcpy2D(h.data(), lb, pool + (size_t)l * lb, qsa::page_bytes(g_kv8), lb, g_pool_pages, cudaMemcpyDeviceToHost));
        return h;
    }
    const uint8_t* block(const std::vector<uint8_t>& lay, int state, int pos) const {
        return lay.data() + (size_t)h_pages[(size_t)state * g_pool_pages + pos / qsa::kPageTokens] * qsa::layer_bytes(g_kv8);
    }
    // A cell's K or V values as BF16 bits: as stored (stage 1), or decoded from kv8's codes (exactly the bf16 values
    // the kernels decode to); byte-equal cells hold equal values.
    using Cell = std::array<uint16_t, 256>;
    Cell kcell(const std::vector<uint8_t>& lay, int state, int pos, int j, bool v) const {
        Cell c{};
        const size_t ci = (size_t)j * qsa::kPageTokens + pos % qsa::kPageTokens;
        if (!g_kv8) {
            std::memcpy(c.data(), block(lay, state, pos) + (v ? qsa::kLayerV : qsa::kLayerK) + ci * qsa::kCellBytes, 512);
            return c;
        }
        const uint8_t* codes = block(lay, state, pos) + (v ? qsa::kLayerV8 : 0) + ci * qsa::kCell8;
        const int8_t* ex = reinterpret_cast<const int8_t*>(block(lay, state, pos) + (v ? qsa::kLayerVe8 : qsa::kLayerKe8)) +
                           ci * qsa::kKv8Exps;
        for (int d = 0; d < 256; ++d) c[d] = f2bf(std::ldexp((float)((int)codes[d] - 128), ex[d / qsa::kKv8Group]));
        return c;
    }
    const float* kg(const std::vector<uint8_t>& lay, int state, int g) const {
        return reinterpret_cast<const float*>(block(lay, state, 4 * g) + qsa::layer_kg(g_kv8)) + (size_t)(g % 64) * 128;
    }
    float* kg_dev(int l, int state, int g) const {
        const int page = h_pages[(size_t)state * g_pool_pages + 4 * g / qsa::kPageTokens];
        return reinterpret_cast<float*>(pool + (size_t)page * qsa::page_bytes(g_kv8) + (size_t)l * qsa::layer_bytes(g_kv8) +
                                        qsa::layer_kg(g_kv8)) + (size_t)(g % 64) * 128;
    }
    std::vector<float> d2h(const float* d, size_t n) const {
        std::vector<float> h(n);
        CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
        return h;
    }
};

// Everything a window run produced, per row (host copies).
struct WinOut {
    std::vector<float> qn, iq, out, rwin, scores;
    std::vector<int32_t> sel;
};
WinOut grab(const Gpu& G, int l, int rows) {
    WinOut w;
    w.qn = G.d2h(G.qn, qsa::scratch_qn(rows));
    w.iq = G.d2h(G.iq, qsa::scratch_iq(rows));
    w.out = G.d2h(G.out, (size_t)rows * qsa::kOut);
    w.rwin = G.d2h(G.rwin + (size_t)l * qsa::scratch_rwin(g_rows_cap), qsa::scratch_rwin(rows));
    w.scores = G.d2h(G.scores, (size_t)rows * g_ld_scores);
    w.sel.resize((size_t)rows * qsa::kBudget);
    CK(cudaMemcpy(w.sel.data(), G.sel, w.sel.size() * 4, cudaMemcpyDeviceToHost));
    return w;
}

// Errors of float32 results against float64 values, relative to the largest reference magnitude.
struct Err {
    double max_rel = 0;
    void add(const float* got, const double* want, int n) {
        double mx = 0, e = 0;
        for (int i = 0; i < n; ++i) mx = std::max(mx, std::fabs(want[i])), e = std::max(e, std::fabs(got[i] - want[i]));
        max_rel = std::max(max_rel, e / std::max(mx, 1e-30));
    }
};

// ---- the per-row reference check of one layer's window ---------------------------------------------------------
struct RowSpec {
    int state, seq, pos;
};

struct Stats {
    Err q, k, kg, iq, u, score64;
    long v_bad = 0, k_bad = 0, r_bad = 0, score_bad = 0, sel_bad = 0, scored = 0, rows = 0, sel_f64_diff = 0;
    long ties_at_cut = 0, selecting = 0;
    double unique_cells = 0, row_cells = 0;
};

void check_window(Gpu& G, int l, int budget, const std::vector<RowSpec>& rows, const WinOut& W,
                  const std::vector<uint8_t>& lay, Stats& st) {
    const LayerData& D = G.data_of(l);
    std::set<std::pair<int, int>> uniq;
    for (size_t r = 0; r < rows.size(); ++r) {
        const RowSpec& R = rows[r];
        const int T = R.pos + 1, cg = T / 4;
        std::vector<float> proj(kProj);
        gen_host(D, Gpu::seed(R.seq, l), R.pos, 0, kProj, proj.data());
        TokRef t;
        token_ref(D, proj.data(), R.pos, t);
        ++st.rows;
        for (int h = 0; h < 16; ++h) st.q.add(&W.qn[(r * 16 + h) * 256], t.q[h], 256);
        for (int j = 0; j < 2; ++j) {
            const auto kc = G.kcell(lay, R.state, R.pos, j, false);
            const auto vc = G.kcell(lay, R.state, R.pos, j, true);
            float kf[256], v8[256];
            if (g_kv8) kv8_row_host(&proj[kOffV + 256 * j], v8);
            const double ktol = g_kv8 ? kv8_tol(t.k[j]) : 0.0;
            for (int d = 0; d < 256; ++d) {
                kf[d] = bf2f(kc[d]);
                const double want = t.k[j][d];
                if (std::fabs(kf[d] - want) > (g_kv8 ? ktol : std::ldexp(std::fabs(want), -8) + 1e-6)) ++st.k_bad;
                if (vc[d] != f2bf(g_kv8 ? v8[d] : proj[kOffV + 256 * j + d])) ++st.v_bad;
            }
            st.k.add(kf, t.k[j], 256);
        }
        for (int d = 0; d < 128; ++d)
            if (fbits(W.rwin[r * 128 + d]) != fbits(proj[kOffIk + 512 + d])) ++st.r_bad;
        if (R.pos % 4 == 3) {   // this row closed group pos / 4
            float rr[4][128];
            for (int m = 0; m < 4; ++m) gen_host(D, Gpu::seed(R.seq, l), R.pos - 3 + m, kOffIk + 512, 128, rr[m]);
            double want[128];
            group_key_ref(D, rr[0], rr[1], rr[2], rr[3], R.pos / 4, want);
            st.kg.add(G.kg(lay, R.state, R.pos / 4), want, 128);
        }
        // cells this row attends to
        std::vector<int> cells;
        if (cg <= budget) {
            for (int c = 0; c < T; ++c) cells.push_back(c);
        } else {
            ++st.selecting;
            for (int h = 0; h < 4; ++h) st.iq.add(&W.iq[(r * 4 + h) * 128], t.iq[h], 128);
            const float* iqg = &W.iq[r * 4 * 128];
            const float* sc = &W.scores[r * g_ld_scores];
            std::vector<double> s64(cg);
            for (int g = 0; g < cg; ++g) {
                const float* k = G.kg(lay, R.state, g);
                const float tw = score_twin(iqg, k);
                if (fbits(tw) != fbits(sc[g])) ++st.score_bad;
                double sum = 0, mag = 0;
                for (int h = 0; h < 4; ++h) {
                    double d = 0, a = 0;
                    for (int i = 0; i < 128; ++i) d += (double)iqg[h * 128 + i] * k[i], a += std::fabs((double)iqg[h * 128 + i] * k[i]);
                    sum += std::max(d, 0.0), mag += a;
                }
                s64[g] = sum;
                st.score64.max_rel = std::max(st.score64.max_rel, std::fabs(sc[g] - sum) / std::max(mag, 1e-30));
            }
            st.scored += cg;
            // exact top-k on the GPU's own scores, ties to the lower group
            std::vector<int> idx(cg);
            std::iota(idx.begin(), idx.end(), 0);
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return fbits(sc[a]) > fbits(sc[b]); });
            if (fbits(sc[idx[budget - 1]]) == fbits(sc[idx[budget]])) ++st.ties_at_cut;
            std::vector<int> want(idx.begin(), idx.begin() + budget);
            std::sort(want.begin(), want.end());
            for (int i = 0; i < budget; ++i)
                if (W.sel[r * qsa::kBudget + i] != want[i]) ++st.sel_bad;
            // the selection a float64 score would make (differences are near-ties, reported only)
            std::vector<int> i64(cg);
            std::iota(i64.begin(), i64.end(), 0);
            std::stable_sort(i64.begin(), i64.end(), [&](int a, int b) { return s64[a] > s64[b]; });
            std::vector<int> w64(i64.begin(), i64.begin() + budget);
            std::sort(w64.begin(), w64.end());
            std::vector<int> diff;
            std::set_symmetric_difference(want.begin(), want.end(), w64.begin(), w64.end(), std::back_inserter(diff));
            st.sel_f64_diff += (long)diff.size() / 2;
            for (int i = 0; i < budget; ++i)
                for (int j = 0; j < 4; ++j) cells.push_back(4 * W.sel[r * qsa::kBudget + i] + j);
            for (int c = 4 * cg; c < T; ++c) cells.push_back(c);
        }
        st.row_cells += (double)cells.size();
        for (int c : cells) uniq.insert({R.state, c});
        // attention in float64 over these cells, from the cache as stored (BF16 K, V) and the reference q, gate
        std::vector<double> u(qsa::kOut);
        std::vector<double> a(cells.size());
        for (int h = 0; h < 16; ++h) {
            const int j = h / 8;
            double mx = -1e300;
            for (size_t c = 0; c < cells.size(); ++c) {
                const auto kc = G.kcell(lay, R.state, cells[c], j, false);
                double d = 0;
                for (int i = 0; i < 256; ++i) d += t.q[h][i] * bf2f(kc[i]);
                a[c] = 0.0625 * d;
                mx = std::max(mx, a[c]);
            }
            double sum = 0;
            for (double& x : a) sum += (x = std::exp(x - mx));
            for (int i = 0; i < 256; ++i) u[256 * h + i] = 0;
            for (size_t c = 0; c < cells.size(); ++c) {
                const auto vc = G.kcell(lay, R.state, cells[c], j, true);
                for (int i = 0; i < 256; ++i) u[256 * h + i] += a[c] / sum * bf2f(vc[i]);
            }
            for (int i = 0; i < 256; ++i) u[256 * h + i] /= 1.0 + std::exp(-(double)proj[512 * h + 256 + i]);
        }
        st.u.add(&W.out[r * qsa::kOut], u.data(), qsa::kOut);
    }
    st.unique_cells += (double)uniq.size();
}

void print_stats(const char* name, const Stats& st) {
    const bool ok = st.q.max_rel < 1e-5 && st.k_bad == 0 && st.v_bad == 0 && st.r_bad == 0 && st.kg.max_rel < 1e-5 &&
                    st.iq.max_rel < 1e-5 && st.score_bad == 0 && st.sel_bad == 0 && st.u.max_rel < g_u_bound &&
                    st.score64.max_rel < 1e-6;
    check(ok,
          "%-34s rows %ld: q %.1e, K %.1e (%ld off), V %ld off, r %ld off, KG %.1e, iq %.1e, scores %ld (%ld off "
          "twin, %.1e vs f64), sel %ld off (%ld ties at cut; f64 picks %ld other groups), u %.1e",
          name, st.rows, st.q.max_rel, st.k.max_rel, st.k_bad, st.v_bad, st.r_bad, st.kg.max_rel, st.iq.max_rel,
          st.scored, st.score_bad, st.score64.max_rel, st.sel_bad, st.ties_at_cut, st.sel_f64_diff, st.u.max_rel);
}

// History positions sampled against the reference: K, V cells and group keys.
void check_history(Gpu& G, int l, int state, int seq, int n, const std::vector<uint8_t>& lay, const char* name) {
    const LayerData& D = G.data_of(l);
    std::mt19937 rng(77 + n + l);
    std::vector<int> pos;
    for (int i = 0; i < std::min(n, 200); ++i) pos.push_back((int)(rng() % (unsigned)n));
    for (int p = std::max(0, n - 6); p < n; ++p) pos.push_back(p);
    Err ke;
    long kbad = 0, vbad = 0;
    for (int p : pos) {
        float pr[kHistCols];
        gen_host(D, Gpu::seed(seq, l), p, kOffK, kHistCols, pr);
        for (int j = 0; j < 2; ++j) {
            double want[256];
            norm_rot_ref(pr + 256 * j, 256, D.norm[1].data(), p, want);
            const auto kc = G.kcell(lay, state, p, j, false);
            const auto vc = G.kcell(lay, state, p, j, true);
            float kf[256], v8[256];
            if (g_kv8) kv8_row_host(pr + qsa::kKv + 256 * j, v8);
            const double ktol = g_kv8 ? kv8_tol(want) : 0.0;
            for (int d = 0; d < 256; ++d) {
                kf[d] = bf2f(kc[d]);
                if (std::fabs(kf[d] - want[d]) > (g_kv8 ? ktol : std::ldexp(std::fabs(want[d]), -8) + 1e-6)) ++kbad;
                if (vc[d] != f2bf(g_kv8 ? v8[d] : pr[qsa::kKv + 256 * j + d])) {
                    if (!vbad && std::getenv("QSA_DEBUG"))
                        std::printf("V mismatch p %d j %d d %d: got %.9g want %.9g x %.9g\n", p, j, d, bf2f(vc[d]), v8[d],
                                    pr[qsa::kKv + 256 * j + d]);
                    ++vbad;
                }
            }
            ke.add(kf, want, 256);
        }
    }
    Err ge;
    const int ng = n / 4;
    std::vector<int> groups;
    for (int i = 0; i < std::min(ng, 100); ++i) groups.push_back((int)(rng() % (unsigned)ng));
    for (int g = std::max(0, ng - 3); g < ng; ++g) groups.push_back(g);
    for (int g : groups) {
        float rr[4][128];
        for (int m = 0; m < 4; ++m) gen_host(D, Gpu::seed(seq, l), 4 * g + m, kOffIk + 512, 128, rr[m]);
        double want[128];
        group_key_ref(D, rr[0], rr[1], rr[2], rr[3], g, want);
        ge.add(G.kg(lay, state, g), want, 128);
    }
    check(kbad == 0 && vbad == 0 && ge.max_rel < 1e-5,
          "%-34s history: %zu cells K %.1e (%s; %ld off by more), V %ld off, %zu group keys %.1e", name, pos.size(), ke.max_rel,
          g_kv8 ? "kv8" : "BF16",
          kbad, vbad, groups.size(), ge.max_rel);
}

// ---- spec 03 4.14 anchors through the kernels -------------------------------------------------------------------
void test_anchor(Gpu& G, const std::map<std::string, Arr>& fx) {
    G.reset();
    G.assign(0, 8);
    const Arr& proj = fx.at("A.proj");
    CK(cudaMemcpy(G.proj, proj.p<float>(), 8 * kProj * 4, cudaMemcpyHostToDevice));
    const std::vector<qsa::Slot> sl{{0, 8, 0, 8, 0, {}}};
    G.upload_slots(sl);
    for (int budget : {512, 1}) {
        qsa::Layer L = G.layer(0, budget);   // layer slot 0 uses layer 3's norms
        CK(qsa::forward(L, g_rows_cap, G.s));
        CK(cudaStreamSynchronize(G.s));
        const WinOut W = grab(G, 0, 8);
        if (budget == 512) {   // forward() with out16 (an NVFP4 o_proj): u unchanged, out16 = f16(bf16(u)) (store_u)
            uint16_t* d16 = nullptr;
            CK(cudaMalloc(&d16, (size_t)8 * qsa::kOut * 2));
            qsa::Layer L16 = L;
            L16.out16 = d16, L16.ld_out16 = qsa::kOut, L16.out16_h = true;
            CK(qsa::forward(L16, g_rows_cap, G.s));
            CK(cudaStreamSynchronize(G.s));
            const WinOut W2 = grab(G, 0, 8);
            std::vector<uint16_t> h16((size_t)8 * qsa::kOut);
            CK(cudaMemcpy(h16.data(), d16, h16.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaFree(d16));
            long bad = 0, ubad = 0;
            for (size_t i = 0; i < h16.size(); ++i) {
                ubad += std::memcmp(&W.out[i], &W2.out[i], 4) != 0;
                bad += h16[i] != f2h(bf2f(f2bf(W.out[i])));
            }
            check(bad == 0 && ubad == 0, "forward() with out16 (NVFP4 o_proj rows): %ld of %zu values differ from "
                  "f16(bf16(u)), %ld u values changed", bad, h16.size(), ubad);
        }
        const auto lay = G.read_layer(0);
        Err q, k, v, r, kg, iq, u, k8e, v8e;
        const double* Aq = fx.at("A.q").p<double>();
        const double* Ak = fx.at("A.k").p<double>();
        const double* Av = fx.at("A.v").p<double>();
        const double* Ar = fx.at("A.r").p<double>();
        const double* Akg = fx.at("A.kg").p<double>();
        const double* Aiq = fx.at("A.iq").p<double>();
        const double* Au = fx.at(budget == 512 ? "A.ub" : "A.u1b").p<double>();
        const double* Au64 = fx.at(budget == 512 ? "A.u" : "A.u1").p<double>();
        Err u64;
        for (int t = 0; t < 8; ++t) {
            q.add(&W.qn[t * 4096], Aq + t * 4096, 4096);
            for (int j = 0; j < 2; ++j) {
                float kf[256], vf[256];
                for (int d = 0; d < 256; ++d)
                    kf[d] = bf2f(G.kcell(lay, 0, t, j, false)[d]), vf[d] = bf2f(G.kcell(lay, 0, t, j, true)[d]);
                if (g_kv8) {   // the cells' own rounding (up to 1/254 of the group's largest value), not the kernels'
                    double k64[256], v64[256];
                    float k8[256], v8[256], kin[256], vin[256];
                    for (int d = 0; d < 256; ++d) kin[d] = (float)Ak[(t * 2 + j) * 256 + d], vin[d] = (float)Av[(t * 2 + j) * 256 + d];
                    kv8_row_host(kin, k8), kv8_row_host(vin, v8);
                    for (int d = 0; d < 256; ++d) k64[d] = k8[d], v64[d] = v8[d];
                    k8e.add(kf, k64, 256), v8e.add(vf, v64, 256);
                }
                k.add(kf, Ak + (t * 2 + j) * 256, 256);
                v.add(vf, Av + (t * 2 + j) * 256, 256);
            }
            r.add(&W.rwin[t * 128], Ar + t * 128, 128);
            u.add(&W.out[t * 4096], Au + t * 4096, 4096);
            u64.add(&W.out[t * 4096], Au64 + t * 4096, 4096);
        }
        for (int g = 0; g < 2; ++g) kg.add(G.kg(lay, 0, g), Akg + g * 128, 128);
        // kv8: K, V within 1/254 of a group's largest value of the anchors, and equal to the anchors' own kv8 values
        // up to the kernels' f32 rounding; u then moves by the cells' rounding (the window tests check u against
        // attention over the cells as stored)
        const double kvb = g_kv8 ? 8e-3 : 4e-3, ub = g_kv8 ? 2e-2 : 1e-4;
        bool ok = q.max_rel < 1e-5 && k.max_rel < kvb && v.max_rel < kvb && r.max_rel < 1e-6 && kg.max_rel < 1e-5 &&
                  u.max_rel < ub && (!g_kv8 || (k8e.max_rel < 1e-2 && v8e.max_rel < 1e-2));
        if (g_kv8)
            std::printf("kv8 anchors: K %.1e, V %.1e against the anchors' own kv8 values\n", k8e.max_rel, v8e.max_rel);
        if (budget == 1) {
            iq.add(&W.iq[7 * 512], Aiq + 7 * 512, 512);
            const double* s7 = fx.at("A.score7").p<double>();
            const double es = std::max(std::fabs(W.scores[7 * g_ld_scores] - s7[0]) / s7[0],
                                       std::fabs(W.scores[7 * g_ld_scores + 1] - s7[1]) / s7[1]);
            ok = ok && iq.max_rel < 1e-5 && es < 1e-5 && W.sel[7 * qsa::kBudget] == 1;
            check(ok, "spec 03 4.14 anchors, budget 1 group: q %.1e, K %.1e, V %.1e, r %.1e, KG %.1e, u %.1e (%.1e vs "
                      "an f64 cache), token 7: iq %.1e, scores %.1e, selects group %d (want 1)",
                  q.max_rel, k.max_rel, v.max_rel, r.max_rel, kg.max_rel, u.max_rel, u64.max_rel, iq.max_rel, es,
                  W.sel[7 * 512]);
        } else {
            check(ok, "spec 03 4.14 anchors, budget 512: q %.1e, K %.1e, V %.1e (BF16 cells), r %.1e, KG %.1e, u %.1e "
                      "(%.1e vs an f64 cache)",
                  q.max_rel, k.max_rel, v.max_rel, r.max_rel, kg.max_rel, u.max_rel, u64.max_rel);
        }
    }
}

// ---- one context case: history, a window of rows, reference checks, then the same rows one at a time -----------
struct SlotSpec {
    int state, seq, ctx, nrows;   // rows at positions ctx - nrows .. ctx - 1
};

bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * 4) == 0; }

// f16 bits -> float
float half_f(uint32_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(1.f + m / 1024.f, e - 15) : std::ldexp((float)m, -24);
    return (h & 0x8000) ? -v : v;
}

// A prompt tile's score row after the two passes (qsa.cu, bound2_kernel and pick_kernel): the f16 lower bounds lb at
// u16 index g; from float g_ld_scores / 2 on the candidate count, L, the row's width W, then (group, exact score) per
// candidate. A row with too many candidates holds every group's exact score instead. exact: the twin's scores; sel:
// the row's selection. Counts bounds that miss (lb <= s <= U = the next f16 above lb x (1 + 2^-19) + W, and U < L
// for every group that is not a candidate), and candidates' scores that differ or selected groups that are not
// candidates.
struct TileCheck {
    long rows = 0, cand = 0, exact = 0, all = 0, bad_bound = 0, bad_exact = 0;
    // pick's one-pass gather (gather_wave): S = {g : lb >= c0}, the count of the histogram bins from c0's up, rows
    // with |S| over kWaveCap = 8,192 (those take the older gather); host arithmetic in double (statistics only)
    long s_rows = 0, s_sum = 0, s_max = 0, s_bound_sum = 0, s_over = 0;
};
void check_tile_row(const float* row, const float* exact, int cg, const int32_t* sel, TileCheck& c) {
    ++c.rows;
    if (same_bits(row, exact, cg)) {
        ++c.all, c.cand += cg, c.exact += cg;
        return;
    }
    const uint16_t* lb = reinterpret_cast<const uint16_t*>(row);
    const uint32_t* list = reinterpret_cast<const uint32_t*>(row) + g_ld_scores / 2;
    const uint32_t nc = list[0];
    float L, W;
    std::memcpy(&L, &list[1], 4);
    std::memcpy(&W, &list[2], 4);
    {
        std::vector<long> h(256);
        for (int g = 0; g < cg; ++g) ++h[lb[g] >> 8];
        int B = 0;
        for (long acc = 0, b = 255; b >= 0; acc += h[b--])
            if (acc + h[b] >= qsa::kBudget) {
                B = (int)b;
                break;
            }
        const double lmin = half_f((uint32_t)B << 8);
        uint32_t c0 = 0;
        while (c0 < 0x7bff && (double)half_f(c0 + 1) * (1 + std::ldexp(1.0, -19)) + W < lmin) ++c0;
        long bound = 0, n = 0;
        for (int b = (int)(c0 >> 8); b < 256; ++b) bound += h[b];
        for (int g = 0; g < cg; ++g) n += lb[g] >= c0;
        ++c.s_rows, c.s_sum += n, c.s_bound_sum += bound, c.s_max = std::max(c.s_max, n);
        c.s_over += n > 8192;
    }
    if (nc < (uint32_t)qsa::kBudget || nc > (uint32_t)cg) {
        ++c.bad_exact;
        return;
    }
    // a sure candidate (score ~0) needs lb > H = U(L) (then it is selected whatever the exact scores)
    double H = -1;
    for (int g = 0; g < cg && H < 0; ++g)
        if (half_f(lb[g]) == L) H = (double)half_f(lb[g] + 1u) * (1 + std::ldexp(1.0, -19)) + W;
    std::vector<char> is_cand(cg), is_sel(cg);
    for (int i = 0; i < qsa::kBudget; ++i)
        if (sel[i] >= 0 && sel[i] < cg) is_sel[sel[i]] = 1;
    long sure = 0;
    for (uint32_t i = 0; i < nc; ++i) {
        const uint32_t g = list[3 + 2 * i];
        if (g >= (uint32_t)cg || (i && g <= list[1 + 2 * i])) {   // groups ascending
            ++c.bad_exact;
            continue;
        }
        is_cand[g] = 1;
        if (list[4 + 2 * i] == ~0u) {
            ++sure;
            c.bad_bound += !(H >= 0 && half_f(lb[g]) > H) || !is_sel[g];
        } else {
            ++c.exact;
            c.bad_exact += list[4 + 2 * i] != fbits(exact[g]);
        }
    }
    c.bad_bound += sure >= qsa::kBudget;
    c.cand += nc;
    for (int i = 0; i < qsa::kBudget; ++i) c.bad_exact += sel[i] < 0 || sel[i] >= cg || !is_cand[sel[i]];
    for (int g = 0; g < cg; ++g) {
        const double l = half_f(lb[g]), u = (double)half_f(lb[g] + 1u) * (1 + std::ldexp(1.0, -19)) + W;
        c.bad_bound += !(l <= exact[g] && exact[g] <= u) + (!is_cand[g] && u >= L);
    }
}

void test_case(Gpu& G, const char* name, const std::vector<SlotSpec>& spec, int plant_ties) {
    G.reset();
    std::vector<qsa::Slot> sl;
    std::vector<int> seqs;
    std::vector<RowSpec> rows;
    int row = 0;
    for (const SlotSpec& s : spec) {
        G.assign(s.state, s.ctx);
        G.build_history(s.state, s.seq, 0, s.ctx - s.nrows);
        sl.push_back({row, s.nrows, s.ctx - s.nrows, s.nrows, s.state, {}});
        seqs.push_back(s.seq);
        for (int i = 0; i < s.nrows; ++i) rows.push_back({s.state, s.seq, s.ctx - s.nrows + i});
        row += s.nrows;
    }
    const int nrows = row;
    const std::vector<float> tail_hist = G.d2h(G.tail, (size_t)kMaxStates * qsa::kTailFloats);
    for (int l = 0; l < 2; ++l) {
        CK(cudaMemcpy(G.tail, tail_hist.data(), tail_hist.size() * 4, cudaMemcpyHostToDevice));
        auto lay = G.read_layer(l);
        char nm[96];
        std::snprintf(nm, sizeof nm, "%s, layer %d", name, l == 0 ? 3 : 23);
        for (const SlotSpec& s : spec)
            if (s.ctx - s.nrows > 0) check_history(G, l, s.state, s.seq, s.ctx - s.nrows, lay, nm);
        if (plant_ties) {
            // 1: every second group key zero (score exactly 0 for every row: ties at 0 at the cut while fewer than
            //    the budget score above 0). 2: group keys in triplets (every score three times: the cut, between
            //    ranks 512 and 513, falls inside a triplet).
            const SlotSpec& s = spec[0];
            const int ng = (s.ctx - s.nrows) / 4;
            std::vector<float> zero(128, 0.f);
            if (plant_ties == 1)
                for (int g = 1; g < ng; g += 2) CK(cudaMemcpy(G.kg_dev(l, s.state, g), zero.data(), 512, cudaMemcpyHostToDevice));
            else
                for (int g = 0; g + 2 < ng; g += 3)
                    for (int d = 1; d <= 2; ++d)
                        CK(cudaMemcpy(G.kg_dev(l, s.state, g + d), G.kg_dev(l, s.state, g), 512, cudaMemcpyDeviceToDevice));
            CK(cudaDeviceSynchronize());   // device-to-device copies return before they are done
        }
        // window: all rows at once
        G.upload_slots(sl);
        G.gen_window(l, sl, seqs);
        const qsa::Layer L = G.layer(l, qsa::kBudget);
        CK(qsa::forward(L, g_rows_cap, G.s));
        CK(cudaStreamSynchronize(G.s));
        WinOut W = grab(G, l, nrows);
        lay = G.read_layer(l);
        Stats st;
        check_window(G, l, qsa::kBudget, rows, W, lay, st);
        std::snprintf(nm, sizeof nm, "%s, layer %d, %d row%s", name, l == 0 ? 3 : 23, nrows, nrows > 1 ? "s" : "");
        print_stats(nm, st);

        // commit with every keep count against the rows committed one at a time; outputs of single rows.
        std::vector<float> tail0 = G.d2h(G.tail, (size_t)kMaxStates * qsa::kTailFloats);
        std::map<int, std::vector<float>> tail_win;
        std::vector<int> keeps;
        for (int k = 0; k <= spec[0].nrows; ++k) keeps.push_back(k);
        for (int k : keeps) {
            CK(cudaMemcpy(G.tail, tail0.data(), tail0.size() * 4, cudaMemcpyHostToDevice));
            std::vector<qsa::Slot> sk = sl;
            for (auto& x : sk) x.keep = 0;   // keep arrives in the stream, as from accept (commit with PDL)
            G.upload_slots(sk);
            late_keep_kernel<<<1, 32, 0, G.s>>>(G.slots, (int)sk.size(), k);
            CK(cudaGetLastError());
            CK(qsa::commit(G.commit_args(G.slots, kMaxSlots, G.rwin, qsa::scratch_rwin(g_rows_cap)), G.s));
            CK(cudaStreamSynchronize(G.s));
            tail_win[k] = G.d2h(G.tail, tail0.size());
        }
        // poison what the window wrote (cells of its rows, group keys it closed), restore the TAIL
        CK(cudaMemcpy(G.tail, tail0.data(), tail0.size() * 4, cudaMemcpyHostToDevice));
        std::vector<uint8_t> junk(qsa::kCellBytes, 0x7F);
        for (const RowSpec& R : rows) {
            const int page = G.h_pages[(size_t)R.state * g_pool_pages + R.pos / qsa::kPageTokens];
            uint8_t* blk = G.pool + (size_t)page * qsa::page_bytes(g_kv8) + (size_t)l * qsa::layer_bytes(g_kv8);
            const size_t ci = (size_t)R.pos % qsa::kPageTokens;
            for (int j = 0; j < 2; ++j)
                if (g_kv8) {
                    for (size_t off : {size_t{0}, qsa::kLayerV8})
                        CK(cudaMemcpy(blk + off + ((size_t)j * qsa::kPageTokens + ci) * qsa::kCell8, junk.data(), qsa::kCell8,
                                      cudaMemcpyHostToDevice));
                    for (size_t off : {qsa::kLayerKe8, qsa::kLayerVe8})
                        CK(cudaMemcpy(blk + off + ((size_t)j * qsa::kPageTokens + ci) * qsa::kKv8Exps, junk.data(),
                                      qsa::kKv8Exps, cudaMemcpyHostToDevice));
                } else {
                    for (size_t off : {qsa::kLayerK, qsa::kLayerV})
                        CK(cudaMemcpy(blk + off + ((size_t)j * qsa::kPageTokens + ci) * qsa::kCellBytes, junk.data(),
                                      qsa::kCellBytes, cudaMemcpyHostToDevice));
                }
            if (R.pos % 4 == 3) CK(cudaMemcpy(G.kg_dev(l, R.state, R.pos / 4), junk.data(), 512, cudaMemcpyHostToDevice));
        }
        CK(cudaDeviceSynchronize());
        long diff_rows = 0, diff_tail = 0;
        for (size_t si = 0; si < spec.size(); ++si) {
            for (int i = 0; i < sl[si].nrows; ++i) {
                const int r = sl[si].row0 + i;
                const std::vector<qsa::Slot> one{{0, 1, sl[si].pos0 + i, 1, sl[si].state, {}}};
                G.upload_slots(one);
                G.gen_window(l, one, {seqs[si]});
                CK(qsa::forward(L, 1, G.s));
                CK(qsa::commit(G.commit_args(G.slots, kMaxSlots, G.rwin, qsa::scratch_rwin(g_rows_cap)), G.s));
                CK(cudaStreamSynchronize(G.s));
                const WinOut S = grab(G, l, 1);
                const int cg = (rows[r].pos + 1) / 4;
                bool same = same_bits(&S.qn[0], &W.qn[(size_t)r * 4096], 4096) &&
                            same_bits(&S.out[0], &W.out[(size_t)r * 4096], 4096) &&
                            same_bits(&S.rwin[0], &W.rwin[(size_t)r * 128], 128);
                if (cg > qsa::kBudget)
                    same = same && same_bits(&S.iq[0], &W.iq[(size_t)r * 512], 512) &&
                           same_bits(&S.scores[0], &W.scores[(size_t)r * g_ld_scores], cg) &&
                           std::memcmp(&S.sel[0], &W.sel[(size_t)r * 512], 512 * 4) == 0;
                diff_rows += !same;
                // TAIL after i + 1 single rows of this slot = window commit with keep i + 1 (other slots untouched)
                const std::vector<float> t = G.d2h(G.tail, tail0.size());
                // This layer's block only (the test fills rwin of this layer alone), and only the entries that are
                // state: positions 4 floor(n'/4) .. n'-1. The others are dead and may differ.
                const size_t b = (size_t)sl[si].state * qsa::kTailFloats + (size_t)l * 4 * qsa::kIdxDim;
                const int valid = (sl[si].pos0 + i + 1) & 3;
                if (std::memcmp(&t[b], &tail_win[i + 1][b], valid * qsa::kIdxDim * 4)) ++diff_tail;
            }
            const size_t b = (size_t)sl[si].state * qsa::kTailFloats + (size_t)l * 4 * qsa::kIdxDim;
            if (std::memcmp(&tail0[b], &tail_win[0][b], 4 * qsa::kIdxDim * 4)) ++diff_tail;   // keep 0: unchanged
        }
        const auto lay2 = G.read_layer(l);
        long diff_cells = 0;
        for (const RowSpec& R : rows) {
            for (int j = 0; j < 2; ++j)
                for (bool v : {false, true})
                    diff_cells += G.kcell(lay, R.state, R.pos, j, v) != G.kcell(lay2, R.state, R.pos, j, v);
            if (R.pos % 4 == 3) diff_cells += std::memcmp(G.kg(lay, R.state, R.pos / 4), G.kg(lay2, R.state, R.pos / 4), 512) != 0;
        }
        check(diff_rows == 0 && diff_tail == 0 && diff_cells == 0,
              "%-34s window vs single rows: %ld rows, %ld cells/keys, %ld TAILs (keep 0..%d) differ in any bit", nm,
              diff_rows, diff_cells, diff_tail, spec[0].nrows);
    }
}

// ---- prompt chunks: every row as if it were run one at a time --------------------------------------------------
constexpr int kPromptCap = 4096, kPromptTileMax = 1024;

struct PromptBufs {   // scratch for one prompt chunk of up to kPromptCap rows (allocated on first use)
    float *proj = nullptr, *qn = nullptr, *iq = nullptr, *out = nullptr, *rwin = nullptr, *scores = nullptr;
    int32_t* sel = nullptr;
    uint32_t* hist = nullptr;
    uint8_t* kg16 = nullptr;   // prompt()'s f16 group keys and norms (required)
    void init() {
        if (proj) return;
        CK(cudaMalloc(&proj, (size_t)kPromptCap * kProj * 4));
        CK(cudaMalloc(&qn, qsa::scratch_qn(kPromptCap) * 4));
        CK(cudaMalloc(&iq, qsa::scratch_iq(kPromptCap) * 4));
        CK(cudaMalloc(&out, (size_t)kPromptCap * qsa::kOut * 4));
        CK(cudaMalloc(&rwin, (size_t)qsa::kLayers * qsa::scratch_rwin(kPromptCap) * 4));
        CK(cudaMalloc(&sel, (size_t)kPromptCap * qsa::kBudget * 4));
        CK(cudaMalloc(&scores, (size_t)kPromptTileMax * g_ld_scores * 4));   // one tile of rows
        CK(cudaMalloc(&hist, qsa::scratch_hist(kPromptTileMax) * 4));
        CK(cudaMalloc(&kg16, qsa::scratch_kg16(g_ld_scores)));
    }
    // Layer l's arguments for a chunk whose projections are in proj (row r = chunk row r).
    qsa::Layer layer(const Gpu& G, int l) const {
        qsa::Layer L = G.layer(l, qsa::kBudget);
        L.q = proj, L.k = proj + kOffK, L.v = proj + kOffV, L.ik = proj + kOffIk;
        L.qn = qn, L.iq = iq, L.out = out, L.sel = sel, L.scores = scores, L.hist = hist;
        L.part_o = nullptr, L.part_ml = nullptr;   // not used by prompt()
        L.a16 = g_a16;
        L.kg16 = kg16;
        L.rwin = rwin + (size_t)l * qsa::scratch_rwin(kPromptCap);
        return L;
    }
} g_pb;

template <class T> std::vector<T> d2h_rows(const T* d, int row, int n, size_t per_row) {
    std::vector<T> h((size_t)n * per_row);
    CK(cudaMemcpy(h.data(), d + (size_t)row * per_row, h.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// History 0..p0-1, then one prompt chunk of np rows at p0..p0+np-1 (tiles of `tile` rows). Checks, per layer: the
// TAIL after commit(keep = np); sampled rows against float64 (as for a window) and against the same row run alone
// with forward() (qn, iq, scores' selection, out, rwin, its cells and group key: 0 bits may differ).
// Adversarial group keys for the two-pass scores: layer l's history groups 1 .. ng - 1 of slot state 0.
// 1: group 3 m: group 0 times 2 with 1-ulp noise (near-ties at the cut); 3 m + 1: the group before it again (exact
//    ties); 3 m + 2 by m mod 4: untouched, 32 elements in f16's subnormal range, every element on an f16 rounding
//    midpoint, or untouched.
// 2: every group group 0 with 1-ulp noise (more candidates than pick_kernel keeps: every group is scored exactly).
// 3: as 1, with one element near the top of f16 (+-6e4) or beyond it (+-1e5) where 1 leaves keys untouched (m mod 4
//    = 0): infinite f16 keys and norms; such keys widen every row's bound (W): every group is a candidate. (Those
//    groups are 12 j + 2, all even, so this kind plants only 6e4: kept as it was.)
// 4: as 3 with 1e5 in every second such group (j odd): infinite f16 keys, W = +inf.
void plant_keys(Gpu& G, int l, int ng, int kind) {
    const auto lay = G.read_layer(l);
    std::mt19937 rng(1234 + l + kind);
    const std::vector<float> k0(G.kg(lay, 0, 0), G.kg(lay, 0, 0) + 128);
    std::vector<float> k(128), prev(128);
    for (int g = 1; g < ng; ++g) {
        const float* src = G.kg(lay, 0, g);
        std::copy(src, src + 128, k.begin());
        const int m = g % 3;
        if (kind == 2 || m == 0) {
            for (int i = 0; i < 128; ++i) {
                k[i] = (kind == 2 ? 1.f : 2.f) * k0[i];
                if (rng() & 1) k[i] = std::nextafter(k[i], (rng() & 2) ? INFINITY : -INFINITY);
            }
        } else if (m == 1) {
            k = prev;
        } else if (g / 3 % 4 == 0 && kind >= 3) {
            k[rng() % 128] = ((rng() & 1) ? 1.f : -1.f) * (((kind == 4 ? g / 12 : g) & 1) ? 1e5f : 6e4f);
        } else if (g / 3 % 4 == 1) {
            for (int i = 0; i < 32; ++i) k[rng() % 128] = std::ldexp((float)(rng() % 1000) - 500.f, -30);
        } else if (g / 3 % 4 == 2) {
            for (float& x : k) {
                int ex;
                (void)std::frexp(x, &ex);
                const float ulp = std::ldexp(1.f, ex - 11);
                x = std::round(x / ulp) * ulp + (x < 0 ? -ulp / 2 : ulp / 2);
            }
        }
        CK(cudaMemcpy(G.kg_dev(l, 0, g), k.data(), 512, cudaMemcpyHostToDevice));
        prev = k;
    }
}

// cap: rows_cap > np; plant: plant_keys' kind (0: none)
// The reference prompt used FP32 pages for its bounds and wrote FP32 u.
// Compare every packed byte (padding too), and every selection after reusing Key16.
void check_w17(Gpu& G, qsa::Layer L, int n, int cap, int tile, bool planted) {
    const size_t bytes = kern::w17_act_bytes(cap, qsa::kOut);
    uint8_t *ref, *packed;
    uint16_t* bf16;
    int* live;
    CK(cudaStreamSynchronize(G.s));
    const auto selections = d2h_rows(L.sel, 0, n, qsa::kBudget);
    CK(cudaMalloc(&ref, bytes));
    CK(cudaMalloc(&packed, bytes + 256));
    CK(cudaMalloc(&bf16, (size_t)cap * qsa::kOut * 2));
    CK(cudaMalloc(&live, sizeof n));
    CK(cudaMemcpy(live, &n, sizeof n, cudaMemcpyHostToDevice));
    CK(cudaMemsetAsync(packed, 0xad, bytes + 256, G.s));
    CK(kern::prod_round_rows(kern::WFmt::bf16, L.out, L.ld_out, bf16, qsa::kOut, qsa::kOut, cap, live, G.s, false));
    CK(kern::w17_quant_bf16_to_k64(bf16, qsa::kOut, qsa::kOut, cap, live, ref, G.s, false));
    L.max_slots = 1;
    L.keep_cand_list = false;   // exercise production bounds against the native diagnostic selection
    L.out = nullptr;
    if (planted) L.ikey16 = nullptr;   // plant_keys replaced only the FP32 history
    L.w17_q4 = packed;
    L.w17_s4 = packed + kern::w17_act_q_bytes(cap, qsa::kOut);
    L.w17_mpad = (cap + 127) & ~127;
    CK(qsa::prompt(L, cap, tile, G.s, false));
    CK(cudaStreamSynchronize(G.s));
    const auto actual = d2h_rows(packed, 0, 1, bytes + 256);
    auto expected = d2h_rows(ref, 0, 1, bytes);
    expected.resize(bytes + 256, 0xad);
    size_t bad = 0;
    for (size_t i = 0; i < actual.size(); ++i) bad += actual[i] != expected[i];
    check(!bad && selections == d2h_rows(L.sel, 0, n, qsa::kBudget),
          "W17 prompt %d/%d: %zu differing bytes including padding and canary, selection with Key16=%d",
          n, cap, bad, L.ikey16 != nullptr);
    CK(cudaFree(live));
    CK(cudaFree(bf16));
    CK(cudaFree(packed));
    CK(cudaFree(ref));
}

void test_prompt(Gpu& G, const char* name, int seq, int p0, int np, int tile, int cap = 0, int plant = 0) {
    g_pb.init();
    G.reset();
    G.assign(0, p0 + np);
    G.build_history(0, seq, 0, p0);
    const size_t ntail = (size_t)kMaxStates * qsa::kTailFloats;
    const std::vector<float> tail_hist = G.d2h(G.tail, ntail);
    // rows to check: the edges of the chunk, of the tiles and of the 8-row groups, the dense/selecting border
    std::set<int> pick{0, 1, 2, 3, 7, 8, np - 1, np - 2, np - 3, np - 4};
    for (int t = tile; t < np; t += tile) pick.insert({t - 1, t, t + 1});
    for (int p : {2050, 2051, 2052, 2055}) pick.insert(p - p0);
    std::mt19937 rng(seq);
    for (int i = 0; i < 12; ++i) pick.insert((int)(rng() % np));
    std::vector<int> rows_i;
    for (int i : pick)
        if (i >= 0 && i < np) rows_i.push_back(i);
    for (int l = 0; l < 2; ++l) {
        const LayerData& D = G.data_of(l);
        CK(cudaMemcpy(G.tail, tail_hist.data(), ntail * 4, cudaMemcpyHostToDevice));
        if (plant) plant_keys(G, l, p0 / 4, plant);
        G.upload_slots({{0, np, p0, np, 0, {}}});
        gen_kernel<<<np, 256, 0, G.s>>>(D.d_basis, Gpu::seed(seq, l), p0, 0, kProj, g_pb.proj, kProj);
        CK(cudaGetLastError());
        const qsa::Layer L = g_pb.layer(G, l);
        CK(qsa::prompt(L, cap > np ? cap : np, tile, G.s));
        // Save the native diagnostic tile before the production W17 pass reuses it for packed bounds.
        const int last_t0 = (np - 1) / tile * tile;
        const std::vector<float> tile_scores = d2h_rows(g_pb.scores, 0, np - last_t0, g_ld_scores);
        if (l == 0) check_w17(G, L, np, std::max(cap, np), tile, plant != 0);
        CK(qsa::commit(G.commit_args(G.slots, kMaxSlots, g_pb.rwin, qsa::scratch_rwin(kPromptCap)), G.s));
        CK(cudaStreamSynchronize(G.s));
        char nm[96];
        std::snprintf(nm, sizeof nm, "%s, layer %d", name, l == 0 ? 3 : 23);
        // TAIL after the chunk: raw keys of positions 4 floor(n/4) .. n-1, n = p0 + np
        const std::vector<float> tail = G.d2h(G.tail, ntail);
        long tail_bad = 0;
        const int n = p0 + np;
        for (int q = n & ~3; q < n; ++q) {
            float raw[128];
            gen_host(D, Gpu::seed(seq, l), q, kOffIk + 512, 128, raw);
            tail_bad += std::memcmp(raw, &tail[(size_t)l * 4 * 128 + (q & 3) * 128], 512) != 0;
        }
        // the checked rows' results of the chunk
        WinOut W;
        std::vector<RowSpec> rows;
        for (int i : rows_i) {
            rows.push_back({0, seq, p0 + i});
            auto app = [](auto& v, const auto& x) { v.insert(v.end(), x.begin(), x.end()); };
            app(W.qn, d2h_rows(g_pb.qn, i, 1, 4096));
            app(W.iq, d2h_rows(g_pb.iq, i, 1, 512));
            app(W.out, d2h_rows(g_pb.out, i, 1, 4096));
            app(W.rwin, d2h_rows(L.rwin, i, 1, 128));
            app(W.sel, d2h_rows(g_pb.sel, i, 1, qsa::kBudget));
        }
        const auto lay = G.read_layer(l);
        TileCheck tc;
        // each checked row alone: TAIL as a single row at p would see it, then forward(1 row)
        long diff_rows = 0;
        Err a16_vs_exact;   // A16 rows: u against the exact form's (the single row's) u
        long a16_rows = 0;
        qsa::Layer L1 = G.layer(l, qsa::kBudget);
        L1.ikey16 = nullptr;   // compare to exact full scores even with a Key16 copy
        for (size_t k = 0; k < rows.size(); ++k) {
            const int p = rows[k].pos;
            std::vector<float> t1 = tail_hist;
            for (int q = p & ~3; q < p; ++q)
                gen_host(D, Gpu::seed(seq, l), q, kOffIk + 512, 128, &t1[(size_t)l * 4 * 128 + (q & 3) * 128]);
            CK(cudaMemcpy(G.tail, t1.data(), ntail * 4, cudaMemcpyHostToDevice));
            const std::vector<qsa::Slot> one{{0, 1, p, 1, 0, {}}};
            G.upload_slots(one);
            G.gen_window(l, one, {seq});
            CK(qsa::forward(L1, 1, G.s));
            CK(cudaStreamSynchronize(G.s));
            const WinOut S = grab(G, l, 1);
            const int cg = (p + 1) / 4;
            // A16: a selecting row's u is the A16 form's, not the single row's bits (dense rows still are)
            const bool a16_row = g_a16 && g_kv8 && cg > qsa::kBudget;
            if (a16_row) {
                std::vector<double> sd(S.out.begin(), S.out.begin() + 4096);
                a16_vs_exact.add(&W.out[k * 4096], sd.data(), 4096);
                ++a16_rows;
            }
            bool same = same_bits(&S.qn[0], &W.qn[k * 4096], 4096) &&
                        (a16_row || same_bits(&S.out[0], &W.out[k * 4096], 4096)) &&
                        same_bits(&S.rwin[0], &W.rwin[k * 128], 128);
            if (cg > qsa::kBudget)
                same = same && same_bits(&S.iq[0], &W.iq[k * 512], 512) &&
                       std::memcmp(&S.sel[0], &W.sel[k * 512], 512 * 4) == 0;
            diff_rows += !same;
            if (cg > qsa::kBudget && rows_i[k] >= last_t0)
                check_tile_row(&tile_scores[(size_t)(rows_i[k] - last_t0) * g_ld_scores], &S.scores[0], cg,
                               &W.sel[k * 512], tc);
            W.scores.insert(W.scores.end(), S.scores.begin(), S.scores.end());   // the chunk keeps only one tile
        }
        const auto lay2 = G.read_layer(l);   // single rows rewrote their cells and group keys
        long diff_cells = 0;
        for (const RowSpec& R : rows) {
            for (int j = 0; j < 2; ++j)
                for (bool v : {false, true})
                    diff_cells += G.kcell(lay, 0, R.pos, j, v) != G.kcell(lay2, 0, R.pos, j, v);
            if (R.pos % 4 == 3) diff_cells += std::memcmp(G.kg(lay, 0, R.pos / 4), G.kg(lay2, 0, R.pos / 4), 512) != 0;
        }
        Stats st;
        check_window(G, l, qsa::kBudget, rows, W, lay, st);
        char nm2[128];
        std::snprintf(nm2, sizeof nm2, "%s (%zu of %d rows)", nm, rows.size(), np);
        print_stats(nm2, st);
        if (a16_rows)
            std::printf("A16 %-34s %ld selecting rows: u against the exact form's u %.2e (relative to the row's largest)\n",
                        nm, a16_rows, a16_vs_exact.max_rel);
        check(diff_rows == 0 && diff_cells == 0 && tail_bad == 0 && tc.bad_bound == 0 && tc.bad_exact == 0,
              "%-34s chunk vs single rows: %ld of %zu rows, %ld cells/keys differ in any bit; TAIL %ld off; "
              "last tile: %ld rows, %.0f candidates, %.0f exact per row (%ld rows all), bounds %ld off, exact %ld off",
              nm, diff_rows, rows.size(), diff_cells, tail_bad, tc.rows, tc.rows ? (double)tc.cand / tc.rows : 0.0,
              tc.rows ? (double)tc.exact / tc.rows : 0.0, tc.all, tc.bad_bound, tc.bad_exact);
    }
}

// pick's one-pass gather threshold (qsa::set_pick_wave_min): NIBBLER_PICK_WAVE_MIN=<groups> (>= 0, main), else the
// library's kPickWaveMin. Coverage runs: 512 sends every selecting row through the one-pass gather.
int g_wave_min = qsa::kPickWaveMin;
// pick's partitions per row (qsa::set_pick_parts, lever 32): NIBBLER_PICK_PARTS=<n> (main), else -1 (the library's
// policy). NIBBLER_AB=parts: tprompt's and tdecode's two graphs are pick without partitions (A) and with g_parts (B),
// tdecode's both with Key16.
int g_parts = -1;
bool g_ab_parts = false;

// One prompt chunk of np rows ending at context ctx, all 10 layers in one graph: us per layer and rows per second,
// for two forms of pick, one graph each, launched A B B A in one process: A every row with the older gathers (the
// threshold above every row's groups), B the threshold g_wave_min (with NIBBLER_AB=parts: A g_wave_min without
// partitions, B with g_parts). Then both forms' bounds and candidates (layer 9, every 32nd row of the last tile) and,
// layer by layer, their selections and outputs for every row of the chunk: they must be the same bits.
void time_prompt(Gpu& G, int ctx, int np, int tile) {
    g_pb.init();
    G.reset();
    G.assign(0, ctx);
    G.build_history(0, 100, 0, ctx - np);
    G.upload_slots({{0, np, ctx - np, np, 0, {}}});
    gen_kernel<<<np, 256, 0, G.s>>>(G.data_of(0).d_basis, Gpu::seed(100, 0), ctx - np, 0, kProj, g_pb.proj, kProj);
    CK(cudaGetLastError());
    std::vector<qsa::Layer> Ls;
    for (int l = 0; l < qsa::kLayers; ++l) Ls.push_back(g_pb.layer(G, l));
    const int form[2] = {g_ab_parts ? g_wave_min : INT_MAX, g_wave_min};
    const int parts[2] = {g_ab_parts ? 0 : g_parts, g_parts};
    const char* fname[2] = {g_ab_parts ? "pick now" : "no wave", g_ab_parts ? "pick parts" : "pick now"};
    cudaGraphExec_t ge[2];
    for (int v = 0; v < 2; ++v) {
        qsa::set_pick_wave_min(form[v]);
        qsa::set_pick_parts(parts[v]);
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(G.s, cudaStreamCaptureModeThreadLocal));
        for (const auto& L : Ls) CK(qsa::prompt(L, np, tile, G.s));
        CK(cudaStreamEndCapture(G.s, &g));
        CK(cudaGraphInstantiate(&ge[v], g, 0));
        CK(cudaGraphDestroy(g));
    }
    qsa::set_pick_wave_min(g_wave_min);
    qsa::set_pick_parts(g_parts);
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    auto once = [&](int v) {
        CK(cudaEventRecord(a, G.s));
        CK(cudaGraphLaunch(ge[v], G.s));
        CK(cudaEventRecord(b, G.s));
        CK(cudaEventSynchronize(b));
        float t = 0;
        CK(cudaEventElapsedTime(&t, a, b));
        return t * 1000.0 / qsa::kLayers;
    };
    for (int v : {0, 1, 1, 0}) (void)once(v);
    std::vector<double> us[2], ratio;
    const int rounds = ctx > 131072 ? 3 : 6;
    for (int round = 0; round < rounds; ++round) {   // A B B A
        double x[2], y[2];
        for (int v = 0; v < 2; ++v) x[v] = once(v);
        for (int v = 1; v >= 0; --v) y[v] = once(v);
        for (int v = 0; v < 2; ++v) us[v].push_back(x[v]), us[v].push_back(y[v]);
        ratio.push_back((x[1] + y[1]) / (x[0] + y[0]));
    }
    for (auto& u : us) std::sort(u.begin(), u.end());
    std::sort(ratio.begin(), ratio.end());
    for (int v = 0; v < 2; ++v) {   // the scratch of the last tile is form v's after its run
        (void)once(v);
        const auto lay = G.read_layer(qsa::kLayers - 1);
        const int t0 = (np - 1) / tile * tile;
        const std::vector<float> sc = d2h_rows(g_pb.scores, 0, np - t0, g_ld_scores);
        TileCheck tc;
        long groups = 0;
        for (int i = t0; i < np; i += 32) {
            const int cg = (ctx - np + i + 1) / 4;
            if (cg <= qsa::kBudget) continue;
            const std::vector<float> iq = d2h_rows(g_pb.iq, i, 1, 512);
            const std::vector<int32_t> sel = d2h_rows(g_pb.sel, i, 1, qsa::kBudget);
            std::vector<float> ex(cg);
            for (int g = 0; g < cg; ++g) ex[g] = score_twin(iq.data(), G.kg(lay, 0, g));
            check_tile_row(&sc[(size_t)(i - t0) * g_ld_scores], ex.data(), cg, sel.data(), tc);
            groups += cg;
        }
        if (tc.rows)
            std::printf("CAND ctx %7d (%s): %.0f candidates, %.0f scored exactly of %.0f groups per row (%ld of %ld rows "
                        "all), bounds %ld off, exact %ld off | S %.0f (max %ld, %ld rows over 8192), bins from c0's %.0f\n", ctx,
                        fname[v], (double)tc.cand / tc.rows, (double)tc.exact / tc.rows, (double)groups / tc.rows,
                        tc.all, tc.rows, tc.bad_bound, tc.bad_exact, tc.s_rows ? (double)tc.s_sum / tc.s_rows : 0.0,
                        tc.s_max, tc.s_over, tc.s_rows ? (double)tc.s_bound_sum / tc.s_rows : 0.0);
        if (tc.bad_bound || tc.bad_exact) ++g_fail;
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    for (auto& x : ge) CK(cudaGraphExecDestroy(x));
    // How much 8 neighbouring selecting rows share (layer 9's selection): distinct groups of the 8 rows over 512, and
    // distinct groups per 16-group chunk (one 64-cell chunk of each row) over 16. 1 = all rows the same, 8 = disjoint.
    const std::vector<int32_t> sel = d2h_rows(g_pb.sel, 0, np, qsa::kBudget);
    double u_all = 0, u_chunk = 0;
    int ng = 0;
    for (int r0 = 0; r0 + 8 <= np; r0 += 8) {
        if (((ctx - np + r0 + 1) >> 2) <= qsa::kBudget) continue;
        std::set<int> all;
        for (int r = r0; r < r0 + 8; ++r) all.insert(&sel[(size_t)r * 512], &sel[(size_t)r * 512 + 512]);
        u_all += all.size() / 512.0;
        for (int z = 0; z < 32; ++z) {
            std::set<int> c;
            for (int r = r0; r < r0 + 8; ++r) c.insert(&sel[(size_t)r * 512 + 16 * z], &sel[(size_t)r * 512 + 16 * z + 16]);
            u_chunk += c.size() / 16.0 / 32;
        }
        ++ng;
    }
    for (int v = 0; v < 2; ++v) {
        const double med = us[v][us[v].size() / 2];
        std::printf("TIME prompt ctx %7d rows %4d tile %3d %-10s | %9.1f us per layer median (best %9.1f) | %7.2f us per "
                    "row per layer, %6.0f rows/s for 10 layers%s",
                    ctx, np, tile, fname[v], med, us[v][0], med / np, np / (med * qsa::kLayers) * 1e6,
                    v ? "" : "\n");
    }
    std::printf(" | B/A per round: median %.3f, range %.3f .. %.3f | 8-row union %.2f, per chunk %.2f\n",
                ratio[ratio.size() / 2], ratio.front(), ratio.back(), ng ? u_all / ng : 0.0, ng ? u_chunk / ng : 0.0);
    // every row of the chunk, layer by layer: selection and u of the two forms bit for bit
    long sel_rows = 0, out_rows = 0, rows_sel = 0;
    for (int l = 0; l < qsa::kLayers; ++l) {
        std::vector<int32_t> s2[2];
        std::vector<float> o2[2];
        for (int v = 0; v < 2; ++v) {
            qsa::set_pick_wave_min(form[v]);
            qsa::set_pick_parts(parts[v]);
            CK(qsa::prompt(Ls[l], np, tile, G.s));
            CK(cudaStreamSynchronize(G.s));
            s2[v] = d2h_rows(g_pb.sel, 0, np, qsa::kBudget);
            o2[v] = d2h_rows(g_pb.out, 0, np, qsa::kOut);
        }
        for (int i = 0; i < np; ++i) {
            if (((ctx - np + i + 1) >> 2) <= qsa::kBudget) continue;
            ++rows_sel;
            sel_rows += std::memcmp(&s2[0][(size_t)i * 512], &s2[1][(size_t)i * 512], 512 * 4) != 0;
            out_rows += !same_bits(&o2[0][(size_t)i * qsa::kOut], &o2[1][(size_t)i * qsa::kOut], qsa::kOut);
        }
    }
    qsa::set_pick_wave_min(g_wave_min);
    qsa::set_pick_parts(g_parts);
    check(sel_rows == 0 && out_rows == 0,
          "ctx %7d, %d rows, 10 layers: %s vs %s: %ld of %ld selecting rows' selections, %ld rows' u differ "
          "in any bit", ctx, np, fname[1], fname[0], sel_rows, rows_sel, out_rows);
    std::fflush(stdout);
}

// The selecting rows' attention alone (qsa::prompt_sel, prompt()'s last launch) of one chunk of np rows ending at
// ctx, 10 layers in one graph after one prompt() per layer: us per layer of the exact form and (kv8) the A16 form,
// launched A B B A. Layer l reads its own pool block and the selection of layer 9 (sel and qn are shared scratch): the
// same access pattern as the engine's. Then every selecting row's u, every layer: the exact form against attend +
// merge (the decode path, windows of g_rows_cap chunk rows over the same qn, sel, gates and pool) bit for bit, the
// A16 form against the exact u within 2^-7 of the row's largest |u| (README "A16").
void time_sel(Gpu& G, int ctx, int np, int tile) {
    g_pb.init();
    G.reset();
    G.assign(0, ctx);
    G.build_history(0, 100, 0, ctx - np);
    G.upload_slots({{0, np, ctx - np, np, 0, {}}});
    gen_kernel<<<np, 256, 0, G.s>>>(G.data_of(0).d_basis, Gpu::seed(100, 0), ctx - np, 0, kProj, g_pb.proj, kProj);
    CK(cudaGetLastError());
    for (int l = 0; l < qsa::kLayers; ++l) CK(qsa::prompt(g_pb.layer(G, l), np, tile, G.s));
    CK(cudaStreamSynchronize(G.s));
    const int kV = g_kv8 ? 2 : 1;   // exact, A16 (kv8 only)
    const char* nm[2] = {"exact", "A16"};
    cudaGraphExec_t ge[2] = {};
    for (int v = 0; v < kV; ++v) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(G.s, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < qsa::kLayers; ++l) {
            qsa::Layer L = g_pb.layer(G, l);
            L.a16 = v == 1;
            CK(qsa::prompt_sel(L, np, G.s));
        }
        CK(cudaStreamEndCapture(G.s, &g));
        CK(cudaGraphInstantiate(&ge[v], g, 0));
        CK(cudaGraphDestroy(g));
    }
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    // one launch at a time in the order A B B A, 1 warm-up round, then 8 rounds: drift and heat hit both alike
    auto once = [&](int v) {
        CK(cudaEventRecord(a, G.s));
        CK(cudaGraphLaunch(ge[v], G.s));
        CK(cudaEventRecord(b, G.s));
        CK(cudaEventSynchronize(b));
        float t = 0;
        CK(cudaEventElapsedTime(&t, a, b));
        return t * 1000.0 / qsa::kLayers;
    };
    for (int v = 0; v < kV; ++v) (void)once(v);
    std::vector<double> us[2], ratio;
    const int rounds = ctx > 131072 ? 3 : 8;
    for (int round = 0; round < rounds; ++round) {
        double x[2] = {}, y[2] = {};
        for (int v = 0; v < kV; ++v) x[v] = once(v);
        for (int v = kV - 1; v >= 0; --v) y[v] = once(v);
        for (int v = 0; v < kV; ++v) us[v].push_back(x[v]), us[v].push_back(y[v]);
        if (kV == 2) ratio.push_back((x[1] + y[1]) / (x[0] + y[0]));
    }
    for (auto& u : us) std::sort(u.begin(), u.end());
    std::sort(ratio.begin(), ratio.end());
    for (int v = 0; v < kV; ++v) {
        std::printf("TIME sel ctx %7d rows %4d (%s) %-5s | %9.1f us per layer median (best %9.1f)", ctx, np,
                    g_kv8 ? "kv8" : "BF16", nm[v], us[v][us[v].size() / 2], us[v][0]);
        if (v == 1)
            std::printf(" | A16/exact per round: median %.3f, range %.3f .. %.3f", ratio[ratio.size() / 2],
                        ratio.front(), ratio.back());
        std::printf("\n");
    }
    std::fflush(stdout);
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    for (int v = 0; v < kV; ++v) CK(cudaGraphExecDestroy(ge[v]));
    // u of every selecting row, every layer: prompt_sel against attend + merge over the same inputs
    int r0 = 0;   // the chunk's first selecting row
    while (r0 < np && ((ctx - np + r0 + 1) >> 2) <= qsa::kBudget) ++r0;
    long rows = 0, bad = 0;
    Err e16;
    for (int l = 0; l < qsa::kLayers; ++l) {
        G.upload_slots({{0, np, ctx - np, np, 0, {}}});   // the chunk's slot (the reference windows replace it)
        std::vector<float> o2[2];
        for (int v = 0; v < kV; ++v) {
            qsa::Layer L = g_pb.layer(G, l);
            L.a16 = v == 1;
            CK(cudaMemset(g_pb.out, 0xff, (size_t)np * qsa::kOut * sizeof(float)));
            CK(qsa::prompt_sel(L, np, G.s));
            CK(cudaStreamSynchronize(G.s));
            o2[v] = d2h_rows(g_pb.out, 0, np, qsa::kOut);
        }
        for (int b0 = r0; b0 < np; b0 += g_rows_cap) {   // the reference: a window of chunk rows b0 .. b0 + nb - 1
            const int nb = std::min(g_rows_cap, np - b0);
            G.upload_slots({{0, nb, ctx - np + b0, nb, 0, {}}});
            qsa::Layer R = G.layer(l, qsa::kBudget);
            R.q = g_pb.proj + (size_t)b0 * kProj;   // the gates
            R.qn = g_pb.qn + (size_t)b0 * qsa::kHeads * qsa::kDim;
            R.sel = g_pb.sel + (size_t)b0 * qsa::kBudget;
            CK(cudaMemset(G.out, 0xff, (size_t)nb * qsa::kOut * sizeof(float)));
            CK(qsa::attend(R, nb, G.s));
            CK(qsa::merge(R, nb, G.s));
            CK(cudaStreamSynchronize(G.s));
            const std::vector<float> ref = G.d2h(G.out, (size_t)nb * qsa::kOut);
            for (int i = 0; i < nb; ++i) {
                const size_t r = (size_t)(b0 + i) * qsa::kOut;
                ++rows;
                bad += !same_bits(&ref[(size_t)i * qsa::kOut], &o2[0][r], qsa::kOut);
                if (kV == 2) {
                    const std::vector<double> want(ref.begin() + (size_t)i * qsa::kOut,
                                                   ref.begin() + (size_t)(i + 1) * qsa::kOut);
                    e16.add(&o2[1][r], want.data(), qsa::kOut);
                }
            }
        }
    }
    check(rows > 0 && bad == 0, "ctx %7d, %d rows, 10 layers (%s): prompt_sel exact vs attend + merge: %ld of %ld "
          "selecting rows' u differ in any bit", ctx, np, g_kv8 ? "kv8" : "BF16", bad, rows);
    if (kV == 2)
        check(e16.max_rel < 0x1p-7, "ctx %7d, %d rows, 10 layers (kv8): prompt_sel A16 vs exact: largest error %.2e of "
              "the row's largest |u| over %ld rows (bound 2^-7 = %.2e)", ctx, np, e16.max_rel, rows, 0x1p-7);
    G.upload_slots({{0, np, ctx - np, np, 0, {}}});
    std::fflush(stdout);
}

// ---- timing ----------------------------------------------------------------------------------------------------
struct TimeRow {
    double us_layer, us_kernel[5];
};

void time_case(Gpu& G, int ctx, int n) {
    G.reset();
    std::vector<qsa::Slot> sl;
    std::vector<int> seqs;
    if (ctx < n) {   // n slots of one token each
        for (int i = 0; i < n; ++i) {
            G.assign(i, ctx);
            G.build_history(i, 100 + i, 0, ctx - 1);
            sl.push_back({i, 1, ctx - 1, 1, i, {}});
            seqs.push_back(100 + i);
        }
    } else {
        G.assign(0, ctx);
        G.build_history(0, 100, 0, ctx - n);
        sl.push_back({0, n, ctx - n, n, 0, {}});
        seqs.push_back(100);
    }
    G.upload_slots(sl);
    std::vector<qsa::Layer> Ls;
    for (int l = 0; l < qsa::kLayers; ++l) {
        G.gen_window(l, sl, seqs);   // the same projections buffer for all layers: the last layer's rows
        Ls.push_back(G.layer(l, qsa::kBudget));
        Ls.back().rwin = G.rwin + (size_t)l * qsa::scratch_rwin(g_rows_cap);
    }
    CK(cudaStreamSynchronize(G.s));
    for (auto& L : Ls) CK(qsa::forward(L, n, G.s));   // fills sel etc. so that kernel-only graphs read valid data
    CK(cudaStreamSynchronize(G.s));
    // unique bytes of one layer: K and V of both heads for the cells of all rows (as selected), group keys once
    const WinOut W = grab(G, 0, n);
    std::set<std::pair<int, int>> cells;
    double kg_bytes = 0;
    for (const auto& s : sl) {
        int cgmax = 0;
        for (int i = 0; i < s.nrows; ++i) {
            const int r = s.row0 + i, pos = s.pos0 + i, T = pos + 1, cg = T / 4;
            cgmax = std::max(cgmax, cg);
            if (cg <= qsa::kBudget) {
                for (int c = 0; c < T; ++c) cells.insert({s.state, c});
            } else {
                for (int k = 0; k < qsa::kBudget; ++k)
                    for (int j = 0; j < 4; ++j) cells.insert({s.state, 4 * W.sel[(size_t)r * 512 + k] + j});
                for (int c = 4 * cg; c < T; ++c) cells.insert({s.state, c});
            }
        }
        if (cgmax > qsa::kBudget) kg_bytes += cgmax * 512.0;
    }
    const double kv_bytes = cells.size() * 2048.0;
    // Graphs of the first k kernels of forward (k = 1..5); a kernel's time is the difference of two prefixes. A graph
    // of one kernel alone would not do: select clears the histogram score fills, attend reads what select wrote.
    auto run_graph = [&](int upto) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(G.s, cudaStreamCaptureModeThreadLocal));
        for (const auto& L : Ls) {
            if (upto >= 5) CK(qsa::forward(L, n, G.s));
            else {
                CK(qsa::prep(L, n, G.s));
                if (upto >= 2) CK(qsa::score(L, n, G.s));
                if (upto >= 3) CK(qsa::select(L, n, G.s));
                if (upto >= 4) CK(qsa::attend(L, n, G.s));
            }
        }
        CK(cudaStreamEndCapture(G.s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        std::vector<float> ms;
        for (int rep = 0; rep < 23; ++rep) {
            CK(cudaEventRecord(a, G.s));
            CK(cudaGraphLaunch(ge, G.s));
            CK(cudaEventRecord(b, G.s));
            CK(cudaEventSynchronize(b));
            float t = 0;
            CK(cudaEventElapsedTime(&t, a, b));
            if (rep >= 3) ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        CK(cudaEventDestroy(a));
        CK(cudaEventDestroy(b));
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
        return std::make_pair(ms[0] * 1000.0 / qsa::kLayers, ms[ms.size() / 2] * 1000.0 / qsa::kLayers);
    };
    const auto all = run_graph(5);
    double k[5], prev = 0;
    for (int i = 0; i < 5; ++i) {
        const double t = i == 4 ? all.first : run_graph(i + 1).first;
        k[i] = t - prev, prev = t;
    }
    const double bytes = kv_bytes + kg_bytes;
    std::printf("TIME ctx %7d  N %d | layer %7.2f us best %7.2f median | prep %5.2f score %6.2f select %5.2f attend %6.2f "
                "merge %5.2f | bytes %6.2f MB (KV %5.2f, KG %5.2f) -> %6.2f us at 280 GB/s, %5.1f GB/s\n",
                ctx, n, all.first, all.second, k[0], k[1], k[2], k[3], k[4], bytes / 1e6, kv_bytes / 1e6,
                kg_bytes / 1e6, bytes / 280e3, bytes / all.first / 1e3);
    std::fflush(stdout);
}

// ---- Key16: decode windows select from the f16 copy (tdecode) ---------------------------------------------------
// f32 -> f16 bits, rounded to nearest even (overflow to inf), then f16 subnormals as +0: the kernels' f16x2_bits.
uint32_t f16_host(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    x &= 0x7fffffffu;
    uint32_t h;
    if (x > 0x7f800000u) h = 0x7e00u;
    else if (x >= 0x477ff000u) h = 0x7c00u;   // >= 65520: inf (and inf itself)
    else if (x < 0x38800000u) h = (uint32_t)std::nearbyint(std::ldexp((double)std::fabs(f), 24));   // up to 0x400
    else {
        h = ((((x >> 23) - 127 + 15) << 10) | ((x & 0x7fffffu) >> 13));
        const uint32_t rem = x & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    }
    h |= sign;
    return (h & 0x7c00u) ? h : 0u;
}
// A group key's copy (qsa.h Key16): 64 words in fragment order, and the real B1, B2 (double) its norms must bound.
struct K16Twin {
    uint32_t w[64];
    double b1, b2;
};
K16Twin key16_twin(const float* k) {
    K16Twin o{};
    uint32_t h[128];
    double a = 0, d = 0;
    for (int i = 0; i < 128; ++i) {
        h[i] = f16_host(k[i]);
        const double dx = (double)k[i] - (double)half_f(h[i]);
        a += (double)k[i] * k[i], d += dx * dx;
    }
    for (int t = 0; t < 4; ++t)
        for (int kk = 0; kk < 8; ++kk)
            for (int hf = 0; hf < 2; ++hf) {
                const int d0 = 16 * kk + 2 * t + 8 * hf;
                o.w[(t * 8 + kk) * 2 + hf] = h[d0] | (h[d0 + 1] << 16);
            }
    o.b1 = std::sqrt(a);
    const double dn = std::sqrt(d);
    o.b2 = dn + std::ldexp(1.0, -14) * (o.b1 + dn);
    return o;
}
// The copy of group g (state 0, layer l) against the twin of its f32 key: words equal, norms >= the real values and
// within 2^-20 of them (rounded-up sums of 128 squares). Returns the groups that differ.
long check_copy(Gpu& G, int l, int state, int ng, std::vector<uint8_t>* planted_upload = nullptr) {
    const auto lay = G.read_layer(l);
    std::vector<uint8_t> blk(qsa::kK16Layer);
    long bad = 0;
    int cur_page = -1;
    for (int g = 0; g < ng; ++g) {
        const int page = G.h_pages[(size_t)state * g_pool_pages + 4 * g / qsa::kPageTokens];
        if (page != cur_page) {
            CK(cudaMemcpy(blk.data(), G.ikey16 + (size_t)page * qsa::kK16Page + (size_t)l * qsa::kK16Layer, blk.size(),
                          cudaMemcpyDeviceToHost));
            cur_page = page;
        }
        const K16Twin tw = key16_twin(G.kg(lay, state, g));
        const uint8_t* e = blk.data() + (size_t)(g % 64) * 256;
        float nb[2];
        std::memcpy(nb, blk.data() + qsa::kK16Norms + (size_t)(g % 64) * 8, 8);
        const bool fin = std::isfinite(tw.b1) && std::isfinite(tw.b2);
        const bool ok = std::memcmp(e, tw.w, 256) == 0 &&
                        (fin ? nb[0] >= tw.b1 && nb[1] >= tw.b2 && nb[0] <= tw.b1 * (1 + 0x1p-20) + 0x1p-90 &&
                                   nb[1] <= tw.b2 * (1 + 0x1p-20) + 0x1p-90
                             : !(nb[0] < INFINITY && nb[1] < INFINITY));
        bad += !ok;
    }
    (void)planted_upload;
    return bad;
}
// After plant_keys (f32 keys written from the host): their copies from the twin, norms rounded up from double.
void plant_copies(Gpu& G, int l, int ng) {
    const auto lay = G.read_layer(l);
    for (int g = 1; g < ng; ++g) {
        const K16Twin tw = key16_twin(G.kg(lay, 0, g));
        const int page = G.h_pages[4 * g / qsa::kPageTokens];
        uint8_t* blk = G.ikey16 + (size_t)page * qsa::kK16Page + (size_t)l * qsa::kK16Layer;
        const float nb[2] = {std::nextafter(std::nextafter((float)tw.b1, INFINITY), INFINITY),
                             std::nextafter(std::nextafter((float)tw.b2, INFINITY), INFINITY)};
        CK(cudaMemcpy(blk + (size_t)(g % 64) * 256, tw.w, 256, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(blk + qsa::kK16Norms + (size_t)(g % 64) * 8, nb, 8, cudaMemcpyHostToDevice));
    }
}

// One decode window at context ctx: slot 0 with n rows at ctx - n .. ctx - 1 (history before), optionally a leaf
// entry beside row 1 (another token at ctx - n + 1) and planted keys (plant_keys' kinds). Layer by layer, the window
// runs forward() with score + select (A) and with Key16's bound16 + pick (B) on the same inputs: the selections and
// u of every row must be the same bits. B's bounds of every row of layer 9 (and of `brows` rows elsewhere) are checked
// against the twin's exact scores (lb <= s <= U(lb), candidates, sure ones; check_tile_row). With timing: graphs of
// 10 layers, A B B A, and each form's kernels (prefix graphs).
void decode_case(Gpu& G, const char* name, int ctx, int n, bool leaf, int plant, bool timing) {
    G.reset();
    G.assign(0, ctx + 4);
    G.build_history(0, 100, 0, ctx - n);
    std::vector<qsa::Slot> sl{{0, n, ctx - n, n, 0, 0, 0, 0}};
    std::vector<int> seqs{100};
    if (leaf) {
        sl.push_back({n, 1, ctx - n + 1, 0, 0, 1, 0, 0});   // anchor: 1 + the window row of position ctx - n (row 0)
        seqs.push_back(777);
    }
    const int rows = n + (leaf ? 1 : 0);
    if (plant)
        for (int l = 0; l < qsa::kLayers; ++l) {
            plant_keys(G, l, (ctx - n) / 4, plant);
            plant_copies(G, l, (ctx - n) / 4);
        }
    G.upload_slots(sl);
    std::vector<qsa::Layer> A, B;
    for (int l = 0; l < qsa::kLayers; ++l) {
        B.push_back(G.layer(l, qsa::kBudget));
        A.push_back(B.back());
        if (!g_ab_parts) A.back().ikey16 = nullptr;
    }
    // exactness, layer by layer (each layer with its own projections)
    long sel_bad = 0, out_bad = 0, nsel = 0;
    TileCheck tc;
    for (int l = 0; l < qsa::kLayers; ++l) {
        G.gen_window(l, sl, seqs);
        if (g_ab_parts) qsa::set_pick_parts(0);
        CK(qsa::forward(A[l], rows, G.s));
        CK(cudaStreamSynchronize(G.s));
        const auto sa = G.d2h(reinterpret_cast<const float*>(G.sel), (size_t)rows * qsa::kBudget);
        const auto oa = G.d2h(G.out, (size_t)rows * qsa::kOut);
        qsa::set_pick_parts(g_parts);
        CK(qsa::forward(B[l], rows, G.s));
        CK(cudaStreamSynchronize(G.s));
        const auto sb = G.d2h(reinterpret_cast<const float*>(G.sel), (size_t)rows * qsa::kBudget);
        const auto ob = G.d2h(G.out, (size_t)rows * qsa::kOut);
        std::vector<int> pos(rows);
        for (int i = 0; i < n; ++i) pos[i] = ctx - n + i;
        if (leaf) pos[n] = ctx - n + 1;
        for (int r = 0; r < rows; ++r) {
            if (((pos[r] + 1) >> 2) <= qsa::kBudget) continue;
            ++nsel;
            sel_bad += !same_bits(&sa[(size_t)r * 512], &sb[(size_t)r * 512], 512);
            out_bad += !same_bits(&oa[(size_t)r * qsa::kOut], &ob[(size_t)r * qsa::kOut], qsa::kOut);
        }
        if (l == qsa::kLayers - 1 || l == 0) {   // B's scratch rows: the bounds against the twin's exact scores
            const auto lay = G.read_layer(l);
            const auto sc = G.d2h(G.scores, (size_t)rows * g_ld_scores);
            const auto iq = G.d2h(G.iq, (size_t)rows * 512);
            std::vector<float> leafkey(128);
            if (leaf)
                CK(cudaMemcpy(leafkey.data(), G.leaf_kv + (size_t)l * qsa::kLeafKvBytes + qsa::kLeafKg + (size_t)n * 512, 512,
                              cudaMemcpyDeviceToHost));
            for (int r = 0; r < rows; ++r) {
                const int cg = (pos[r] + 1) >> 2;
                if (cg <= qsa::kBudget || (ctx > 300000 && r % 4 && r != rows - 1)) continue;   // deep: every 4th row
                std::vector<float> ex(cg);
                const bool lr = leaf && r == n, lg = lr && (pos[r] & 3) == 3;
                for (int g = 0; g < cg; ++g)
                    ex[g] = score_twin(&iq[(size_t)r * 512], lg && g == cg - 1 ? leafkey.data() : G.kg(lay, 0, g));
                check_tile_row(&sc[(size_t)r * g_ld_scores], ex.data(), cg, reinterpret_cast<const int32_t*>(&sb[(size_t)r * 512]), tc);
            }
        }
    }
    const bool leaf_closes = leaf && ((ctx - n + 1) & 3) == 3;
    std::printf("CAND decode ctx %7d rows %2d%s: %.0f candidates, %.0f scored exactly per row (%ld rows, %ld all), "
                "bounds %ld off, exact %ld off\n", ctx, rows, leaf ? (leaf_closes ? " + leaf closing its group" : " + leaf") : "",
                tc.rows ? (double)tc.cand / tc.rows : 0.0, tc.rows ? (double)tc.exact / tc.rows : 0.0, tc.rows, tc.all,
                tc.bad_bound, tc.bad_exact);
    check(sel_bad == 0 && out_bad == 0 && tc.bad_bound == 0 && tc.bad_exact == 0,
          "%s: score + select vs Key16 (bound16 + pick), 10 layers: %ld of %ld selecting rows' selections, %ld rows' u "
          "differ in any bit; bounds %ld off, exact %ld off",
          name, sel_bad, nsel, out_bad, tc.bad_bound, tc.bad_exact);
    // the copy mirrors the f32 keys: history (prep's KV-only form), window rows, and after a commit that keeps the
    // leaf (take), the leaf's group
    if (leaf && !plant) {
        std::vector<qsa::Slot> kept(sl);
        kept[0].keep = 2, kept[0].take = 1 + n;
        G.upload_slots(kept);
        qsa::Commit c = G.commit_args(G.slots, kMaxSlots, G.rwin, qsa::scratch_rwin(g_rows_cap));
        c.leaf_kv = G.leaf_kv, c.leaf_layer_stride = qsa::kLeafKvBytes, c.pool = G.pool, c.pages = G.pages;
        c.ld_pages = g_pool_pages, c.ikey16 = G.ikey16, c.ikey16_leaf = g_pool_pages;
        CK(qsa::commit(c, G.s, false));
        CK(cudaStreamSynchronize(G.s));
    }
    if (!plant) {
        long bad = 0;
        const int ng = (ctx - n + (leaf ? 2 : n)) / 4;
        for (int l = 0; l < qsa::kLayers; l += (ctx > 300000 ? 9 : 1)) bad += check_copy(G, l, 0, ng);
        check(bad == 0, "%s: Key16 copy of %d groups (state 0%s) equals the twin of the f32 keys: %ld differ", name, ng,
              leaf ? ", after the commit that keeps the leaf" : "", bad);
    }
    if (!timing) return;
    G.upload_slots(sl);
    for (int l = 0; l < qsa::kLayers; ++l) G.gen_window(l, sl, seqs);   // the last layer's projections for every layer
    CK(cudaStreamSynchronize(G.s));
    auto graph = [&](const std::vector<qsa::Layer>& Ls, int upto) {   // the first `upto` of forward's 5 launches
        qsa::set_pick_parts(g_ab_parts && &Ls == &A ? 0 : g_parts);
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(G.s, cudaStreamCaptureModeThreadLocal));
        for (const auto& L : Ls) {
            if (upto >= 5) CK(qsa::forward(L, rows, G.s));
            else {
                CK(qsa::prep(L, rows, G.s));
                if (upto >= 2) CK(L.ikey16 ? qsa::bound16(L, rows, G.s) : qsa::score(L, rows, G.s));
                if (upto >= 3) CK(L.ikey16 ? qsa::pick(L, rows, G.s) : qsa::select(L, rows, G.s));
                if (upto >= 4) CK(qsa::attend(L, rows, G.s));
            }
        }
        CK(cudaStreamEndCapture(G.s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphDestroy(g));
        return ge;
    };
    cudaEvent_t ea, eb;
    CK(cudaEventCreate(&ea));
    CK(cudaEventCreate(&eb));
    auto once = [&](cudaGraphExec_t ge) {
        CK(cudaEventRecord(ea, G.s));
        CK(cudaGraphLaunch(ge, G.s));
        CK(cudaEventRecord(eb, G.s));
        CK(cudaEventSynchronize(eb));
        float t = 0;
        CK(cudaEventElapsedTime(&t, ea, eb));
        return t * 1000.0 / qsa::kLayers;
    };
    cudaGraphExec_t full[2] = {graph(A, 5), graph(B, 5)};
    for (int v : {0, 1, 1, 0}) (void)once(full[v]);
    std::vector<double> us[2], ratio;
    for (int round = 0; round < 8; ++round) {   // A B B A
        double x[2], y[2];
        for (int v = 0; v < 2; ++v) x[v] = once(full[v]);
        for (int v = 1; v >= 0; --v) y[v] = once(full[v]);
        for (int v = 0; v < 2; ++v) us[v].push_back(x[v]), us[v].push_back(y[v]);
        ratio.push_back((x[1] + y[1]) / (x[0] + y[0]));
    }
    for (auto& u : us) std::sort(u.begin(), u.end());
    std::sort(ratio.begin(), ratio.end());
    // kernels: differences of prefix graphs (best of 9 launches each)
    double k[2][5];
    for (int v = 0; v < 2; ++v) {
        double prev = 0;
        for (int upto = 1; upto <= 5; ++upto) {
            cudaGraphExec_t ge = upto == 5 ? full[v] : graph(v ? B : A, upto);
            double best = 1e30;
            for (int rep = 0; rep < 9; ++rep) best = std::min(best, once(ge));
            if (upto < 5) CK(cudaGraphExecDestroy(ge));
            k[v][upto - 1] = best - prev, prev = best;
        }
    }
    qsa::set_pick_parts(g_parts);
    const char* nm[2] = {g_ab_parts ? "key16" : "score+select", g_ab_parts ? "key16+parts" : "key16"};
    for (int v = 0; v < 2; ++v)
        std::printf("TIME decode ctx %7d rows %2d (%s) %-12s | %8.1f us per layer median (best %8.1f) | prep %5.1f %s %7.1f "
                    "%s %6.1f attend %6.1f merge %5.1f\n",
                    ctx, rows, g_kv8 ? "kv8" : "BF16", nm[v], us[v][us[v].size() / 2], us[v][0], k[v][0],
                    v || g_ab_parts ? "bound16" : "score", k[v][1], v || g_ab_parts ? "pick" : "select", k[v][2], k[v][3],
                    k[v][4]);
    std::printf("TIME decode ctx %7d rows %2d key16/old per round: median %.3f, range %.3f .. %.3f\n", ctx, rows,
                ratio[ratio.size() / 2], ratio.front(), ratio.back());
    std::fflush(stdout);
    for (auto& x : full) CK(cudaGraphExecDestroy(x));
    CK(cudaEventDestroy(ea));
    CK(cudaEventDestroy(eb));
}

// ---- A B across builds: today's bits (dump / cmpdump) and the prep kernel's time (tprep) --------------------------
// A variant changes the layer arguments and the slot table of a run before its launch (rows: the run's rows).
using Tweak = void (*)(qsa::Layer& L, std::vector<qsa::Slot>& sl, int rows);

struct Section {
    std::string name;
    std::vector<uint8_t> bytes;
};
template <class T> void put(std::vector<Section>& out, const std::string& name, const T* p, size_t n) {
    out.push_back({name, std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(p), reinterpret_cast<const uint8_t*>(p + n))});
}
// K and V cells (as kcell gives them) and the group keys of the rows at positions [p0, p0 + n) of state 0.
void put_cells(std::vector<Section>& out, const std::string& name, const Gpu& G, int l, int p0, int n) {
    const auto lay = G.read_layer(l);
    std::vector<uint16_t> c;
    std::vector<float> kg;
    for (int p = p0; p < p0 + n; ++p) {
        for (int j = 0; j < 2; ++j)
            for (bool v : {false, true}) {
                const auto x = G.kcell(lay, 0, p, j, v);
                c.insert(c.end(), x.begin(), x.end());
            }
        if (p % 4 == 3) kg.insert(kg.end(), G.kg(lay, 0, p / 4), G.kg(lay, 0, p / 4) + 128);
    }
    put(out, name + " cells", c.data(), c.size());
    put(out, name + " group keys", kg.data(), kg.size());
}

// A fixed window (ctx 2,060, 8 rows: dense and selecting) and a fixed prompt chunk (1,901..2,200, tiles of 100,
// across the 2,051 border), layers 3 and 23: every output as a list of sections.
std::vector<Section> ab_run(Gpu& G, Tweak tw) {
    std::vector<Section> out;
    {
        G.reset();
        G.assign(0, 2060);
        G.build_history(0, 50, 0, 2052);
        const std::vector<float> tail_hist = G.d2h(G.tail, (size_t)kMaxStates * qsa::kTailFloats);
        for (int l = 0; l < 2; ++l) {
            CK(cudaMemcpy(G.tail, tail_hist.data(), tail_hist.size() * 4, cudaMemcpyHostToDevice));
            std::vector<qsa::Slot> sl{{0, 8, 2052, 8, 0, {}}};
            qsa::Layer L = G.layer(l, qsa::kBudget);
            if (tw) tw(L, sl, 8);
            G.upload_slots(sl);
            G.gen_window(l, {{0, 8, 2052, 8, 0, {}}}, {50});
            CK(qsa::forward(L, g_rows_cap, G.s));
            CK(qsa::commit(G.commit_args(G.slots, kMaxSlots, G.rwin, qsa::scratch_rwin(g_rows_cap)), G.s));
            CK(cudaStreamSynchronize(G.s));
            const WinOut W = grab(G, l, 8);
            const std::string nm = "window layer " + std::to_string(l);
            put(out, nm + " qn", W.qn.data(), W.qn.size());
            put(out, nm + " iq", W.iq.data(), W.iq.size());
            put(out, nm + " out", W.out.data(), W.out.size());
            put(out, nm + " rwin", W.rwin.data(), W.rwin.size());
            put(out, nm + " sel", W.sel.data(), W.sel.size());
            put_cells(out, nm, G, l, 2052, 8);
            const std::vector<float> t = G.d2h(G.tail, qsa::kTailFloats);
            put(out, nm + " TAIL", t.data(), t.size());
        }
    }
    {
        g_pb.init();
        G.reset();
        const int p0 = 1901, np = 300;
        G.assign(0, p0 + np);
        G.build_history(0, 51, 0, p0);
        const std::vector<float> tail_hist = G.d2h(G.tail, (size_t)kMaxStates * qsa::kTailFloats);
        for (int l = 0; l < 2; ++l) {
            CK(cudaMemcpy(G.tail, tail_hist.data(), tail_hist.size() * 4, cudaMemcpyHostToDevice));
            std::vector<qsa::Slot> sl{{0, np, p0, np, 0, {}}};
            qsa::Layer L = g_pb.layer(G, l);
            if (tw) tw(L, sl, np);
            G.upload_slots(sl);
            gen_kernel<<<np, 256, 0, G.s>>>(G.data_of(l).d_basis, Gpu::seed(51, l), p0, 0, kProj, g_pb.proj, kProj);
            CK(cudaGetLastError());
            CK(qsa::prompt(L, np, 100, G.s));
            CK(qsa::commit(G.commit_args(G.slots, kMaxSlots, g_pb.rwin, qsa::scratch_rwin(kPromptCap)), G.s));
            CK(cudaStreamSynchronize(G.s));
            const std::string nm = "prompt layer " + std::to_string(l);
            const auto qn = d2h_rows(g_pb.qn, 0, np, 4096);
            const auto iq = d2h_rows(g_pb.iq, 0, np, 512);
            const auto o = d2h_rows(g_pb.out, 0, np, 4096);
            const auto rw = d2h_rows(L.rwin, 0, np, 128);
            const auto se = d2h_rows(g_pb.sel, 0, np, qsa::kBudget);
            put(out, nm + " qn", qn.data(), qn.size());
            put(out, nm + " iq", iq.data(), iq.size());
            put(out, nm + " out", o.data(), o.size());
            put(out, nm + " rwin", rw.data(), rw.size());
            put(out, nm + " sel", se.data(), se.size());
            put_cells(out, nm, G, l, p0, np);
            const std::vector<float> t = G.d2h(G.tail, qsa::kTailFloats);
            put(out, nm + " TAIL", t.data(), t.size());
        }
    }
    return out;
}

void ab_write(const char* path, const std::vector<Section>& s) {
    FILE* f = std::fopen(path, "wb");
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", path);
        std::exit(1);
    }
    for (const Section& x : s) {
        const uint32_t nl = (uint32_t)x.name.size();
        const uint64_t nb = x.bytes.size();
        std::fwrite(&nl, 4, 1, f), std::fwrite(x.name.data(), 1, nl, f), std::fwrite(&nb, 8, 1, f);
        std::fwrite(x.bytes.data(), 1, nb, f);
    }
    std::fclose(f);
}
std::vector<Section> ab_read(const char* path) {
    std::vector<Section> s;
    FILE* f = std::fopen(path, "rb");
    if (!f) {
        std::fprintf(stderr, "cannot read %s\n", path);
        std::exit(1);
    }
    for (;;) {
        uint32_t nl = 0;
        uint64_t nb = 0;
        if (std::fread(&nl, 4, 1, f) != 1) break;
        Section x;
        x.name.resize(nl);
        if (std::fread(x.name.data(), 1, nl, f) != nl || std::fread(&nb, 8, 1, f) != 1) std::exit(1);
        x.bytes.resize(nb);
        if (std::fread(x.bytes.data(), 1, nb, f) != nb) std::exit(1);
        s.push_back(std::move(x));
    }
    std::fclose(f);
    return s;
}
// Sections of got that differ from want (name, size or any byte); prints each. A TAIL section is compared only in the
// block of its own layer: commit() also writes the other 9 layers' blocks, from their rwin scratch, which holds
// whatever earlier runs in the process left there.
long diff_sections(const std::vector<Section>& got, const std::vector<Section>& want, size_t& bytes, size_t& diff) {
    long bad = 0;
    for (size_t i = 0; i < std::max(got.size(), want.size()); ++i) {
        if (i >= got.size() || i >= want.size() || got[i].name != want[i].name || got[i].bytes.size() != want[i].bytes.size()) {
            ++bad;
            continue;
        }
        const std::string& nm = got[i].name;
        size_t b0 = 0, b1 = got[i].bytes.size();
        if (nm.size() > 5 && nm.compare(nm.size() - 5, 5, " TAIL") == 0) {
            const int l = nm[nm.find("layer ") + 6] - '0';
            b0 = (size_t)l * 4 * qsa::kIdxDim * 4, b1 = b0 + 4 * qsa::kIdxDim * 4;
        }
        size_t d = 0;
        for (size_t k = b0; k < b1; ++k) d += got[i].bytes[k] != want[i].bytes[k];
        if (d) std::printf("  section %-40s %zu of %zu bytes differ\n", nm.c_str(), d, b1 - b0);
        bad += d != 0, bytes += b1 - b0, diff += d;
    }
    return bad;
}
// The run of variant tw against want (another build's stream, or another variant): every section byte for byte.
void ab_compare(Gpu& G, const std::vector<Section>& want, Tweak tw, const char* name, const char* against) {
    const std::vector<Section> got = ab_run(G, tw);
    size_t bytes = 0, diff = 0;
    const long bad = diff_sections(got, want, bytes, diff);
    check(bad == 0 && !want.empty(), "%-52s vs %s: %zu sections, %zu of %zu bytes differ", name, against, want.size(),
          diff, bytes);
}

// ---- three-axis positions (Layer::pos3) and the slot delta (spec 16 3.1-3.8, design vision 3.2) ----------------
int32_t* g_tab = nullptr;   // [kPromptCap][8] Layer::pos3
int32_t* g_on[2] = {};      // device words 0 and 1 for Layer::pos3_on
void tab_init() {
    if (g_tab) return;
    CK(cudaMalloc(&g_tab, (size_t)kPromptCap * 32));
    for (int v : {0, 1}) {
        CK(cudaMalloc(&g_on[v], 4));
        CK(cudaMemcpy(g_on[v], &v, 4, cudaMemcpyHostToDevice));
    }
}
using Tab = std::vector<std::array<int32_t, 8>>;
void upload_tab(const Tab& t) {
    tab_init();
    CK(cudaMemcpy(g_tab, t.data(), t.size() * 32, cudaMemcpyHostToDevice));
}
// Rows [0, rows) at cells pos0 + r: own (t, h, w) = cell + d on every axis, group start (cell & ~3) + d.
Tab text_tab(int pos0, int rows, int d) {
    Tab t(rows);
    for (int r = 0; r < rows; ++r) {
        const int c = pos0 + r, g = (c & ~3) + d;
        t[r] = {c + d, c + d, c + d, g, g, g, -1, -1};
    }
    return t;
}
constexpr int kDelta = -47;   // not a multiple of 4: (cell + delta) & ~3 is not (cell & ~3) + delta
// A B variants of ab_run.
void tw_off(qsa::Layer& L, std::vector<qsa::Slot>&, int rows) {   // a table of junk, flag 0: today's path
    Tab t(rows);
    std::mt19937 rng(rows);
    for (auto& x : t)
        for (auto& v : x) v = (int32_t)(rng() % 2000000) - 1000000;
    upload_tab(t);
    L.pos3 = g_tab, L.pos3_on = g_on[0];
}
void tw_thw(qsa::Layer& L, std::vector<qsa::Slot>& sl, int rows) {   // flag on, t = h = w = cell (delta ignored)
    upload_tab(text_tab(sl[0].pos0, rows, 0));
    L.pos3 = g_tab, L.pos3_on = g_on[1];
    sl[0].delta = 999;
}
void tw_delta(qsa::Layer&, std::vector<qsa::Slot>& sl, int) {
    for (auto& s : sl) s.delta = kDelta;
}
void tw_thw_delta(qsa::Layer& L, std::vector<qsa::Slot>& sl, int rows) {   // the same positions through the table
    upload_tab(text_tab(sl[0].pos0, rows, kDelta));
    L.pos3 = g_tab, L.pos3_on = g_on[1];
}

// Host twin of prep's arithmetic (qsa.cu rope_lane, rms_norm, rotate, the group-key mean): the same operations in the
// same order, so its results must equal the kernel's bit for bit. Products as one rounding of the exact double product
// (no contraction can fuse them with a following add).
float fmul(float a, float b) { return (float)((double)a * (double)b); }
// Frequency i's (cos, sin) for a position triple: axis i mod 3 (0 t, 1 h, 2 w; spec 16 3.1), angle float32(p) times
// inv_freq[i] in float32, cos and sin in double rounded once.
void rope3_twin(const int32_t* thw, float* c, float* s) {
    for (int i = 0; i < 32; ++i) {
        float inv;
        std::memcpy(&inv, &kInvFreqBits[i], 4);
        const float ang = fmul((float)thw[i % 3], inv);
        c[i] = (float)std::cos((double)ang);
        s[i] = (float)std::sin((double)ang);
    }
}
// RMS norm (gain 1 + w) of n = 32 E values held E per lane, then the rotation of 0..63 in pairs (i, i + 32).
void norm_rot_twin(const float* x, int n, const uint16_t* w, const float* c, const float* s, float* out) {
    const int E = n / 32;
    float part[32];
    for (int l = 0; l < 32; ++l) {
        float ss = fmul(x[E * l], x[E * l]);
        for (int e = 1; e < E; ++e) ss = std::fmaf(x[E * l + e], x[E * l + e], ss);
        part[l] = ss;
    }
    for (int o = 16; o > 0; o >>= 1) {   // xor butterfly: every lane ends with the same sum
        float q[32];
        for (int l = 0; l < 32; ++l) q[l] = part[l] + part[l ^ o];
        std::memcpy(part, q, sizeof q);
    }
    const float inv = 1.f / std::sqrt(fmul(part[0], 1.f / (float)n) + 1e-6f);
    for (int i = 0; i < n; ++i) out[i] = fmul(fmul(x[i], inv), 1.f + bf2f(w[i]));
    for (int i = 0; i < 32; ++i) {
        const float a = out[i], b = out[i + 32];
        out[i] = fmul(a, c[i]) - fmul(b, s[i]);
        out[i + 32] = fmul(b, c[i]) + fmul(a, s[i]);
    }
}
struct PrepTwin {
    float q[16][256], k[2][256], iq[4][128], kg[128];
};
// Row at `cell` of sequence seq (layer data D), rotated at the triples own and grp (the group key, cell % 4 == 3).
void prep_twin(const LayerData& D, uint64_t seed, int cell, const int32_t* own, const int32_t* grp, PrepTwin& t) {
    std::vector<float> proj(kProj);
    gen_host(D, seed, cell, 0, kProj, proj.data());
    float c[32], s[32];
    rope3_twin(own, c, s);
    for (int h = 0; h < 16; ++h) norm_rot_twin(&proj[512 * h], 256, D.norm[0].data(), c, s, t.q[h]);
    for (int j = 0; j < 2; ++j) norm_rot_twin(&proj[kOffK + 256 * j], 256, D.norm[1].data(), c, s, t.k[j]);
    for (int h = 0; h < 4; ++h) norm_rot_twin(&proj[kOffIk + 128 * h], 128, D.norm[2].data(), c, s, t.iq[h]);
    if (cell % 4 != 3) return;
    float r[4][128], m[128];
    for (int i = 0; i < 4; ++i) gen_host(D, seed, cell - 3 + i, kOffIk + 512, 128, r[i]);
    for (int e = 0; e < 128; ++e) m[e] = fmul(((r[0][e] + r[1][e]) + r[2][e]) + r[3][e], 0.25f);
    rope3_twin(grp, c, s);
    norm_rot_twin(m, 128, D.norm[3].data(), c, s, t.kg);
}
// The twin's K of head j as the cell holds it: BF16, or kv8's value (Gpu::kcell decodes both to bf16).
Gpu::Cell k_twin(const PrepTwin& t, int j) {
    Gpu::Cell c{};
    float v[256];
    if (g_kv8) kv8_row_host(t.k[j], v);
    else std::memcpy(v, t.k[j], sizeof v);
    for (int d = 0; d < 256; ++d) c[d] = f2bf(v[d]);
    return c;
}
struct TwinCount {
    long rows = 0, q = 0, k = 0, iq_rows = 0, iq = 0, kg_rows = 0, kg = 0, mixed_rows = 0, mixed_groups = 0;
    bool ok() const { return q == 0 && k == 0 && iq == 0 && kg == 0; }
};
// One row's prep results (qn and iq rows of the kernel, the layer's cells and group keys as read_layer gave them)
// against the twin at the triples own / grp; iq only if the row selects.
void twin_row(const Gpu& G, int l, int state, int seq, int cell, const int32_t* own, const int32_t* grp, int budget,
              const float* qn, const float* iq, const std::vector<uint8_t>& lay, TwinCount& n) {
    PrepTwin t;
    prep_twin(G.data_of(l), Gpu::seed(seq, l), cell, own, grp, t);
    ++n.rows;
    n.mixed_rows += own[0] != own[1] || own[0] != own[2];
    for (int h = 0; h < 16; ++h)
        for (int d = 0; d < 256; ++d) n.q += fbits(qn[h * 256 + d]) != fbits(t.q[h][d]);
    for (int j = 0; j < 2; ++j) {
        const auto want = k_twin(t, j), got = G.kcell(lay, state, cell, j, false);
        for (int d = 0; d < 256; ++d) n.k += got[d] != want[d];
    }
    if (((cell + 1) >> 2) > budget) {
        ++n.iq_rows;
        for (int h = 0; h < 4; ++h)
            for (int d = 0; d < 128; ++d) n.iq += fbits(iq[h * 128 + d]) != fbits(t.iq[h][d]);
    }
    if (cell % 4 == 3) {
        ++n.kg_rows;
        n.mixed_groups += grp[0] != grp[1] || grp[0] != grp[2];
        const float* kg = G.kg(lay, state, cell / 4);
        for (int d = 0; d < 128; ++d) n.kg += fbits(kg[d]) != fbits(t.kg[d]);
    }
}

// Positions of cells [0, n) with media spans {first cell, gh, gw} by spec 16 3.3: span row j at
// (s, s + j / gw, s + j % gw) with s = its first cell + D; after the span D += max(gh, gw) - gh gw; text at cell + D.
std::vector<std::array<int32_t, 3>> mrope_cells(int n, const std::vector<std::array<int, 3>>& spans) {
    std::vector<std::array<int32_t, 3>> p(n);
    int D = 0;
    size_t k = 0;
    for (int c = 0; c < n;) {
        if (k < spans.size() && c == spans[k][0]) {
            const int gh = spans[k][1], gw = spans[k][2], s = c + D;
            for (int j = 0; j < gh * gw && c < n; ++j, ++c) p[c] = {s, s + j / gw, s + j % gw};
            D += std::max(gh, gw) - gh * gw, ++k;
        } else {
            p[c] = {c + D, c + D, c + D}, ++c;
        }
    }
    return p;
}

// prep with the table on (rows [cell0, cell0 + n) of one chunk, slot delta 777 which the table overrides) against the
// twin at each row's own triple and its group start's triple, layers 3 and 23. budget: small, so most rows select and
// make index queries.
void rope3_case(Gpu& G, const char* name, int seq, int cell0, const Tab& tab, int budget) {
    g_pb.init();
    upload_tab(tab);
    const int n = (int)tab.size();
    G.reset();
    G.assign(0, cell0 + n);
    for (int l = 0; l < 2; ++l) {
        const LayerData& D = G.data_of(l);
        // TAIL: raw keys of the cells of cell0's group before it (members of the first group key)
        std::vector<float> t1((size_t)kMaxStates * qsa::kTailFloats, 0.f);
        for (int q = cell0 & ~3; q < cell0; ++q)
            gen_host(D, Gpu::seed(seq, l), q, kOffIk + 512, 128, &t1[(size_t)l * 4 * 128 + (q & 3) * 128]);
        CK(cudaMemcpy(G.tail, t1.data(), t1.size() * 4, cudaMemcpyHostToDevice));
        G.upload_slots({{0, n, cell0, n, 0, 0, 0, 777}});
        gen_kernel<<<n, 256, 0, G.s>>>(D.d_basis, Gpu::seed(seq, l), cell0, 0, kProj, g_pb.proj, kProj);
        CK(cudaGetLastError());
        qsa::Layer L = g_pb.layer(G, l);
        L.budget = budget, L.hist = nullptr, L.pos3 = g_tab, L.pos3_on = g_on[1];
        CK(qsa::prep(L, n, G.s));
        CK(cudaStreamSynchronize(G.s));
        const auto qn = d2h_rows(g_pb.qn, 0, n, 4096), iq = d2h_rows(g_pb.iq, 0, n, 512);
        const auto lay = G.read_layer(l);
        TwinCount c;
        for (int r = 0; r < n; ++r)
            twin_row(G, l, 0, seq, cell0 + r, &tab[r][0], &tab[r][3], budget, &qn[(size_t)r * 4096], &iq[(size_t)r * 512],
                     lay, c);
        check(c.ok() && c.mixed_rows > 0 && c.mixed_groups > 0,
              "%-44s layer %2d: table on, %ld rows (%ld with distinct axes) vs the host twin per axis: q %ld, K %ld "
              "values differ; iq %ld (%ld rows); group keys %ld (%ld, %ld at distinct group-start axes)",
              name, l == 0 ? 3 : 23, c.rows, c.mixed_rows, c.q, c.k, c.iq, c.iq_rows, c.kg, c.kg_rows, c.mixed_groups);
    }
}

// Two slots with their own deltas in one window (forward(): state 0 at 2,056..2,059, selecting; state 1 at
// 297..300, dense): prep's results against the twin at cell + delta and group start (cell & ~3) + delta; then the
// same window with the table holding those positions (and slot deltas the table overrides): every output the same.
void delta_case(Gpu& G) {
    tab_init();
    G.reset();
    struct S {
        int state, seq, ctx, nrows, delta;
    };
    const S ss[2] = {{0, 70, 2060, 4, kDelta}, {1, 71, 301, 4, -5}};
    std::vector<qsa::Slot> sl;
    std::vector<int> seqs;
    Tab tab;
    int row = 0;
    for (const S& s : ss) {
        G.assign(s.state, s.ctx);
        G.build_history(s.state, s.seq, 0, s.ctx - s.nrows);
        sl.push_back({row, s.nrows, s.ctx - s.nrows, s.nrows, s.state, 0, 0, s.delta});
        seqs.push_back(s.seq);
        const Tab t = text_tab(s.ctx - s.nrows, s.nrows, s.delta);
        tab.insert(tab.end(), t.begin(), t.end());
        row += s.nrows;
    }
    const int nrows = row;
    const std::vector<float> tail_hist = G.d2h(G.tail, (size_t)kMaxStates * qsa::kTailFloats);
    for (int l = 0; l < 2; ++l) {
        WinOut W[2];
        std::vector<uint8_t> lay[2];
        for (int v = 0; v < 2; ++v) {   // v = 0: slot deltas; v = 1: the table, slot deltas junk
            CK(cudaMemcpy(G.tail, tail_hist.data(), tail_hist.size() * 4, cudaMemcpyHostToDevice));
            std::vector<qsa::Slot> s2 = sl;
            qsa::Layer L = G.layer(l, qsa::kBudget);
            if (v) {
                for (auto& x : s2) x.delta = 12345;
                upload_tab(tab);
                L.pos3 = g_tab, L.pos3_on = g_on[1];
            }
            G.upload_slots(s2);
            G.gen_window(l, sl, seqs);
            CK(qsa::forward(L, g_rows_cap, G.s));
            CK(cudaStreamSynchronize(G.s));
            W[v] = grab(G, l, nrows);
            lay[v] = G.read_layer(l);
        }
        TwinCount c;
        long wrong_kg = 0, kg_rows = 0;   // group keys that equal a twin rotated at (cell + delta) & ~3 instead
        for (size_t si = 0; si < sl.size(); ++si)
            for (int i = 0; i < sl[si].nrows; ++i) {
                const int r = sl[si].row0 + i, cell = sl[si].pos0 + i;
                twin_row(G, l, sl[si].state, seqs[si], cell, &tab[r][0], &tab[r][3], qsa::kBudget, &W[0].qn[(size_t)r * 4096],
                         &W[0].iq[(size_t)r * 512], lay[0], c);
                if (cell % 4 == 3) {
                    const int g = (cell + sl[si].delta) & ~3;
                    const int32_t bad[3] = {g, g, g};
                    PrepTwin t;
                    prep_twin(G.data_of(l), Gpu::seed(seqs[si], l), cell, &tab[r][0], bad, t);
                    wrong_kg += std::memcmp(t.kg, G.kg(lay[0], sl[si].state, cell / 4), 512) == 0, ++kg_rows;
                }
            }
        check(c.ok() && c.iq_rows > 0 && kg_rows > 0 && wrong_kg == 0,
              "slot deltas %d and %d, window of %d rows, layer %2d: vs the host twin at cell + delta: q %ld, K %ld, iq %ld "
              "(%ld rows), group keys at (cell & ~3) + delta %ld (%ld rows; %ld equal the twin at (cell + delta) & ~3)",
              ss[0].delta, ss[1].delta, nrows, l == 0 ? 3 : 23, c.q, c.k, c.iq, c.iq_rows, c.kg, c.kg_rows, wrong_kg);
        long diff = 0;
        diff += !same_bits(W[0].qn.data(), W[1].qn.data(), W[0].qn.size()) + !same_bits(W[0].iq.data(), W[1].iq.data(), W[0].iq.size());
        diff += !same_bits(W[0].out.data(), W[1].out.data(), W[0].out.size()) +
                !same_bits(W[0].rwin.data(), W[1].rwin.data(), W[0].rwin.size());
        diff += W[0].sel != W[1].sel;
        for (size_t si = 0; si < sl.size(); ++si)
            for (int i = 0; i < sl[si].nrows; ++i) {
                const int cell = sl[si].pos0 + i, st = sl[si].state;
                for (int j = 0; j < 2; ++j)
                    for (bool vv : {false, true}) diff += G.kcell(lay[0], st, cell, j, vv) != G.kcell(lay[1], st, cell, j, vv);
                if (cell % 4 == 3) diff += std::memcmp(G.kg(lay[0], st, cell / 4), G.kg(lay[1], st, cell / 4), 512) != 0;
            }
        check(diff == 0, "the same window, layer %2d, with the table at those positions (slot deltas ignored): qn, iq, "
              "u, rwin, sel, cells, group keys: %ld differ", l == 0 ? 3 : 23, diff);
    }
}

void test_rope3(Gpu& G) {
    // An image layout from cell 0 (spec 16 3.3): text, an image of 4 x 16 rows at cells 41..104 (the group of 40..43
    // starts on text and ends in the image), text, an image of 8 x 5 at 151..190 (groups 148..151 and 188..191
    // straddle its borders), text to 255.
    {
        const auto p = mrope_cells(256, {{41, 4, 16}, {151, 8, 5}});
        Tab t(256);
        for (int c = 0; c < 256; ++c) {
            const auto& o = p[c];
            const auto& g = p[c & ~3];
            t[c] = {o[0], o[1], o[2], g[0], g[1], g[2], 0, 0};
        }
        rope3_case(G, "images 4x16 at 41, 8x5 at 151, cells 0..255", 80, 0, t, 8);
    }
    {   // independent random triples up to 140,000 for every row and group start, a chunk from cell 5,002
        std::mt19937 rng(81);
        Tab t(128);
        for (auto& x : t) {
            for (int i = 0; i < 6; ++i) x[i] = (int32_t)(rng() % 140000);
            x[6] = x[7] = 0;
        }
        rope3_case(G, "random triples, cells 5,002..5,129", 81, 5002, t, 8);
    }
    delta_case(G);
    // The table with t = h = w = cell, and a junk table with the flag 0, give today's bits (window and prompt
    // chunk); a slot delta gives the bits of the table at cell + delta.
    const std::vector<Section> base = ab_run(G, nullptr);
    ab_compare(G, base, tw_off, "junk table, flag 0", "no table");
    ab_compare(G, base, tw_thw, "table on, t = h = w = cell, slot delta 999", "no table");
    const std::vector<Section> dslot = ab_run(G, tw_delta);
    ab_compare(G, dslot, tw_thw_delta, "table on at cell - 47, group (cell & ~3) - 47", "slot delta -47");
}

// prep alone, 10 layers in one graph (PDL), rows 1 or 8 (a window) or 4,096 (a prompt chunk, as prompt() launches it,
// without the score histogram): us per layer, median and best of 41 launches.
void time_prep(Gpu& G, int rows, Tweak tw, const char* name) {
    const bool chunk = rows > 32;   // the window forms up to 32 rows (time_prep is never run with tdecode's 128)
    if (chunk) g_pb.init();
    G.reset();
    const int p0 = 10000;   // every row selects: the index queries are made too
    G.assign(0, p0 + rows);
    std::vector<qsa::Slot> sl{{0, rows, p0, rows, 0, {}}};
    std::vector<qsa::Layer> Ls;
    for (int l = 0; l < qsa::kLayers; ++l) {
        qsa::Layer L = chunk ? g_pb.layer(G, l) : G.layer(l, qsa::kBudget);
        L.rwin = chunk ? g_pb.rwin + (size_t)l * qsa::scratch_rwin(kPromptCap) : G.rwin + (size_t)l * qsa::scratch_rwin(g_rows_cap);
        if (chunk) L.hist = nullptr;
        std::vector<qsa::Slot> s2 = sl;
        if (tw) tw(L, s2, rows);
        if (l == 0) sl = s2;
        Ls.push_back(L);
    }
    G.upload_slots(sl);
    gen_kernel<<<rows, 256, 0, G.s>>>(G.data_of(0).d_basis, Gpu::seed(60, 0), p0, 0, kProj, chunk ? g_pb.proj : G.proj, kProj);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(G.s));
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(G.s, cudaStreamCaptureModeThreadLocal));
    for (const auto& L : Ls) CK(qsa::prep(L, rows, G.s));
    CK(cudaStreamEndCapture(G.s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    std::vector<float> ms;
    for (int rep = 0; rep < 45; ++rep) {
        CK(cudaEventRecord(a, G.s));
        CK(cudaGraphLaunch(ge, G.s));
        CK(cudaEventRecord(b, G.s));
        CK(cudaEventSynchronize(b));
        float t = 0;
        CK(cudaEventElapsedTime(&t, a, b));
        if (rep >= 4) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    std::printf("TIME prep rows %4d %-28s | %8.2f us per layer median, %8.2f best\n", rows, name,
                ms[ms.size() / 2] * 1000.0 / qsa::kLayers, ms[0] * 1000.0 / qsa::kLayers);
    std::fflush(stdout);
}

}   // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    if (const char* e = std::getenv("NIBBLER_STAGE2")) g_kv8 = ("," + std::string(e) + ",").find(",kv8,") != std::string::npos;
    if (const char* e = std::getenv("NIBBLER_PICK_WAVE_MIN")) g_wave_min = std::max(0, std::atoi(e));
    qsa::set_pick_wave_min(g_wave_min);
    if (const char* e = std::getenv("NIBBLER_PICK_PARTS")) g_parts = std::atoi(e);
    qsa::set_pick_parts(g_parts);
    if (const char* e = std::getenv("NIBBLER_AB"); e && std::strcmp(e, "parts") == 0) g_ab_parts = true;
    std::printf("pick parts: %s%s\n", g_parts < 0 ? "default policy" : std::to_string(g_parts).c_str(),
                g_ab_parts ? " (tprompt / tdecode: A without, B with)" : "");
    std::printf("pick: one-pass gather above %d groups\n", g_wave_min);
    if ((mode == "tprompt" || mode == "time" || mode == "tdecode") && argc > 2) {   // deep contexts: pages for every
        const int ctx = std::atoi(argv[2]);                                         // position, a score row per group
        g_pool_pages = std::max(g_pool_pages, ctx / qsa::kPageTokens + 2);
        g_ld_scores = std::max(g_ld_scores, (ctx / 4 + 3) & ~3);
    }
    // Include a native/packed boundary inside a tile and a partial final wave.
    if (mode == "prompt") g_ld_scores = g_pool_pages * 64;
    g_key16 = mode == "tdecode" || mode == "prompt" || mode == "prompt16";
    if (g_key16) g_rows_cap = 128;
    std::printf("KV format: %s\n", g_kv8 ? "kv8 (int8 codes, 2^e per 64 values)" : "BF16");
    const auto fx = load_fixture(FP4_QSA_FIXTURE);
    LayerData L3, L23;
    for (auto [D, pre] : {std::pair{&L3, "L3."}, std::pair{&L23, "L23."}}) {
        const Arr& b = fx.at(std::string(pre) + "basis");
        D->basis.assign(b.p<float>(), b.p<float>() + (size_t)kNB * kProj);
        CK(cudaMalloc(&D->d_basis, D->basis.size() * 4));
        CK(cudaMemcpy(D->d_basis, D->basis.data(), D->basis.size() * 4, cudaMemcpyHostToDevice));
        const char* names[4] = {"q_norm", "k_norm", "iq_norm", "ik_norm"};
        for (int i = 0; i < 4; ++i) {
            const Arr& a = fx.at(std::string(pre) + names[i]);
            D->norm[i].assign(a.p<uint16_t>(), a.p<uint16_t>() + a.dims[0]);
            CK(cudaMalloc(&D->d_norm[i], D->norm[i].size() * 2));
            CK(cudaMemcpy(D->d_norm[i], D->norm[i].data(), D->norm[i].size() * 2, cudaMemcpyHostToDevice));
        }
    }
    Gpu G;
    G.init(&L3, &L23);
    if (mode == "check" || mode == "all") {
        test_anchor(G, fx);
        test_case(G, "ctx 1, 8 slots of 1 row", {{0, 1, 1, 1}, {1, 2, 1, 1}, {2, 3, 1, 1}, {3, 4, 1, 1},
                                                 {4, 5, 1, 1}, {5, 6, 1, 1}, {6, 7, 1, 1}, {7, 8, 1, 1}}, 0);
        for (int ctx : {100, 1000, 2048, 2051, 2052, 2060, 9000, 10000, 100000}) {
            char nm[64];
            const int ties = ctx == 2060 ? 1 : ctx == 9000 ? 2 : 0;
            std::snprintf(nm, sizeof nm, "ctx %d%s", ctx, ties ? " +ties" : "");
            test_case(G, nm, {{0, 10 + ctx % 7, ctx, 8}}, ties);
        }
        test_case(G, "2 slots: ctx 2051 + ctx 10000", {{0, 21, 2051, 4}, {1, 22, 10000, 4}}, 0);
    }
    if (mode == "prompt" || mode == "all") {
        test_prompt(G, "prompt 0..299, tile 64", 31, 0, 300, 64);
        test_prompt(G, "prompt 1901..2200, tile 100", 32, 1901, 300, 100);
        test_prompt(G, "prompt 2047..2058, tile 5", 33, 2047, 12, 5);
        test_prompt(G, "prompt 9001..10000, tile 128", 34, 9001, 1000, 128);
        test_prompt(G, "prompt 30001..34096, tile 256", 35, 30001, 4096, 256);
        test_prompt(G, "prompt 30001..34059, rows_cap 4096, tile 256", 36, 30001, 4059, 256, 4096);
        test_prompt(G, "prompt 9001..10000, tile 128, adversarial keys", 37, 9001, 1000, 128, 0, 1);
        test_prompt(G, "prompt 30001..30500, tile 256, one key", 38, 30001, 500, 256, 0, 2);
        test_prompt(G, "prompt 9001..9200, tile 128, keys beyond f16", 39, 9001, 200, 128, 0, 3);
        // past 8,192 groups, where pick's one-pass gather runs: keys near f16's top; its set S outgrows kWaveCap
        // (one key: found by the pass; infinite f16 keys, W = +inf: by the histogram) and the older gather takes over
        test_prompt(G, "prompt 40001..40200, tile 128, keys near f16's top", 41, 40001, 200, 128, 0, 3);
        test_prompt(G, "prompt 40001..40300, tile 256, one key", 40, 40001, 300, 256, 0, 2);
        test_prompt(G, "prompt 40001..40200, tile 128, infinite f16 keys", 42, 40001, 200, 128, 0, 4);
        test_prompt(G, "page edge, tile 512, partial last tile", 43, 65533, 523, 512);
        test_prompt(G, "page edge, tile 1024, partial last tile", 44, 65533, 1031, 1024);
        test_prompt(G, "packed threshold, tile 512", 45, 131065, 523, 512);
        test_prompt(G, "packed full-score ties", 46, 131073, 71, 64, 0, 2);
        test_prompt(G, "packed nonfinite width", 47, 131073, 71, 64, 0, 4);
    }
    if (mode == "prompt16") {   // the prompt cases with Layer::a16 (kv8 only: NIBBLER_STAGE2=kv8)
        if (!g_kv8) check(false, "prompt16 needs kv8 pages (NIBBLER_STAGE2=kv8)");
        g_a16 = true, g_u_bound = 0x1p-7;
        test_prompt(G, "a16 prompt 0..299, tile 64", 31, 0, 300, 64);
        test_prompt(G, "a16 prompt 2047..2058, tile 5", 33, 2047, 12, 5);
        test_prompt(G, "a16 prompt 9001..10000, tile 128", 34, 9001, 1000, 128);
        test_prompt(G, "a16 prompt 30001..34096, tile 256", 35, 30001, 4096, 256);
        test_prompt(G, "a16 prompt 9001..10000, tile 128, adversarial", 37, 9001, 1000, 128, 0, 1);
        test_prompt(G, "a16 prompt 30001..30500, tile 256, one key", 38, 30001, 500, 256, 0, 2);
        test_prompt(G, "a16 prompt 9001..9200, tile 128, keys beyond f16", 39, 9001, 200, 128, 0, 3);
        g_a16 = false, g_u_bound = 1e-4;
    }
    if (mode == "tsel") {   // tsel [ctx ...] (default 32768 131072): the selecting rows' attention alone; exact vs
                            // attend + merge (bits), A16 vs exact (2^-7, kv8 only)
        std::vector<int> ctxs;
        for (int i = 2; i < argc; ++i) ctxs.push_back(std::atoi(argv[i]));
        if (ctxs.empty()) ctxs = {32768, 131072};
        for (int ctx : ctxs) time_sel(G, ctx, std::min(ctx, 4096), 256);
    }
    if (mode == "tprompt" && argc > 2) {   // tprompt <ctx> [tile]: one chunk of 4,096 rows ending at ctx
        const int ctx = std::atoi(argv[2]);
        const int tile = argc > 3 ? std::atoi(argv[3]) : 256;
        if (tile <= 0 || tile > kPromptTileMax) return 2;
        time_prompt(G, ctx, std::min(ctx, 4096), tile);
    } else if (mode == "tprompt" || mode == "all") {
        for (int ctx : {2048, 4096, 8192, 32768}) time_prompt(G, ctx, std::min(ctx, 4096), 256);
        time_prompt(G, 4096, 4096, 64);
    }
    if (mode == "time" || mode == "all") {
        std::vector<int> ctxs{1, 100, 2048, 2051, 10000, 100000};
        std::vector<int> ns{1, 8};
        if (argc > 2) ctxs = {std::atoi(argv[2])};   // time <ctx> [n ...]: one context only, window rows n (<= 32)
        if (argc > 3) {
            ns.clear();
            for (int i = 3; i < argc; ++i) ns.push_back(std::min(g_rows_cap, std::atoi(argv[i])));
        }
        for (int ctx : ctxs)
            for (int n : ns) time_case(G, ctx, n);
    }
    if (mode == "tdecode") {   // tdecode [ctx [n ...]]: Key16 against score + select (default: the exactness cases)
        if (argc > 2) {
            const int ctx = std::atoi(argv[2]);
            std::vector<int> ns;
            for (int i = 3; i < argc; ++i) ns.push_back(std::min(g_rows_cap - 1, std::atoi(argv[i])));
            if (ns.empty()) ns = {1, 8, 16};
            for (int n : ns) {
                char nm[96];
                std::snprintf(nm, sizeof nm, "decode ctx %d, %d rows", ctx, n);
                decode_case(G, nm, ctx, n, false, 0, true);
            }
        } else {
            decode_case(G, "decode ctx 2060, 8 rows + leaf (the border)", 2060, 8, true, 0, false);
            decode_case(G, "decode ctx 10002, 8 rows + leaf closing its group", 10002, 8, true, 0, false);
            decode_case(G, "decode ctx 40001, 1 row", 40001, 1, false, 0, false);
            decode_case(G, "decode ctx 40033, 31 rows + leaf closing its group", 40033, 31, true, 0, false);
            decode_case(G, "decode ctx 40001, 8 rows, adversarial keys", 40001, 8, false, 1, false);
            decode_case(G, "decode ctx 40001, 8 rows, one key", 40001, 8, false, 2, false);
            decode_case(G, "decode ctx 40001, 8 rows, keys beyond f16", 40001, 8, false, 3, false);
            decode_case(G, "decode ctx 40001, 8 rows, infinite f16 keys", 40001, 8, false, 4, false);
            decode_case(G, "decode ctx 131074, 16 rows + leaf closing its group", 131074, 16, true, 0, false);
            // wide copy rounds (engine copy_wide: one slot, up to 128 rows, no leaves): bound16 in 3 and 4 passes
            decode_case(G, "decode ctx 40072, 72 rows", 40072, 72, false, 0, false);
            decode_case(G, "decode ctx 131072, 128 rows", 131072, 128, false, 0, false);
        }
    }
    if (mode == "rope3" || mode == "all") test_rope3(G);
    if (mode == "dump" && argc > 2) ab_write(argv[2], ab_run(G, nullptr));
    if (mode == "cmpdump" && argc > 2) {   // today's bits from another build: the text path and both table forms
        const std::vector<Section> want = ab_read(argv[2]);
        ab_compare(G, want, nullptr, "no table, slot delta 0", "the other build");
        ab_compare(G, want, tw_off, "junk table, flag 0", "the other build");
        ab_compare(G, want, tw_thw, "table on, t = h = w = cell, slot delta 999", "the other build");
    }
    if (mode == "tprep")
        for (int rows : {1, 8, 4096}) {
            time_prep(G, rows, nullptr, "(no table)");
            time_prep(G, rows, tw_off, "(table, flag 0)");
            time_prep(G, rows, tw_thw, "(table on, t = h = w)");
        }
    std::printf("%s: %d failed checks\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
