// ple_tests - layer 1's PLE block (src/kern/ple): gather from a full-size mapped table, the K/V products of src/kern/prod
// and the mix kernel against gen_ple.py's float64 reference (hash rows exact, including the spec 06 4.6 example; e
// exact; K, V, H' within bounds), then the window rules: the same rows in windows with rejected drafts, and two
// sequences in one window, bit for bit equal to token-by-token decode, with a ring full of NaN before each run (no
// zeroing needed); windows of 32 rows and prompt chunks (sub-chunks over the ring, no grid barrier) equal it too.
// Speed for 1, 8 and 32 rows. Exit 1 on any mismatch. Run through tools\gpu.ps1.
// Linux: NIBBLER_PIN_MODE=register pins the table as the server's arena does there (mmap, pages faulted in by 16
// threads, cudaHostRegister; NIBBLER_PIN_HUGE=1 asks for huge pages), so the gather can be timed in both modes
// (docs/LEVERS.md 77); default cudaHostAlloc, as on Windows.
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#ifndef _WIN32
#include <sys/mman.h>

#include <string_view>
#include <thread>
#include <vector>
#endif

#include "src/kern/ple/ple.h"
#include "src/kern/prod/prod.h"
#include "tests/kern/fixture.h"

using namespace fp4;

namespace {

const std::string P = "model.language_model.layers.1.ple.";
constexpr int kSlots = 2, kRing = 41;   // 9 + the largest window
constexpr int kCap = 40;                // rows of the test buffers (prompt chunks of up to 40 rows)

std::vector<uint16_t> as16(const std::vector<uint8_t>& v) {
    std::vector<uint16_t> o(v.size() / 2);
    std::memcpy(o.data(), v.data(), v.size());
    return o;
}

struct Dev {
    ple::Weights w{};
    kern::ProdMatrix key{}, value{};
    uint8_t* table = nullptr;   // device pointer of the mapped table
    ple::Consts c{};
    // window buffers
    ple::Row* rows = nullptr;
    int32_t* nrows = nullptr;
    float *R = nullptr, *y = nullptr, *w_in = nullptr, *K = nullptr, *V = nullptr, *ring = nullptr;
    uint16_t* e = nullptr;
    int32_t* g = nullptr;
    void* work = nullptr;
};

// ncap 16: the M1 calls (gather, prod, mix); up to 32: the window calls; above: the prompt-chunk calls.
void products(const Dev& d, cudaStream_t s, bool pdl, const int32_t* nrows, int ncap) {
    if (ncap <= 32) {
        CK(kern::prod(d.key, kern::XFmt::x16, d.e, ple::kHidden, d.K, ple::kWidth, ncap, nrows, s, pdl));
        CK(kern::prod(d.value, kern::XFmt::x16, d.e, ple::kHidden, d.V, ple::kHidden, ncap, nrows, s, pdl));
    } else {
        CK(kern::prod_rows(d.key, kern::XFmt::x16, d.e, ple::kHidden, d.K, ple::kWidth, ncap, nrows, s, pdl));
        CK(kern::prod_rows(d.value, kern::XFmt::x16, d.e, ple::kHidden, d.V, ple::kHidden, ncap, nrows, s, pdl));
    }
}

void enqueue(const Dev& d, cudaStream_t s, bool pdl, const ple::Row* rows, const int32_t* nrows, float* R,
             const float* y, const float* w_in, int ncap = ple::kMaxRows, int ring_rows = kRing) {
    const ple::Gather ga{d.table, d.c, rows, nrows, d.e, d.g};
    const ple::Mix mx{d.w, rows, nrows, R, y, w_in, d.K, d.V, d.ring, ring_rows, d.work};
    if (ncap == ple::kMaxRows) CK(ple::gather(ga, s, pdl));
    else CK(ple::gather_rows(ga, ncap, s, pdl));
    products(d, s, pdl, nrows, ncap);
    if (ncap == ple::kMaxRows) CK(ple::mix(mx, s, pdl));
    else CK(ple::mix_rows(mx, ncap, s, pdl));
}

struct Out {
    std::vector<float> R, K, V;
    std::vector<uint16_t> e;
    std::vector<int32_t> g;
};

// One pass over fixture rows `idx` (in that order, with their slots); returns the outputs per window row.
Out run(const Dev& d, const fix::Fixture& fx, const std::vector<int>& idx, cudaStream_t s, int ncap = ple::kMaxRows,
        int ring_rows = kRing) {
    const int W = (int)idx.size();
    const auto& rows = fx.get("rows");
    std::vector<ple::Row> hr(W);
    std::vector<float> R(W * ple::kWidth), y(W * ple::kHidden), w(W * 4);
    for (int j = 0; j < W; ++j) {
        const int i = idx[j];
        const int32_t* r = rows.as<int32_t>() + 5 * i;
        hr[j] = {r[0], r[1], r[2], r[3], r[4]};
        std::memcpy(&R[j * ple::kWidth], fx.get("R").as<float>() + (size_t)i * ple::kWidth, ple::kWidth * 4);
        std::memcpy(&y[j * ple::kHidden], fx.get("y").as<float>() + (size_t)i * ple::kHidden, ple::kHidden * 4);
        std::memcpy(&w[j * 4], fx.get("w").as<float>() + i * 4, 16);
    }
    CK(cudaMemcpy(d.rows, hr.data(), W * sizeof(ple::Row), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.nrows, &W, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.R, R.data(), R.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.y, y.data(), y.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.w_in, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
    enqueue(d, s, true, d.rows, d.nrows, d.R, d.y, d.w_in, ncap, ring_rows);
    CK(cudaStreamSynchronize(s));
    Out o;
    o.R = fix::to_host(d.R, (size_t)W * ple::kWidth);
    o.K = fix::to_host(d.K, (size_t)W * ple::kWidth);
    o.V = fix::to_host(d.V, (size_t)W * ple::kHidden);
    o.e = fix::to_host(d.e, (size_t)W * ple::kHidden);
    o.g = fix::to_host(d.g, (size_t)W * ple::kHeads);
    return o;
}

void nan_ring(const Dev& d) { CK(cudaMemset(d.ring, 0xFF, (size_t)kSlots * kRing * ple::kWidth * 4)); }

}  // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::strcmp(argv[1], "quick") == 0;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    fix::Fixture fx;
    if (!fx.load(FP4_REPO_DIR "/tests/kern/ple/data/ple_cases.bin")) {
        std::fprintf(stderr, "fixture missing: run tests/kern/ple/gen_ple.py\n");
        return 1;
    }
    fix::Checks ck;
    Dev d;
    CK(ple::setup());

    // Constants from the checkpoint, compared with the fixture (which gen_ple.py checked against spec 06 4.0).
    {
        auto m = fix::read_tensor(P + "ple_embedding.layer_multipliers");
        auto pv = fix::read_tensor(P + "ple_embedding.ngram_heads_vocab_sizes");
        auto ov = fix::read_tensor(P + "ple_embedding.ngram_heads_offsets");
        auto sc = fix::read_tensor(P + "ple_embedding.ngram_embedding.weight_scale");
        std::memcpy(d.c.m, m.data(), 24);
        std::memcpy(d.c.P, pv.data(), 128);
        std::memcpy(d.c.O, ov.data(), 128);
        std::memcpy(&d.c.scale, sc.data(), 4);
        const bool same = std::memcmp(d.c.m, fx.get("m").data.data(), 24) == 0 &&
                          std::memcmp(d.c.P, fx.get("P").data.data(), 128) == 0 &&
                          std::memcmp(d.c.O, fx.get("O").data.data(), 128) == 0 && d.c.scale == 21.0f / 4096.0f;
        ck.check(same, "constants from the checkpoint equal the spec's (m, P, O, scale 21 * 2^-12)");
    }
    // Weights.
    auto up = [](const std::string& n) { return fix::to_device(as16(fix::read_tensor(n))); };
    auto matrix = [&](const std::string& name, int M) {
        kern::ProdMatrix m{};
        m.fmt = kern::WFmt::bf16, m.M = M, m.K = ple::kHidden, m.w = up(name);
        m.chains = kern::prod_chains(kern::WFmt::bf16, M, ple::kHidden);
        return m;
    };
    d.key = matrix(P + "key_proj.weight", ple::kWidth);
    d.value = matrix(P + "value_proj.weight", ple::kHidden);
    d.w = {up(P + "norm_key.weight"), up(P + "norm_query.weight"), up(P + "norm_conv.weight"), up(P + "conv1d.weight")};

    // The table: full size in mapped host memory, only the fixture's rows written.
    const size_t table_bytes = ple::kTableRows * ple::kRowBytes;
    uint8_t* host_table = nullptr;
    bool registered = false;
    {
        cudaEvent_t t0;
        auto a = std::chrono::steady_clock::now();
#ifndef _WIN32
        const char* pm = std::getenv("NIBBLER_PIN_MODE");
        registered = pm && std::string_view(pm) == "register";
        if (registered) {
            const char* hg = std::getenv("NIBBLER_PIN_HUGE");
            const bool huge = hg && std::string_view(hg) == "1";
            void* m = mmap(nullptr, table_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (m == MAP_FAILED) return std::printf("mmap of the table failed\n"), 1;
            if (huge) (void)madvise(m, table_bytes, MADV_HUGEPAGE);
            host_table = static_cast<uint8_t*>(m);
            std::vector<std::thread> th;
            const size_t per = (table_bytes / 16 + 4095) & ~size_t(4095);
            for (size_t i = 0; i < 16; ++i)
                th.emplace_back([=] {
                    for (size_t o = std::min(table_bytes, per * i); o < std::min(table_bytes, per * (i + 1)); o += 4096)
                        reinterpret_cast<volatile uint8_t*>(host_table)[o] = 0;
                });
            for (auto& t : th) t.join();
            CK(cudaHostRegister(host_table, table_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
            std::printf("table: registered mmap (NIBBLER_PIN_MODE=register%s)\n", huge ? ", huge pages" : "");
        }
#endif
        if (!registered) CK(cudaHostAlloc(&host_table, table_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        auto b = std::chrono::steady_clock::now();
        std::printf("table: %zu bytes of mapped host memory in %.2f s\n", table_bytes, std::chrono::duration<double>(b - a).count());
        (void)t0;
    }
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d.table), host_table, 0));
    const auto& rows = fx.get("rows");
    const int n = (int)rows.dims[0];
    const int32_t* G = fx.get("g").as<int32_t>();
    const uint8_t* trows = fx.get("trows").as<uint8_t>();
    for (int i = 0; i < n * ple::kHeads; ++i) std::memcpy(host_table + (size_t)G[i] * ple::kRowBytes, trows + (size_t)i * 128, 128);

    CK(cudaMalloc(&d.rows, kCap * sizeof(ple::Row)));
    CK(cudaMalloc(&d.nrows, 4));
    CK(cudaMalloc(&d.R, kCap * ple::kWidth * 4));
    CK(cudaMalloc(&d.y, kCap * ple::kHidden * 4));
    CK(cudaMalloc(&d.w_in, kCap * 16));
    CK(cudaMalloc(&d.K, kCap * ple::kWidth * 4));
    CK(cudaMalloc(&d.V, kCap * ple::kHidden * 4));
    CK(cudaMalloc(&d.e, kCap * ple::kHidden * 2));
    CK(cudaMalloc(&d.g, kCap * ple::kHeads * 4));
    CK(cudaMalloc(&d.ring, (size_t)kSlots * kRing * ple::kWidth * 4));
    CK(cudaMalloc(&d.work, ple::workspace_bytes()));
    CK(cudaMemset(d.work, 0, ple::workspace_bytes()));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    // ---- Token by token (W = 1), every real row, against float64. ----------------------------------------------
    const int32_t* real = fx.get("real").as<int32_t>();
    const uint16_t* E = fx.get("e").as<uint16_t>();
    const double* Kr = fx.get("K").as<double>();
    const double* Vr = fx.get("V").as<double>();
    const double* Ka = fx.get("Kabs").as<double>();
    const double* Va = fx.get("Vabs").as<double>();
    const double* Hp = fx.get("Hp").as<double>();
    const double* Drms = fx.get("Drms").as<double>();
    nan_ring(d);
    std::vector<std::vector<float>> single(n);
    int g_bad = 0, g_spec_bad = 0, e_bad = 0, rows_done = 0;
    double k_err = 0, v_err = 0, h_err = 0;
    for (int i = 0; i < n; ++i) {
        if (!real[i]) continue;
        Out o = run(d, fx, {i}, s);
        single[i] = o.R;
        ++rows_done;
        for (int h = 0; h < 16; ++h) {
            g_bad += o.g[h] != G[i * 16 + h];
            if (i < 9) g_spec_bad += o.g[h] != G[i * 16 + h];
        }
        for (int k = 0; k < ple::kHidden; ++k) e_bad += o.e[k] != E[(size_t)i * ple::kHidden + k];
        for (int k = 0; k < ple::kWidth; ++k)
            k_err = std::max(k_err, std::fabs(o.K[k] - Kr[(size_t)i * ple::kWidth + k]) / Ka[(size_t)i * ple::kWidth + k]);
        for (int k = 0; k < ple::kHidden; ++k)
            v_err = std::max(v_err, std::fabs(o.V[k] - Vr[(size_t)i * ple::kHidden + k]) / Va[(size_t)i * ple::kHidden + k]);
        for (int k = 0; k < ple::kWidth; ++k) {
            const double err = std::fabs(o.R[k] - Hp[(size_t)i * ple::kWidth + k]) / Drms[i];
            h_err = std::isnan(err) ? 1e30 : std::max(h_err, err);
        }
    }
    ck.check(g_spec_bad == 0, "hash rows of the spec 06 4.6 example: %d of 144 differ", g_spec_bad);
    ck.check(g_bad == 0, "hash rows of all %d token-by-token rows: %d of %d differ", rows_done, g_bad, rows_done * 16);
    ck.check(e_bad == 0, "e (BF16 of scale * E4M3) from the mapped table: %d of %d values differ", e_bad, rows_done * 2048);
    // At most 128 chained k16 mma, each truncating by up to 3.9 x 2^-24 of its sum |p| (lab/mma): 128 * 4 * 2^-24.
    const double chain = 128 * 4 * std::ldexp(1.0, -24);
    ck.check(k_err < chain && v_err < chain, "K, V vs float64: largest error %.2e, %.2e of sum |p| (mma truncation bound %.2e)", k_err, v_err, chain);
    // H': the products' truncation passes through the norms into G and N.
    ck.check(h_err < 1e-4, "H' vs float64 over %d rows (2 sequences, conv history from the ring): largest error %.2e of RMS(D) (bound 1e-4)", rows_done, h_err);

    // ---- Windows on sequence 1 (rows 9..32 = positions 0..23; rows 33..35 = rejected drafts at 13..15). -----------
    auto compare = [&](const Out& o, const std::vector<int>& idx, int keep) {
        int bad = 0;
        for (int j = 0; j < keep; ++j)
            bad += std::memcmp(&o.R[(size_t)j * ple::kWidth], single[idx[j]].data(), ple::kWidth * 4) != 0;
        return bad;
    };
    {
        nan_ring(d);
        int bad = 0;
        std::vector<int> a, b, c;
        for (int p = 0; p < 8; ++p) a.push_back(9 + p);
        for (int p = 8; p < 13; ++p) b.push_back(9 + p);
        for (int k = 0; k < 3; ++k) b.push_back(33 + k);   // drafts at 13..15, rejected: keep 5 of 8
        for (int p = 13; p < 24; ++p) c.push_back(9 + p);   // 11 rows
        bad += compare(run(d, fx, a, s), a, 8);
        bad += compare(run(d, fx, b, s), b, 5);
        bad += compare(run(d, fx, c, s), c, 11);
        ck.check(bad == 0, "windows 8 + 8 (3 rejected) + 11 rows equal token by token, bit for bit (%d of 24 rows differ)", bad);
        // Whole sequence 0 in one window of 9, and sequence 1 as one window of 16 then 8.
        nan_ring(d);
        std::vector<int> s0, s1a, s1b;
        for (int p = 0; p < 9; ++p) s0.push_back(p);
        for (int p = 0; p < 16; ++p) s1a.push_back(9 + p);
        for (int p = 16; p < 24; ++p) s1b.push_back(9 + p);
        bad = compare(run(d, fx, s0, s), s0, 9) + compare(run(d, fx, s1a, s), s1a, 16) + compare(run(d, fx, s1b, s), s1b, 8);
        ck.check(bad == 0, "windows of 9, 16 and 8 rows equal token by token, bit for bit (%d of 33 rows differ)", bad);
        // Two sequences interleaved in one window of 8.
        nan_ring(d);
        std::vector<int> mixw = {0, 9, 1, 10, 2, 11, 3, 12};
        bad = compare(run(d, fx, mixw, s), mixw, 8);
        ck.check(bad == 0, "two slots interleaved in one window equal token by token, bit for bit (%d of 8 rows differ)", bad);
        // Windows of 32 rows (mix_rows, one kernel): sequence 1 whole and sequence 0's first 8 rows, interleaved.
        nan_ring(d);
        std::vector<int> w32;
        for (int p = 0; p < 24; ++p) {
            w32.push_back(9 + p);
            if (p < 8) w32.push_back(p);
        }
        bad = compare(run(d, fx, w32, s, 32), w32, 32);
        nan_ring(d);
        std::vector<int> w20(w32.begin(), w32.begin() + 20);
        bad += compare(run(d, fx, w20, s, 32), w20, 20);
        ck.check(bad == 0, "windows of 32 and of 20 rows in a 32-row call equal token by token, bit for bit (%d of 52 rows differ)", bad);
        // Prompt chunks (mix_rows above 32 rows: sub-chunks of ring_rows - 9 rows, two kernels each): both sequences
        // whole, 33 rows, with ring_rows 41 (sub-chunks 32 + 1) and 19 (sub-chunks of 10), and with 7 of 40 rows
        // beyond nrows.
        std::vector<int> all;
        for (int p = 0; p < 24; ++p) {
            all.push_back(9 + p);
            if (p < 9) all.push_back(p);
        }
        nan_ring(d);
        bad = compare(run(d, fx, all, s, 33), all, 33);
        nan_ring(d);
        bad += compare(run(d, fx, all, s, 33, 19), all, 33);
        nan_ring(d);
        bad += compare(run(d, fx, all, s, 40, 14), all, 33);
        ck.check(bad == 0, "prompt chunks of 33 rows (ring rows 41, 19; and 33 live of 40 with 14) equal token by token, "
                 "bit for bit (%d of 99 rows differ)", bad);
    }
    // Reuse the 33 live rows, K and V above. Compare the same BF16 fold with a wrapped ring.
    {
        const size_t nr = (size_t)33 * ple::kWidth;
        uint16_t *r16, *y16;
        CK(cudaMalloc(&r16, nr * 2));
        CK(cudaMalloc(&y16, (size_t)33 * ple::kHidden * 2));
        auto fold = [&](bool compact) {
            nan_ring(d);
            CK(kern::prod_round_rows(kern::WFmt::bf16, d.R, ple::kWidth, r16, ple::kWidth, ple::kWidth, 33, nullptr, s, false));
            CK(kern::prod_round_rows(kern::WFmt::bf16, d.y, ple::kHidden, y16, ple::kHidden, ple::kHidden, 33, nullptr, s, false));
            ple::Mix m{d.w, d.rows, d.nrows, nullptr, compact ? nullptr : d.y, d.w_in, d.K, d.V, d.ring, 14, d.work};
            m.R16 = r16;
            m.y16 = compact ? y16 : nullptr;
            CK(ple::mix_rows(m, kCap, s, false));
            CK(cudaStreamSynchronize(s));
            return fix::to_host(r16, nr);
        };
        const auto ref = fold(false);
        const auto ring = fix::to_host(d.ring, (size_t)kSlots * 14 * ple::kWidth);
        const auto out = fold(true);
        const auto after = fix::to_host(d.ring, ring.size());
        ck.check(ref == out && !std::memcmp(ring.data(), after.data(), ring.size() * 4),
                 "BF16 y vs f32 y: identical PLE streams and ring, 33 live of 40");
        CK(cudaFree(r16));
        CK(cudaFree(y16));
    }
    // nrows = 0: nothing written.
    {
        std::vector<float> before = fix::to_host(d.R, (size_t)kCap * ple::kWidth);
        const int zero = 0;
        CK(cudaMemcpy(d.nrows, &zero, 4, cudaMemcpyHostToDevice));
        for (int ncap : {ple::kMaxRows, 32, kCap}) enqueue(d, s, true, d.rows, d.nrows, d.R, d.y, d.w_in, ncap);
        CK(cudaStreamSynchronize(s));
        std::vector<float> after = fix::to_host(d.R, (size_t)kCap * ple::kWidth);
        ck.check(std::memcmp(before.data(), after.data(), before.size() * 4) == 0, "nrows = 0 writes nothing (16, 32, 40 rows)");
    }
    if (ck.failed) {
        std::printf("%d checks, %d failed\n", ck.run, ck.failed);
        return 1;
    }

    // ---- Speed: a graph of `reps` passes, each with its own random rows (all over the 19 GiB table). ---------------
    const int reps = quick ? 16 : 48;
    std::mt19937 rng(7);
    const double prod_bytes = 2.0 * ple::kWidth * ple::kHidden + 2.0 * ple::kHidden * ple::kHidden;
    std::printf("byte model: products %.0f B = %.1f us at 280 GB/s; gather ~3.3 us per 16 rows (lab/memory)\n", prod_bytes, prod_bytes / 280e3);
    for (int W : {1, 8, 32}) {
        const int cap = W <= ple::kMaxRows ? ple::kMaxRows : 32;
        std::vector<ple::Row> hr((size_t)reps * cap);
        for (int k = 0; k < reps; ++k)
            for (int j = 0; j < cap; ++j)
                hr[(size_t)k * cap + j] = {(int32_t)(rng() % 248320), (int32_t)(rng() % 248320), (int32_t)(rng() % 248320), 100 + 7 * k + j, j % kSlots};
        ple::Row* drows = fix::to_device(hr);
        int32_t* dn = nullptr;
        CK(cudaMalloc(&dn, 4));
        CK(cudaMemcpy(dn, &W, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d.ring, 0, (size_t)kSlots * kRing * ple::kWidth * 4));
        for (int part = 0; part < 4; ++part) {
            cudaGraph_t gr;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int k = 0; k < reps; ++k) {
                const ple::Row* rr = drows + (size_t)k * cap;
                if (part == 0) enqueue(d, s, true, rr, dn, d.R, d.y, d.w_in, cap);
                if (part == 1) CK(ple::gather_rows({d.table, d.c, rr, dn, d.e, nullptr}, cap, s, true));
                if (part == 2) products(d, s, true, dn, cap);
                if (part == 3) CK(ple::mix_rows({d.w, rr, dn, d.R, d.y, d.w_in, d.K, d.V, d.ring, kRing, d.work}, cap, s, true));
            }
            CK(cudaStreamEndCapture(s, &gr));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            // Fresh random rows before every launch: the gathers meet cold TLB entries and L2, as in decode.
            cudaEvent_t ea, eb;
            CK(cudaEventCreate(&ea));
            CK(cudaEventCreate(&eb));
            std::vector<double> ms;
            for (int rep = 0; rep < (quick ? 7 : 17); ++rep) {
                for (auto& r : hr) r.id = (int32_t)(rng() % 248320), r.prev1 = (int32_t)(rng() % 248320), r.prev2 = (int32_t)(rng() % 248320);
                CK(cudaMemcpy(drows, hr.data(), hr.size() * sizeof(ple::Row), cudaMemcpyHostToDevice));
                CK(cudaEventRecord(ea, s));
                CK(cudaGraphLaunch(ge, s));
                CK(cudaEventRecord(eb, s));
                CK(cudaEventSynchronize(eb));
                float f = 0;
                CK(cudaEventElapsedTime(&f, ea, eb));
                if (rep >= 2) ms.push_back(f);
            }
            std::sort(ms.begin(), ms.end());
            const std::pair<double, double> t{ms.front(), ms[ms.size() / 2]};
            CK(cudaEventDestroy(ea));
            CK(cudaEventDestroy(eb));
            static const char* nm[] = {"whole block", "gather", "K+V (prod)", "mix"};
            std::printf("RESULT ple rows %d  %-13s best %7.2f us  median %7.2f us per pass (PDL graph)", W, nm[part],
                        1e3 * t.first / reps, 1e3 * t.second / reps);
            if (part == 2) std::printf("  %.1f GB/s", prod_bytes / (1e3 * t.first / reps) / 1e3);
            std::printf("\n");
            CK(cudaGraphExecDestroy(ge));
            CK(cudaGraphDestroy(gr));
        }
        CK(cudaFree(drows));
        CK(cudaFree(dn));
    }
#ifndef _WIN32
    if (registered) {
        CK(cudaHostUnregister(host_table));
        munmap(host_table, table_bytes);
    }
#endif
    if (!registered) CK(cudaFreeHost(host_table));
    std::printf("%d checks, %d failed\n", ck.run, ck.failed);
    return ck.failed ? 1 : 0;
}
