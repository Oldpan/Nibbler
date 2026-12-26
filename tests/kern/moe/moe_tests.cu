// moe_tests.cu - proves fp4_kern_moe on the real weights of layers 0 and 20: routing, weights and outputs of 32
// rows against the numpy reference of gen_moe.py (data/moe_L*.bin, itself checked against spec 04 4.7); every row
// of an n-row call equal bit for bit to the row alone (n = 1..32, permuted, n_live, identical and near-identical
// rows sharing experts: design A4); a PDL graph equal to plain launches; then time per layer against the byte model.
//   kern_moe_tests            everything
//   kern_moe_tests check      checks only
//   kern_moe_tests speed      speed lines only (layer 0)
//   kern_moe_tests prompt     prompt path (moe_prompt) at 4,096 rows: identity to moe() and time per layer
//   kern_moe_tests prompt16   the same with y stored as f16 (stage 2 moe_y) in both paths
//   kern_moe_tests prompta8q  stage 2 moe_a8 (W4A8, form H4): y vs a host emulation, moe() == moe_prompt per row, every
//                             tile shape
//   kern_moe_tests prompta8   the same (one shape) and the routed stage / block A16 vs H4 in its 3 shapes at 4,096 and
//                             8,192 rows
//   kern_moe_tests storea8    the routed stage of H4 with transcoded vs stored (simulated) weights, 4,096 / 8,192 rows
//   kern_moe_tests reala8     decode (speed real, y f16): A16, H4, two rounds
//   kern_moe_tests promptk4   prompt_k4x2 (MoeLayer::a4): y vs a host emulation of the same arithmetic, layers 0 and 20
//   kern_moe_tests speedk4    the routed stage and the block, H4 vs k4x2, at 4,096 / 8,192 / 16,384 rows (A B B A)
//   kern_moe_tests sc5        scale codes (lever 66): the GPU encoder against sc5.h's host reference, every scale back
//                             bit-equal, moe() / moe_prompt with codes == with K3 scales (A16, H4, k4x2)
//   kern_moe_tests sc5speed   decode time (speed real, layer 0; sc5speed20: layer 20), K3 vs codes, A16 and H4
//   kern_moe_tests sc5prompt  the same identity at 4,096 rows and the routed stage's time, K3 vs codes, A16 / H4 / k4x2
//                             (layer 0; sc5prompt20: layer 20); sc5wide: the same at 64 and 128 rows (wide rounds)
//                             sc5all: sc5, sc5prompt(20), sc5wide, sc5speed(20) in one run
//   kern_moe_tests mid        lever 20g: windows of 8 slots x 2..8 rows in the served form (layers 0, 20, 39): moe()
//                             at 16-32 rows, moe_prompt at 40 / 64 live rows of a 64-row bucket, moe() on 32-row slices
#include "src/kern/moe/moe.h"
#include "src/kern/prod/prod.h"
#include "src/kern/prod/sc5.h"
#include "tests/kern/prod/kt.h"

using namespace fp4::kern;

namespace {

int g_fail = 0;
const int kNs[] = {1, 2, 3, 4, 5, 8, 11, 16, 32};
constexpr size_t kDenseBytes = 256ull * 2048 * 2 + 2048 * 2 + 3ull * 512 * 2048 * 2;   // router, gate vec, shared
constexpr size_t kExpertBytes = 3ull * (512 * 1024 + 512 * 128);                        // 1,769,472

struct Weights {
    MoeLayer L;
    std::vector<void*> allocs;
    void* dev(const std::vector<uint8_t>& v) {
        void* p = kt::dev_upload(v);
        allocs.push_back(p);
        return p;
    }
    void release() {
        for (void* p : allocs) CK(cudaFree(p));
        allocs.clear();
    }
};

// Reads one layer from the checkpoint and builds the load-time layouts of moe.h (a stand-in for src/load).
Weights load_layer(const kt::Ckpt& ck, int layer) {
    const std::string P = "model.language_model.layers." + std::to_string(layer) + ".mlp.";
    Weights w;
    w.L.router = w.dev(ck.read(P + "gate.weight"));
    w.L.gate_vec = w.dev(ck.read(P + "shared_expert_gate.weight"));
    {
        const std::vector<uint8_t> g = ck.read(P + "shared_expert.gate_proj.weight"), u = ck.read(P + "shared_expert.up_proj.weight");
        std::vector<uint8_t> f(g.size() * 2);
        moe_interleave_gate_up(g.data(), u.data(), 2048 * 2, f.data());
        w.L.sh_gu = w.dev(f);
    }
    w.L.sh_down = w.dev(ck.read(P + "shared_expert.down_proj.weight"));
    std::vector<uint8_t> guc(256 * kMoeGuCodeBytes), gus(256 * kMoeGuScaleBytes), dnc(256 * kMoeDnCodeBytes),
        dns(256 * kMoeDnScaleBytes);
    std::vector<float> s2g(256), s2d(256), isg(256), isd(256);
    std::atomic<int> bad{0};
    kt::parallel_for(256, [&](int e) {
        const std::string X = P + "experts." + std::to_string(e) + ".";
        const std::vector<uint8_t> gc = ck.read(X + "gate_proj.weight"), gs = ck.read(X + "gate_proj.weight_scale"),
                                   uc = ck.read(X + "up_proj.weight"), us = ck.read(X + "up_proj.weight_scale"),
                                   dc = ck.read(X + "down_proj.weight"), ds = ck.read(X + "down_proj.weight_scale");
        std::vector<uint8_t> fc(gc.size() * 2), fs(gs.size() * 2);
        moe_interleave_gate_up(gc.data(), uc.data(), 1024, fc.data());
        moe_interleave_gate_up(gs.data(), us.data(), 128, fs.data());
        prod_nvfp4_layout(fc.data(), fs.data(), 1024, 2048, &guc[e * kMoeGuCodeBytes], &gus[e * kMoeGuScaleBytes]);
        prod_nvfp4_layout(dc.data(), ds.data(), 2048, 512, &dnc[e * kMoeDnCodeBytes], &dns[e * kMoeDnScaleBytes]);
        s2g[e] = ck.scalar_f32(X + "gate_proj.weight_scale_2");
        s2d[e] = ck.scalar_f32(X + "down_proj.weight_scale_2");
        if (ck.scalar_f32(X + "up_proj.weight_scale_2") != s2g[e]) ++bad;
        isg[e] = ck.scalar_f32(X + "gate_proj.input_scale");
        isd[e] = ck.scalar_f32(X + "down_proj.input_scale");
        if (ck.scalar_f32(X + "up_proj.input_scale") != isg[e]) ++bad;
    });
    w.L.sx = isg[0], w.L.sh = isd[0];   // k4x2 units (S04 3.4: one value per layer)
    for (int e = 1; e < 256; ++e)
        if (isg[e] != isg[0] || isd[e] != isd[0]) ++bad;
    if (bad) {
        std::printf("FAIL layer %d: %d experts with gate scale_2 != up scale_2 or input scales not one per layer\n", layer,
                    bad.load());
        g_fail = 1;
    }
    w.L.gu_codes = w.dev(guc), w.L.gu_scales = w.dev(gus), w.L.dn_codes = w.dev(dnc), w.L.dn_scales = w.dev(dns);
    float* a = kt::dev_upload(s2g);
    float* b = kt::dev_upload(s2d);
    w.allocs.push_back(a), w.allocs.push_back(b);
    w.L.gu_scale2 = a, w.L.dn_scale2 = b;
    return w;
}

// Lever 66: re-codes the layer's routed scales as sc5 (on the device, as the engine does) into new buffers and points
// w.L at them (sc5 = 1); the K3 scales stay where they were (raw->). Checks the GPU bytes against encode_host and every
// decoded scale against the K3 bytes. Returns the escaped tiles of gate+up and down.
struct Sc5Raw {
    const void* gu = nullptr;
    const void* dn = nullptr;
};
std::pair<int, int> sc5_apply(Weights& w, Sc5Raw* raw, bool host_check) {
    struct M {
        const void* src;
        int K, tiles;
        size_t bytes;
    } m[2] = {{w.L.gu_scales, 2048, 256 * 64, 256 * kMoeGuSc5Bytes}, {w.L.dn_scales, 512, 256 * 128, 256 * kMoeDnSc5Bytes}};
    int esc[2] = {0, 0};
    void *coded[2], *ovf[2];
    int *work, *cnt;
    CK(cudaMalloc(&work, 32768 * 4));
    CK(cudaMalloc(&cnt, 8));
    CK(cudaMemset(cnt, 0, 8));
    for (int i = 0; i < 2; ++i) {
        CK(cudaMalloc(&coded[i], m[i].bytes));
        CK(cudaMalloc(&ovf[i], static_cast<size_t>(m[i].tiles) * m[i].K));
        w.allocs.push_back(coded[i]), w.allocs.push_back(ovf[i]);
        const auto* src = static_cast<const uint8_t*>(m[i].src);
        CK(sc5_encode(src, m[i].K, m[i].tiles, static_cast<uint8_t*>(coded[i]), static_cast<uint8_t*>(ovf[i]), work, cnt, nullptr));
        CK(cudaMemcpy(&esc[i], cnt, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemset(cnt, 0, 4));
        CK(sc5_verify(static_cast<const uint8_t*>(coded[i]), static_cast<const uint8_t*>(ovf[i]), src, m[i].K, m[i].tiles, cnt, nullptr));
        int bad = -1;
        CK(cudaMemcpy(&bad, cnt, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemset(cnt, 0, 4));
        if (bad) std::printf("FAIL sc5 %s: sc5_verify finds %d K3 scale words that do not decode\n", i ? "down" : "gate+up", bad), g_fail = 1;
        if (host_check) {
            const std::vector<uint8_t> r = kt::dev_download(src, static_cast<size_t>(m[i].tiles) * m[i].K);
            const std::vector<uint8_t> gc = kt::dev_download(static_cast<const uint8_t*>(coded[i]), m[i].bytes);
            const std::vector<uint8_t> go = kt::dev_download(static_cast<const uint8_t*>(ovf[i]), static_cast<size_t>(esc[i]) * m[i].K);
            std::vector<uint8_t> hc(m[i].bytes), ho(static_cast<size_t>(m[i].tiles) * m[i].K), back(m[i].K);
            const int he = sc5::encode_host(r.data(), m[i].K, m[i].tiles, hc.data(), ho.data());
            size_t dec_bad = 0;
            for (int t = 0; t < m[i].tiles; ++t) {
                sc5::decode_host(gc.data(), go.data(), m[i].K, t, back.data());
                dec_bad += std::memcmp(back.data(), &r[static_cast<size_t>(t) * m[i].K], m[i].K) != 0;
            }
            const bool same_bytes = he == esc[i] && hc == gc && std::memcmp(ho.data(), go.data(), go.size()) == 0;
            std::printf("%s sc5 %s: %d of %d tiles escaped (%.2f %%), GPU bytes %s encode_host, %zu tiles decode wrong on the host\n",
                        same_bytes && !dec_bad ? "ok  " : "FAIL", i ? "down   " : "gate+up", esc[i], m[i].tiles,
                        100.0 * esc[i] / m[i].tiles, same_bytes ? "==" : "!=", dec_bad);
            if (!same_bytes || dec_bad) g_fail = 1;
        }
    }
    CK(cudaFree(work));
    CK(cudaFree(cnt));
    if (raw) raw->gu = w.L.gu_scales, raw->dn = w.L.dn_scales;
    w.L.sc5 = 1;
    w.L.gu_scales = coded[0], w.L.dn_scales = coded[1], w.L.gu_ovf = ovf[0], w.L.dn_ovf = ovf[1];
    return {esc[0], esc[1]};
}

struct RefRow {
    int top9[9];
    double p9[9], w[8], l[256], z, out[2048];
};
struct Fixture {
    int layer = 0, R = 0;
    std::vector<float> x;   // [R][2048]
    std::vector<RefRow> ref;
};
Fixture read_fixture(int layer) {
    Fixture f;
    const std::string path = std::string(FP4_REPO_DIR) + "/tests/kern/moe/data/moe_L" + std::to_string(layer) + ".bin";
    FILE* fp = std::fopen(path.c_str(), "rb");
    char magic[4];
    int hdr[2];
    if (!fp || std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "MOE1", 4) || std::fread(hdr, 4, 2, fp) != 2) {
        std::printf("FAIL cannot read %s (run gen_moe.py)\n", path.c_str());
        std::exit(1);
    }
    f.layer = hdr[0], f.R = hdr[1];
    f.x.resize(static_cast<size_t>(f.R) * 2048);
    f.ref.resize(f.R);
    bool ok = std::fread(f.x.data(), 4, f.x.size(), fp) == f.x.size();
    for (RefRow& r : f.ref)
        ok = ok && std::fread(r.top9, 4, 9, fp) == 9 && std::fread(r.p9, 8, 9, fp) == 9 && std::fread(r.w, 8, 8, fp) == 8 &&
             std::fread(r.l, 8, 256, fp) == 256 && std::fread(&r.z, 8, 1, fp) == 1 && std::fread(r.out, 8, 2048, fp) == 2048;
    std::fclose(fp);
    if (!ok) {
        std::printf("FAIL short fixture %s\n", path.c_str());
        std::exit(1);
    }
    return f;
}

struct Result {
    std::vector<float> out, w, logits;
    std::vector<int> idx;
};

struct Run {
    void* scratch_mem = nullptr;
    MoeScratch s{};
    float* x = nullptr;
    float* out = nullptr;
    int* nl = nullptr;
    int R = 32;   // rows of the scratch and the buffers (kMoeMidRows: lever 20g)
    explicit Run(int rows = 32) : R(rows) {
        CK(cudaMalloc(&scratch_mem, moe_scratch_bytes(R)));
        s = moe_scratch(scratch_mem, R);
        CK(cudaMalloc(&x, static_cast<size_t>(R) * 2048 * 4));
        CK(cudaMalloc(&out, static_cast<size_t>(R) * 2048 * 4));
        CK(cudaMalloc(&nl, 4));
    }
    ~Run() {
        for (void* p : {scratch_mem, static_cast<void*>(x), static_cast<void*>(out), static_cast<void*>(nl)}) cudaFree(p);
    }
    // rows: indices into the fixture's x; n_live < 0: none
    Result go(const MoeLayer& L, const std::vector<float>& X, const std::vector<int>& rows, int ncap, int n_live = -1) {
        std::vector<float> hx(rows.size() * 2048);
        for (size_t i = 0; i < rows.size(); ++i) std::memcpy(&hx[i * 2048], &X[static_cast<size_t>(rows[i]) * 2048], 2048 * 4);
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(out, 0xFF, static_cast<size_t>(R) * 2048 * 4));
        if (n_live >= 0) CK(cudaMemcpy(nl, &n_live, 4, cudaMemcpyHostToDevice));
        CK(moe(L, x, 2048, out, 2048, ncap, n_live >= 0 ? nl : nullptr, s, nullptr, false));
        CK(cudaDeviceSynchronize());
        return fetch();
    }
    Result fetch() const {
        Result r;
        r.out = kt::dev_download(out, static_cast<size_t>(R) * 2048);
        r.w = kt::dev_download(s.w, static_cast<size_t>(R) * 8);
        r.idx = kt::dev_download(s.idx, static_cast<size_t>(R) * 8);
        r.logits = kt::dev_download(s.logits, static_cast<size_t>(R) * kMoeLogitsLd);
        return r;
    }
};

bool same(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * 4) == 0; }

// Independent reconstruction of the pool from the uncapped device outputs.
// Exercise both decode bucket sizes and the grouped wide-copy graph.
void cap_check(const kt::Ckpt& ck) {
    Weights W = load_layer(ck, 20);
    W.L.yfmt = kMoeYf16;
    W.L.a8 = 2;
    sc5_apply(W, nullptr, false);
    int errors = 0, changed = 0;
    for (int l = 0; l < 40; ++l)
        errors += moe_layer_budget(l, 40, 4, 32) != (l >= 4 && l < 36 ? 32 : 0);
    for (int n : {32, 64, 128}) {
        std::vector<float> x(n * 2048);
        kt::Rng rng{12345};
        for (float& v : x) v = static_cast<float>(rng.gauss());
        std::vector<int> rows(n);
        for (int i = 0; i < n; ++i) rows[i] = i;
        Run run(std::min(n, 64));
        auto evaluate = [&](const MoeLayer& l) {
            if (n <= 64) return run.go(l, x, rows, n);
            float* input = kt::dev_upload(x);
            float* output;
            void* mem;
            CK(cudaMalloc(&output, x.size() * 4));
            CK(cudaMalloc(&mem, moe_prompt_scratch_bytes(n, l.yfmt)));
            const MoePromptScratch ps = moe_prompt_scratch(mem, n, l.yfmt);
            CK(moe_prompt(l, input, 2048, output, 2048, n, nullptr, ps, nullptr, false));
            Result v;
            v.idx = kt::dev_download(ps.idx, n * 8);
            v.w = kt::dev_download(ps.w, n * 8);
            v.out = kt::dev_download(output, x.size());
            CK(cudaFree(input));
            CK(cudaFree(output));
            CK(cudaFree(mem));
            return v;
        };
        const Result ref = evaluate(W.L);
        MoeAnchors a{};
        for (int r = 0; r < n;) {
            a.bits[r >> 5] |= 1u << (r & 31);
            const int width = std::min(n - r, r == 0 ? 3 : n / 4 + 1);
            for (int i = 0; i < width; ++i) a.width[r++] = static_cast<uint8_t>(width);
        }
        MoeLayer l = W.L;
        l.anchors = kt::dev_upload(std::vector<MoeAnchors>{a});
        auto is_anchor = [&](int r) { return (a.bits[r >> 5] >> (r & 31)) & 1u; };
        float bank[8][256]{}, score[256]{};
        for (int p = 0; p < n * 8; ++p) {
            const int r = p / 8;
            bank[r % 8][ref.idx[p]] += is_anchor(r) ? 1.e6f : ref.w[p] / a.width[r];
        }
        for (int e = 0; e < 256; ++e)
            for (int w = 0; w < 8; ++w) score[e] += bank[w][e];
        for (int b : {0, 256, 8, 32, 40, 44}) {
            l.batch_ecap = b;
            const Result v = evaluate(l);
            if (b == 0 || b == 256) {
                errors += ref.idx != v.idx || !same(ref.w.data(), v.w.data(), n * 8) ||
                          !same(ref.out.data(), v.out.data(), x.size());
                continue;
            }
            bool keep[256]{};
            int kept = 0, anchors = 0;
            for (int e = 0; e < 256; ++e) {
                int rank = 0;
                for (int j = 0; j < 256; ++j)
                    rank += score[j] > score[e] || (score[j] == score[e] && j < e);
                anchors += score[e] >= 1.e6f;
                keep[e] = rank < b || score[e] >= 1.e6f;
                kept += keep[e];
            }
            errors += kept != std::max(b, anchors);
            for (int r = 0; r < n; ++r) {
                if (is_anchor(r)) {
                    errors += std::memcmp(&ref.idx[r * 8], &v.idx[r * 8], 32) != 0 ||
                              !same(&ref.w[r * 8], &v.w[r * 8], 8) ||
                              !same(&ref.out[r * 2048], &v.out[r * 2048], 2048);
                    continue;
                }
                float sum = 0.f;
                for (int k = 0; k < 8; ++k) {
                    const int p = r * 8 + k, e = v.idx[p];
                    errors += e < 0 || e >= 256 || !keep[e] || !(v.w[p] >= 0.f);
                    for (int j = 0; j < k; ++j) errors += e == v.idx[r * 8 + j];
                    sum += v.w[p];
                    changed += ref.idx[p] != e;
                }
                errors += sum != 1.f;
            }
            std::printf("cap rows=%d B=%d anchors=%d kept=%d errors=%d\n", n, b, anchors, kept, errors);
        }
        // Prompt and score replay of a graph containing the optional branch.
        CK(cudaMemset(const_cast<MoeAnchors*>(l.anchors), 0, sizeof(a)));
        const Result replay = evaluate(l);
        errors += ref.idx != replay.idx || !same(ref.w.data(), replay.w.data(), n * 8) ||
                  !same(ref.out.data(), replay.out.data(), x.size());
        CK(cudaFree(const_cast<MoeAnchors*>(l.anchors)));
    }
    W.release();
    if (!changed || errors) g_fail = 1;
    std::printf("cap: %d draft ranks changed, %d errors\n", changed, errors);
}

void check_layer(const kt::Ckpt& ck, int layer, bool identity) {
    const Fixture fx = read_fixture(layer);
    Weights W = load_layer(ck, layer);
    Run run;
    std::vector<int> all(fx.R);
    for (int i = 0; i < fx.R; ++i) all[i] = i;
    // A. 32 rows against the numpy reference
    const Result r = run.go(W.L, fx.x, all, 32);
    int route_bad = 0, ties = 0, out_bad = 0;
    double mx_w = 0, mx_l = 0, mx_out = 0;
    for (int i = 0; i < fx.R; ++i) {
        const RefRow& f = fx.ref[i];
        bool same_route = true;
        for (int k = 0; k < 8; ++k) {
            const int g = r.idx[i * 8 + k];
            if (g == f.top9[k]) continue;
            same_route = false;
            int j = -1;
            for (int q = 0; q < 9; ++q)
                if (f.top9[q] == g) j = q;
            if (j < 0 || std::fabs(f.p9[j] - f.p9[k]) > 1e-6 * f.p9[k]) ++route_bad;
        }
        if (!same_route) {
            ++ties;
            continue;
        }
        for (int k = 0; k < 8; ++k) mx_w = std::max(mx_w, std::fabs(r.w[i * 8 + k] - f.w[k]));
        for (int e = 0; e < 256; ++e) mx_l = std::max(mx_l, std::fabs(r.logits[i * kMoeLogitsLd + e] - f.l[e]));
        mx_l = std::max(mx_l, std::fabs(r.logits[i * kMoeLogitsLd + 256] - f.z));
        double rms = 0, mx = 0;
        for (int c = 0; c < 2048; ++c) rms += f.out[c] * f.out[c], mx = std::max(mx, std::fabs(r.out[i * 2048 + c] - f.out[c]));
        rms = std::sqrt(rms / 2048);
        mx_out = std::max(mx_out, mx / rms);
        if (!(mx <= 2e-4 * rms)) ++out_bad;
    }
    const bool okA = route_bad == 0 && out_bad == 0 && mx_w <= 1e-5 && mx_l <= 1e-4;
    std::printf("CHECK layer %d, 32 rows vs numpy (gen_moe.py): routing %s (%d near-tie rows), max |w - ref| %.2g, max |logit - "
                "ref| %.2g, out max err %.2g of rms (bound 2e-4): %s\n",
                layer, route_bad ? "FAIL" : "ok", ties, mx_w, mx_l, mx_out, okA ? "ok" : "FAIL");
    if (!okA) g_fail = 1;
    // spec 04 4.7 row (row 0 is the check row): the experts of the table
    if (!identity) {
        W.release();
        return;
    }
    // B. rows identical: each row alone, then in every n and order
    std::vector<Result> one(fx.R);
    for (int i = 0; i < fx.R; ++i) one[i] = run.go(W.L, fx.x, {i}, 1);
    int nonid = 0, cases = 0;
    auto cmp = [&](const Result& got, const std::vector<int>& rows, int n, const char* what) {
        for (int i = 0; i < n; ++i) {
            const Result& o = one[rows[i]];
            ++cases;
            if (!same(&got.out[i * 2048], o.out.data(), 2048) || !same(&got.w[i * 8], o.w.data(), 8) ||
                std::memcmp(&got.idx[i * 8], o.idx.data(), 32) || !same(&got.logits[i * kMoeLogitsLd], o.logits.data(), 257)) {
                if (nonid < 4) std::printf("  layer %d: %s row %d (fixture row %d) differs from the row alone\n", layer, what, i, rows[i]);
                ++nonid;
            }
        }
    };
    for (int N : kNs) {
        std::vector<int> rows(all.begin(), all.begin() + N);
        cmp(run.go(W.L, fx.x, rows, N), rows, N, "n-row call");
    }
    {
        std::vector<int> perm = all;
        kt::Rng rg{static_cast<uint64_t>(layer) + 3};
        for (int i = 31; i > 0; --i) std::swap(perm[i], perm[rg.below(i + 1)]);
        cmp(run.go(W.L, fx.x, perm, 32), perm, 32, "permuted");
        cmp(run.go(W.L, fx.x, perm, 32, 7), perm, 7, "n_live 7 of 32");
        // the same row many times: one expert group of 16 identical columns
        std::vector<int> same16(16, 5);
        cmp(run.go(W.L, fx.x, same16, 16), same16, 16, "one row 16 times");
    }
    // C. PDL graph (two calls sharing the scratch) equals the plain calls
    {
        std::vector<int> a(all.begin(), all.begin() + 11), b(all.begin() + 11, all.end());
        const Result ra = run.go(W.L, fx.x, a, 11), rb = run.go(W.L, fx.x, b, 21);
        float *x2, *o2;
        CK(cudaMalloc(&x2, 32 * 2048 * 4));
        CK(cudaMalloc(&o2, 32 * 2048 * 4));
        std::vector<float> ha(fx.x.begin(), fx.x.begin() + 11 * 2048), hb(fx.x.begin() + 11 * 2048, fx.x.end());
        CK(cudaMemcpy(run.x, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(x2, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
        auto diffs = [](const std::vector<float>& g, const std::vector<float>& r) {
            int d = 0;
            for (size_t i = 0; i < g.size(); ++i) d += std::memcmp(&g[i], &r[i], 4) != 0;
            return d;
        };
        bool ok = true;
        for (int v = 0; v < 3; ++v) {   // 0: graph with PDL, 1: graph without, 2: stream with PDL
            CK(cudaMemset(run.out, 0xFF, 11 * 2048 * 4));
            CK(cudaMemset(o2, 0xFF, 21 * 2048 * 4));
            auto rec = [&](cudaStream_t s) {
                CK(moe(W.L, run.x, 2048, run.out, 2048, 11, nullptr, run.s, s, v != 1));
                CK(moe(W.L, x2, 2048, o2, 2048, 21, nullptr, run.s, s, v != 1));
            };
            if (v < 2) kt::run_graph_once(rec);
            else {
                rec(nullptr);
                CK(cudaDeviceSynchronize());
            }
            const std::vector<float> ga = kt::dev_download(run.out, 11 * 2048), gb = kt::dev_download(o2, 21 * 2048);
            const int da = diffs(ga, std::vector<float>(ra.out.begin(), ra.out.begin() + ga.size())),
                      db = diffs(gb, std::vector<float>(rb.out.begin(), rb.out.begin() + gb.size()));
            if (da || db) {
                ok = false;
                std::printf("  layer %d: %s: %d of %zu values of call 1 and %d of %zu of call 2 differ\n", layer,
                            v == 0 ? "graph with PDL" : v == 1 ? "graph without PDL" : "stream with PDL", da, ga.size(), db, gb.size());
            }
        }
        if (!ok) ++nonid;
        std::printf("CHECK layer %d: two calls sharing the scratch (graph with and without PDL, stream) equal plain launches: %s\n",
                    layer, ok ? "ok" : "FAIL");
        CK(cudaFree(x2));
        CK(cudaFree(o2));
    }
    std::printf("CHECK layer %d: rows identical to the row alone (n in 1..32, permuted, n_live, a row 16 times; out, w, idx, "
                "logits; %d rows): %s\n",
                layer, cases, nonid ? "FAIL" : "ok");
    if (nonid) g_fail = 1;
    W.release();
}

// ---- prompt chunks: moe_prompt over N rows equals moe() in 32-row calls (itself equal to each row alone), bit for
// bit: out, idx, w, router logits. Rows: the fixture's 32 real rows, copies of them, perturbed copies and random
// rows. Also n_live inside a PDL graph. Then time per layer at N rows.
void check_prompt(const kt::Ckpt& ck, int layer, int N, bool timing, int yf = kMoeYf32) {
    Weights W = load_layer(ck, layer);
    W.L.yfmt = yf;   // moe() and moe_prompt() alike (stage 2 moe_y: y as f16)
    const char* yt = yf == kMoeYf16 ? ", y f16" : "";
    const Fixture f = read_fixture(layer);
    std::vector<float> hx(static_cast<size_t>(N) * 2048);
    kt::Rng r{777 + static_cast<uint64_t>(layer)};
    for (int i = 0; i < N; ++i) {
        float* row = &hx[static_cast<size_t>(i) * 2048];
        const int kind = i < 32 ? 0 : r.below(4);
        const float* src = &f.x[static_cast<size_t>(r.below(f.R)) * 2048];
        for (int k = 0; k < 2048; ++k) {
            if (i < 32) row[k] = f.x[static_cast<size_t>(i) * 2048 + k];
            else if (kind == 0) row[k] = src[k];
            else if (kind == 1) row[k] = src[k] * static_cast<float>(1.0 + 1e-3 * r.gauss());
            else row[k] = static_cast<float>(r.gauss() * 1.16);
        }
    }
    float* x = kt::dev_upload(hx);
    float *out, *ref;
    const size_t no = static_cast<size_t>(N) * 2048;
    CK(cudaMalloc(&out, no * 4));
    CK(cudaMalloc(&ref, no * 4));
    void *dm, *pm;
    CK(cudaMalloc(&dm, moe_scratch_bytes()));
    CK(cudaMalloc(&pm, moe_prompt_scratch_bytes(N)));
    const MoeScratch ds = moe_scratch(dm);
    const MoePromptScratch ps = moe_prompt_scratch(pm, N);
    // x rounded by the canonical rounding (prod_round_rows), for the x16 form of moe_prompt
    uint16_t *xb16, *xh16;
    CK(cudaMalloc(&xb16, static_cast<size_t>(N) * 2048 * 2));
    CK(cudaMalloc(&xh16, static_cast<size_t>(N) * 2048 * 2));
    CK(prod_round_rows(WFmt::bf16, x, 2048, xb16, 2048, 2048, N, nullptr, nullptr, false));
    CK(prod_round_rows(WFmt::nvfp4, x, 2048, xh16, 2048, 2048, N, nullptr, nullptr, false));
    std::vector<int> ridx(static_cast<size_t>(N) * 8);
    std::vector<float> rw(static_cast<size_t>(N) * 8), rl(static_cast<size_t>(N) * kMoeLogitsLd);
    for (int i = 0; i < N; i += 32) {
        const int n = std::min(32, N - i);
        CK(moe(W.L, x + static_cast<size_t>(i) * 2048, 2048, ref + static_cast<size_t>(i) * 2048, 2048, n, nullptr, ds, nullptr, false));
        CK(cudaMemcpy(&ridx[static_cast<size_t>(i) * 8], ds.idx, n * 8 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&rw[static_cast<size_t>(i) * 8], ds.w, n * 8 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&rl[static_cast<size_t>(i) * kMoeLogitsLd], ds.logits, static_cast<size_t>(n) * kMoeLogitsLd * 4,
                      cudaMemcpyDeviceToHost));
    }
    const std::vector<float> want = kt::dev_download(ref, no);
    int bad = 0;
    auto compare = [&](const char* what, int n) {
        const std::vector<float> got = kt::dev_download(out, no);
        const std::vector<int> gi = kt::dev_download(ps.idx, static_cast<size_t>(n) * 8);
        const std::vector<float> gw = kt::dev_download(ps.w, static_cast<size_t>(n) * 8);
        const std::vector<float> gl = kt::dev_download(ps.logits, static_cast<size_t>(n) * kMoeLogitsLd);
        size_t d = 0, dr = 0;
        for (size_t i = 0; i < static_cast<size_t>(n) * 2048; ++i) d += std::memcmp(&got[i], &want[i], 4) != 0;
        for (size_t i = 0; i < static_cast<size_t>(n) * 8; ++i) dr += gi[i] != ridx[i] || std::memcmp(&gw[i], &rw[i], 4) != 0;
        for (int i = 0; i < n; ++i) dr += std::memcmp(&gl[static_cast<size_t>(i) * kMoeLogitsLd], &rl[static_cast<size_t>(i) * kMoeLogitsLd], 257 * 4) != 0;
        bool untouched = true;
        for (size_t i = static_cast<size_t>(n) * 2048; i < no && untouched; ++i) {
            uint32_t u;
            std::memcpy(&u, &got[i], 4);
            untouched = u == 0xFFFFFFFFu;
        }
        if (d || dr || !untouched) {
            std::printf("  layer %d %s n = %d: %zu outputs, %zu routing values differ%s\n", layer, what, n, d, dr,
                        untouched ? "" : ", rows beyond n written");
            ++bad;
        }
    };
    for (int n : {33, 300, N}) {
        CK(cudaMemset(out, 0xFF, no * 4));
        CK(moe_prompt(W.L, x, 2048, out, 2048, n, nullptr, ps, nullptr, false));
        CK(cudaDeviceSynchronize());
        compare("plain", n);
        CK(cudaMemset(out, 0xFF, no * 4));
        CK(moe_prompt(W.L, xb16, xh16, 2048, out, 2048, n, nullptr, ps, nullptr, false));
        CK(cudaDeviceSynchronize());
        compare("x16 rows", n);
    }
    {
        int* nl;
        const int live = N - 77;
        CK(cudaMalloc(&nl, 4));
        CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(out, 0xFF, no * 4));
        kt::run_graph_once([&](cudaStream_t s) {
            CK(moe_prompt(W.L, x, 2048, out, 2048, N, nl, ps, s, true));
            CK(moe_prompt(W.L, x, 2048, out, 2048, N, nl, ps, s, true));   // shared scratch, twice
        });
        compare("PDL graph, n_live", live);
        CK(cudaMemset(out, 0xFF, no * 4));
        kt::run_graph_once([&](cudaStream_t s) {   // the x16 form after itself: the counters it leaves are zero
            CK(moe_prompt(W.L, xb16, xh16, 2048, out, 2048, N, nl, ps, s, true));
            CK(moe_prompt(W.L, xb16, xh16, 2048, out, 2048, N, nl, ps, s, true));
        });
        compare("PDL graph, n_live, x16 rows", live);
        {   // the shared expert's gate+up on a graph branch (MoePromptScratch::side, the engine's windows of 33+ rows)
            cudaStream_t side;
            cudaEvent_t fork, join;
            CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
            MoePromptScratch pss = ps;
            pss.side = side, pss.fork = fork, pss.join = join;
            CK(cudaMemset(out, 0xFF, no * 4));
            kt::run_graph_once([&](cudaStream_t s) {
                CK(moe_prompt(W.L, x, 2048, out, 2048, N, nl, pss, s, true));
                CK(moe_prompt(W.L, x, 2048, out, 2048, N, nl, pss, s, true));
            });
            compare("PDL graph, n_live, shared expert on a branch", live);
            CK(cudaEventDestroy(fork));
            CK(cudaEventDestroy(join));
            CK(cudaStreamDestroy(side));
        }
        CK(cudaFree(nl));
    }
    int used = 0;
    {
        std::vector<int> cnt = kt::dev_download(ps.cnt, 256);
        int left = 0;
        for (int c : cnt) left += c != 0;
        if (left) std::printf("  layer %d: %d expert counters not zero after the call\n", layer, left), ++bad;
        std::vector<char> seen(256, 0);
        for (int e : ridx) seen[static_cast<size_t>(e & 255)] = 1;
        for (char c : seen) used += c;
    }
    std::printf("CHECK layer %d prompt path%s: moe_prompt (f32 rows and x16 rows) for n = 33, 300, %d and n_live in a "
                "PDL graph (also with the shared expert on a graph branch) equals moe() per row (out, idx, w, logits; "
                "%d experts used): %s\n",
                layer, yt, N, used, bad ? "FAIL" : "ok");
    std::fflush(stdout);
    if (bad) g_fail = 1;
    if (timing) {
        for (int n : {256, 1024, N}) {
            if (n > N) continue;
            const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                for (int k = 0; k < 4; ++k) CK(moe_prompt(W.L, x, 2048, out, 2048, n, nullptr, ps, s, true));
            }, 5);
            const kt::Timing t16 = kt::time_graph([&](cudaStream_t s) {
                for (int k = 0; k < 4; ++k) CK(moe_prompt(W.L, xb16, xh16, 2048, out, 2048, n, nullptr, ps, s, true));
            }, 5);
            std::printf("SPEED moe_prompt layer %d N=%-5d x16 rows%s: %8.1f us/layer (median %8.1f)\n", layer, n, yt,
                        1000.0 * t16.best_ms / 4, 1000.0 * t16.median_ms / 4);
            const double us = 1000.0 * t.best_ms / 4;
            const double fl = 2.0 * n * (257.0 * 2048 + 1024.0 * 2048 + 2048.0 * 512 + 8 * (1024.0 * 2048 + 2048.0 * 512));
            std::printf("SPEED moe_prompt layer %d N=%-5d: %8.1f us/layer (median %8.1f), %6.2f us/row, %5.1f TFLOPS, "
                        "40 layers %6.1f ms = %5.2f us per token\n",
                        layer, n, us, 1000.0 * t.median_ms / 4, us / n, fl / us / 1e6, 40 * us / 1000, 40 * us / n);
            std::fflush(stdout);
        }
    }
    for (void* p : {static_cast<void*>(x), static_cast<void*>(out), static_cast<void*>(ref), dm, pm, static_cast<void*>(xb16),
                    static_cast<void*>(xh16)})
        CK(cudaFree(p));
    W.release();
}

// ---- stage 2 moe_a8 (W4A8 routed experts, moe_a8.cuh) -------------------------------------------------------
// Host emulation of the A8 arithmetic (moe_a8.cuh header): E4M3 round to nearest even with saturation, the MX block
// exponent, the weight transcode.
double e4m3_rn(double v) {
    static std::vector<double> pos = [] {
        std::vector<double> p;
        for (int b = 0; b < 0x7F; ++b) p.push_back(kt::e4m3(b));
        return p;
    }();
    const double a = std::fabs(v);
    double r;
    if (a >= 448.0) r = 448.0;
    else {
        const size_t hi = std::upper_bound(pos.begin(), pos.end(), a) - pos.begin();   // pos[hi - 1] <= a < pos[hi]
        const double lo_v = pos[hi - 1], hi_v = pos[hi];
        if (a - lo_v < hi_v - a) r = lo_v;
        else if (a - lo_v > hi_v - a) r = hi_v;
        else r = ((hi - 1) & 1) == 0 ? lo_v : hi_v;
    }
    return v < 0 ? -r : r;
}
int mx_k_host(float amax) {
    int e;
    const float m = std::frexp(amax * (1.0f / 448.0f), &e);
    const int k = m == 0.5f ? e - 1 : e;
    return std::max(-127, std::min(127, k));
}
// v quantised in blocks of 32 to MXFP8 and back.
void mx_round(std::vector<double>& v) {
    for (size_t b = 0; b < v.size(); b += 32) {
        float a = 0;
        for (size_t i = b; i < b + 32; ++i) a = std::max(a, std::fabs(static_cast<float>(v[i])));
        if (!(a > 0)) {
            for (size_t i = b; i < b + 32; ++i) v[i] = 0;
            continue;
        }
        const double s = std::ldexp(1.0, mx_k_host(a));
        for (size_t i = b; i < b + 32; ++i) v[i] = e4m3_rn(static_cast<float>(v[i]) / s) * s;
    }
}
// An NVFP4 matrix [M][K] (codes [M][K/2], scales [M][K/16] as in the checkpoint) transcoded to the A8 weights.
std::vector<float> transcode(const std::vector<uint8_t>& c, const std::vector<uint8_t>& s, int M, int K) {
    std::vector<float> w(static_cast<size_t>(M) * K);
    for (int r = 0; r < M; ++r)
        for (int b = 0; b < K / 32; ++b) {
            const double sa = kt::e4m3(s[static_cast<size_t>(r) * (K / 16) + 2 * b]), sb = kt::e4m3(s[static_cast<size_t>(r) * (K / 16) + 2 * b + 1]);
            int ex;
            std::frexp(std::max(sa, sb), &ex);
            const double p2 = std::ldexp(1.0, ex - 1);   // 2^floor(log2 max)
            const double ra = e4m3_rn(sa / p2), rb = e4m3_rn(sb / p2);
            for (int k = 32 * b; k < 32 * b + 32; ++k) {
                const int nib = (c[static_cast<size_t>(r) * (K / 2) + k / 2] >> (4 * (k & 1))) & 15;
                w[static_cast<size_t>(r) * K + k] = static_cast<float>(e4m3_rn(kt::e2m1(nib) * (k - 32 * b < 16 ? ra : rb)) * p2);
            }
        }
    return w;
}
// H4 (tests/gate "h forms", act_fake kAfI8G / wfake_i8): the smallest power of two >= v (v > 0) as frexp gives it,
// and blocks of 32 values as int8 with the power of two >= amax / 127 (f32 division, RN), codes RN clamped.
float pow2_at_least_host(float v) {
    int ex;
    const float f = std::frexp(v, &ex);
    return std::ldexp(1.f, f == 0.5f ? ex - 1 : ex);
}
void i8_round(double* v, int n) {
    for (int b = 0; b < n; b += 32) {
        float m = 0;
        for (int i = b; i < b + 32; ++i) m = std::max(m, std::fabs(static_cast<float>(v[i])));
        const float p = m > 0 ? pow2_at_least_host(m / 127.f) : 0.f;
        for (int i = b; i < b + 32; ++i)
            v[i] = p > 0 ? std::min(127.f, std::max(-127.f, std::nearbyint(static_cast<float>(v[i]) / p))) * static_cast<double>(p) : 0.0;
    }
}
// The same matrix as NVFP4 decodes it (H4's down weights start from it, as wfake_i8).
std::vector<float> dequant(const std::vector<uint8_t>& c, const std::vector<uint8_t>& s, int M, int K) {
    std::vector<float> w(static_cast<size_t>(M) * K);
    for (int r = 0; r < M; ++r)
        for (int k = 0; k < K; ++k) {
            const int nib = (c[static_cast<size_t>(r) * (K / 2) + k / 2] >> (4 * (k & 1))) & 15;
            w[static_cast<size_t>(r) * K + k] = static_cast<float>(kt::e2m1(nib) * kt::e4m3(s[static_cast<size_t>(r) * (K / 16) + k / 16]));
        }
    return w;
}

// moe_prompt with L.a8 against the host emulation of y for the pairs of the first 16 rows, and against A16 (the
// block's output difference, for information); then the routed stage alone and the block, A16 vs A8, at N rows.
// Form H4 (h and down int8); v: the tile shape (MoeLayer::a8).
// store: the timing compares H4 with the stored-weight simulations (MoeLayer::a8sim) instead of the shapes.
void prompt_a8(const kt::Ckpt& ck, int layer, int N, bool timing, int v = 1, bool store = false) {
    Weights W = load_layer(ck, layer);
    W.L.yfmt = kMoeYf16;   // as served (moe_y)
    const Fixture f = read_fixture(layer);
    std::vector<float> hx(static_cast<size_t>(N) * 2048);
    kt::Rng r{777 + static_cast<uint64_t>(layer)};
    for (int i = 0; i < N; ++i) {
        float* row = &hx[static_cast<size_t>(i) * 2048];
        const int kind = i < 32 ? 0 : r.below(4);
        const float* src = &f.x[static_cast<size_t>(r.below(f.R)) * 2048];
        for (int k = 0; k < 2048; ++k) {
            if (i < 32) row[k] = f.x[static_cast<size_t>(i) * 2048 + k];
            else if (kind == 0) row[k] = src[k];
            else if (kind == 1) row[k] = src[k] * static_cast<float>(1.0 + 1e-3 * r.gauss());
            else row[k] = static_cast<float>(r.gauss() * 1.16);
        }
    }
    float* x = kt::dev_upload(hx);
    float *out16, *out8;
    const size_t no = static_cast<size_t>(N) * 2048;
    CK(cudaMalloc(&out16, no * 4));
    CK(cudaMalloc(&out8, no * 4));
    void* pm;
    CK(cudaMalloc(&pm, moe_prompt_scratch_bytes(N, kMoeYf16)));
    const MoePromptScratch ps = moe_prompt_scratch(pm, N, kMoeYf16);
    MoeLayer L8 = W.L;
    L8.a8 = v;
    CK(moe_prompt(W.L, x, 2048, out16, 2048, N, nullptr, ps, nullptr, false));
    CK(moe_prompt(L8, x, 2048, out8, 2048, N, nullptr, ps, nullptr, false));
    CK(cudaDeviceSynchronize());
    const std::vector<float> o16 = kt::dev_download(out16, no), o8 = kt::dev_download(out8, no);
    const std::vector<int> idx = kt::dev_download(ps.idx, static_cast<size_t>(N) * 8);
    const std::vector<uint16_t> yg = kt::dev_download(reinterpret_cast<const uint16_t*>(ps.y), static_cast<size_t>(N) * 8 * 2048);
    {
        double d2 = 0, r2 = 0;
        int bad = 0;
        for (size_t i = 0; i < no; ++i) {
            d2 += (static_cast<double>(o8[i]) - o16[i]) * (static_cast<double>(o8[i]) - o16[i]), r2 += static_cast<double>(o16[i]) * o16[i];
            bad += !std::isfinite(o8[i]);
        }
        std::printf("INFO layer %d N=%d: A8 H4 block output vs A16: rel. rms %.4g, %d non-finite values\n", layer, N, std::sqrt(d2 / r2), bad);
        if (bad) g_fail = 1;
    }
    {   // moe() with a8 (calls of 1..32 rows) gives every row the bits of moe_prompt with a8 (A1)
        void* dm;
        CK(cudaMalloc(&dm, moe_scratch_bytes()));
        const MoeScratch ds = moe_scratch(dm);
        const int M = std::min(N, 1024);
        float* dref;
        CK(cudaMalloc(&dref, static_cast<size_t>(M) * 2048 * 4));
        const int sizes[] = {32, 5, 17, 1, 32, 9, 24};
        int calls = 0;
        for (int i = 0, k = 0; i < M; ++k) {
            const int n = std::min(sizes[k % 7], M - i);
            CK(moe(L8, x + static_cast<size_t>(i) * 2048, 2048, dref + static_cast<size_t>(i) * 2048, 2048, n, nullptr, ds, nullptr, false));
            i += n, ++calls;
        }
        CK(cudaDeviceSynchronize());
        const std::vector<float> dr = kt::dev_download(dref, static_cast<size_t>(M) * 2048);
        size_t d = 0;
        for (size_t i = 0; i < dr.size(); ++i) d += std::memcmp(&dr[i], &o8[i], 4) != 0;
        std::printf("CHECK layer %d moe_a8 H4 shape %d: moe() in %d calls of 1..32 rows equals moe_prompt per row (%d rows): %zu "
                    "differing values: %s\n", layer, v, calls, M, d, d ? "FAIL" : "ok");
        if (d) g_fail = 1;
        CK(cudaFree(dm));
        CK(cudaFree(dref));
    }
    // Host emulation for the pairs of rows 0..15, grouped by expert.
    const std::string P = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
    constexpr int kRows = 16;
    std::vector<std::vector<int>> by(256);
    for (int p = 0; p < kRows * 8; ++p) by[idx[p]].push_back(p);
    std::vector<int> used;
    for (int e = 0; e < 256; ++e)
        if (!by[e].empty()) used.push_back(e);
    std::vector<double> err2(kRows * 8, 0), ref2(kRows * 8, 0), emax(kRows * 8, 0);
    kt::parallel_for(static_cast<int>(used.size()), [&](int ui) {
        const int e = used[ui];
        const std::string X = P + std::to_string(e) + ".";
        const std::vector<float> wg = transcode(ck.read(X + "gate_proj.weight"), ck.read(X + "gate_proj.weight_scale"), 512, 2048);
        const std::vector<float> wu = transcode(ck.read(X + "up_proj.weight"), ck.read(X + "up_proj.weight_scale"), 512, 2048);
        std::vector<float> wd = dequant(ck.read(X + "down_proj.weight"), ck.read(X + "down_proj.weight_scale"), 2048, 512);
        {   // wfake_i8: per row and 32 values of the exact NVFP4 weights
            std::vector<double> row(512);
            for (int o = 0; o < 2048; ++o) {
                for (int j = 0; j < 512; ++j) row[j] = wd[static_cast<size_t>(o) * 512 + j];
                i8_round(row.data(), 512);
                for (int j = 0; j < 512; ++j) wd[static_cast<size_t>(o) * 512 + j] = static_cast<float>(row[j]);
            }
        }
        const double c = ck.scalar_f32(X + "gate_proj.weight_scale_2"), cd = ck.scalar_f32(X + "down_proj.weight_scale_2");
        for (int p : by[e]) {
            std::vector<double> xv(2048), h(512);
            for (int k = 0; k < 2048; ++k) xv[k] = kt::f16_round(hx[static_cast<size_t>(p / 8) * 2048 + k]);
            mx_round(xv);
            for (int u = 0; u < 512; ++u) {
                double gs = 0, us = 0;
                for (int k = 0; k < 2048; ++k) gs += wg[static_cast<size_t>(u) * 2048 + k] * xv[k], us += wu[static_cast<size_t>(u) * 2048 + k] * xv[k];
                const double gv = c * gs;
                h[u] = static_cast<float>(gv / (1.0 + std::exp(-gv)) * (c * us));
            }
            for (double& hv : h) hv = kt::f16_round(static_cast<float>(hv));
            i8_round(h.data(), 512);
            for (int o = 0; o < 2048; ++o) {
                double s = 0;
                for (int j = 0; j < 512; ++j) s += wd[static_cast<size_t>(o) * 512 + j] * h[j];
                const double want = cd * s, got = kt::f16_to_f(yg[static_cast<size_t>(p) * 2048 + o]);
                err2[p] += (got - want) * (got - want), ref2[p] += want * want;
                emax[p] = std::max(emax[p], std::fabs(got - want));
            }
        }
    });
    double worst = 0, sum_e = 0, sum_r = 0, worst_max = 0;
    for (int p = 0; p < kRows * 8; ++p) {
        worst = std::max(worst, std::sqrt(err2[p] / ref2[p]));
        worst_max = std::max(worst_max, emax[p] / std::sqrt(ref2[p] / 2048));
        sum_e += err2[p], sum_r += ref2[p];
    }
    const bool ok = std::sqrt(sum_e / sum_r) < 3e-3 && worst < 1e-2;
    std::printf("CHECK layer %d moe_a8 H4 y of %d pairs (%zu experts) vs host emulation: rel. rms %.3g (worst pair %.3g, max "
                "error %.3g of the pair's rms): %s\n",
                layer, kRows * 8, used.size(), std::sqrt(sum_e / sum_r), worst, worst_max, ok ? "ok" : "FAIL");
    if (!ok) g_fail = 1;
    std::fflush(stdout);
    if (timing) {   // A16, H4 in the 3 shapes (a8 = 1: 8 warps x 1 m16, 2: 4 x 2, 3: 2 x 4) or (store) H4 4 x 2 with the
                    // stored-weight simulations; 2 rounds
        constexpr int kV = 5;
        const int nv = store ? 5 : 4;
        const int va0[kV] = {0, 1, 2, 3, 0}, va1[kV] = {0, 2, 2, 2, 2};
        const int vs[kV] = {0, 0, 1, 2, 3};
        const int* va = store ? va1 : va0;
        const char* vn0[kV] = {"A16      ", "A8 H4 8x1", "A8 H4 4x2", "A8 H4 2x4", ""};
        const char* vn1[kV] = {"A16                    ", "H4 4x2 (transcode)     ", "H4, down stored int8   ",
                               "H4, gate+up stored E4M3", "H4, both stored        "};
        const char* const* vn = store ? vn1 : vn0;
        for (int n : {4096, 8192}) {
            if (n > N) continue;
            std::vector<double> st[kV], bl[kV];
            for (int round = 0; round < 2; ++round)
                for (int a = 0; a < nv; ++a) {
                    MoeLayer La = W.L;
                    La.a8 = va[a], La.a8sim = store ? vs[a] : 0;
                    CK(moe_prompt(La, x, 2048, out8, 2048, n, nullptr, ps, nullptr, false));
                    const kt::Timing ts = kt::time_graph([&](cudaStream_t s) {
                        for (int k = 0; k < 4; ++k) CK(moe_prompt_routed(La, n, ps, s));
                    }, 5);
                    const kt::Timing tb = kt::time_graph([&](cudaStream_t s) {
                        for (int k = 0; k < 4; ++k) CK(moe_prompt(La, x, 2048, out8, 2048, n, nullptr, ps, s, true));
                    }, 5);
                    st[a].push_back(1000.0 * ts.median_ms / 4), bl[a].push_back(1000.0 * tb.median_ms / 4);
                }
            for (int a = 0; a < nv; ++a) {
                const double s0 = std::min(st[a][0], st[a][1]), b0 = std::min(bl[a][0], bl[a][1]);
                const double s16 = std::min(st[0][0], st[0][1]), b16 = std::min(bl[0][0], bl[0][1]);
                std::printf("SPEED layer %d N=%-5d %s: routed stage %8.1f / %8.1f us (%.2fx), block %8.1f / %8.1f us (%.2fx)\n", layer, n,
                            vn[a], st[a][0], st[a][1], s16 / s0,
                            bl[a][0], bl[a][1], b16 / b0);
            }
            std::fflush(stdout);
        }
    }
    for (void* p : {static_cast<void*>(x), static_cast<void*>(out16), static_cast<void*>(out8), pm}) CK(cudaFree(p));
    W.release();
}

// ---- prompt_k4x2 (MoeLayer::a4, moe_a8.cuh "k4x2") ------------------------------------------------------------
double e2m1_rn_host(float a) {   // RN to E2M1 (ties to the even code), satfinite, sign kept
    const float x = std::fabs(a);
    const double r = x <= 0.25f ? 0 : x < 0.75f ? 0.5 : x <= 1.25f ? 1 : x < 1.75f ? 1.5 : x <= 2.5f ? 2 : x < 3.5f ? 3 : x <= 5.f ? 4 : 6;
    return a < 0 ? -r : r;
}
// v (f32 values) in blocks of 16 as two NVFP4 terms, the kernel's arithmetic: eff = c0 k0 + c1 k1 (the mma's operand
// values, without the unit s).
void k4_round(std::vector<double>& v, float s) {
    const float r6 = 1.0f / (6.0f * s);
    for (size_t b = 0; b < v.size(); b += 16) {
        float r[16];
        double eff[16] = {};
        for (int i = 0; i < 16; ++i) r[i] = static_cast<float>(v[b + i]);
        for (int term = 0; term < 2; ++term) {
            float m = 0;
            for (float x : r) m = std::max(m, std::fabs(x));
            const double kv = e4m3_rn(static_cast<double>(m * r6));
            const float q = static_cast<float>(kv) * s;
            const float inv = q > 0 ? 1.0f / q : 0.0f;
            for (int i = 0; i < 16; ++i) {
                const double cv = e2m1_rn_host(r[i] * inv);
                eff[i] += cv * kv;
                r[i] = std::fma(static_cast<float>(-cv), q, r[i]);
            }
        }
        for (int i = 0; i < 16; ++i) v[b + i] = eff[i];
    }
}

// moe_prompt with L.a4 against the host emulation of y for the pairs of the first 16 rows (layer's own input scales),
// the block against A16 and H4 (for information); timing: the routed stage and the block, H4 vs k4x2, A B B A.
void prompt_k4(const kt::Ckpt& ck, int layer, int N, bool check, bool timing) {
    Weights W = load_layer(ck, layer);
    W.L.yfmt = kMoeYf16;   // as served (moe_y)
    std::printf("INFO layer %d: input_scale gate/up %.6g, down %.6g\n", layer, W.L.sx, W.L.sh);
    const Fixture f = read_fixture(layer);
    std::vector<float> hx(static_cast<size_t>(N) * 2048);
    kt::Rng r{991 + static_cast<uint64_t>(layer)};
    for (int i = 0; i < N; ++i) {
        float* row = &hx[static_cast<size_t>(i) * 2048];
        const int kind = i < 32 ? 0 : r.below(4);
        const float* src = &f.x[static_cast<size_t>(r.below(f.R)) * 2048];
        for (int k = 0; k < 2048; ++k) {
            if (i < 32) row[k] = f.x[static_cast<size_t>(i) * 2048 + k];
            else if (kind == 0) row[k] = src[k];
            else if (kind == 1) row[k] = src[k] * static_cast<float>(1.0 + 1e-3 * r.gauss());
            else row[k] = static_cast<float>(r.gauss() * 1.16);
        }
    }
    float* x = kt::dev_upload(hx);
    float *outa, *outb;
    const size_t no = static_cast<size_t>(N) * 2048;
    CK(cudaMalloc(&outa, no * 4));
    CK(cudaMalloc(&outb, no * 4));
    void* pm;
    CK(cudaMalloc(&pm, moe_prompt_scratch_bytes(N, kMoeYf16)));
    const MoePromptScratch ps = moe_prompt_scratch(pm, N, kMoeYf16);
    MoeLayer L8 = W.L, L4 = W.L;
    L8.a8 = 2;
    L4.a4 = 1;
    if (check) {
        CK(moe_prompt(W.L, x, 2048, outa, 2048, N, nullptr, ps, nullptr, false));
        const std::vector<float> o16 = kt::dev_download(outa, no);
        CK(moe_prompt(L8, x, 2048, outa, 2048, N, nullptr, ps, nullptr, false));
        const std::vector<float> o8 = kt::dev_download(outa, no);
        CK(moe_prompt(L4, x, 2048, outb, 2048, N, nullptr, ps, nullptr, false));
        CK(cudaDeviceSynchronize());
        const std::vector<float> o4 = kt::dev_download(outb, no);
        const std::vector<int> idx = kt::dev_download(ps.idx, static_cast<size_t>(N) * 8);
        const std::vector<uint16_t> yg = kt::dev_download(reinterpret_cast<const uint16_t*>(ps.y), static_cast<size_t>(N) * 8 * 2048);
        {
            double d4 = 0, d8 = 0, r2 = 0;
            int bad = 0;
            for (size_t i = 0; i < no; ++i) {
                d4 += (static_cast<double>(o4[i]) - o16[i]) * (static_cast<double>(o4[i]) - o16[i]);
                d8 += (static_cast<double>(o8[i]) - o16[i]) * (static_cast<double>(o8[i]) - o16[i]);
                r2 += static_cast<double>(o16[i]) * o16[i];
                bad += !std::isfinite(o4[i]);
            }
            std::printf("INFO layer %d N=%d: block output vs A16: k4x2 rel. rms %.4g, H4 %.4g; %d non-finite k4x2 values\n", layer,
                        N, std::sqrt(d4 / r2), std::sqrt(d8 / r2), bad);
            if (bad) g_fail = 1;
        }
        {   // the same call twice gives the same bits (no race between the h quantiser and the down jobs)
            CK(moe_prompt(L4, x, 2048, outa, 2048, N, nullptr, ps, nullptr, false));
            CK(cudaDeviceSynchronize());
            const std::vector<float> o4b = kt::dev_download(outa, no);
            size_t d = 0;
            for (size_t i = 0; i < no; ++i) d += std::memcmp(&o4[i], &o4b[i], 4) != 0;
            std::printf("CHECK layer %d k4x2 N=%d: a second call gives the same bits: %zu differing values: %s\n", layer, N, d,
                        d ? "FAIL" : "ok");
            if (d) g_fail = 1;
        }
        {   // opt-in Phase 2 1-term NVFP4 (k4x1, a4=2): bounded rel. rms vs A16 + deterministic across calls
            MoeLayer L4x1 = W.L;
            L4x1.a4 = 2;
            CK(moe_prompt(L4x1, x, 2048, outa, 2048, N, nullptr, ps, nullptr, false));
            CK(cudaDeviceSynchronize());
            const std::vector<float> o4x1 = kt::dev_download(outa, no);
            CK(moe_prompt(L4x1, x, 2048, outa, 2048, N, nullptr, ps, nullptr, false));
            CK(cudaDeviceSynchronize());
            const std::vector<float> o4x1b = kt::dev_download(outa, no);
            auto compact = ps;
            compact.out_bf16 = reinterpret_cast<uint16_t*>(outa);
            CK(moe_prompt(L4x1, x, 2048, nullptr, 2048, N, nullptr, compact, nullptr, false));
            const auto rounded = kt::dev_download(compact.out_bf16, no);
            size_t ydiff = 0;
            for (size_t i = 0; i < no; ++i) ydiff += rounded[i] != kt::f_to_bf16(o4x1[i]);
            std::printf("CHECK layer %d k4x1 combined BF16 y vs f32 y: %zu values differ\n", layer, ydiff);
            if (ydiff) g_fail = 1;
            double d1 = 0, r2 = 0;
            int bad = 0;
            size_t diff = 0;
            for (size_t i = 0; i < no; ++i) {
                d1 += (static_cast<double>(o4x1[i]) - o16[i]) * (static_cast<double>(o4x1[i]) - o16[i]);
                r2 += static_cast<double>(o16[i]) * o16[i];
                bad += !std::isfinite(o4x1[i]);
                diff += std::memcmp(&o4x1[i], &o4x1b[i], 4) != 0;
            }
            const double rel = std::sqrt(d1 / r2);
            const bool ok1 = (bad == 0 && diff == 0 && rel < 0.15);
            std::printf("CHECK layer %d k4x1 N=%d: vs A16 rel. rms %.4g, %d non-finite, %zu det-diff: %s\n", layer, N, rel,
                        bad, diff, ok1 ? "ok" : "FAIL");
            if (!ok1) g_fail = 1;
        }
        const std::string P = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
        constexpr int kRows = 16;
        std::vector<std::vector<int>> by(256);
        for (int p = 0; p < kRows * 8; ++p) by[idx[p]].push_back(p);
        std::vector<int> used;
        for (int e = 0; e < 256; ++e)
            if (!by[e].empty()) used.push_back(e);
        std::vector<double> err2(kRows * 8, 0), ref2(kRows * 8, 0), emax(kRows * 8, 0);
        kt::parallel_for(static_cast<int>(used.size()), [&](int ui) {
            const int e = used[ui];
            const std::string X = P + std::to_string(e) + ".";
            const std::vector<float> wg = dequant(ck.read(X + "gate_proj.weight"), ck.read(X + "gate_proj.weight_scale"), 512, 2048);
            const std::vector<float> wu = dequant(ck.read(X + "up_proj.weight"), ck.read(X + "up_proj.weight_scale"), 512, 2048);
            const std::vector<float> wd = dequant(ck.read(X + "down_proj.weight"), ck.read(X + "down_proj.weight_scale"), 2048, 512);
            const float scg = ck.scalar_f32(X + "gate_proj.weight_scale_2") * W.L.sx;   // RN f32, as the kernel
            const float scd = ck.scalar_f32(X + "down_proj.weight_scale_2") * W.L.sh;
            for (int p : by[e]) {
                std::vector<double> xv(2048), h(512);
                for (int k = 0; k < 2048; ++k) xv[k] = kt::f16_round(hx[static_cast<size_t>(p / 8) * 2048 + k]);
                k4_round(xv, W.L.sx);
                for (int u = 0; u < 512; ++u) {
                    double gs = 0, us = 0;
                    for (int k = 0; k < 2048; ++k) gs += wg[static_cast<size_t>(u) * 2048 + k] * xv[k], us += wu[static_cast<size_t>(u) * 2048 + k] * xv[k];
                    const float gv = scg * static_cast<float>(gs), uv = scg * static_cast<float>(us);
                    h[u] = kt::f16_round(gv / (1.0f + std::exp(-gv)) * uv);
                }
                k4_round(h, W.L.sh);
                for (int o = 0; o < 2048; ++o) {
                    double sum = 0;
                    for (int j = 0; j < 512; ++j) sum += wd[static_cast<size_t>(o) * 512 + j] * h[j];
                    const double want = scd * sum, got = kt::f16_to_f(yg[static_cast<size_t>(p) * 2048 + o]);
                    err2[p] += (got - want) * (got - want), ref2[p] += want * want;
                    emax[p] = std::max(emax[p], std::fabs(got - want));
                }
            }
        });
        double worst = 0, sum_e = 0, sum_r = 0, worst_max = 0;
        for (int p = 0; p < kRows * 8; ++p) {
            worst = std::max(worst, std::sqrt(err2[p] / ref2[p]));
            worst_max = std::max(worst_max, emax[p] / std::sqrt(ref2[p] / 2048));
            sum_e += err2[p], sum_r += ref2[p];
        }
        const bool ok = std::sqrt(sum_e / sum_r) < 1e-3 && worst < 3e-3;
        std::printf("CHECK layer %d k4x2 y of %d pairs (%zu experts) vs host emulation of the same arithmetic: rel. rms %.3g "
                    "(worst pair %.3g, max error %.3g of the pair's rms): %s\n",
                    layer, kRows * 8, used.size(), std::sqrt(sum_e / sum_r), worst, worst_max, ok ? "ok" : "FAIL");
        if (!ok) g_fail = 1;
        std::fflush(stdout);
    }
    if (timing) {   // H4 (A) vs k4x2 (B), A B B A twice per size; the routed stage (x quantiser + kernel) x 4 per graph
        for (int n : {4096, 8192, 16384}) {
            if (n > N) continue;
            std::vector<double> st[2], bl[2];
            const int order[8] = {0, 1, 1, 0, 0, 1, 1, 0};
            for (int a : order) {
                const MoeLayer& La = a ? L4 : L8;
                CK(moe_prompt(La, x, 2048, outa, 2048, n, nullptr, ps, nullptr, false));
                const kt::Timing ts = kt::time_graph([&](cudaStream_t s) {
                    for (int k = 0; k < 4; ++k) CK(moe_prompt_routed(La, n, ps, s));
                }, 5);
                const kt::Timing tb = kt::time_graph([&](cudaStream_t s) {
                    for (int k = 0; k < 2; ++k) CK(moe_prompt(La, x, 2048, outa, 2048, n, nullptr, ps, s, true));
                }, 5);
                st[a].push_back(1000.0 * ts.best_ms / 4), bl[a].push_back(1000.0 * tb.best_ms / 2);
            }
            for (int a = 0; a < 2; ++a) {
                std::string ss, sb;
                for (double v : st[a]) ss += std::to_string(static_cast<int>(v + 0.5)) + " ";
                for (double v : bl[a]) sb += std::to_string(static_cast<int>(v + 0.5)) + " ";
                std::printf("SPEED layer %d N=%-5d %s routed stage best %8.1f us (runs: %s), block best %8.1f us (runs: %s)\n", layer, n,
                            a ? "k4x2" : "H4  ", *std::min_element(st[a].begin(), st[a].end()), ss.c_str(),
                            *std::min_element(bl[a].begin(), bl[a].end()), sb.c_str());
            }
            const double s8 = *std::min_element(st[0].begin(), st[0].end()), s4 = *std::min_element(st[1].begin(), st[1].end());
            const double b8 = *std::min_element(bl[0].begin(), bl[0].end()), b4 = *std::min_element(bl[1].begin(), bl[1].end());
            std::printf("SPEED layer %d N=%-5d k4x2 vs H4: routed stage %+.1f %%, block %+.1f %% (%.2f vs %.2f us per row)\n", layer, n,
                        100.0 * (s4 / s8 - 1), 100.0 * (b4 / b8 - 1), b4 / n, b8 / n);
            std::fflush(stdout);
        }
    }
    for (void* p : {static_cast<void*>(x), static_cast<void*>(outa), static_cast<void*>(outb), pm}) CK(cudaFree(p));
    W.release();
}

// Time per layer call: a graph of 40 calls, each with its own copy of the dense weights (router, gate vector,
// shared expert) and its own rows (so its own routing), all over the 256 experts of one layer.
// clustered ("speed real"): the rows of a call share one random vector and come in groups of 4 around a second one
// (x = 0.6 common + 0.6 group + 0.53 noise, each N(0, 1.16)), like a decode round's slots of 4 draft rows: the
// expert counts are then the engine's (batch_probe: about 55 experts at 32 rows; random rows use about twice as many).
// sc5: each N timed with the K3 scales and with sc5 codes (lever 66), K3 sc5 sc5 K3 (one session, same rows).
void speed(const kt::Ckpt& ck, bool clustered, int a8 = -1, bool sc5 = false, int layer = 0) {   // a8 >= 0: y f16, MoeLayer::a8 = a8
    Weights W = load_layer(ck, layer);
    const int C = 40;
    if (a8 >= 0) W.L.a8 = a8, W.L.yfmt = kMoeYf16;
    const MoeLayer Lk3 = W.L;
    if (sc5) sc5_apply(W, nullptr, false);
    const MoeLayer Lsc5 = W.L;
    W.L = Lk3;
    std::vector<MoeLayer> Ls(C, W.L);
    std::vector<void*> extra;
    auto copy = [&](const void* src, size_t bytes) {
        void* p;
        CK(cudaMalloc(&p, bytes));
        CK(cudaMemcpy(p, src, bytes, cudaMemcpyDeviceToDevice));
        extra.push_back(p);
        return p;
    };
    for (int c = 1; c < C; ++c) {
        Ls[c].router = copy(W.L.router, 256 * 2048 * 2);
        Ls[c].gate_vec = copy(W.L.gate_vec, 2048 * 2);
        Ls[c].sh_gu = copy(W.L.sh_gu, 1024 * 2048 * 2);
        Ls[c].sh_down = copy(W.L.sh_down, 2048 * 512 * 2);
    }
    void* smem;
    CK(cudaMalloc(&smem, moe_scratch_bytes()));
    const MoeScratch s = moe_scratch(smem);
    float *x, *out;
    CK(cudaMalloc(&x, static_cast<size_t>(C) * 32 * 2048 * 4));
    CK(cudaMalloc(&out, static_cast<size_t>(C) * 32 * 2048 * 4));
    std::vector<float> hx(static_cast<size_t>(C) * 32 * 2048);
    kt::Rng r{12345};
    for (auto& v : hx) v = static_cast<float>(r.gauss() * 1.16);
    if (clustered) {
        const float ca = 0.6f, cb = 0.6f, cn = 0.53f;
        std::vector<float> g(hx.begin(), hx.begin() + 2048 * C);   // one common vector per call
        for (auto& v : g) v = static_cast<float>(r.gauss() * 1.16);
        for (size_t row = 0; row < hx.size() / 2048; ++row)
            for (size_t k = 0; k < 2048; ++k)
                hx[row * 2048 + k] = ca * g[(row / 32) * 2048 + k] + cb * hx[(row & ~static_cast<size_t>(3)) * 2048 + k] +
                                     static_cast<float>(cn * 1.16 * r.gauss());
    }
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    for (int N : {1, 2, 4, 8, 16, 32}) {
        if (clustered && N < 4 && !sc5) continue;
        // the expert union of every call, from the jobs of a plain run
        double ex = 0;
        for (int c = 0; c < C; ++c) {
            CK(moe(Ls[c], x + static_cast<size_t>(c) * 32 * 2048, 2048, out, 2048, N, nullptr, s, nullptr, false));
            int nj = 0;
            CK(cudaMemcpy(&nj, s.nexp, 4, cudaMemcpyDeviceToHost));
            ex += nj;
        }
        const char* tag = a8 > 0 ? " a8 H4 (y f16)" : a8 == 0 ? " a16 (y f16)" : "";
        auto timed = [&](bool codes) {
            return kt::time_graph([&](cudaStream_t st) {
                for (int c = 0; c < C; ++c) {
                    MoeLayer L = Ls[c];
                    if (codes) L.sc5 = 1, L.gu_scales = Lsc5.gu_scales, L.dn_scales = Lsc5.dn_scales, L.gu_ovf = Lsc5.gu_ovf, L.dn_ovf = Lsc5.dn_ovf;
                    CK(moe(L, x + static_cast<size_t>(c) * 32 * 2048, 2048, out + static_cast<size_t>(c) * 32 * 2048, 2048, N,
                           nullptr, s, st, true));
                }
            });
        };
        if (sc5) {   // K3 sc5 sc5 K3
            kt::Timing t[4] = {timed(false), timed(true), timed(true), timed(false)};
            const double k3 = 1000.0 * std::min(t[0].best_ms, t[3].best_ms) / C, c5 = 1000.0 * std::min(t[1].best_ms, t[2].best_ms) / C;
            std::printf("SPEED moe%s%s L%d N=%-2d: K3 %7.2f us/layer (%7.2f %7.2f), sc5 %7.2f (%7.2f %7.2f): %+.2f %%, %5.1f experts/layer\n",
                        clustered ? " real" : "", tag, layer, N, k3, 1000.0 * t[0].best_ms / C, 1000.0 * t[3].best_ms / C, c5,
                        1000.0 * t[1].best_ms / C, 1000.0 * t[2].best_ms / C, 100.0 * (c5 / k3 - 1), ex / C);
            std::fflush(stdout);
            continue;
        }
        const kt::Timing t = timed(false);
        const double bytes = C * static_cast<double>(kDenseBytes) + ex * kExpertBytes;
        const double us = 1000.0 * t.best_ms / C, gbs = bytes / t.best_ms / 1e6;
        std::printf("SPEED moe%s%s N=%-2d: %7.2f us/layer (median %7.2f), %5.1f experts/layer, %6.2f MB/layer, %6.1f GB/s; at 280 GB/s "
                    "%6.2f us\n",
                    clustered ? " real" : "", tag, N, us, 1000.0 * t.median_ms / C, ex / C, bytes / C / 1e6, gbs, bytes / C / 280e3);
        std::fflush(stdout);
    }
    for (void* p : extra) CK(cudaFree(p));
    CK(cudaFree(smem));
    CK(cudaFree(x));
    CK(cudaFree(out));
    W.release();
}

// Lever 66: the codes against the K3 scales on layer `layer`: encoder and decoder (sc5_apply), then moe() of 1..32
// rows bit-equal with codes and with K3 scales in every decode form (A16 y f32 / f16, H4).
void sc5_check(const kt::Ckpt& ck, int layer) {
    Weights W = load_layer(ck, layer);
    const MoeLayer Lk3 = W.L;
    const auto esc = sc5_apply(W, nullptr, true);
    const MoeLayer Lc = W.L;
    std::printf("INFO sc5 layer %d: expert scale bytes %zu -> %zu codes + %zu escaped (%.2f %% of the expert bytes saved)\n",
                layer, 256 * (kMoeGuScaleBytes + kMoeDnScaleBytes), 256 * (kMoeGuSc5Bytes + kMoeDnSc5Bytes),
                static_cast<size_t>(esc.first) * 2048 + static_cast<size_t>(esc.second) * 512,
                100.0 * (1.0 - (256.0 * (kMoeGuCodeBytes + kMoeDnCodeBytes + kMoeGuSc5Bytes + kMoeDnSc5Bytes) +
                                esc.first * 2048.0 + esc.second * 512.0) / (256.0 * kExpertBytes)));
    std::vector<float> X(32 * 2048);
    kt::Rng r{777u + static_cast<unsigned>(layer)};
    for (auto& v : X) v = static_cast<float>(r.gauss() * 1.16);
    std::vector<int> rows(32);
    for (int i = 0; i < 32; ++i) rows[i] = i;
    Run run;
    struct F {
        const char* name;
        int a8, yf;
    } forms[] = {{"A16", 0, kMoeYf32}, {"A16 y16", 0, kMoeYf16}, {"H4", 2, kMoeYf16}};
    for (const F& f : forms) {
        MoeLayer a = Lk3, b = Lc;
        a.a8 = b.a8 = f.a8, a.yfmt = b.yfmt = f.yf;
        int bad = 0;
        for (int N : kNs) {
            const Result ra = run.go(a, X, std::vector<int>(rows.begin(), rows.begin() + N), N);
            const Result rb = run.go(b, X, std::vector<int>(rows.begin(), rows.begin() + N), N);
            if (!same(ra.out.data(), rb.out.data(), static_cast<size_t>(N) * 2048)) ++bad;
        }
        std::printf("%s sc5 layer %d moe() %-7s: codes == K3 scales bit for bit at N = 1..32 (%d of %zu N differ)\n",
                    bad ? "FAIL" : "ok  ", layer, f.name, bad, std::size(kNs));
        if (bad) g_fail = 1;
    }
    W.release();
}

// Lever 66 in the prompt path: moe_prompt with codes == with K3 scales, every form (A16 y f32 / f16, H4, k4x2), N
// rows (random and clustered, the routing of real traffic); timing: the routed stage (moe_prompt_routed),
// K3 sc5 sc5 K3, A16 / H4 / k4x2.
void sc5_prompt(const kt::Ckpt& ck, int layer, int N, bool timing) {
    Weights W = load_layer(ck, layer);
    const MoeLayer Lk3 = W.L;
    sc5_apply(W, nullptr, false);
    const MoeLayer Lc = W.L;
    std::vector<float> hx(static_cast<size_t>(N) * 2048);
    kt::Rng r{4242u + static_cast<unsigned>(layer)};
    for (auto& v : hx) v = static_cast<float>(r.gauss() * 1.16);
    for (int i = N / 2; i < N; ++i)   // the second half in groups of 4 around shared vectors
        for (int k = 0; k < 2048; ++k)
            hx[static_cast<size_t>(i) * 2048 + k] = 0.8f * hx[static_cast<size_t>(i & ~3) * 2048 + k] + 0.5f * hx[static_cast<size_t>(i) * 2048 + k];
    float* x = kt::dev_upload(hx);
    const size_t no = static_cast<size_t>(N) * 2048;
    float *oa, *ob;
    CK(cudaMalloc(&oa, no * 4));
    CK(cudaMalloc(&ob, no * 4));
    void* pm;
    CK(cudaMalloc(&pm, moe_prompt_scratch_bytes(N)));
    const MoePromptScratch ps = moe_prompt_scratch(pm, N);
    struct F {
        const char* name;
        int a8, yf, a4;
    } forms[] = {{"A16", 0, kMoeYf32, 0}, {"A16 y16", 0, kMoeYf16, 0}, {"H4", 2, kMoeYf16, 0}, {"k4x2", 0, kMoeYf16, 1},
                 {"k4x1", 0, kMoeYf16, 2}};
    for (const F& f : forms) {
        MoeLayer a = Lk3, b = Lc;
        a.a8 = b.a8 = f.a8, a.yfmt = b.yfmt = f.yf, a.a4 = b.a4 = f.a4;
        CK(cudaMemset(oa, 0xFF, no * 4));
        CK(cudaMemset(ob, 0xFF, no * 4));
        CK(moe_prompt(a, x, 2048, oa, 2048, N, nullptr, ps, nullptr, false));
        CK(moe_prompt(b, x, 2048, ob, 2048, N, nullptr, ps, nullptr, false));
        CK(cudaDeviceSynchronize());
        const std::vector<float> va = kt::dev_download(oa, no), vb = kt::dev_download(ob, no);
        size_t d = 0;
        for (size_t i = 0; i < no; ++i) d += std::memcmp(&va[i], &vb[i], 4) != 0;
        std::printf("%s sc5 layer %d moe_prompt N=%d %-7s: codes == K3 scales bit for bit (%zu of %zu values differ)\n",
                    d ? "FAIL" : "ok  ", layer, N, f.name, d, no);
        if (d) g_fail = 1;
        if (!timing || (f.a8 == 0 && f.a4 == 0 && f.yf == kMoeYf32)) continue;
        // the routed stage again on the routing of the call just made (b's: the same routing as a's)
        auto timed = [&](const MoeLayer& L) {
            return kt::time_graph([&](cudaStream_t s) {
                for (int k = 0; k < 4; ++k) CK(moe_prompt_routed(L, N, ps, s));
            }, 5);
        };
        const kt::Timing t[4] = {timed(a), timed(b), timed(b), timed(a)};
        const double k3 = 1000.0 * std::min(t[0].best_ms, t[3].best_ms) / 4, c5 = 1000.0 * std::min(t[1].best_ms, t[2].best_ms) / 4;
        std::printf("SPEED sc5 layer %d moe_prompt routed stage N=%d %-7s: K3 %8.1f us (%8.1f %8.1f), sc5 %8.1f (%8.1f %8.1f): %+.2f %%\n",
                    layer, N, f.name, k3, 1000.0 * t[0].best_ms / 4, 1000.0 * t[3].best_ms / 4, c5, 1000.0 * t[1].best_ms / 4,
                    1000.0 * t[2].best_ms / 4, 100.0 * (c5 / k3 - 1));
        std::fflush(stdout);
    }
    for (void* p : {static_cast<void*>(x), static_cast<void*>(oa), static_cast<void*>(ob), pm}) CK(cudaFree(p));
    W.release();
}

// ---- lever 20g: decode windows of 33-64 rows (8 slots x 5-8 rows) --------------------------------------------------
// A BF16 matrix [M][K] (as shipped, on the device) as NVFP4 in fragment order: per 16 values the smallest E4M3 scale
// >= amax / 6, codes RN (ties to the even code), weight_scale_2 1. Stands in for the side file's dense_w4 shared
// expert (the engine's served form) in timings and identity checks, where any NVFP4 matrix of the shape does.
int e2m1_nib_host(double a) {   // RN, ties to the even code, satfinite
    const double x = std::fabs(a);
    const int m = x <= 0.25 ? 0 : x < 0.75 ? 1 : x <= 1.25 ? 2 : x < 1.75 ? 3 : x <= 2.5 ? 4 : x < 3.5 ? 5 : x <= 5 ? 6 : 7;
    return (a < 0 && m ? 8 : 0) | m;
}
ProdMatrix nvfp4_of_bf16(Weights& w, const void* dev, int M, int K, int chains) {
    const std::vector<uint16_t> b = kt::dev_download(static_cast<const uint16_t*>(dev), static_cast<size_t>(M) * K);
    std::vector<uint8_t> codes(static_cast<size_t>(M) * K / 2, 0), scales(static_cast<size_t>(M) * K / 16, 0);
    for (int r = 0; r < M; ++r)
        for (int blk = 0; blk < K / 16; ++blk) {
            double amax = 0;
            for (int k = 16 * blk; k < 16 * blk + 16; ++k) amax = std::max(amax, std::fabs(static_cast<double>(kt::bf16_to_f(b[static_cast<size_t>(r) * K + k]))));
            int sb = 0;
            while (sb < 0x7E && kt::e4m3(sb) < amax / 6) ++sb;
            const double s = kt::e4m3(sb);
            scales[static_cast<size_t>(r) * (K / 16) + blk] = static_cast<uint8_t>(sb);
            for (int k = 16 * blk; k < 16 * blk + 16 && s > 0; ++k) {
                const int nib = e2m1_nib_host(kt::bf16_to_f(b[static_cast<size_t>(r) * K + k]) / s);
                codes[static_cast<size_t>(r) * (K / 2) + k / 2] |= static_cast<uint8_t>(nib << (4 * (k & 1)));
            }
        }
    std::vector<uint8_t> cf(codes.size()), sf(scales.size());
    prod_nvfp4_layout(codes.data(), scales.data(), M, K, cf.data(), sf.data());
    ProdMatrix m{};
    m.fmt = WFmt::nvfp4, m.M = M, m.K = K, m.chains = chains, m.w = w.dev(cf), m.s = w.dev(sf), m.scale2 = 1.f;
    return m;
}
// The layer as the engine serves it: H4 routed experts (a8 = 2), y as f16, sc5 scale codes, the shared expert as
// NVFP4 (dense_w4).
void served_form(Weights& w) {
    sc5_apply(w, nullptr, false);
    w.L.a8 = 2, w.L.yfmt = kMoeYf16;
    w.L.sh_gu4 = nvfp4_of_bf16(w, w.L.sh_gu, 1024, 2048, 8);
    w.L.sh_dn4 = nvfp4_of_bf16(w, w.L.sh_down, 2048, 512, 2);
}

// Rows like a decode window of 8 slots: each slot's rows around a vector of its own, all rows of a call around one
// common vector (speed()'s coefficients, which give the engine's expert counts at 8 x 4 rows). [C][slots][64 / slots
// rows] (8 slots: a window of several slots; 1: a one-slot wide copy round); slot_gather puts the first `rps` rows of
// every slot first (the core's rows are slot-major).
std::vector<float> slot_rows(int C, uint64_t seed, int slots = 8) {
    std::vector<float> hx(static_cast<size_t>(C) * 64 * 2048);
    kt::Rng r{seed};
    std::vector<float> g(2048), v(2048);
    const int per = 64 / slots;
    for (int c = 0; c < C; ++c) {
        for (auto& e : g) e = static_cast<float>(r.gauss() * 1.16);
        for (int s = 0; s < slots; ++s) {
            for (auto& e : v) e = static_cast<float>(r.gauss() * 1.16);
            for (int j = 0; j < per; ++j)
                for (int k = 0; k < 2048; ++k)
                    hx[(static_cast<size_t>(c) * 64 + s * per + j) * 2048 + k] =
                        0.6f * g[k] + 0.6f * v[k] + static_cast<float>(0.53 * 1.16 * r.gauss());
        }
    }
    return hx;
}
std::vector<float> slot_gather(const std::vector<float>& hx, int C, int rps) {
    std::vector<float> o(hx.size(), 0.f);
    for (int c = 0; c < C; ++c)
        for (int s = 0; s < 8; ++s)
            for (int j = 0; j < rps; ++j)
                std::memcpy(&o[(static_cast<size_t>(c) * 64 + s * rps + j) * 2048], &hx[(static_cast<size_t>(c) * 64 + s * 8 + j) * 2048],
                            2048 * 4);
    return o;
}

// Lever 20g: moe() of 33..64 rows (a scratch of kMoeMidRows rows) gives every row the bits of the row alone, and of
// moe_prompt for that row, in the forms the engine runs (A16 y f32 BF16 shared; H4 y f16 sc5 with the K8 and the NVFP4
// shared expert): slot rows (experts with more than 32 pairs: two jobs), one row 64 times (8 experts of 64 pairs),
// n = 33..64, permuted, n_live 40 of 64 in a PDL graph of two calls sharing the scratch, and 17 rows on the big scratch.
void mid_check(const kt::Ckpt& ck, int layer) {
    Weights W = load_layer(ck, layer);
    const MoeLayer Lk3 = W.L;
    std::vector<void*> allocs;
    auto to_k8 = [&](const void* bf16, int M, int K, int chains) {
        uint8_t* w8;
        CK(cudaMalloc(&w8, k8_bytes(M, K)));
        allocs.push_back(w8);
        float* sc = reinterpret_cast<float*>(w8 + static_cast<size_t>(M) * K);
        CK(prod8_quantize(static_cast<const uint16_t*>(bf16), M, K, w8, sc, nullptr));
        CK(cudaDeviceSynchronize());
        return K8Matrix{M, K, chains, w8, sc};
    };
    const MoePlans pl = moe_plans();
    served_form(W);   // sc5, H4, y f16, NVFP4 shared
    const MoeLayer Lw4 = W.L;
    MoeLayer L8 = W.L;
    L8.sh_gu4 = {}, L8.sh_dn4 = {};
    L8.sh_gu8 = to_k8(Lk3.sh_gu, 1024, 2048, pl.sh_gu), L8.sh_dn8 = to_k8(Lk3.sh_down, 2048, 512, pl.sh_down);
    struct F {
        const char* name;
        MoeLayer L;
    } forms[] = {{"A16 y32, BF16 shared ", Lk3}, {"H4 y16 sc5, K8 shared", L8}, {"H4 y16 sc5, w4 shared", Lw4}};
    std::vector<float> X(128 * 2048);
    {
        const std::vector<float> sr = slot_rows(1, 31u + static_cast<unsigned>(layer));
        std::memcpy(X.data(), sr.data(), 64 * 2048 * 4);   // rows 0..63: one window of 8 slots x 8 rows
        for (int i = 64; i < 128; ++i) std::memcpy(&X[static_cast<size_t>(i) * 2048], &sr[5 * 2048], 2048 * 4);   // row 5 64 times
    }
    Run one(32), big(kMoeMidRows);
    void* pm;
    CK(cudaMalloc(&pm, moe_prompt_scratch_bytes(64)));
    const MoePromptScratch ps = moe_prompt_scratch(pm, 64);
    CK(cudaMemset(ps.cnt, 0, 256 * 4));
    bool all_ok = true;
    for (const F& f : forms) {
        std::vector<Result> alone(65);
        for (int i = 0; i < 65; ++i) alone[i] = one.go(f.L, X, {i < 64 ? i : 64}, 1);
        int bad = 0, cases = 0, two = 0;
        auto cmp = [&](const Result& got, const std::vector<int>& rows, int n, const char* what) {
            for (int i = 0; i < n; ++i) {
                const Result& o = alone[std::min(rows[i], 64)];
                ++cases;
                if (!same(&got.out[i * 2048], o.out.data(), 2048) || !same(&got.w[i * 8], o.w.data(), 8) ||
                    std::memcmp(&got.idx[i * 8], o.idx.data(), 32) || !same(&got.logits[i * kMoeLogitsLd], o.logits.data(), 257)) {
                    if (bad < 4) std::printf("  layer %d %s: %s row %d (row %d) differs from the row alone\n", layer, f.name, what, i, rows[i]);
                    ++bad;
                }
            }
        };
        auto rows = [](int a, int n) {
            std::vector<int> v(n);
            for (int i = 0; i < n; ++i) v[i] = a + i;
            return v;
        };
        for (int n : {33, 40, 57, 64}) {
            cmp(big.go(f.L, X, rows(0, n), n), rows(0, n), n, "n-row call");
            int nj = 0;
            CK(cudaMemcpy(&nj, big.s.njobs, 4, cudaMemcpyDeviceToHost));
            int ne = 0;
            CK(cudaMemcpy(&ne, big.s.nexp, 4, cudaMemcpyDeviceToHost));
            two += nj - ne;   // experts that took two jobs
        }
        cmp(big.go(f.L, X, rows(0, 17), 17), rows(0, 17), 17, "17 rows, 64-row scratch");
        cmp(big.go(f.L, X, rows(64, 64), 64), rows(64, 64), 64, "one row 64 times");
        {
            std::vector<int> perm = rows(0, 64);
            kt::Rng rg{static_cast<uint64_t>(layer) + 11};
            for (int i = 63; i > 0; --i) std::swap(perm[i], perm[rg.below(i + 1)]);
            cmp(big.go(f.L, X, perm, 64), perm, 64, "permuted");
            cmp(big.go(f.L, X, perm, 64, 40), perm, 40, "n_live 40 of 64");
        }
        {   // a PDL graph of two calls sharing the scratch: 64 rows with n_live 40, then the 64 repeated rows
            const std::vector<int> a = rows(0, 64), b = rows(64, 64);
            float *x2, *o2;
            CK(cudaMalloc(&x2, 64 * 2048 * 4));
            CK(cudaMalloc(&o2, 64 * 2048 * 4));
            CK(cudaMemcpy(big.x, X.data(), 64 * 2048 * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(x2, &X[64 * 2048], 64 * 2048 * 4, cudaMemcpyHostToDevice));
            const int live = 40;
            CK(cudaMemcpy(big.nl, &live, 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(big.out, 0xFF, 64 * 2048 * 4));
            kt::run_graph_once([&](cudaStream_t s) {
                CK(moe(f.L, big.x, 2048, big.out, 2048, 64, big.nl, big.s, s, true));
                CK(moe(f.L, x2, 2048, o2, 2048, 64, nullptr, big.s, s, true));
            });
            // (the scratch holds the second call's routing now: outputs only)
            const std::vector<float> oa = kt::dev_download(big.out, 64 * 2048), ob = kt::dev_download(o2, 64 * 2048);
            int da = 0, db = 0;
            for (int i = 0; i < 40; ++i) da += !same(&oa[static_cast<size_t>(i) * 2048], alone[a[i]].out.data(), 2048);
            for (int i = 0; i < 64; ++i) db += !same(&ob[static_cast<size_t>(i) * 2048], alone[std::min(b[i], 64)].out.data(), 2048);
            if (da || db)
                std::printf("  layer %d %s: PDL graph: %d of 40 rows of call 1, %d of 64 of call 2 differ from the row alone\n",
                            layer, f.name, da, db), ++bad;
            cases += 2;
            bool untouched = true;   // rows 40..63 of the first call: not written
            for (size_t i = 40 * 2048; i < oa.size() && untouched; ++i) {
                uint32_t u;
                std::memcpy(&u, &oa[i], 4);
                untouched = u == 0xFFFFFFFFu;
            }
            if (!untouched) std::printf("  layer %d %s: rows beyond n_live written\n", layer, f.name), ++bad;
            CK(cudaFree(x2));
            CK(cudaFree(o2));
        }
        {   // moe_prompt over the same 64-row bucket with n_live 40 (the core's other form) == moe() per row
            float* po;
            CK(cudaMalloc(&po, 64 * 2048 * 4));
            CK(cudaMemcpy(big.x, X.data(), 64 * 2048 * 4, cudaMemcpyHostToDevice));
            const int live = 40;
            CK(cudaMemcpy(big.nl, &live, 4, cudaMemcpyHostToDevice));
            CK(moe_prompt(f.L, big.x, 2048, po, 2048, 64, big.nl, ps, nullptr, false));
            CK(cudaDeviceSynchronize());
            const std::vector<float> got = kt::dev_download(po, 40 * 2048);
            int d = 0;
            for (int i = 0; i < 40; ++i) d += !same(&got[static_cast<size_t>(i) * 2048], alone[i].out.data(), 2048);
            if (d) std::printf("  layer %d %s: moe_prompt, %d of 40 rows differ from moe() of the row alone\n", layer, f.name, d), ++bad;
            ++cases;
            CK(cudaFree(po));
        }
        std::printf("%s mid layer %d %s: moe() of 33..64 rows (64-row scratch) == each row alone (n 33/40/57/64, 17, a row 64 "
                    "times, permuted, n_live, PDL graph; moe_prompt == moe()): %d of %d rows/checks differ; %d experts took "
                    "two jobs at n 33..64\n", bad ? "FAIL" : "ok  ", layer, f.name, bad, cases, two);
        if (bad) all_ok = false;
        std::fflush(stdout);
    }
    if (!all_ok) g_fail = 1;
    CK(cudaFree(pm));
    for (void* p : allocs) CK(cudaFree(p));
    W.release();
}

// Lever 20g, first step: what the 64-row graph's MoE (moe_prompt, 64-row bucket, n_live = 40 or 64, the shared
// gate+up on a branch) costs against the decode kernels (moe() at 16 / 24 / 32 rows), on the same slot rows, served
// form, 40 calls per graph with their own dense copies and rows. Prints us per layer, the distinct experts per call,
// the busiest expert's pairs, and the decode kernels' time at 40 / 64 rows from their cost per expert.
void mid_speed(const kt::Ckpt& ck, int layer) {
    Weights W = load_layer(ck, layer);
    served_form(W);
    const int C = 40;
    std::vector<MoeLayer> Ls(C, W.L);
    std::vector<void*> extra;
    auto copy = [&](const void* src, size_t bytes) {
        void* p;
        CK(cudaMalloc(&p, bytes));
        CK(cudaMemcpy(p, src, bytes, cudaMemcpyDeviceToDevice));
        extra.push_back(p);
        return p;
    };
    for (int c = 1; c < C; ++c) {
        MoeLayer& L = Ls[c];
        L.router = copy(W.L.router, 256 * 2048 * 2);
        L.gate_vec = copy(W.L.gate_vec, 2048 * 2);
        L.sh_gu4.w = copy(W.L.sh_gu4.w, 1024 * 2048 / 2), L.sh_gu4.s = copy(W.L.sh_gu4.s, 1024 * 2048 / 16);
        L.sh_dn4.w = copy(W.L.sh_dn4.w, 2048 * 512 / 2), L.sh_dn4.s = copy(W.L.sh_dn4.s, 2048 * 512 / 16);
    }
    const std::vector<float> hx = slot_rows(C, 9000u + static_cast<unsigned>(layer));
    float *x, *out;
    int* nl;
    CK(cudaMalloc(&x, hx.size() * 4));
    CK(cudaMalloc(&out, hx.size() * 4));
    CK(cudaMalloc(&nl, 4));
    void *dm, *dm64, *pm;
    CK(cudaMalloc(&dm, moe_scratch_bytes()));
    CK(cudaMalloc(&dm64, moe_scratch_bytes(kMoeMidRows)));
    CK(cudaMalloc(&pm, moe_prompt_scratch_bytes(64, kMoeYf16)));
    const MoeScratch ds = moe_scratch(dm), ds64 = moe_scratch(dm64, kMoeMidRows);
    MoePromptScratch ps = moe_prompt_scratch(pm, 64, kMoeYf16);
    CK(cudaMemset(ps.cnt, 0, 256 * 4));
    cudaStream_t side;
    CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ps.fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ps.join, cudaEventDisableTiming));
    ps.side = side;
    const size_t cs = static_cast<size_t>(64) * 2048;   // a call's rows
    struct Exp {
        double mean = 0;
        int busiest = 0, over32 = 0;
    };
    // distinct experts per call (and the pairs of the busiest expert) from moe_prompt's routing of the call's rows
    auto experts = [&](int n) {
        Exp e;
        CK(cudaMemcpy(nl, &n, 4, cudaMemcpyHostToDevice));
        for (int c = 0; c < C; ++c) {
            CK(moe_prompt(Ls[c], x + c * cs, 2048, out + c * cs, 2048, 64, nl, ps, nullptr, false));
            const std::vector<int> idx = kt::dev_download(ps.idx, static_cast<size_t>(n) * 8);
            int cnt[256] = {};
            for (int v : idx) ++cnt[v & 255];
            int d = 0;
            for (int k : cnt) d += k > 0, e.busiest = std::max(e.busiest, k), e.over32 += k > 32;
            e.mean += static_cast<double>(d) / C;
        }
        return e;
    };
    auto decode = [&](int n) {
        return kt::time_graph([&](cudaStream_t s) {
            for (int c = 0; c < C; ++c) CK(moe(Ls[c], x + c * cs, 2048, out + c * cs, 2048, n, nullptr, ds, s, true));
        }, 7);
    };
    auto prompt = [&](int n) {   // the core's many-row graphs: a 64-row bucket with n live rows
        CK(cudaMemcpy(nl, &n, 4, cudaMemcpyHostToDevice));
        return kt::time_graph([&](cudaStream_t s) {
            for (int c = 0; c < C; ++c) CK(moe_prompt(Ls[c], x + c * cs, 2048, out + c * cs, 2048, 64, nl, ps, s, true));
        }, 7);
    };
    auto mid = [&](int n) {   // moe() of 33..64 rows on the 64-row scratch, as the 64-row graphs run it
        CK(cudaMemcpy(nl, &n, 4, cudaMemcpyHostToDevice));
        return kt::time_graph([&](cudaStream_t s) {
            for (int c = 0; c < C; ++c) CK(moe(Ls[c], x + c * cs, 2048, out + c * cs, 2048, 64, nl, ds64, s, true));
        }, 7);
    };
    auto slices = [&](int n) {   // moe() on the 32-row slices of the window
        return kt::time_graph([&](cudaStream_t s) {
            for (int c = 0; c < C; ++c)
                for (int r0 = 0; r0 < n; r0 += 32)
                    CK(moe(Ls[c], x + c * cs + static_cast<size_t>(r0) * 2048, 2048, out + c * cs + static_cast<size_t>(r0) * 2048,
                           2048, std::min(32, n - r0), nullptr, ds, s, true));
        }, 7);
    };
    auto us = [&](const kt::Timing& t) { return 1000.0 * t.best_ms / C; };
    double e_rps[9] = {}, t_dec[9] = {};
    const std::vector<float> hx1 = slot_rows(C, 7000u + static_cast<unsigned>(layer), 1);
    for (int rps : {2, 3, 4, 5, 8, 0}) {   // 0: one slot of 64 rows (a wide copy round)
        const bool one = rps == 0;
        if (one) rps = 8;
        const int n = 8 * rps;
        const std::vector<float> xs = one ? hx1 : slot_gather(hx, C, rps);
        if (one) std::printf("INFO mid L%d one slot of 64 rows (a wide copy round), as 8 x 8 below:\n", layer);
        CK(cudaMemcpy(x, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice));
        const Exp e = experts(n);
        e_rps[rps] = e.mean;
        std::printf("INFO mid L%d 8 x %d rows (%d): %6.1f distinct experts per call, busiest expert %d pairs, %d experts with "
                    "more than 32 pairs in %d calls\n", layer, rps, n, e.mean, e.busiest, e.over32, C);
        if (n <= 32) {   // decode kernels A B B A
            const kt::Timing a = decode(n), b = decode(n);
            t_dec[rps] = std::min(us(a), us(b));
            std::printf("SPEED mid L%d moe()         8 x %d (%2d rows): %7.1f us/layer (runs %7.1f %7.1f)\n", layer, rps, n,
                        t_dec[rps], us(a), us(b));
        } else {
            const kt::Timing p0 = prompt(n), m0 = mid(n), m1 = mid(n), p1 = prompt(n), s0 = slices(n), s1 = slices(n);
            const double tp = std::min(us(p0), us(p1)), tm = std::min(us(m0), us(m1));
            std::printf("SPEED mid L%d moe_prompt    8 x %d (%2d of 64): %7.1f us/layer (runs %7.1f %7.1f)\n", layer, rps, n,
                        tp, us(p0), us(p1));
            std::printf("SPEED mid L%d moe() 64-row  8 x %d (%2d of 64): %7.1f us/layer (runs %7.1f %7.1f): %+6.1f us/layer = "
                        "%+5.2f ms per round of 40 layers\n", layer, rps, n, tm, us(m0), us(m1), tm - tp, 40 * (tm - tp) / 1000);
            std::printf("SPEED mid L%d moe() slices  8 x %d (%2d rows): %7.1f us/layer (runs %7.1f %7.1f)\n", layer, rps, n,
                        std::min(us(s0), us(s1)), us(s0), us(s1));
            // the decode kernels at n rows, each expert read once: 32 rows' time + the extra experts at the cost per
            // expert of 24 -> 32 rows
            const double slope = (t_dec[4] - t_dec[3]) / (e_rps[4] - e_rps[3]);
            const double est = t_dec[4] + slope * (e.mean - e_rps[4]);
            std::printf("ESTIMATE mid L%d decode kernels at %d rows: %7.1f us/layer (%.2f us per expert); against moe_prompt "
                        "%+7.1f us/layer = %+5.2f ms per round of 40 layers\n", layer, n, est, slope,
                        est - std::min(us(p0), us(p1)), 40 * (est - std::min(us(p0), us(p1))) / 1000);
        }
        std::fflush(stdout);
    }
    CK(cudaEventDestroy(ps.fork));
    CK(cudaEventDestroy(ps.join));
    CK(cudaStreamDestroy(side));
    for (void* p : extra) CK(cudaFree(p));
    for (void* p : {static_cast<void*>(x), static_cast<void*>(out), static_cast<void*>(nl), dm, dm64, pm}) CK(cudaFree(p));
    W.release();
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    const kt::Ckpt ck(FP4_REPO_DIR);
    {
        const MoePlans p = moe_plans();
        std::printf("INFO K-plans (chains): router %d, shared gate+up %d, shared down %d, routed gate+up %d, routed down %d\n",
                    p.router, p.sh_gu, p.sh_down, p.gu, p.dn);
    }
    if (mode == "cap") cap_check(ck);
    if (mode == "all" || mode == "check") {
        cap_check(ck);
        check_layer(ck, 0, true);
        check_layer(ck, 20, false);
    }
    if (mode == "all" || mode == "check" || mode == "prompt") check_prompt(ck, 0, mode == "prompt" ? 4096 : 1024, mode == "prompt");
    if (mode == "prompt") check_prompt(ck, 20, 4096, false);
    if (mode == "prompt16") check_prompt(ck, 0, 4096, true, kMoeYf16), check_prompt(ck, 20, 4096, false, kMoeYf16);
    if (mode == "prompta8") prompt_a8(ck, 0, 8192, true), prompt_a8(ck, 20, 1024, false);
    if (mode == "storea8") prompt_a8(ck, 0, 8192, true, 2, true);   // stored-weight simulations (timing)
    if (mode == "prompta8q")   // correctness of every A8 shape (H4), layer 0
        for (int v = 1; v <= 3; ++v) prompt_a8(ck, 0, 1024, false, v);
    if (mode == "reala8")   // decode: A16, H4 (y f16 in both), interleaved
        for (int r = 0; r < 2; ++r) speed(ck, true, 0), speed(ck, true, 2);
    if (mode == "promptk4") prompt_k4(ck, 0, 1024, true, false), prompt_k4(ck, 20, 1024, true, false);
    if (mode == "speedk4") prompt_k4(ck, 0, 16384, false, true);
    const bool sc5all = mode == "sc5all";   // all of the below in one run
    if (mode == "sc5" || sc5all) sc5_check(ck, 0), sc5_check(ck, 20), sc5_prompt(ck, 0, 1000, false), sc5_prompt(ck, 20, 300, false);
    if (mode == "sc5prompt" || sc5all) sc5_prompt(ck, 0, 4096, true);
    if (mode == "sc5prompt20" || sc5all) sc5_prompt(ck, 20, 4096, true);
    if (mode == "sc5wide" || sc5all)   // wide decode rounds (33..128 rows) run moe_prompt
        for (int n : {64, 128}) sc5_prompt(ck, 0, n, true), sc5_prompt(ck, 20, n, true);
    for (int l : {0, 20})
        if (mode == (l ? "sc5speed20" : "sc5speed") || sc5all) {   // decode, K3 vs codes: A16 (y f32), H4 (y f16)
            speed(ck, true, -1, true, l);
            speed(ck, true, 2, true, l);
        }
    if (mode == "mid" || mode == "midcheck")   // lever 20g: moe() of 33-64 rows, identity
        for (int l : {0, 20}) mid_check(ck, l);
    if (mode == "mid" || mode == "midspeed")   // lever 20g: decode windows of 33-64 rows, timing
        for (int l : {0, 20, 39}) mid_speed(ck, l);
    if (mode == "all" || mode == "speed") speed(ck, false);
    if (mode == "all" || mode == "speed" || mode == "real") speed(ck, true);
    std::printf("%s\n", g_fail ? "FAILED" : "all checks ok");
    return g_fail;
}
