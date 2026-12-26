// tower.cpp - the vision tower's host side: the config check, the one-time load of the model.visual.* tensors
// (matrices and product biases BF16 as stored, LayerNorm parameters as float32), the workspace, and encode(), which
// enqueues the whole tower (docs/spec/18-vision-tower.md section 5 lists the steps).
#include "src/vision/tower.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <system_error>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <string>
#include <string_view>

#include "src/gpu/gpu.h"
#include "src/json/json.h"
#include "src/model/model.h"

namespace fp4::vision {

namespace {

using kern::bf16_t;

constexpr std::string_view kPrefix = "model.visual.";
constexpr size_t kAlign = 256;
constexpr size_t kStage = 32u << 20;          // two pinned read buffers of 32 MiB

// Kinds of steps for the profile.
enum Step : int { sInput, sPatch, sPos, sNorm, sQkv, sRope, sAttn, sProj, sFc1, sFc2, sMerger, kSteps };
constexpr const char* kStepNames[kSteps] = {"input copy + bf16", "patch embed", "pos + rope table",
                                            "layernorm x2", "qkv product", "rope", "attention",
                                            "proj product", "fc1 product + gelu", "fc2 product", "merger"};
constexpr int kProfileEvents = 8 + kDepth * 12;

// big_ per row, at different times (offsets in bytes per row): the f32 input [0, 6144) and its BF16 copy
// [6144, 9216); qkv [0, 6912); the MLP middle [0, 8608).
constexpr size_t kInBf16 = 6144, kBigPerRow = 9216;

size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

Result<std::string> read_text(const std::filesystem::path& path) {
#ifdef _MSC_VER
    std::FILE* f = _wfopen(path.c_str(), L"rb");
#else
    std::FILE* f = std::fopen(path.c_str(), "rbe");   // e: not inherited by a program started later
#endif
    if (!f) return fail("cannot open {}", path.string());
    std::string text;
    char buf[65536];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    std::fclose(f);
    return text;
}

// The kernels are compiled for one geometry; a checkpoint with other values must not load silently.
Result<void> check_config(const std::filesystem::path& file) {
    auto text = read_text(file);
    if (!text) return std::unexpected(text.error());
    json::Document doc;
    if (!doc.parse(*text)) return fail("{} is not JSON", file.string());
    const json::Value& vc = doc.root()["vision_config"];
    if (!vc.is_object()) return fail("{} has no vision_config", file.string());
    const struct {
        const char* key;
        int want;
    } ints[] = {{"depth", kDepth},
                {"hidden_size", kHidden},
                {"num_heads", kHeads},
                {"intermediate_size", kInter},
                {"patch_size", kPatch},
                {"temporal_patch_size", kTemporal},
                {"spatial_merge_size", kMerge},
                {"out_hidden_size", kOut},
                {"num_position_embeddings", kSide * kSide},
                {"in_channels", 3}};
    for (const auto& e : ints) {
        const json::Value* v = vc.find(e.key);
        if (!v || !v->is_int64() || v->as_int64() != e.want)
            return fail("{}: vision_config.{} is not {}, the value the vision kernels are built for", file.string(),
                        e.key, e.want);
    }
    if (vc["hidden_act"].as_string() != "gelu_pytorch_tanh")
        return fail("{}: vision_config.hidden_act is not gelu_pytorch_tanh", file.string());
    if (vc["deepstack_visual_indexes"].items().size() != 0)
        return fail("{}: vision_config.deepstack_visual_indexes is not empty (not supported)", file.string());
    const json::Value& rp = vc["rope_parameters"];
    if (rp.is_object()) {
        const json::Value* theta = rp.find("rope_theta");
        if (theta && theta->as_double() != 10000.0)
            return fail("{}: vision rope_theta {} is not 10000", file.string(), theta->as_double());
    }
    return {};
}

struct Want {
    std::string name;   // without the model.visual. prefix
    std::vector<int64_t> shape;
    bool matrix = false;                       // BF16 as stored; else a 1-D tensor kept as float32 (LayerNorm
                                               // parameters, biases of float32-out products)
    const model::TensorInfo* info = nullptr;
    size_t offset = 0;                         // in the weights allocation
};

std::vector<Want> wanted() {
    std::vector<Want> w;
    auto mat = [&](std::string n, std::vector<int64_t> s) { w.push_back({std::move(n), std::move(s), true}); };
    auto vec = [&](std::string n, int64_t len) { w.push_back({std::move(n), {len}, false}); };
    mat("patch_embed.proj.weight", {kHidden, 3, kTemporal, kPatch, kPatch});
    vec("patch_embed.proj.bias", kHidden);
    mat("pos_embed.weight", {kSide * kSide, kHidden});
    for (int b = 0; b < kDepth; ++b) {
        const std::string p = std::format("blocks.{}.", b);
        vec(p + "norm1.weight", kHidden);
        vec(p + "norm1.bias", kHidden);
        mat(p + "attn.qkv.weight", {3 * kHidden, kHidden});
        mat(p + "attn.qkv.bias", {3 * kHidden});   // BF16-out products keep their bias BF16
        mat(p + "attn.proj.weight", {kHidden, kHidden});
        vec(p + "attn.proj.bias", kHidden);
        vec(p + "norm2.weight", kHidden);
        vec(p + "norm2.bias", kHidden);
        mat(p + "mlp.linear_fc1.weight", {kInter, kHidden});
        mat(p + "mlp.linear_fc1.bias", {kInter});   // BF16 out through the GELU epilogue
        mat(p + "mlp.linear_fc2.weight", {kHidden, kInter});
        vec(p + "mlp.linear_fc2.bias", kHidden);
    }
    vec("merger.norm.weight", kHidden);
    vec("merger.norm.bias", kHidden);
    mat("merger.linear_fc1.weight", {kMergedWidth, kMergedWidth});
    mat("merger.linear_fc1.bias", {kMergedWidth});
    mat("merger.linear_fc2.weight", {kOut, kMergedWidth});
    mat("merger.linear_fc2.bias", {kOut});
    return w;
}

#ifdef _WIN32
Result<void> read_at(HANDLE h, uint64_t offset, void* dst, size_t n, const std::filesystem::path& file) {
    auto* p = static_cast<char*>(dst);
    while (n > 0) {
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(offset);
        ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
        const DWORD want = static_cast<DWORD>(std::min<size_t>(n, size_t{1} << 30));
        DWORD got = 0;
        if (!ReadFile(h, p, want, &got, &ov) || got == 0)
            return fail("reading {} at {}: Windows error {}", file.string(), offset, GetLastError());
        p += got;
        offset += got;
        n -= got;
    }
    return {};
}
#else
// pread may give fewer bytes than asked for (a signal, a network or 9p file system): the loop goes on until all n
// are there. Nothing more before n is a file shorter than its header says; errno says nothing then.
Result<void> read_at(int fd, uint64_t offset, void* dst, size_t n, const std::filesystem::path& file) {
    auto* p = static_cast<char*>(dst);
    while (n > 0) {
        const ssize_t got = pread(fd, p, n, static_cast<off_t>(offset));
        if (got < 0 && errno == EINTR) continue;
        if (got < 0)
            return fail("reading {} at {}: {}", file.string(), offset, std::generic_category().message(errno));
        if (got == 0) return fail("reading {} at {}: the file ends here", file.string(), offset);
        p += got;
        offset += static_cast<uint64_t>(got);
        n -= static_cast<size_t>(got);
    }
    return {};
}
#endif

float bf16_to_float(uint16_t u) {
    const uint32_t w = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}

}  // namespace

Tower::~Tower() {
    for (cudaEvent_t e : prof_events_) cudaEventDestroy(e);
    if (work_) cudaFree(work_);
    if (weights_) cudaFree(weights_);
}

Result<std::unique_ptr<Tower>> Tower::load(const TowerOptions& options, cudaStream_t stream) {
    const auto t0 = std::chrono::steady_clock::now();
    if (options.max_rows < 4) return fail("vision tower: max_rows {} is too small", options.max_rows);
    FP4_TRY(check_config(options.model_dir / "config.json"));
    auto index = model::TensorIndex::open(options.model_dir);
    if (!index) return fail_with("vision tower: reading the checkpoint's tensor index", index.error());

    std::unique_ptr<Tower> t(new Tower());
    t->max_rows_ = options.max_rows;

    // Placement: matrices first, then the float32 vectors; every tensor 256-aligned.
    std::vector<Want> want = wanted();
    size_t off = 0;
    for (Want& w : want) {
        const std::string full = std::string(kPrefix) + w.name;
        w.info = index->find(full);
        if (!w.info) return fail("vision tower: {} is not in the checkpoint", full);
        bool shape_ok = w.info->dtype == model::DType::bf16 && w.info->ndim == w.shape.size();
        for (size_t d = 0; shape_ok && d < w.shape.size(); ++d) shape_ok = w.info->shape[d] == w.shape[d];
        if (!shape_ok) return fail("vision tower: {} is {} {}, expected BF16 of another shape", full,
                                   model::dtype_name(w.info->dtype), w.info->shape_text());
        if (w.matrix) {
            w.offset = off;
            off = align_up(off + w.info->bytes, kAlign);
        }
    }
    const size_t vec_base = off;
    for (Want& w : want) {
        if (w.matrix) continue;
        w.offset = off;
        off = align_up(off + static_cast<size_t>(w.info->elements()) * sizeof(float), kAlign);
    }
    const size_t weight_bytes = off;
    FP4_CUDA(cudaMalloc(&t->weights_, weight_bytes));
    auto* blob = static_cast<unsigned char*>(t->weights_);

    // Reads in file order through two pinned buffers: one is read into while the other is copied to the device.
    std::vector<size_t> order(want.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const auto* x = want[a].info;
        const auto* y = want[b].info;
        return x->file != y->file ? x->file < y->file : x->offset < y->offset;
    });
    std::vector<float> vec_host((weight_bytes - vec_base) / sizeof(float), 0.f);
    void* stage[2] = {nullptr, nullptr};
    cudaEvent_t done[2] = {nullptr, nullptr};
#ifdef _WIN32
    std::vector<HANDLE> files(index->files().size(), INVALID_HANDLE_VALUE);
#else
    std::vector<int> files(index->files().size(), -1);   // file descriptors
#endif
    auto cleanup = [&] {
#ifdef _WIN32
        for (HANDLE h : files)
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
#else
        for (int fd : files)
            if (fd >= 0) {
#if defined(__linux__)
                (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                close(fd);
            }
#endif
        for (int i = 0; i < 2; ++i) {
            if (done[i]) cudaEventDestroy(done[i]);
            if (stage[i]) cudaFreeHost(stage[i]);
        }
    };
    auto read_all = [&]() -> Result<void> {
        for (int i = 0; i < 2; ++i) {
            FP4_CUDA(cudaHostAlloc(&stage[i], kStage, cudaHostAllocDefault));
            FP4_CUDA(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
            FP4_CUDA(cudaEventRecord(done[i], stream));
        }
        int cur = 0;
        for (size_t i : order) {
            const Want& w = want[i];
            const auto& path = index->files()[w.info->file];
#ifdef _WIN32
            HANDLE& h = files[w.info->file];
            if (h == INVALID_HANDLE_VALUE) {
                h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
                if (h == INVALID_HANDLE_VALUE) return fail("cannot open {}: Windows error {}", path.string(), GetLastError());
            }
#else
            int& h = files[w.info->file];
            if (h < 0) {
                h = open(path.c_str(), O_RDONLY | O_CLOEXEC);
                if (h < 0) return fail("cannot open {}: {}", path.string(), std::generic_category().message(errno));
            }
#endif
            for (size_t pos = 0; pos < w.info->bytes; pos += kStage) {
                const size_t n = std::min<size_t>(kStage, w.info->bytes - pos);
                FP4_CUDA(cudaEventSynchronize(done[cur]));
                FP4_TRY(read_at(h, w.info->offset + pos, stage[cur], n, path));
                if (w.matrix) {
                    FP4_CUDA(cudaMemcpyAsync(blob + w.offset + pos, stage[cur], n, cudaMemcpyHostToDevice, stream));
                } else {
                    const auto* src = static_cast<const uint16_t*>(stage[cur]);
                    float* dst = vec_host.data() + (w.offset - vec_base) / sizeof(float) + pos / 2;
                    for (size_t e = 0; e < n / 2; ++e) dst[e] = bf16_to_float(src[e]);
                }
                FP4_CUDA(cudaEventRecord(done[cur], stream));
                cur ^= 1;
            }
        }
        FP4_CUDA(cudaMemcpyAsync(blob + vec_base, vec_host.data(), vec_host.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
        FP4_CUDA(cudaStreamSynchronize(stream));
        return {};
    };
    Result<void> r = read_all();
    cleanup();
    FP4_TRY(r);

    // Pointers by name.
    size_t next = 0;
    auto m = [&]() { return reinterpret_cast<const bf16_t*>(blob + want[next++].offset); };
    auto v = [&]() { return reinterpret_cast<const float*>(blob + want[next++].offset); };
    t->patch_w_ = m();
    t->patch_b_ = v();
    t->pos_ = m();
    for (BlockW& b : t->blocks_) {
        b.n1w = v(), b.n1b = v(), b.qkv = m(), b.qkv_b = m(), b.proj = m(), b.proj_b = v();
        b.n2w = v(), b.n2b = v(), b.fc1 = m(), b.fc1_b = m(), b.fc2 = m(), b.fc2_b = v();
    }
    t->mnw_ = v(), t->mnb_ = v(), t->m1_ = m(), t->m1_b_ = m(), t->m2_ = m(), t->m2_b_ = m();

    for (int j = 0; j < kRopePairs / 2; ++j)
        t->freqs_.f[j] = static_cast<float>(std::pow(10000.0, -2.0 * j / static_cast<double>(kRopePairs)));

    // Workspace, per row (P rows, rounded up to 64): residual h f32 1152, x bf16 1152, big kBigPerRow bytes (see
    // encode), rope 36 float2, output BF16 512 per row (2048 per token), and the tables.
    const size_t P = align_up(static_cast<size_t>(options.max_rows), 64);
    t->big_stride_ = P;
    const size_t max_images = P / 4 + 1;
    const size_t max_tiles = P / kAttnRows + P / 4 + 1;
    const size_t sz_h = P * kHidden * 4, sz_x = P * kHidden * 2, sz_big = P * kBigPerRow;
    const size_t sz_rope = P * kRopePairs * 8, sz_out = P / 4 * kOut * 2;
    const size_t sz_img = align_up(max_images * sizeof(kern::ImageDesc), kAlign);
    const size_t sz_tiles = align_up(max_tiles * sizeof(kern::AttnTile), kAlign);
    const size_t work_bytes = sz_h + sz_x + sz_big + sz_rope + sz_out + sz_img + sz_tiles;
    FP4_CUDA(cudaMalloc(&t->work_, work_bytes));
    auto* wp = static_cast<unsigned char*>(t->work_);
    t->h_ = reinterpret_cast<float*>(wp);
    wp += sz_h;
    t->x_ = reinterpret_cast<bf16_t*>(wp);
    wp += sz_x;
    t->big_ = wp;
    wp += sz_big;
    t->rope_ = reinterpret_cast<float2*>(wp);
    wp += sz_rope;
    t->out_ = reinterpret_cast<bf16_t*>(wp);
    wp += sz_out;
    t->images_ = reinterpret_cast<kern::ImageDesc*>(wp);
    wp += sz_img;
    t->tiles_ = reinterpret_cast<kern::AttnTile*>(wp);
    t->host_images_.reserve(max_images);
    t->host_tiles_.reserve(max_tiles);

    t->mem_.weights = weight_bytes;
    t->mem_.workspace = work_bytes;
    FP4_CUDA(cudaMemsetAsync(t->work_, 0, work_bytes, stream));   // no stale bytes from an earlier owner
    FP4_CUDA(cudaStreamSynchronize(stream));
    t->load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return t;
}

Result<void> Tower::gemm(const bf16_t* x, int n, int k, const bf16_t* w, int m, const void* bias, void* y, Out out,
                         cudaStream_t stream) {
    FP4_CUDA(kern::gemm(x, n, k, w, m, bias, y, out, stream));
    return {};
}

Result<int> Tower::encode(const float* patches, bool on_device, std::span<const Grid> grids, cudaStream_t stream,
                          int blocks) {
    if (grids.empty()) return fail("vision encode: no grids");
    if (blocks < 0 || blocks > kDepth) return fail("vision encode: blocks {} is not in 0..{}", blocks, kDepth);
    host_images_.clear();
    host_tiles_.clear();
    int64_t rows = 0;
    for (const Grid& g : grids) {
        if (g.t < 1 || g.h < kMerge || g.w < kMerge || g.h % kMerge || g.w % kMerge)
            return fail("vision encode: grid {}x{}x{} needs t >= 1 and even h, w >= 2", g.t, g.h, g.w);
        if (rows + rows_of(g) > max_rows_)
            return fail("vision encode: {} patch rows or more, the tower was set up for {}", rows + rows_of(g),
                        max_rows_);
        host_images_.push_back({static_cast<int>(rows), g.t, g.h, g.w});
        const int seg = g.h * g.w;
        for (int f = 0; f < g.t; ++f)   // one attention segment per temporal patch (spec 4.5)
            for (int q0 = 0; q0 < seg; q0 += kAttnRows)
                host_tiles_.push_back({static_cast<int>(rows) + f * seg, seg, q0, 0});
        rows += rows_of(g);
    }
    const int n = static_cast<int>(rows);
    const int tokens = n / (kMerge * kMerge);
    FP4_CUDA(cudaMemcpyAsync(images_, host_images_.data(), host_images_.size() * sizeof(kern::ImageDesc),
                             cudaMemcpyHostToDevice, stream));
    FP4_CUDA(cudaMemcpyAsync(tiles_, host_tiles_.data(), host_tiles_.size() * sizeof(kern::AttnTile),
                             cudaMemcpyHostToDevice, stream));

    const size_t P = big_stride_;
    auto* f32_in = reinterpret_cast<float*>(big_);
    auto* x_in = reinterpret_cast<bf16_t*>(big_ + kInBf16 * P);
    auto* qkv = reinterpret_cast<bf16_t*>(big_);
    auto* mid = reinterpret_cast<bf16_t*>(big_);

    prof_used_ = 0;
    auto mark = [&](int step) -> Result<void> {
        if (prof_events_.empty() || prof_used_ >= static_cast<int>(prof_events_.size())) return {};
        prof_steps_[prof_used_] = step;
        return gpu::check(cudaEventRecord(prof_events_[prof_used_++], stream), "cudaEventRecord");
    };
    FP4_TRY(mark(sInput));

    const float* src = patches;
    if (!on_device) {
        FP4_CUDA(cudaMemcpyAsync(f32_in, patches, static_cast<size_t>(n) * kRow * sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
        src = f32_in;
    }
    FP4_CUDA(kern::to_bf16(src, x_in, static_cast<size_t>(n) * kRow, stream));
    FP4_TRY(mark(sInput));
    FP4_TRY(gemm(x_in, n, kRow, patch_w_, kHidden, patch_b_, h_, Out::f32, stream));
    FP4_TRY(mark(sPatch));
    FP4_CUDA(kern::pos_and_rope(images_, static_cast<int>(host_images_.size()), n, pos_, h_, rope_, freqs_, stream));
    FP4_TRY(mark(sPos));

    // The residual h stays float32: proj and fc2 add into it in the product (beta = 1). BF16 deltas added by the
    // next LayerNorm were faster but doubled the error after one block (docs/spec/18 section 5).
    for (int b = 0; b < blocks; ++b) {
        const BlockW& w = blocks_[b];
        FP4_CUDA(kern::layer_norm(h_, w.n1w, w.n1b, x_, n, stream));
        FP4_TRY(mark(sNorm));
        FP4_TRY(gemm(x_, n, kHidden, w.qkv, 3 * kHidden, w.qkv_b, qkv, Out::bf16, stream));
        FP4_TRY(mark(sQkv));
        FP4_CUDA(kern::rope_inplace(qkv, rope_, n, stream));
        FP4_TRY(mark(sRope));
        FP4_CUDA(kern::attention(qkv, tiles_, static_cast<int>(host_tiles_.size()), x_, stream));
        FP4_TRY(mark(sAttn));
        FP4_TRY(gemm(x_, n, kHidden, w.proj, kHidden, w.proj_b, h_, Out::f32_add, stream));
        FP4_TRY(mark(sProj));
        FP4_CUDA(kern::layer_norm(h_, w.n2w, w.n2b, x_, n, stream));
        FP4_TRY(mark(sNorm));
        FP4_TRY(gemm(x_, n, kHidden, w.fc1, kInter, w.fc1_b, mid, Out::bf16_gelu, stream));
        FP4_TRY(mark(sFc1));
        FP4_TRY(gemm(mid, n, kInter, w.fc2, kHidden, w.fc2_b, h_, Out::f32_add, stream));
        FP4_TRY(mark(sFc2));
    }
    if (blocks < kDepth) return tokens;

    // Merger: the normed rows of a 2 x 2 window are contiguous, so [n][1152] is [n / 4][4608] as it stands.
    FP4_CUDA(kern::layer_norm(h_, mnw_, mnb_, x_, n, stream));
    FP4_TRY(gemm(x_, tokens, kMergedWidth, m1_, kMergedWidth, m1_b_, mid, Out::bf16, stream));
    FP4_CUDA(kern::gelu_erf(mid, static_cast<size_t>(tokens) * kMergedWidth, stream));   // nn.GELU(): erf form
    FP4_TRY(gemm(mid, tokens, kMergedWidth, m2_, kOut, m2_b_, out_, Out::bf16, stream));
    FP4_TRY(mark(sMerger));
    return tokens;
}

Result<void> Tower::set_profile(bool on) {
    for (cudaEvent_t e : prof_events_) cudaEventDestroy(e);
    prof_events_.clear();
    prof_steps_.clear();
    prof_used_ = 0;
    if (!on) return {};
    prof_events_.resize(kProfileEvents, nullptr);
    prof_steps_.resize(kProfileEvents, 0);
    for (cudaEvent_t& e : prof_events_) FP4_CUDA(cudaEventCreate(&e));
    return {};
}

std::string Tower::profile_report() const {
    if (prof_used_ < 2) return "no profile (set_profile(true) before encode)";
    double ms[kSteps] = {};
    double total = 0;
    cudaEventSynchronize(prof_events_[prof_used_ - 1]);
    for (int i = 1; i < prof_used_; ++i) {
        float t = 0;
        cudaEventElapsedTime(&t, prof_events_[i - 1], prof_events_[i]);
        ms[prof_steps_[i]] += t;
        total += t;
    }
    std::string s;
    for (int k = 0; k < kSteps; ++k)
        if (ms[k] > 0) s += std::format("    {:<18} {:9.2f} ms  {:5.1f} %\n", kStepNames[k], ms[k], 100.0 * ms[k] / total);
    s += std::format("    {:<18} {:9.2f} ms\n", "total", total);
    return s;
}

Result<void> Tower::copy_output(float* host, int tokens, cudaStream_t stream) const {
    const size_t n = static_cast<size_t>(tokens) * kOut;
    std::vector<uint16_t> raw(n);
    FP4_CUDA(cudaMemcpyAsync(raw.data(), out_, n * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    FP4_CUDA(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < n; ++i) host[i] = bf16_to_float(raw[i]);
    return {};
}

}  // namespace fp4::vision
