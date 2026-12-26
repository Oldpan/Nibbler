#include "src/engine/probe.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <sstream>

namespace fp4::engine {
namespace {
int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class T> Result<> dump(const std::string& path, const T* src, size_t n) {
    std::ofstream f(path, std::ios::binary);
    std::vector<T> data(n);
    FP4_CUDA(cudaMemcpy(data.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost));
    if (!f.write(reinterpret_cast<const char*>(data.data()), n * sizeof(T)).flush()) return fail("probe: writing {}", path);
    return {};
}
}  // namespace

Probe::~Probe() {
    for (void* p : std::array<void*, 6>{route_, chain_, sel_, iq_, codes_, norms_})
        if (p) cudaFree(p);
}

Result<> Probe::open(const char* dir, int ld) {
    dir_ = std::string(dir) + "/";
    ld_ = ld;
    const char* v = std::getenv("NIBBLER_PROBE_MODE");
    const std::string_view mode = v ? v : "time";
    auto t = gpu::EventTimer::create();
    if (!t) return std::unexpected(t.error());
    timer_ = std::move(*t);
    trace_.open(dir_ + "events.tsv");
    if (!trace_) return fail("probe: cannot write in {}", dir_);
    if (mode == "routes") {
        routes_.open(dir_ + "routes.u8", std::ios::binary);
        if (!routes_) return fail("probe: cannot write routes");
        FP4_CUDA(cudaMalloc(&route_, kLayers * kMaxWide * 8 * sizeof(int)));
    } else if (mode == "qsa") {
        const char* end = std::getenv("NIBBLER_PROBE_ENDS");
        std::istringstream input(end ? end : "49152 262144 1007616");
        int n;
        while (input >> n) {
            if (n < 2 * kChunk || n > ld * qsa::kGroup) return fail("probe: invalid chunk end {}", n);
            ends_.push_back(n);
        }
        if (!input.eof() || ends_.empty()) return fail("probe: need space-separated chunk ends");
        chains_.open(dir_ + "chains.i32", std::ios::binary);
        if (!chains_) return fail("probe: cannot write decode selections");
        FP4_CUDA(cudaMalloc(&chain_, qsa::kLayers * kChain * qsa::kBudget * sizeof(int)));
        FP4_CUDA(cudaMalloc(&sel_, kAttention * kChunk * qsa::kBudget * sizeof(int)));
        FP4_CUDA(cudaMalloc(&iq_, kAttention * qsa::scratch_iq(kSample) * sizeof(float)));
        FP4_CUDA(cudaMalloc(&codes_, size_t{kAttention} * kSample * ld * sizeof(uint16_t)));
        FP4_CUDA(cudaMalloc(&norms_, kAttention * kSample * 4 * sizeof(uint32_t)));
    } else if (mode != "time") return fail("probe: expected time, routes or qsa");
    trace_ << "mode\t" << mode << '\t' << ld_ << std::endl;
    return {};
}

Result<> Probe::start(cudaStream_t s) {
    start_ns_ = now_ns();
    return timer_.start(s);
}

Result<> Probe::stop(cudaStream_t s) { return timer_.stop(s); }

Result<> Probe::route(int layer, int rows, const int* idx, cudaStream_t s) {
    if (route_)
        FP4_CUDA(cudaMemcpyAsync(route_ + layer * kMaxWide * 8, idx, rows * 8 * sizeof(int), cudaMemcpyDeviceToDevice, s));
    return {};
}

Result<> Probe::decode(const qsa::Layer& layer, int rows, cudaStream_t s) {
    if (chain_)
        FP4_CUDA(cudaMemcpyAsync(chain_ + layer.layer * kChain * qsa::kBudget, layer.sel,
                                 std::min(kChain, rows) * qsa::kBudget * sizeof(int), cudaMemcpyDeviceToDevice, s));
    return {};
}

qsa::BoundSample Probe::sample(const qsa::Layer& layer, int rows) const {
    if (!codes_ || rows != kChunk || layer.layer >= kAttention) return {};
    const size_t off = layer.layer * kSample;
    return {kSample, codes_ + off * ld_, norms_ + off * 4};
}

Result<> Probe::prompt(const qsa::Layer& layer, int rows, cudaStream_t s) {
    if (!sample(layer, rows).rows) return {};
    FP4_CUDA(cudaMemcpyAsync(sel_ + layer.layer * kChunk * qsa::kBudget, layer.sel,
                             kChunk * qsa::kBudget * sizeof(int), cudaMemcpyDeviceToDevice, s));
    FP4_CUDA(cudaMemcpyAsync(iq_ + layer.layer * qsa::scratch_iq(kSample), layer.iq + qsa::scratch_iq(rows - kSample),
                             qsa::scratch_iq(kSample) * sizeof(float), cudaMemcpyDeviceToDevice, s));
    return {};
}

void Probe::joint(int slots, int rows) { trace_ << "joint\t" << slots << '\t' << rows << std::endl; }

Result<> Probe::round(int bucket, int pos, std::span<const WindowIn> in, std::span<const WindowOut> out) {
    auto ms = timer_.ms();
    if (!ms) return std::unexpected(ms.error());
    int rows = 0, emitted = 0, leaves = 0, drafters = 0;
    for (size_t i = 0; i < in.size(); ++i) {
        leaves += static_cast<int>(in[i].leaves.size());
        rows += static_cast<int>(in[i].tokens.size() + in[i].leaves.size());
        emitted += out[i].emitted;
        drafters += in[i].draft;
    }
    const int chain = chain_ && in.size() == 1 && pos >= kChunk ? std::min<int>(kChain, in[0].tokens.size()) : 0;
    trace_ << "round\t" << start_ns_ << '\t' << in.size() << '\t' << rows << '\t' << bucket << '\t' << emitted << '\t'
           << *ms << '\t' << pos << '\t' << chain << '\t' << leaves << '\t' << drafters;
    // In route mode, the cumulative widths locate every protected anchor in the live-row tensor.
    if (route_)
        for (const auto& slot : in) trace_ << '\t' << slot.tokens.size() + slot.leaves.size();
    trace_ << std::endl;
    if (!trace_) return fail("probe: writing round");
    if (route_) {
        // Keep exactly the live rows, including rejected drafts and leaves. idx survives the entire MoE call.
        std::vector<int> ids(kLayers * rows * 8);
        const size_t pitch = rows * 8 * sizeof(int);
        FP4_CUDA(cudaMemcpy2D(ids.data(), pitch, route_, kMaxWide * 8 * sizeof(int), pitch, kLayers, cudaMemcpyDeviceToHost));
        for (int id : ids)
            if (id < 0 || id > 255) return fail("probe: expert {} does not fit in routes.u8", id);
        std::vector<uint8_t> compact(ids.begin(), ids.end());
        if (!routes_.write(reinterpret_cast<const char*>(compact.data()), compact.size())) return fail("probe: writing routes");
    }
    if (chain) {
        const size_t pitch = chain * qsa::kBudget * sizeof(int);
        std::vector<int> ids(qsa::kLayers * chain * qsa::kBudget);
        FP4_CUDA(cudaMemcpy2D(ids.data(), pitch, chain_, kChain * qsa::kBudget * sizeof(int), pitch, qsa::kLayers,
                              cudaMemcpyDeviceToHost));
        if (!chains_.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(int))) return fail("probe: writing chains");
    }
    return {};
}

Result<> Probe::chunk(int end, int rows, const uint8_t* pool, bool kv8, std::span<const int> pages) {
    auto ms = timer_.ms();
    if (!ms) return std::unexpected(ms.error());
    trace_ << "chunk\t" << start_ns_ << '\t' << now_ns() << '\t' << end << '\t' << rows << '\t' << *ms << std::endl;
    if (!trace_) return fail("probe: writing chunk");
    if (rows != kChunk || std::find(ends_.begin(), ends_.end(), end) == ends_.end()) return {};
    std::erase(ends_, end);
    const auto path = dir_ + std::to_string(end);
    FP4_TRY(dump(path + ".sel.i32", sel_, kAttention * kChunk * qsa::kBudget));
    FP4_TRY(dump(path + ".iq.f32", iq_, kAttention * qsa::scratch_iq(kSample)));
    // A short prefix leaves uninitialized scratch columns. Never persist their contents.
    std::ofstream bounds(path + ".lb.u16", std::ios::binary);
    std::vector<uint16_t> codes(ld_);
    for (int i = 0; i < kAttention * kSample; ++i) {
        const int visible = (end - kSample + 1 + i % kSample) / qsa::kGroup;
        FP4_CUDA(cudaMemcpy(codes.data(), codes_ + size_t(i) * ld_, visible * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        std::fill(codes.begin() + visible, codes.end(), 0);
        if (!bounds.write(reinterpret_cast<const char*>(codes.data()), ld_ * sizeof(uint16_t)))
            return fail("probe: writing bounds");
    }
    if (!bounds.flush()) return fail("probe: flushing bounds");
    FP4_TRY(dump(path + ".norm.f32", norms_, kAttention * kSample * 4));
    // Logical, not physical, group order. Copy only complete groups from the full-precision page keys.
    std::ofstream keys(path + ".kg.f32", std::ios::binary);
    constexpr int per = qsa::kPageTokens / qsa::kGroup;
    const int groups = end / qsa::kGroup;
    if (pages.size() * per < static_cast<size_t>(groups)) return fail("probe: missing KV pages");
    std::vector<float> layer(static_cast<size_t>(groups) * qsa::kIdxDim);
    for (int l = 0; l < kAttention; ++l) {
        for (int g = 0; g < groups; g += per) {
            const auto* kg = pool + pages[g / per] * qsa::page_bytes(kv8) + l * qsa::layer_bytes(kv8) + qsa::layer_kg(kv8);
            FP4_CUDA(cudaMemcpy(layer.data() + g * qsa::kIdxDim, kg,
                                std::min(per, groups - g) * qsa::kIdxDim * sizeof(float), cudaMemcpyDeviceToHost));
        }
        if (!keys.write(reinterpret_cast<const char*>(layer.data()), layer.size() * sizeof(float)).flush())
            return fail("probe: writing group keys");
    }
    return {};
}
}  // namespace fp4::engine
