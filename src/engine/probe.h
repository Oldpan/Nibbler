// Opt-in graph diagnostics. See probe.md. Only compiled with NIBBLER_ENABLE_PROBES.
#pragma once

#include "src/engine/core.h"
#include "src/gpu/stream.h"
#include "src/kern/qsa/qsa.h"

#include <fstream>

namespace fp4::engine {

class Probe {
public:
    Probe() = default;
    Probe(const Probe&) = delete;
    Probe& operator=(const Probe&) = delete;
    ~Probe();
    Result<> open(const char* dir, int ld);
    Result<> start(cudaStream_t s);
    Result<> stop(cudaStream_t s);
    Result<> round(int bucket, int pos, std::span<const WindowIn> in, std::span<const WindowOut> out);
    Result<> chunk(int end, int rows, const uint8_t* pool, bool kv8, std::span<const int> pages);
    void joint(int slots, int rows);

    // The following calls enqueue device copies during graph capture only.
    Result<> route(int layer, int rows, const int* idx, cudaStream_t s);
    Result<> decode(const qsa::Layer& layer, int rows, cudaStream_t s);
    qsa::BoundSample sample(const qsa::Layer& layer, int rows) const;
    Result<> prompt(const qsa::Layer& layer, int rows, cudaStream_t s);

private:
    static constexpr int kChunk = 8192, kSample = 16, kChain = 8;
    static constexpr int kAttention = qsa::kLayers - 1;   // final prompt layer is KV-only
    int ld_ = 0;
    std::string dir_;
    std::vector<int> ends_;
    std::ofstream trace_, routes_, chains_;
    gpu::EventTimer timer_;
    int64_t start_ns_ = 0;
    int *route_ = nullptr, *chain_ = nullptr, *sel_ = nullptr;
    float* iq_ = nullptr;
    uint16_t* codes_ = nullptr;
    uint32_t* norms_ = nullptr;
};

}  // namespace fp4::engine
