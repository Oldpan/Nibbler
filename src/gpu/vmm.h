// vmm.h - device memory whose addresses are reserved once and backed chunk by chunk (CUDA's virtual memory management;
// docs/LEVERS.md 50): the engine's KV pool reserves its whole range at start and maps physical memory only for the
// pages in use, so a server holds no fixed pool from the start. Kernels and captured graphs keep their addresses while
// chunks come and go (lab/vmm: a graph reads remapped memory without a new capture). The driver API comes through the
// runtime's entry points (cudaGetDriverEntryPointByVersion), as the tensor maps do: nothing more is linked or shipped.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "src/gpu/result.h"

namespace fp4::gpu {

class VirtualRange {
public:
    // Reserves `bytes` of device addresses, rounded up to whole chunks of `chunk` bytes (a multiple of the device's
    // granularity, granularity()); nothing is mapped yet. Fails where the driver has no virtual memory management.
    static Result<std::unique_ptr<VirtualRange>> reserve(size_t bytes, size_t chunk);
    // The device's smallest chunk (2 MiB on this machine, lab/vmm).
    static Result<size_t> granularity();
    ~VirtualRange();   // unmaps every chunk and frees the range: nothing on the GPU may still use it
    VirtualRange(const VirtualRange&) = delete;
    VirtualRange& operator=(const VirtualRange&) = delete;

    uint8_t* base() const noexcept { return base_; }
    size_t chunk_bytes() const noexcept { return chunk_; }
    size_t chunks() const noexcept { return handles_.size(); }
    bool mapped(size_t c) const noexcept { return handles_[c].ready; }
    // Physical bytes still held, including handles awaiting a retry after a failed release.
    size_t mapped_bytes() const noexcept { return held_ * chunk_; }
    // Creates chunk c's physical memory and maps it read-write for the GPU (nothing if it is mapped). A failure (out
    // of memory: the message says so, memplan.h memory_failure) leaves it unmapped.
    Result<void> map(size_t c);
    // Unmaps chunk c and gives its memory back (nothing if it is not mapped). No queued GPU work may still touch it.
    Result<void> unmap(size_t c);

private:
    VirtualRange() = default;
    uint8_t* base_ = nullptr;
    size_t chunk_ = 0;
    struct Chunk {
        unsigned long long handle = 0;   // retained until cuMemRelease succeeds
        bool bound = false;               // cuMemMap succeeded and cuMemUnmap has not
        bool ready = false;               // also accessible by the GPU
    };
    size_t held_ = 0;
    std::vector<Chunk> handles_;
};

}  // namespace fp4::gpu
