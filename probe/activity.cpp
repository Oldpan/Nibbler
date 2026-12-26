// Optional Linux/CUDA 13 CUPTI activity collector. See src/engine/probe.md.
// Loaded only for diagnostic runs, never linked into the engine.
#include <cupti.h>

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>

namespace {
FILE* output = nullptr;
std::mutex output_mutex;

void check(CUptiResult rc) {
    if (rc == CUPTI_SUCCESS) return;
    const char* message = nullptr;
    cuptiGetResultString(rc, &message);
    std::fprintf(stderr, "activity probe: CUPTI error %d (%s)\n", rc, message ? message : "unknown");
    std::abort();
}

// Linux steady_clock in the engine uses CLOCK_MONOTONIC.
uint64_t CUPTIAPI stamp() {
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) std::abort();
    return uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

void CUPTIAPI request(uint8_t** buffer, size_t* bytes, size_t* limit) {
    *limit = 0;
    *bytes = 8 << 20;
    *buffer = static_cast<uint8_t*>(std::malloc(*bytes));
    if (!*buffer) std::abort();
}

void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t* buffer, size_t, size_t valid) {
    std::lock_guard lock(output_mutex);
    if (!output) {
        std::free(buffer);
        return;
    }
    CUpti_Activity* rec = nullptr;
    while (valid) {
        auto rc = cuptiActivityGetNextRecord(buffer, valid, &rec);
        if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        check(rc);
        if (rec->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL && rec->kind != CUPTI_ACTIVITY_KIND_KERNEL) continue;
        const auto* k = reinterpret_cast<CUpti_ActivityKernel10*>(rec);
        std::fprintf(output, "%" PRIu64 "\t%" PRIu64 "\t%u\t%u\t%u\t%s\n", k->start, k->end, k->streamId,
                     k->graphId, k->correlationId, k->name ? k->name : "?");
    }
    size_t dropped = 0;
    check(cuptiActivityGetNumDroppedRecords(ctx, stream, &dropped));
    std::fprintf(output, "# dropped %zu\n", dropped);
    if (std::fflush(output) || std::ferror(output)) std::abort();
    std::free(buffer);
}

void finish() {
    // The driver can already be shutting down. A flush can call complete()
    // synchronously, so only take the writer lock after the API returns.
    const auto periodic = cuptiActivityFlushPeriod(0);
    const auto flush = cuptiActivityFlushAll(1);
    if (periodic != CUPTI_SUCCESS || flush != CUPTI_SUCCESS)
        std::fprintf(stderr, "activity probe: final flush failed (%d, %d)\n", periodic, flush);
    std::lock_guard lock(output_mutex);
    if (output && std::fclose(output)) std::perror("activity probe: close");
    output = nullptr;
}
}  // namespace

extern "C" int InitializeInjection() {
    const char* path = std::getenv("NIBBLER_PROBE_ACTIVITY");
    if (!path || !*path || output) return 1;
    output = std::fopen(path, "w");
    if (!output) {
        std::perror(path);
        std::abort();
    }
    check(cuptiActivityRegisterTimestampCallback(stamp));
    check(cuptiActivityRegisterCallbacks(request, complete));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    check(cuptiActivityFlushPeriod(1000));
    std::atexit(finish);
    return 1;
}
