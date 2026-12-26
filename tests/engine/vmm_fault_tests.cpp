// Exercise the driver's two distinct failure points with a real allocation.
#include "src/gpu/gpu.h"
#include "src/gpu/vmm.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>

static bool fail_unmap = false, fail_release = false;
static int unmaps = 0, releases = 0;

CUresult CUDAAPI test_unmap(CUdeviceptr va, size_t n) {
    ++unmaps;
    return fail_unmap ? CUDA_ERROR_INVALID_VALUE : cuMemUnmap(va, n);
}

CUresult CUDAAPI test_release(CUmemGenericAllocationHandle handle) {
    ++releases;
    return fail_release ? CUDA_ERROR_INVALID_VALUE : cuMemRelease(handle);
}

#define CHECK(x) do { if (!(x)) return std::fprintf(stderr, "FAIL: %s\n", #x), 1; } while (0)

int main() {
    using namespace fp4::gpu;
    CHECK(cudaSetDevice(0) == cudaSuccess);
    const size_t before = held().device;
    auto g = VirtualRange::granularity();
    CHECK(g);
    auto range = VirtualRange::reserve(*g, *g);
    CHECK(range);
    auto& v = **range;
    CHECK(v.map(0));
    fail_unmap = true;
    CHECK(!v.unmap(0) && v.mapped(0) && releases == 0);
    CHECK(v.map(0) && held().device == before + *g);
    fail_unmap = false;
    fail_release = true;
    CHECK(!v.unmap(0) && !v.mapped(0) && v.mapped_bytes() == *g);
    CHECK(!v.map(0) && unmaps == 2 && held().device == before + *g);
    fail_release = false;
    CHECK(v.map(0) && unmaps == 2 && releases == 3);
    CHECK(cudaMemset(v.base(), 0x5a, *g) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
    CHECK(v.unmap(0) && v.mapped_bytes() == 0 && held().device == before);
    std::puts("PASS: VMM unmap and release failures, retry and accounting");
}
