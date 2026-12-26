// prod.cu - dense products on top of prod_core.cuh: one matrix, 1..32 contiguous activation rows, f32 output rows.
// The launch shapes here were chosen by the sweep of tests/kern/prod (README "Speed").
#include "src/kern/prod/prod.h"
#include "src/kern/prod/prod_core.cuh"
#include "src/kern/prod/rows_core.cuh"
#include "src/kern/prod/tile_core.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>

namespace fp4::kern {
namespace {

using namespace prodcore;

template <int FMT, class XT>
struct Dense {
    static constexpr bool kStaticWeights = true;
    const uint8_t* w;
    const uint8_t* s;
    float scale2;
    int M, K;
    const XT* x;
    int ldx;
    float* y;
    int ldy;
    const int* n_live;
    int n;   // ncap until ready()

    __device__ void ready() {
        if (n_live) n = min(n, *n_live);
    }
    __device__ int items() const { return (M + 15) >> 4; }
    __device__ int ncols(int) const { return n; }
    __device__ TileRef tile(int i) const {
        if constexpr (FMT == kBF16) return tile_bf16(w, M, K, i);
        else return tile_nvfp4(w, s, K, i);
    }
    __device__ const XT* xrow(int, int col) const { return col < n ? x + static_cast<size_t>(col) * ldx : nullptr; }
    __device__ void store(int i, int col, int r, float a, float b) const {
        if (col >= n) return;
        if constexpr (FMT == kNVFP4) a *= scale2, b *= scale2;
        float* yc = y + static_cast<size_t>(col) * ldy;
        const int row = i * 16 + r;
        if (row < M) yc[row] = a;
        if (row + 8 < M) yc[row + 8] = b;
    }
};

// RB (rb_for): constant barrier ids, so the CTAs per SM are set by registers and threads, not by the 16 barriers a
// register id reserves (README "Barriers").
template <int FMT, int NT, int G, class XT, int RB>
__global__ void __launch_bounds__(256) dense_kernel(Dense<FMT, XT> p, int chains) {
    extern __shared__ float sm[];
    run<FMT, NT, G, XT, RB>(p, p.K, chains, sm);
}

template <int FMT, int NT, int G, class XT>
cudaError_t go(const ProdMatrix& m, const void* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
               cudaStream_t st, bool pdl, const ProdLaunch& L) {
    Dense<FMT, XT> p{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K,
                     static_cast<const XT*>(x), ldx, y, ldy, n_live, ncap};
    const int warps = m.chains * L.groups, items = (m.M + 15) / 16;
    int grid = (items + L.groups - 1) / L.groups;
    if (L.ctas > 0 && grid > L.ctas) grid = L.ctas;
    return with_rb(m.chains, L.groups, L.sm == 1, [&](auto rb) {
        return launch(dense_kernel<FMT, NT, G, XT, decltype(rb)::value>, grid, 32 * warps,
                      smem_bytes(NT, m.chains, warps), st, pdl, p, m.chains);
    });
}

template <int FMT, int NT, class XT>
cudaError_t go_g(const ProdMatrix& m, const void* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                 cudaStream_t st, bool pdl, const ProdLaunch& L) {
    if constexpr (FMT == kBF16) {
        if (L.G == 1) return go<FMT, NT, 1, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
        return go<FMT, NT, 2, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
    } else {
        if (L.G == 4) return go<FMT, NT, 4, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
        return go<FMT, NT, 8, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
    }
}

template <int FMT, class XT>
cudaError_t go_nt(const ProdMatrix& m, const void* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                  cudaStream_t st, bool pdl, const ProdLaunch& L) {
    switch ((ncap + 7) / 8) {
    case 1: return go_g<FMT, 1, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
    case 2: return go_g<FMT, 2, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
    case 3: return go_g<FMT, 3, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
    default: return go_g<FMT, 4, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
    }
}

// ------------------------------------------------------- NVFP4, 1..32 rows, the activations staged once per CTA
// The bits of run<kNVFP4> (prod_core.cuh), the data moved differently. There a CTA holds the C chain warps of one
// tile, and every 16-row tile reads all n activation rows over the whole K from L1/L2 again: at 32 rows 4 KB of
// activations per 576 bytes of weights and scales (7x), so above 16 rows the L2 reads, not the weights, set the
// time (README "W4", 46-57 % of the memory rate). Here (README "W4 decode at 17-32 rows"):
// - A CTA holds W = 8 warps on 8 tiles of ONE chain c; the C CTAs of a tile group form a cluster (CTA c = chain c).
// - Persistent: cluster j takes the tile groups j, j + nclus, .. (nclus = the clusters resident at once); CTA c
//   stages its chain's whole f16 slice (n rows x S steps, swizzled, 4 cp.async groups) once, and its warps stream the
//   weights group after group with two units of 4 steps in registers (the next group's units load during the
//   chain sum). Activation bytes from L2: the slice once per CTA instead of once per tile.
// - Each warp computes chain c of its tile exactly as run() does (steps c S .. c S + S - 1 ascending, the same decoded
//   fragments, the same 4 mma per step, from 0). Per group: the partial sums into `part`, a cluster barrier, then CTA c
//   finishes values e = c, c + C, .. of every tile of the group from all C CTAs (distributed shared memory) in run()'s
//   pairwise tree, times weight_scale_2; a second barrier phase, whose wait comes only before the next group's partials
//   are written. No scratch, no atomics. 16-bit rows only; the slice and `part` must fit 99 KB (S <= 8 at 32 rows
//   with 48 KB, 2 CTAs per SM), else prod() keeps the loop.
namespace stg {

constexpr int kW = 8;   // warps (tiles) per CTA

struct Args {
    const uint8_t* w;
    const uint8_t* s;
    float scale2;
    int M, K, C;
    const uint16_t* x;
    int ldx;
    float* y;
    int ldy;
    int ncap;
    const int* n_live;
};

// cp.async and the cluster barrier phases (ptx.cuh, shared with k8.cu stg8)
using ptx::cluster_wait;
using ptx::cp_async16;
using ptx::cp_commit;
using ptx::cp_wait;
using ptx::ld_cluster;
__device__ __forceinline__ void arrive_publish() { ptx::cluster_arrive_publish(); }
__device__ __forceinline__ void arrive_relaxed() { ptx::cluster_arrive_relaxed(); }
// Piece p (16 bytes) of a step of slice row r lies at piece p ^ swz(r) of the step's 128 bytes: the 8 lanes of a
// quarter warp (rows 2q, 2q + 1; t = 0..3) then read 8 different bank groups in both B loads (p = t and 4 + t).
__host__ __device__ constexpr int swz(int r) { return ((r & 1) << 2) | ((r >> 1) & 3); }

__host__ __device__ constexpr int smem_bytes(int nt, int S) { return nt * 8 * S * 128 + kW * nt * 4 * 32 * 4; }

template <int NT>
__global__ void __launch_bounds__(32 * kW, 2) kernel(const Args a, const int nclus) {
    extern __shared__ __align__(16) uint8_t sm[];
    constexpr int T = 32 * kW, E = NT * 4;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int C = a.C, clus = static_cast<int>(blockIdx.x) / C, c = static_cast<int>(blockIdx.x) - clus * C;
    const int tiles = a.M >> 4, groups = (tiles + kW - 1) / kW;
    const int S = (a.K >> 6) / C, s0 = c * S, U = S >> 2, RB = S * 128;
    const int mine = (groups - 1 - clus) / nclus + 1;   // groups of this cluster (nclus <= groups)
    const int total = mine * U;                         // units of every warp of the CTA
    float* part = reinterpret_cast<float*>(sm + NT * 8 * RB) + warp * (E * 32) + lane;
    const size_t tw = static_cast<size_t>(a.K >> 6) * 512, ts = static_cast<size_t>(a.K >> 8) * 256;
    const uint8_t* wb = a.w + static_cast<size_t>(s0) * 512 + static_cast<size_t>(lane) * 16;
    const uint8_t* sb = a.s + static_cast<size_t>(s0 >> 2) * 256 + static_cast<size_t>(g * 2 + (t >> 1)) * 16;
    auto tile_of = [&](int k) { return (clus + k * nclus) * kW + warp; };

    ptx::pdl_trigger();
    uint4 ua[5], ub[5];
    auto load = [&](uint4 (&u)[5], int k, int j) {   // unit j of group k: the codes of 4 steps and their scale word
        const int tile = tile_of(k);
        if (tile >= tiles) return;
        const uint8_t* wc = wb + tile * tw + static_cast<size_t>(j) * 2048;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) u[jj] = ptx::ldw(wc + jj * 512);
        u[4] = ptx::ldw(sb + tile * ts + static_cast<size_t>(j) * 256);
    };
    // static weights: the first two units before the wait
    load(ua, 0, 0);
    if (total > 1) load(ub, U > 1 ? 0 : 1, U > 1 ? 1 : 0);
    ptx::pdl_wait();
    const int n = a.n_live ? min(a.ncap, *a.n_live) : a.ncap;
    // The chain's slice of rows 0..n-1 in 4 commit groups of U = S / 4 steps (rows n.. stay as they are: they reach
    // only columns that are not stored, mma columns being independent).
    {
        const int q4 = S * 2;   // 16-byte pieces of one row per commit group
        const uint16_t* src = a.x + static_cast<size_t>(s0) * 64;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            for (int i = tid; i < n * q4; i += T) {
                const int r = i / q4, p = i - r * q4 + h * q4;
                cp_async16(sm + r * RB + (p >> 3) * 128 + (((p & 7) ^ swz(r)) << 4),
                           src + static_cast<size_t>(r) * a.ldx + p * 8);
            }
            cp_commit();
        }
    }

    float d[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.f;
    const int off0 = (t ^ swz(g)) << 4, off1 = ((4 + t) ^ swz(g)) << 4;

    // The 4 steps of unit j: run()'s decode (lane (g, t): rows g / g + 8, values 8t.. and 32 + 8t.. of the step, scale
    // word {g blk t/2, g blk 2+t/2, g+8 blk t/2, g+8 blk 2+t/2}), the B words from the slice, the same 4 mma per n8 tile.
    auto unit = [&](const uint4 (&u)[5], int k, int j, bool has) {
        sfor<4>([&](auto J) {
            constexpr int jj = decltype(J)::value;
            const int st = 4 * j + jj;
            if (k == 0 && st % U == 0) {   // the first group waits for the slice's commit groups one by one
                switch (st / U) {
                case 0: cp_wait<3>(); break;
                case 1: cp_wait<2>(); break;
                case 2: cp_wait<1>(); break;
                default: cp_wait<0>(); break;
                }
                __syncthreads();
            }
            if (!has) return;
            const uint8_t* xs = sm + st * 128;
            const uint32_t s4 = comp<jj>(u[4]);
            const uint32_t c01 = ptx::e4m3x2_to_f16x2(s4), c23 = ptx::e4m3x2_to_f16x2(s4 >> 16);
            const uint32_t sc[4] = {__byte_perm(c01, 0, 0x1010), __byte_perm(c23, 0, 0x1010),
                                    __byte_perm(c01, 0, 0x3232), __byte_perm(c23, 0, 0x3232)};
            const uint32_t wv[4] = {u[jj].x, u[jj].y, u[jj].z, u[jj].w};
            uint32_t h[4][4];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int p = 0; p < 4; ++p) h[r][p] = ptx::hmul2(ptx::e2m1x2_to_f16x2(wv[r] >> (8 * p)), sc[r]);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if (nt > 0 && 8 * nt >= n) break;
                const uint8_t* xr = xs + (8 * nt + g) * RB;
                const uint4 b0 = *reinterpret_cast<const uint4*>(xr + off0), b1 = *reinterpret_cast<const uint4*>(xr + off1);
                const uint32_t xb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int wr = i < 2 ? 0 : 2, p = 2 * (i & 1);
                    const uint32_t A[4] = {h[wr][p], h[wr + 1][p], h[wr][p + 1], h[wr + 1][p + 1]};
                    const uint32_t Bv[2] = {xb[2 * i], xb[2 * i + 1]};
                    ptx::mma_f16(d[nt], A, Bv);
                }
            }
        });
    };
    // value e = 4 nt + i of a lane: tile row g (i < 2) or g + 8, column 8 nt + 2 t + (i & 1) (run()'s store order)
    auto put = [&](int tile, int e, float v) {
        const int col = 8 * (e >> 2) + 2 * t + (e & 1);
        if (col < n) a.y[static_cast<size_t>(col) * a.ldy + tile * 16 + g + ((e & 2) ? 8 : 0)] = v * a.scale2;
    };
    auto finish = [&](int k, int tile, bool has) {
        if (C == 1) {
            if (has)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int i = 0; i < 4; ++i) put(tile, 4 * nt + i, d[nt][i]);
        } else {
            if (k > 0) cluster_wait();   // the peers have read this CTA's partial sums of group k - 1
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) part[(4 * nt + i) * 32] = d[nt][i];
            arrive_publish();
            cluster_wait();
            if (has)
                for (int e = c; e < E; e += C) {
                    if (8 * (e >> 2) >= n) break;
                    float v[kMaxChains];
#pragma unroll
                    for (int cc = 0; cc < kMaxChains; ++cc) v[cc] = cc < C ? ld_cluster(part + e * 32, cc) : 0.f;
#pragma unroll
                    for (int s = 1; s < kMaxChains; s *= 2)
#pragma unroll
                        for (int q = 0; q + s < kMaxChains; q += 2 * s)
                            if (q + s < C) v[q] += v[q + s];
                    put(tile, e, v[0]);
                }
            arrive_relaxed();
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.f;
    };

    // Two units in registers along the warp's sequence (group k, unit j): A holds unit q, B unit q + 1.
    int ka = 0, ja = 0;
    for (int q = 0;;) {
        int kb = ka, jb = ja + 1;
        if (jb == U) jb = 0, ++kb;
        {
            const int tile = tile_of(ka);
            unit(ua, ka, ja, tile < tiles);
            int k2 = kb, j2 = jb + 1;   // unit q + 2
            if (j2 == U) j2 = 0, ++k2;
            if (q + 2 < total) load(ua, k2, j2);
            if (ja == U - 1) finish(ka, tile, tile < tiles);
            ka = k2, ja = j2;
        }
        if (++q >= total) break;
        {
            const int tile = tile_of(kb);
            unit(ub, kb, jb, tile < tiles);
            int k3 = ka, j3 = ja + 1;   // unit q + 2, the one after A's new unit
            if (j3 == U) j3 = 0, ++k3;
            if (q + 2 < total) load(ub, k3, j3);
            if (jb == U - 1) finish(kb, tile, tile < tiles);
        }
        if (++q >= total) break;
    }
    if (C > 1) cluster_wait();   // no CTA leaves while another may still read its shared memory
}

// Whether the staged product can run this matrix at ncap rows (the slice and `part` in 99 KB).
bool fits(const ProdMatrix& m, int ncap) { return smem_bytes((ncap + 7) / 8, m.K / 64 / m.chains) <= 99 * 1024; }

template <int NT>
cudaError_t go(const Args& a, cudaStream_t st, bool pdl, int cap) {
    const int S = (a.K >> 6) / a.C, smem = smem_bytes(NT, S);
    static bool big = false;
    if (smem > 48 * 1024 && !big) {
        const cudaError_t e = cudaFuncSetAttribute(kernel<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024);
        if (e != cudaSuccess) return e;
        big = true;
    }
    cudaLaunchConfig_t cfg{};
    cfg.blockDim = dim3(32 * kW);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = a.C;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    // the clusters resident at once (occupancy API; cached per chain count and shared-memory size)
    static int occ[kMaxChains + 1] = {}, occ_smem[kMaxChains + 1] = {};
    if (occ_smem[a.C] != smem) {
        cfg.gridDim = dim3(a.C * 64);
        cfg.numAttrs = 1;
        int nc = 0;
        const cudaError_t e = cudaOccupancyMaxActiveClusters(&nc, kernel<NT>, &cfg);
        if (e != cudaSuccess) return e;
        occ[a.C] = nc > 0 ? nc : 1, occ_smem[a.C] = smem;
    }
    const int groups = ((a.M >> 4) + kW - 1) / kW;
    int nclus = std::min(groups, occ[a.C]);
    if (cap > 0) nclus = std::min(nclus, cap);
    cfg.gridDim = dim3(nclus * a.C);
    cfg.numAttrs = pdl ? 2 : 1;
    return cudaLaunchKernelEx(&cfg, kernel<NT>, a, nclus);
}

// cap: at most this many clusters (tests: several groups per cluster), 0 = as many as are resident
cudaError_t run(const ProdMatrix& m, const uint16_t* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                cudaStream_t st, bool pdl, int cap) {
    const Args a{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, m.chains,
                 x, ldx, y, ldy, ncap, n_live};
    switch ((ncap + 7) / 8) {
    case 1: return go<1>(a, st, pdl, cap);
    case 2: return go<2>(a, st, pdl, cap);
    case 3: return go<3>(a, st, pdl, cap);
    default: return go<4>(a, st, pdl, cap);
    }
}

}  // namespace stg

bool valid(const ProdMatrix& m) {
    if (m.M <= 0 || m.K <= 0 || !m.w) return false;
    if (m.chains != 1 && m.chains != 2 && m.chains != 4 && m.chains != 8) return false;
    const int steps = m.K / 64;
    if (m.K % 64 || steps % m.chains) return false;
    if (m.fmt == WFmt::nvfp4) return m.s && m.M % 16 == 0 && m.K % 256 == 0 && (steps / m.chains) % 4 == 0;
    return true;
}


// ---------------------------------------------------------------------------------------------- many rows (tiles)

template <int FMT, class Y = float>
struct DenseTile {
    const uint8_t* w;
    const uint8_t* s;
    float scale2;
    int M, K;
    const uint16_t* x;
    int ldx;
    Y* y;
    int ldy;
    const int* n_live;
    int n;                // ncap until jobs()
    int bm16, bn, mt, gm;   // m16 tiles per job, columns per job, m-tiles, m-tiles per raster group
    int ntn = 0;

    // Jobs in groups of gm m-tiles; inside a group the m-tile changes fastest, so the CTAs in flight share their
    // activation rows and the group's weight panel (<= ~6 MB) stays in L2 while the group sweeps the columns.
    __device__ int jobs() {
        if (n_live) n = min(n, *n_live);
        ntn = (n + bn - 1) / bn;
        return mt * ntn;
    }
    __device__ tilecore::Job job(int i) const {
        const int grp = i / (gm * ntn), m0 = grp * gm, gs = min(gm, mt - m0), l = i - grp * gm * ntn;
        return {(m0 + l % gs) * bm16, (l / gs) * bn, 0};
    }
    __device__ bool m16_valid(const tilecore::Job&, int m16) const { return m16 * 16 < M; }
    __device__ TileRef tile(const tilecore::Job&, int m16) const {
        if constexpr (FMT == kBF16) return tile_bf16(w, M, K, m16);
        else return tile_nvfp4(w, s, K, m16);
    }
    __device__ const uint16_t* xrow(const tilecore::Job&, int col) const {
        return col < n ? x + static_cast<size_t>(col) * ldx : nullptr;
    }
    __device__ void store(const tilecore::Job&, int m16, int col, int r, float a, float b) const {
        if (col >= n) return;
        if constexpr (FMT == kNVFP4) a *= scale2, b *= scale2;
        Y* yc = y + static_cast<size_t>(col) * ldy;
        const int row = m16 * 16 + r;
        if constexpr (sizeof(Y) == 2) {
            if (row < M) yc[row] = __bfloat16_as_ushort(__float2bfloat16_rn(a));
            if (row + 8 < M) yc[row + 8] = __bfloat16_as_ushort(__float2bfloat16_rn(b));
        } else {
            if (row < M) yc[row] = a;
            if (row + 8 < M) yc[row + 8] = b;
        }
    }
};

// Behind a row gate (prod.h RowGate): one CTA per job, the activation-row block outermost; jobs() waits until the
// rows of the CTA's own job are published.
template <int FMT>
struct DenseTileG : DenseTile<FMT> {
    tilecore::Gate gate;
    __device__ int jobs() {
        const int blk = static_cast<int>(blockIdx.x) / this->mt;
        gate.wait(static_cast<unsigned>(min((blk + 1) * this->bn, this->n)));
        return DenseTile<FMT>::jobs();
    }
    __device__ tilecore::Job job(int i) const { return {(i % this->mt) * this->bm16, (i / this->mt) * this->bn, 0}; }
    __device__ void gate_exit() const { gate.exit(); }
};

constexpr int kSMs = 48;

template <int FMT, int C, int WM, int WN, int MI, int NI, int ST>
cudaError_t gated_tiles(const ProdMatrix& m, const uint16_t* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                        cudaStream_t st, bool pdl, const RowGate& gate) {
    using G = tilecore::Cfg<FMT, C, WM, WN, MI, NI, ST>;
    const int mt = (m.M + G::BM - 1) / G::BM, ntn = (ncap + G::BN - 1) / G::BN;
    DenseTileG<FMT> p{{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, x, ldx,
                       y, ldy, n_live, ncap, G::M16, G::BN, mt, 1},
                      {gate.done, gate.nwords, gate.exits}};
    return tilecore::launch<G>(p, m.K, mt * ntn, st, pdl);
}

// The default shape of dense_tiles_c (below) behind the gate.
template <int FMT, int C>
cudaError_t gated_tiles_c(const ProdMatrix& m, const uint16_t* x, int ldx, float* y, int ldy, int ncap,
                          const int* n_live, cudaStream_t st, bool pdl, const RowGate& gate) {
    if (FMT == kBF16 && C <= 4 && m.M >= 4096 && ncap >= 1024)
        return gated_tiles<FMT, C, 2, 4, 4, 4, 3>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, gate);
    return gated_tiles<FMT, C, 2, 4, 2, 4, 4>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, gate);
}

template <int FMT, int C, int WM, int WN, int ST, class Y>
cudaError_t dense_tiles(const ProdMatrix& m, const uint16_t* x, int ldx, Y* y, int ldy, int ncap, const int* n_live,
                        cudaStream_t st, bool pdl) {
    using G = tilecore::Cfg<FMT, C, WM, WN, 2, 4, ST>;
    const int mt = (m.M + G::BM - 1) / G::BM, ntn = (ncap + G::BN - 1) / G::BN;
    const double panel = static_cast<double>(G::BM) * m.K * (FMT == kBF16 ? 2.0 : 0.5625);
    const int gm = std::max(1, std::min(mt, static_cast<int>(6.0e6 / panel)));
    DenseTile<FMT, Y> p{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, x, ldx, y,
                     ldy, n_live, ncap, G::M16, G::BN, mt, gm};
    return tilecore::launch<G>(p, m.K, std::min(mt * ntn, kSMs), st, pdl);
}

template <int FMT, int C, int WM, int WN, int MI, int NI, int ST>
cudaError_t dense_tiles_x(const ProdMatrix& m, const uint16_t* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                          cudaStream_t st, bool pdl) {
    using G = tilecore::Cfg<FMT, C, WM, WN, MI, NI, ST>;
    const int mt = (m.M + G::BM - 1) / G::BM, ntn = (ncap + G::BN - 1) / G::BN;
    const double panel = static_cast<double>(G::BM) * m.K * (FMT == kBF16 ? 2.0 : 0.5625);
    const int gm = std::max(1, std::min(mt, static_cast<int>(6.0e6 / panel)));
    DenseTile<FMT> p{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, x, ldx, y,
                     ldy, n_live, ncap, G::M16, G::BN, mt, gm};
    return tilecore::launch<G>(p, m.K, std::min(mt * ntn, kSMs), st, pdl);
}

template <int FMT, int C>
cudaError_t dense_tiles_c(const ProdMatrix& m, const uint16_t* x, int ldx, float* y, int ldy, int ncap,
                          const int* n_live, cudaStream_t st, bool pdl, int shape) {
    // Default: 128 x 128 tiles (8 warps of 32 x 64, 3 stages) for large bf16 matrices of at most 4 chains and many
    // rows; M7, N = 1,024 / 4,096: GDN in 12352x2048 59 -> 64 / 63 -> 69 TFLOPS, 8192x2048 59 -> 64 / 61 -> 68.
    // Slower for 8 chains (register spills), small M and N <= 256 (fewer CTAs): those keep 64 x 128.
    if (shape == 0 && FMT == kBF16 && C <= 4 && m.M >= 4096 && ncap >= 1024) shape = 3;
    if (shape == 2) return dense_tiles<FMT, C, 4, 2, 4>(m, x, ldx, y, ldy, ncap, n_live, st, pdl);
    if (shape == 3) return dense_tiles_x<FMT, C, 2, 4, 4, 4, 3>(m, x, ldx, y, ldy, ncap, n_live, st, pdl);
    return dense_tiles<FMT, C, 2, 4, 4>(m, x, ldx, y, ldy, ncap, n_live, st, pdl);
}

template <int FMT>
cudaError_t dense_tiles_f(const ProdMatrix& m, const uint16_t* x, int ldx, float* y, int ldy, int ncap,
                          const int* n_live, cudaStream_t st, bool pdl, int shape) {
    switch (m.chains) {
    case 1: return dense_tiles_c<FMT, 1>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, shape);
    case 2: return dense_tiles_c<FMT, 2>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, shape);
    case 4: return dense_tiles_c<FMT, 4>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, shape);
    default: return dense_tiles_c<FMT, 8>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, shape);
    }
}

template <int FMT>
__global__ void __launch_bounds__(256) round_kernel(const float* x, int ldx, uint16_t* o, int ldo, int cols, int ncap,
                                                    const int* n_live) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int per = cols / 8;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < static_cast<size_t>(n) * per;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t r = i / per, c = (i - r * per) * 8;
        uint32_t w[4];
        prodcore::ldx8<FMT>(x + r * ldx + c, w);
        *reinterpret_cast<uint4*>(o + r * ldo + c) = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// h = f16(bf16(x)) per value (dense_w4, prod.h prod_round_rows_bh): f32 rows are rounded to bf16 first (RN), bf16 rows
// taken as they are; the bf16 value then to f16 (RN; exact for |v| in f16's normal range). In place for bf16 rows.
template <bool F32>
__global__ void __launch_bounds__(256) round_bh_kernel(const void* x, int ldx, uint16_t* o, int ldo, int cols, int ncap,
                                                       const int* n_live) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int per = cols / 8;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < static_cast<size_t>(n) * per;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t r = i / per, c = (i - r * per) * 8;
        float v[8];
        if constexpr (F32) {
            const float4* p = reinterpret_cast<const float4*>(static_cast<const float*>(x) + r * ldx + c);
            const float4 a = p[0], b = p[1];
            const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = __bfloat162float(__float2bfloat16_rn(f[j]));
        } else {
            const uint4 u = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(x) + r * ldx + c);
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[2 * j] = __uint_as_float(w[j] << 16);
                v[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
            }
        }
        uint32_t h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 p = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
            h[j] = *reinterpret_cast<const uint32_t*>(&p);
        }
        *reinterpret_cast<uint4*>(o + r * ldo + c) = make_uint4(h[0], h[1], h[2], h[3]);
    }
}

}  // namespace

cudaError_t prod_round_rows_bh(XFmt xf, const void* x, int ldx, uint16_t* x16, int ldx16, int cols, int ncap,
                               const int* n_live, cudaStream_t stream, bool pdl) {
    if (!x || !x16 || ncap < 1 || cols < 8 || cols % 8 || ldx < cols || ldx % 8 || ldx16 < cols || ldx16 % 8)
        return cudaErrorInvalidValue;
    const long long work = static_cast<long long>(ncap) * (cols / 8);
    const int grid = static_cast<int>(std::min<long long>((work + 255) / 256, 48 * 16));
    if (xf == XFmt::f32) return launch(round_bh_kernel<true>, grid, 256, 0, stream, pdl, x, ldx, x16, ldx16, cols, ncap, n_live);
    return launch(round_bh_kernel<false>, grid, 256, 0, stream, pdl, x, ldx, x16, ldx16, cols, ncap, n_live);
}

int prod_chains(WFmt fmt, int M, int K, int per_call) {
    const int steps = K / 64, min_steps = fmt == WFmt::nvfp4 ? 4 : 2;
    int maxc = 1;
    while (maxc < 8 && steps % (2 * maxc) == 0 && steps / (2 * maxc) >= min_steps &&
           (fmt != WFmt::nvfp4 || (steps / (2 * maxc)) % 4 == 0))
        maxc *= 2;
    const long long tiles = static_cast<long long>((M + 15) / 16) * per_call;
    int c = 1;
    while (c < maxc && tiles * c < 2048) c *= 2;
    return c;
}

ProdLaunch prod_default_launch(const ProdMatrix& m, int ncap) {
    // From the sweeps (README "Speed"): one tile per group and a grid of all tiles is within noise of the best
    // shape up to 8 rows; above, more groups per CTA share the activations in L1 (8192x2048 f32, n = 32: 69 -> 85 %).
    ProdLaunch L;
    const int S = m.K / 64 / m.chains;
    if (m.fmt == WFmt::bf16) L.G = S % 2 == 0 ? 2 : 1;
    else L.G = S % 8 == 0 ? 8 : 4;
    const int warps = ncap <= 8 ? 4 : 8;
    L.groups = m.chains >= warps ? 1 : warps / m.chains;
    L.ctas = 0;
    // CTAs per SM (kern_prod_tests occ, README "Barriers"): BF16 matrices above 4 MiB stream best alone on their SM
    // (several CTAs: 8192x2048 and 2048x4096 11-14 % slower up to 16 rows); smaller ones and NVFP4 (more work per
    // byte) gain from several (512x2048 +3-13 %, NVFP4 1024x2048 +46-78 %, 2048x512 +12-98 %), and above 16 rows
    // they do best with one group per CTA (2048x512 at 32 rows +17 %).
    const bool big = m.fmt == WFmt::bf16 && static_cast<long long>(m.M) * m.K * 2 > (4ll << 20);
    L.sm = big ? 1 : 2;
    if (!big && ncap > 16) L.groups = 1;
    // NVFP4 from 16 rows: the activations staged once per CTA (stg above; 16-bit rows only, prod() keeps the loop for
    // f32 rows). Matrices below 2,048 rows (k_proj, v_proj, the index q/k: 32-40 tiles) are faster on the loop.
    L.staged = m.fmt == WFmt::nvfp4 && ncap >= 16 && m.M >= 2048 && stg::fits(m, ncap) ? 1 : -1;
    return L;
}

cudaError_t prod(const ProdMatrix& m, XFmt xf, const void* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                 cudaStream_t stream, bool pdl, ProdLaunch L) {
    if (!valid(m) || !x || !y || ncap < 1 || ncap > kMaxRows || ldx < m.K || ldy < m.M) return cudaErrorInvalidValue;
    const ProdLaunch D = prod_default_launch(m, ncap);
    if (L.G == 0) L.G = D.G;
    if (L.groups == 0) L.groups = D.groups;
    if (L.ctas == 0) L.ctas = D.ctas;
    if (L.sm == 0) L.sm = D.sm;
    if (L.staged == 0) L.staged = xf == XFmt::x16 ? D.staged : -1;
    const int S = m.K / 64 / m.chains;
    const bool gok = m.fmt == WFmt::bf16 ? (L.G == 1 || L.G == 2) : (L.G == 4 || L.G == 8);
    if (!gok || S % L.G || L.groups < 1 || m.chains * L.groups > kMaxWarps) return cudaErrorInvalidValue;
    if (L.staged > 0 && (m.fmt != WFmt::nvfp4 || xf != XFmt::x16)) return cudaErrorInvalidValue;
    if (L.staged > 0 && stg::fits(m, ncap))
        return stg::run(m, static_cast<const uint16_t*>(x), ldx, y, ldy, ncap, n_live, stream, pdl, L.ctas);
    if (m.fmt == WFmt::bf16)
        return xf == XFmt::f32 ? go_nt<kBF16, float>(m, x, ldx, y, ldy, ncap, n_live, stream, pdl, L)
                               : go_nt<kBF16, uint16_t>(m, x, ldx, y, ldy, ncap, n_live, stream, pdl, L);
    return xf == XFmt::f32 ? go_nt<kNVFP4, float>(m, x, ldx, y, ldy, ncap, n_live, stream, pdl, L)
                           : go_nt<kNVFP4, uint16_t>(m, x, ldx, y, ldy, ncap, n_live, stream, pdl, L);
}


cudaError_t prod_round_rows(WFmt fmt, const float* x, int ldx, uint16_t* x16, int ldx16, int cols, int ncap,
                            const int* n_live, cudaStream_t stream, bool pdl) {
    if (!x || !x16 || ncap < 1 || cols < 8 || cols % 8 || ldx < cols || ldx % 4 || ldx16 < cols || ldx16 % 8)
        return cudaErrorInvalidValue;
    const long long work = static_cast<long long>(ncap) * (cols / 8);
    const int grid = static_cast<int>(std::min<long long>((work + 255) / 256, 48 * 16));
    if (fmt == WFmt::bf16) return launch(round_kernel<kBF16>, grid, 256, 0, stream, pdl, x, ldx, x16, ldx16, cols, ncap, n_live);
    return launch(round_kernel<kNVFP4>, grid, 256, 0, stream, pdl, x, ldx, x16, ldx16, cols, ncap, n_live);
}

cudaError_t prod_rows_bf16(const ProdMatrix& m, const uint16_t* x, int ldx, uint16_t* y, int ldy, int ncap,
                           const int* n_live, cudaStream_t stream, bool pdl) {
    if (!valid(m) || m.fmt != WFmt::bf16 || m.chains != 8 || !x || !y || ncap <= kMaxRows ||
        ldx < m.K || ldx % 8 || ldy < m.M) return cudaErrorInvalidValue;
    return dense_tiles<kBF16, 8, 2, 4, 4>(m, x, ldx, y, ldy, ncap, n_live, stream, pdl);
}

cudaError_t prod_rows_tiles(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap,
                            const int* n_live, cudaStream_t stream, bool pdl, ProdTileLaunch L) {
    if (!valid(m) || !x16 || !y || ncap < 1 || ldx < m.K || ldx % 8 || ldy < m.M) return cudaErrorInvalidValue;
    if (m.fmt == WFmt::bf16) return dense_tiles_f<kBF16>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, L.shape);
    return dense_tiles_f<kNVFP4>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, L.shape);
}

cudaError_t prod_rows_gated(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap,
                            const int* n_live, cudaStream_t stream, bool pdl, const RowGate& gate) {
    if (!valid(m) || !x16 || !y || ncap <= kMaxRows || ldx < m.K || ldx % 8 || ldy < m.M) return cudaErrorInvalidValue;
    if (!gate.done || !gate.exits || gate.nwords < 1) return cudaErrorInvalidValue;
    if (m.fmt == WFmt::nvfp4) switch (m.chains) {   // dense_w4's out_proj (the default NVFP4 tile shape, 64 x 128)
        case 1: return gated_tiles_c<kNVFP4, 1>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
        case 2: return gated_tiles_c<kNVFP4, 2>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
        case 4: return gated_tiles_c<kNVFP4, 4>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
        default: return gated_tiles_c<kNVFP4, 8>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
        }
    switch (m.chains) {
    case 1: return gated_tiles_c<kBF16, 1>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
    case 2: return gated_tiles_c<kBF16, 2>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
    case 4: return gated_tiles_c<kBF16, 4>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
    default: return gated_tiles_c<kBF16, 8>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
    }
}

cudaError_t prod_rows(const ProdMatrix& m, XFmt xf, const void* x, int ldx, float* y, int ldy, int ncap,
                      const int* n_live, cudaStream_t stream, bool pdl, uint16_t* x16_scratch) {
    if (ncap <= kMaxRows) return prod(m, xf, x, ldx, y, ldy, ncap, n_live, stream, pdl);
    if (!valid(m) || !x) return cudaErrorInvalidValue;
    const uint16_t* x16 = static_cast<const uint16_t*>(x);
    if (xf == XFmt::f32) {
        if (!x16_scratch) return cudaErrorInvalidValue;
        const cudaError_t e = prod_round_rows(m.fmt, static_cast<const float*>(x), ldx, x16_scratch, m.K, m.K, ncap,
                                              n_live, stream, pdl);
        if (e != cudaSuccess) return e;
        x16 = x16_scratch, ldx = m.K;
    }
    return prod_rows_tiles(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, {});
}

// ------------------------------------------------- NVFP4, 33..64 rows of the many-row decode windows (lever 20e)
namespace {
// The form per shape. kern_prod_tests midspeed (2026-12-23; the 64-row bucket, weights from DRAM, us per call at 40 /
// 64 live rows; README "33-64 rows"): the 4-chain matrices on rows_core's all-chains form (gdn in_proj 12352x2048
// tiles 116 / 122 -> 77 / 99, q 8192x2048 69 / 70 -> 54 / 70); the small 8-chain ones as prod() per 32-row slice (k
// and v 512x2048 23 / 23 -> 6.8 / 9.3, the index key 640x2048 23 / 23 -> 7.3 / 9.7: 4-5 tile groups give the tiles 8-10
// CTAs); o 2048x4096 one chain per CTA (45 / 45 -> 28 / 38). Unmeasured shapes keep the tiles.
int mid_default(const ProdMatrix& m) {
    if (m.chains == 4) return 2;
    if (m.chains == 8) return m.M < 2048 ? 5 : 4;
    return 1;
}
}  // namespace

size_t prod_rows_mid_part_bytes(const ProdMatrix& m, int ncap, int form) {
    if (form == 0) form = mid_default(m);
    if (m.chains <= 1 || (form != 3 && form != 4)) return 0;
    const int groups = ((m.M >> 4) + rowscore::kWarps - 1) / rowscore::kWarps;
    return static_cast<size_t>(groups) * (form == 3 ? m.chains / 4 : m.chains) * rowscore::kWarps * ((ncap + 7) / 8) *
           4 * 32 * 4;
}

int prod_rows_mid_counters(const ProdMatrix& m, int form) {
    if (form == 0) form = mid_default(m);
    if (m.chains <= 1 || (form != 3 && form != 4)) return 0;
    return ((m.M >> 4) + rowscore::kWarps - 1) / rowscore::kWarps;
}

cudaError_t prod_rows_mid(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap,
                          const int* n_live, const int* slice_n, float* part, int* ctr, cudaStream_t stream, bool pdl,
                          int form) {
    if (!valid(m) || m.fmt != WFmt::nvfp4 || !x16 || !y || ncap <= kMaxRows || ncap > 2 * kMaxRows || ldx < m.K ||
        ldx % 8 || ldy < m.M)
        return cudaErrorInvalidValue;
    if (form == 0) form = mid_default(m);
    const rowscore::Args a{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, m.chains,
                           x16, ldx, y, ldy, ncap, n_live, part, ctr};
    switch (form) {
    case 1: return prod_rows_tiles(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, {});
    case 2:
        if (m.chains != 2 && m.chains != 4) return cudaErrorInvalidValue;
        return rowscore::tree(a, rowscore::StoreY{}, stream, pdl);
    case 3:
        if (m.chains != 8 || !part || !ctr) return cudaErrorInvalidValue;
        return rowscore::partial(a, rowscore::StoreY{}, stream, pdl);
    case 4:
        if (m.chains > 1 && (!part || !ctr)) return cudaErrorInvalidValue;
        return rowscore::chains(a, rowscore::StoreY{}, stream, pdl);
    case 5: {
        if (!slice_n) return cudaErrorInvalidValue;
        const cudaError_t e = prod(m, XFmt::x16, x16, ldx, y, ldy, kMaxRows, slice_n, stream, pdl);
        if (e != cudaSuccess) return e;
        return prod(m, XFmt::x16, x16 + static_cast<size_t>(kMaxRows) * ldx, ldx, y + static_cast<size_t>(kMaxRows) * ldy,
                    ldy, ncap - kMaxRows, slice_n + 1, stream, pdl);
    }
    default: return cudaErrorInvalidValue;
    }
}

}  // namespace fp4::kern

// Bound probes (src/gpu/probe.h): this file's weight loads and product loops as family "prod" (probe builds only).
FP4_PROBE_FAMILY("prod")
