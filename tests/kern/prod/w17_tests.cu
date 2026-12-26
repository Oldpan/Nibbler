// w17_tests.cu - Accuracy & GB10 TFLOP/s unit test for W17 NVFP4xNVFP4 prefill GEMM & FP8 BA64 GEMM.
#include "src/kern/prod/w17_fp4.h"
#include "src/kern/prod/k8.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-18);
}

static void test_w17_shape(int rows, int M, int K, int row_off, int sub_M) {
    std::mt19937 rng(42 + M + K + rows);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    const int eff_M = sub_M > 0 ? sub_M : M;

    std::vector<uint16_t> h_x((size_t)rows * K), h_w((size_t)M * K);
    for (auto& v : h_x) v = __bfloat16_as_ushort(__float2bfloat16_rn(dist(rng)));
    for (auto& v : h_w) v = __bfloat16_as_ushort(__float2bfloat16_rn(dist(rng)));

    uint16_t *d_x = nullptr, *d_w = nullptr;
    float *d_y_ref = nullptr, *d_y_w17 = nullptr;
    fp4::kern::W17K64Block* d_w17 = nullptr;
    void* d_act = nullptr;
    CK(cudaMalloc(&d_x, h_x.size() * 2));
    CK(cudaMalloc(&d_w, h_w.size() * 2));
    CK(cudaMalloc(&d_y_ref, (size_t)rows * M * 4));
    CK(cudaMalloc(&d_y_w17, (size_t)rows * eff_M * 4));
    CK(cudaMalloc(&d_w17, fp4::kern::w17_bytes(eff_M, K)));
    CK(cudaMalloc(&d_act, fp4::kern::w17_act_bytes(rows, K)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));

    // Reference: BF16 prod_rows
    fp4::kern::ProdMatrix pm{fp4::kern::WFmt::bf16, M, K, fp4::kern::prod_chains(fp4::kern::WFmt::bf16, M, K), d_w, nullptr, 1.0f};
    CK(fp4::kern::prod_rows(pm, fp4::kern::XFmt::x16, d_x, K, d_y_ref, M, rows, nullptr, nullptr, false));

    // W17 from BF16
    fp4::kern::W17Matrix wm{};
    CK(fp4::kern::w17_quant_from_bf16(d_w, M, K, d_w17, &wm, nullptr, row_off, sub_M));
    CK(fp4::kern::w17_quant_bf16_to_k64(d_x, K, K, rows, nullptr, d_act, nullptr, false));
    CK(fp4::kern::w17_gemm_f32(wm, d_act, d_y_w17, eff_M, rows, nullptr, nullptr, false));
    CK(cudaDeviceSynchronize());

    std::vector<float> h_ref((size_t)rows * M), h_w17((size_t)rows * eff_M);
    CK(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_w17.data(), d_y_w17, h_w17.size() * 4, cudaMemcpyDeviceToHost));

    if (M == 2048 && K == 4096) {
        uint16_t* compact;
        CK(cudaMalloc(&compact, h_ref.size() * 2));
        CK(fp4::kern::prod_rows_bf16(pm, d_x, K, compact, M, rows, nullptr, nullptr, false));
        std::vector<uint16_t> y16(h_ref.size());
        CK(cudaMemcpy(y16.data(), compact, y16.size() * 2, cudaMemcpyDeviceToHost));
        size_t bad = 0;
        for (size_t i = 0; i < y16.size(); ++i)
            bad += y16[i] != __bfloat16_as_ushort(__float2bfloat16_rn(h_ref[i]));
        std::printf("CHECK retained BF16 o_proj vs f32 y: %zu values differ\n", bad);
        if (bad) std::exit(1);
        CK(cudaFree(compact));
    }
    std::vector<float> h_ref_sub((size_t)rows * eff_M);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < eff_M; ++c)
            h_ref_sub[(size_t)r * eff_M + c] = h_ref[(size_t)r * M + row_off + c];

    const double cos = cosine_sim(h_ref_sub, h_w17);

    // Timing W17 GEMM (20 iters)
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int i = 0; i < 3; ++i) CK(fp4::kern::w17_gemm_f32(wm, d_act, d_y_w17, eff_M, rows, nullptr, nullptr, false));
    CK(cudaEventRecord(e0));
    const int iters = 20;
    for (int i = 0; i < iters; ++i) CK(fp4::kern::w17_gemm_f32(wm, d_act, d_y_w17, eff_M, rows, nullptr, nullptr, false));
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    const double us = (ms * 1000.0) / iters;
    const double tflops = (2.0 * rows * eff_M * K) / (us * 1e6);

    const bool ok = cos > 0.990;
    std::printf("CHECK %-4s W17 BF16->FP4 rows=%4d M=%5d(sub=%5d@%2d) K=%4d | cos=%.6f | %.1f us (%.1f TFLOP/s)\n",
                ok ? "ok" : "FAIL", rows, M, eff_M, row_off, K, cos, us, tflops);
    if (!ok) std::exit(1);

    // Verify single-pass BF16 output matches f32 output rounded to BF16 bit-for-bit + benchmark TFLOP/s
    {
        uint16_t* d_y_bf16 = nullptr;
        CK(cudaMalloc(&d_y_bf16, (size_t)rows * eff_M * 2));
        CK(fp4::kern::w17_gemm_bf16(wm, d_act, d_y_bf16, eff_M, rows, nullptr, nullptr, false));
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> h_bf16((size_t)rows * eff_M);
        CK(cudaMemcpy(h_bf16.data(), d_y_bf16, h_bf16.size() * 2, cudaMemcpyDeviceToHost));
        size_t bf_diff = 0;
        for (size_t i = 0; i < h_bf16.size(); ++i) {
            const uint16_t exp_b = __bfloat16_as_ushort(__float2bfloat16_rn(h_w17[i]));
            if (h_bf16[i] != exp_b) ++bf_diff;
        }
        if (M == 2048 && K == 4096) {
            // Word 512 is the exit counter, the gap belongs to other slots in joint graphs.
            std::vector<unsigned> gate(513, 0);
            std::fill_n(gate.begin(), 32, (unsigned)rows);
            unsigned* wg;
            CK(cudaMalloc(&wg, gate.size() * 4));
            CK(cudaMemcpy(wg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
            fp4::kern::RowGate rg{wg, 32, wg + 512};
            CK(cudaMemset(d_y_bf16, 0xff, h_bf16.size() * 2));
            CK(fp4::kern::w17_gemm_bf16(wm, d_act, d_y_bf16, eff_M, rows, nullptr, nullptr, false, &rg));
            std::vector<uint16_t> gated(h_bf16.size());
            CK(cudaMemcpy(gated.data(), d_y_bf16, gated.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(gate.data(), wg, gate.size() * 4, cudaMemcpyDeviceToHost));
            if (gated != h_bf16 || gate != std::vector<unsigned>(gate.size(), 0)) std::exit(1);
            std::puts("CHECK gated BF16 W17 identical, gate cleared");
            CK(cudaFree(wg));
        }
        CK(cudaEventRecord(e0));
        for (int it = 0; it < iters; ++it)
            CK(fp4::kern::w17_gemm_bf16(wm, d_act, d_y_bf16, eff_M, rows, nullptr, nullptr, false));
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms_bf = 0.0f;
        CK(cudaEventElapsedTime(&ms_bf, e0, e1));
        const double us_bf = (ms_bf * 1000.0) / iters;
        const double tf_bf = (2.0 * rows * eff_M * K) / (us_bf * 1e6);
        std::printf("CHECK %-4s W17 BF16-out  rows=%4d M=%5d(sub=%5d@%2d) K=%4d | diff=%zu | %.1f us (%.1f TFLOP/s)\n",
                    bf_diff == 0 ? "ok" : "FAIL", rows, M, eff_M, row_off, K, bf_diff, us_bf, tf_bf);
        if (bf_diff != 0) std::exit(1);
        CK(cudaFree(d_y_bf16));
    }

    // Verify exact bytewise K3->W17 repack equivalence (including BA-sliced subranges!) + output canary bounds
    if ((K % 256) == 0) {
        std::vector<uint8_t> codes((size_t)M * K / 2), scales((size_t)M * K / 16);
        std::vector<uint8_t> cf(codes.size()), sf(scales.size());
        for (int r = 0; r < M; ++r) {
            for (int b = 0; b < K / 16; ++b) {
                scales[(size_t)r * (K / 16) + b] = static_cast<uint8_t>(0x30u + ((r + b) & 15));
                for (int j = 0; j < 8; ++j)
                    codes[(size_t)r * (K / 2) + b * 8 + j] = static_cast<uint8_t>(((r + b + j) & 15) | (((r + b + j + 3) & 15) << 4));
            }
        }
        fp4::kern::prod_nvfp4_layout(codes.data(), scales.data(), M, K, cf.data(), sf.data());
        uint8_t *d_cf = nullptr, *d_sf = nullptr;
        CK(cudaMalloc(&d_cf, cf.size()));
        CK(cudaMalloc(&d_sf, sf.size()));
        CK(cudaMemcpy(d_cf, cf.data(), cf.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sf, sf.data(), sf.size(), cudaMemcpyHostToDevice));
        fp4::kern::ProdMatrix k3{fp4::kern::WFmt::nvfp4, M, K, fp4::kern::prod_chains(fp4::kern::WFmt::nvfp4, M, K), d_cf, d_sf, 0.125f};
        fp4::kern::W17Matrix wm_k3{};
        CK(fp4::kern::w17_pack_from_k3(k3, d_w17, &wm_k3, nullptr, row_off, sub_M));
        CK(cudaDeviceSynchronize());
        std::vector<fp4::kern::W17K64Block> h_blk(fp4::kern::w17_bytes(eff_M, K) / sizeof(fp4::kern::W17K64Block));
        CK(cudaMemcpy(h_blk.data(), d_w17, h_blk.size() * sizeof(fp4::kern::W17K64Block), cudaMemcpyDeviceToHost));
        size_t byte_mismatches = 0;
        const int N_blks = eff_M >> 5;
        for (int k64 = 0; k64 < (K >> 6); ++k64) {
            for (int nb = 0; nb < N_blks; ++nb) {
                const auto& blk = h_blk[(size_t)k64 * N_blks + nb];
                for (int nl = 0; nl < 32; ++nl) {
                    const int gr = row_off + nb * 32 + nl;
                    const uint32_t exp_s4 =
                        (uint32_t)scales[(size_t)gr * (K / 16) + k64 * 4 + 0] |
                        ((uint32_t)scales[(size_t)gr * (K / 16) + k64 * 4 + 1] << 8) |
                        ((uint32_t)scales[(size_t)gr * (K / 16) + k64 * 4 + 2] << 16) |
                        ((uint32_t)scales[(size_t)gr * (K / 16) + k64 * 4 + 3] << 24);
                    if (blk.ws[nl] != exp_s4) ++byte_mismatches;
                    const uint32_t* exp_c = reinterpret_cast<const uint32_t*>(&codes[(size_t)gr * (K / 2) + k64 * 32]);
                    if (blk.wq0[nl].x != exp_c[0] || blk.wq0[nl].y != exp_c[1] ||
                        blk.wq0[nl].z != exp_c[2] || blk.wq0[nl].w != exp_c[3] ||
                        blk.wq1[nl].x != exp_c[4] || blk.wq1[nl].y != exp_c[5] ||
                        blk.wq1[nl].z != exp_c[6] || blk.wq1[nl].w != exp_c[7])
                        ++byte_mismatches;
                }
            }
        }
        std::printf("CHECK %-4s W17 K3->W17 bytewise M=%5d(sub=%5d@%2d) K=%4d | mismatches=%zu\n",
                    byte_mismatches == 0 ? "ok" : "FAIL", M, eff_M, row_off, K, byte_mismatches);
        if (byte_mismatches != 0) std::exit(1);

        // Canary bounds + partial n_live test (ncap=rows, n_live=min(rows, 137))
        const int live = std::min(rows, 137);
        const int ldy_pad = eff_M + 64;
        constexpr float kCanary = -12345.5f;
        std::vector<float> h_can((size_t)rows * ldy_pad, kCanary);
        float* d_can = nullptr;
        int* d_nlive = nullptr;
        CK(cudaMalloc(&d_can, h_can.size() * 4));
        CK(cudaMalloc(&d_nlive, 4));
        CK(cudaMemcpy(d_can, h_can.data(), h_can.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_nlive, &live, 4, cudaMemcpyHostToDevice));
        CK(fp4::kern::w17_quant_bf16_to_k64(d_x, K, K, rows, d_nlive, d_act, nullptr, false));
        CK(fp4::kern::w17_gemm_f32(wm_k3, d_act, d_can + 32, ldy_pad, rows, d_nlive, nullptr, false));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_can.data(), d_can, h_can.size() * 4, cudaMemcpyDeviceToHost));
        size_t can_bad = 0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < ldy_pad; ++c) {
                const bool in_out = (r < live) && (c >= 32) && (c < 32 + eff_M);
                if (!in_out && h_can[(size_t)r * ldy_pad + c] != kCanary) ++can_bad;
            }
        }
        std::printf("CHECK %-4s W17 canary+nlive(%d/%d) sub=%5d@%2d | bad=%zu\n",
                    can_bad == 0 ? "ok" : "FAIL", live, rows, eff_M, row_off, can_bad);
        if (can_bad != 0) std::exit(1);
        CK(cudaFree(d_can));
        CK(cudaFree(d_nlive));
        CK(cudaFree(d_cf));
        CK(cudaFree(d_sf));
    }

    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaFree(d_x));
    CK(cudaFree(d_w));
    CK(cudaFree(d_y_ref));
    CK(cudaFree(d_y_w17));
    CK(cudaFree(d_w17));
    CK(cudaFree(d_act));
}

static void test_ba64_fp8(int rows, int K) {
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    std::vector<uint16_t> h_x((size_t)rows * K), h_w(64ull * K);
    for (auto& v : h_x) v = __bfloat16_as_ushort(__float2bfloat16_rn(dist(rng)));
    for (auto& v : h_w) v = __bfloat16_as_ushort(__float2bfloat16_rn(dist(rng)));

    uint16_t *d_x = nullptr, *d_w = nullptr;
    uint8_t* d_xfp8 = nullptr;
    float *d_xsc = nullptr, *d_y_ref = nullptr, *d_y_fp8 = nullptr;
    void* d_wbuf = nullptr;
    CK(cudaMalloc(&d_x, h_x.size() * 2));
    CK(cudaMalloc(&d_w, h_w.size() * 2));
    CK(cudaMalloc(&d_xfp8, (size_t)rows * K));
    CK(cudaMalloc(&d_xsc, (size_t)rows * 4));
    CK(cudaMalloc(&d_y_ref, (size_t)rows * 64 * 4));
    CK(cudaMalloc(&d_y_fp8, (size_t)rows * 64 * 4));
    CK(cudaMalloc(&d_wbuf, fp4::kern::w17_ba_fp8_bytes(K)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));

    fp4::kern::ProdMatrix pm{fp4::kern::WFmt::bf16, 64, K, fp4::kern::prod_chains(fp4::kern::WFmt::bf16, 64, K), d_w, nullptr, 1.0f};
    CK(fp4::kern::prod_rows(pm, fp4::kern::XFmt::x16, d_x, K, d_y_ref, 64, rows, nullptr, nullptr, false));

    fp4::kern::W17BaFp8Matrix bm{};
    CK(fp4::kern::w17_ba_quant_from_bf16(d_w, K, d_wbuf, &bm, nullptr));
    CK(fp4::kern::w17_fp8_quant_act(d_x, K, K, rows, nullptr, d_xfp8, d_xsc, nullptr, false));
    CK(fp4::kern::w17_ba64_fp8_gemm(bm, d_xfp8, d_xsc, d_y_fp8, 64, rows, nullptr, nullptr, false));
    CK(cudaDeviceSynchronize());

    std::vector<float> h_ref((size_t)rows * 64), h_fp8((size_t)rows * 64);
    CK(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_fp8.data(), d_y_fp8, h_fp8.size() * 4, cudaMemcpyDeviceToHost));
    const double cos = cosine_sim(h_ref, h_fp8);
    const bool ok = cos > 0.998;
    std::printf("CHECK %-4s W17 BA64 FP8  rows=%4d M=   64            K=%4d | cos=%.6f\n", ok ? "ok" : "FAIL", rows, K, cos);
    if (!ok) std::exit(1);

    CK(cudaFree(d_x));
    CK(cudaFree(d_w));
    CK(cudaFree(d_xfp8));
    CK(cudaFree(d_xsc));
    CK(cudaFree(d_y_ref));
    CK(cudaFree(d_y_fp8));
    CK(cudaFree(d_wbuf));
}

int main() {
    test_w17_shape(4096, 12352, 2048, 0, 0);        // full GDN in_proj (non-mult-128!)
    test_w17_shape(4096, 12352, 2048, 64, 12288);   // GDN qkv|z slice (rows 64..12351)
    test_w17_shape(4096, 8192, 2048, 0, 0);         // QSA q_proj
    test_w17_shape(4096, 2048, 4096, 0, 0);         // GDN out_proj / QSA o_proj
    test_w17_shape(4096, 640, 2048, 0, 0);          // QSA ik (non-mult-128!)
    test_w17_shape(1024, 512, 2048, 0, 0);          // QSA k_proj / v_proj
    test_w17_shape(4096, 2048, 512, 0, 0);          // MoE shared_down
    test_ba64_fp8(4096, 2048);                      // GDN in_proj a|b FP8
    std::printf("ALL W17 TESTS PASSED!\n");
    return 0;
}
