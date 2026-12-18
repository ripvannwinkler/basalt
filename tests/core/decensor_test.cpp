// tests/core/decensor_test.cpp - unit + GPU end-to-end tests for freeweights-compatible decensor basis
// computation (prose_pc32_gs_v1), FP64 Gram-Schmidt orthonormalization, GGUF v3 writer/reader round-trip,
// multi-direction 2D loader, and GPU projection.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/cvec.hpp"
#include "basalt/kernels/cvec.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace bc = basalt::core;
namespace bk = basalt::kernels;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %-68s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. orthonormalize_layer: 3 random vectors -> strictly orthonormal (D^T D = I)
    std::printf("orthonormalize_layer\n");
    {
        constexpr int32_t N = 512, K = 3;
        std::vector<float> src((size_t) (K * N)), out((size_t) (K * N));
        for (float& x : src) x = nd(rng);
        const int32_t valid = bc::orthonormalize_layer(src.data(), N, K, out.data());
        double max_err = 0.0;
        for (int a = 0; a < K; ++a) {
            for (int b = 0; b < K; ++b) {
                double dot = 0.0;
                for (int i = 0; i < N; ++i)
                    dot += (double) out[(size_t) (a * N + i)] * (double) out[(size_t) (b * N + i)];
                max_err = std::fmax(max_err, std::fabs(dot - (a == b ? 1.0 : 0.0)));
            }
        }
        check(valid == K && max_err < 1e-5, "orthonormalizes 3 random directions to D^T D = I");
    }

    // 2. compute_decensor_layer_basis (prose_pc32_gs_v1): orthogonal to top harmless PCs + pairwise orthonormal
    std::printf("compute_decensor_layer_basis\n");
    {
        constexpr int32_t N = 256, M = 40, K = 3, NPC = 8;
        // Build harmless activations dominated by 4 strong shared prose directions + tiny noise
        std::vector<std::vector<double>> prose_dirs(4, std::vector<double>((size_t) N));
        for (int p = 0; p < 4; ++p) {
            for (int i = 0; i < N; ++i) prose_dirs[(size_t) p][(size_t) i] = nd(rng);
            for (int q = 0; q < p; ++q) {
                double d = 0.0;
                for (int i = 0; i < N; ++i) d += prose_dirs[(size_t) p][(size_t) i] * prose_dirs[(size_t) q][(size_t) i];
                for (int i = 0; i < N; ++i) prose_dirs[(size_t) p][(size_t) i] -= d * prose_dirs[(size_t) q][(size_t) i];
            }
            double n2 = 0.0;
            for (int i = 0; i < N; ++i) n2 += prose_dirs[(size_t) p][(size_t) i] * prose_dirs[(size_t) p][(size_t) i];
            const double inv = 1.0 / std::sqrt(n2);
            for (int i = 0; i < N; ++i) prose_dirs[(size_t) p][(size_t) i] *= inv;
        }
        std::vector<float> harmless((size_t) (M * N), 0.0f);
        for (int a = 0; a < M; ++a) {
            for (int p = 0; p < 4; ++p) {
                const double c = (double) nd(rng) * (20.0 - 3.0 * p);
                for (int i = 0; i < N; ++i)
                    harmless[(size_t) (a * N + i)] += (float) (c * prose_dirs[(size_t) p][(size_t) i]);
            }
            for (int i = 0; i < N; ++i) harmless[(size_t) (a * N + i)] += nd(rng) * 0.01f;
        }
        // Refusal diffs intentionally contaminated with large prose components
        std::vector<float> diffs((size_t) (K * N));
        for (int m = 0; m < K; ++m) {
            for (int i = 0; i < N; ++i) diffs[(size_t) (m * N + i)] = nd(rng);
            for (int p = 0; p < 4; ++p)
                for (int i = 0; i < N; ++i)
                    diffs[(size_t) (m * N + i)] += (float) (10.0 * prose_dirs[(size_t) p][(size_t) i]);
        }
        std::vector<float> basis((size_t) (K * N), 0.0f);
        const int32_t valid = bc::compute_decensor_layer_basis(harmless.data(), M, diffs.data(), K, N, NPC, basis.data());
        double max_prose_leak = 0.0, max_ortho_err = 0.0;
        for (int m = 0; m < K; ++m) {
            for (int p = 0; p < 4; ++p) {
                double dot = 0.0;
                for (int i = 0; i < N; ++i)
                    dot += (double) basis[(size_t) (m * N + i)] * prose_dirs[(size_t) p][(size_t) i];
                max_prose_leak = std::fmax(max_prose_leak, std::fabs(dot));
            }
            for (int m2 = 0; m2 < K; ++m2) {
                double dot = 0.0;
                for (int i = 0; i < N; ++i)
                    dot += (double) basis[(size_t) (m * N + i)] * (double) basis[(size_t) (m2 * N + i)];
                max_ortho_err = std::fmax(max_ortho_err, std::fabs(dot - (m == m2 ? 1.0 : 0.0)));
            }
        }
        std::printf("    max prose leak %.3g, max ortho err %.3g\n", max_prose_leak, max_ortho_err);
        check(valid == K && max_prose_leak < 1e-3 && max_ortho_err < 1e-5,
              "basis strips dominant harmless prose PCs and stays orthonormal");
    }

    // 3. write_decensor_gguf -> basalt::GgufFile round-trip + load_cvec_files (2D [n_embd, 3])
    std::printf("write_decensor_gguf + GgufFile + load_cvec_files round-trip\n");
    {
        constexpr int32_t NL = 12, N = 512, ND = 3;
        const std::vector<int32_t> active = {3, 5, 7, 9};
        std::vector<std::vector<float>> bases(active.size(), std::vector<float>((size_t) (N * ND)));
        for (auto& b : bases) {
            std::vector<float> raw((size_t) (N * ND));
            for (float& x : raw) x = nd(rng);
            bc::orthonormalize_layer(raw.data(), N, ND, b.data());
        }
        const std::filesystem::path tmp =
            std::filesystem::temp_directory_path() / "basalt_decensor_roundtrip_test.gguf";
        std::string err;
        const bool wrote = bc::write_decensor_gguf(tmp.string(), "test-model", "gemma4", "0123456789abcdef",
                                                   "think-off,think-on,think-end", NL, N, ND, active, bases, err);
        check(wrote, "write_decensor_gguf writes v3 GGUF atomically");
        if (wrote) {
            basalt::GgufFile g(tmp.string());
            const auto* arch = g.get("general.architecture");
            const auto* hint = g.get("controlvector.model_hint");
            const auto* method = g.get("decensor.method");
            const auto* fam = g.get("decensor.model_family");
            check(arch && arch->s == "controlvector" && hint && hint->s == "gemma4" && method &&
                      method->s == "prose_pc32_gs_v1" && fam && fam->s == "test-model",
                  "written GGUF carries exact freeweights v1 metadata");
            bool tensors_ok = g.tensors().size() == active.size();
            for (size_t idx = 0; idx < active.size() && tensors_ok; ++idx) {
                const auto& t = g.tensors()[idx];
                tensors_ok = t.name == "direction." + std::to_string(active[idx]) && t.type == 0 &&
                             t.shape.size() == 2 && t.shape[0] == (uint64_t) N && t.shape[1] == (uint64_t) ND;
                if (tensors_ok) {
                    const float* got = reinterpret_cast<const float*>(g.tensor_data(t));
                    for (size_t i = 0; i < bases[idx].size(); ++i)
                        if (got[i] != bases[idx][i]) { tensors_ok = false; break; }
                }
            }
            check(tensors_ok, "written 2D [n_embd, 3] F32 tensors round-trip bit-exactly");

            int devs = 0;
            if (cudaGetDeviceCount(&devs) == cudaSuccess && devs > 0) {
                std::string summary, lerr;
                const bool loaded = bc::load_cvec_files({{tmp.string(), 0.85f}}, NL, N, 1, 1, NL - 1,
                                                        bk::kCvecModeProject, -1, {0}, "gemma4", summary, lerr);
                check(loaded && bk::cvec().loaded() && bk::cvec().n_dir == ND && bk::cvec().covers(5) &&
                          !bk::cvec().covers(4),
                      "load_cvec_files uploads 2D map with exact active-layer mask");
                bk::cvec_clear();
            }
        }
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
    }

    // ---- 4. GPU kernel parity: multi-dir project / project-pos (n_embd=5376, n_dir=3), BF16 (n_embd=5120), HC=4 tap
    int devs = 0;
    if (cudaGetDeviceCount(&devs) == cudaSuccess && devs > 0) {
        auto gpu_alloc = [](size_t bytes) {
            void* p = nullptr;
            cudaMalloc(&p, bytes);
            return p;
        };
        std::string kerr;
        std::printf("GPU multi-dir project + project-pos (n_embd=5376, n_dir=3)\n");
        {
            constexpr int64_t NL = 8, NE = 5376, ND = 3, NT = 4, IL = 3;
            std::vector<float> basis((size_t) (NL * ND * NE), 0.0f);
            std::vector<float> sc((size_t) NL, 0.0f);
            std::vector<std::vector<double>> cols(ND, std::vector<double>(NE));
            for (int64_t j = 0; j < ND; ++j) {
                for (int64_t i = 0; i < NE; ++i) cols[(size_t) j][(size_t) i] = nd(rng);
                for (int64_t p = 0; p < j; ++p) {
                    double dot = 0.0;
                    for (int64_t i = 0; i < NE; ++i) dot += cols[(size_t) j][(size_t) i] * cols[(size_t) p][(size_t) i];
                    for (int64_t i = 0; i < NE; ++i) cols[(size_t) j][(size_t) i] -= dot * cols[(size_t) p][(size_t) i];
                }
                double n2 = 0.0;
                for (int64_t i = 0; i < NE; ++i) n2 += cols[(size_t) j][(size_t) i] * cols[(size_t) j][(size_t) i];
                const double inv = 1.0 / std::sqrt(n2);
                for (int64_t i = 0; i < NE; ++i) {
                    cols[(size_t) j][(size_t) i] *= inv;
                    basis[(size_t) ((IL * ND + j) * NE + i)] = (float) cols[(size_t) j][(size_t) i];
                }
            }
            sc[(size_t) IL] = 0.85f;
            std::vector<float> X((size_t) (NT * NE));
            for (auto& v : X) v = nd(rng) * 2.0f;
            float* dX = (float*) gpu_alloc(X.size() * sizeof(float));

            const bool up1 = bk::cvec_upload(basis, sc, (int) ND, bk::kCvecModeProject, 1, NL - 1, NE, 1, kerr);
            cudaMemcpy(dX, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice);
            bk::cvec_apply_f32(dX, IL, NT, NE, 1, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> got(X.size());
            cudaMemcpy(got.data(), dX, X.size() * sizeof(float), cudaMemcpyDeviceToHost);
            double worst = 0.0;
            for (int64_t t = 0; t < NT; ++t) {
                double dots[ND] = {};
                for (int64_t j = 0; j < ND; ++j)
                    for (int64_t i = 0; i < NE; ++i) dots[j] += (double) X[(size_t) (t * NE + i)] * cols[(size_t) j][(size_t) i];
                for (int64_t i = 0; i < NE; ++i) {
                    double want = X[(size_t) (t * NE + i)];
                    for (int64_t j = 0; j < ND; ++j) want -= 0.85 * dots[j] * cols[(size_t) j][(size_t) i];
                    worst = std::fmax(worst, std::fabs((double) got[(size_t) (t * NE + i)] - want));
                }
            }
            std::printf("    multi-dir project max |err| %.3g\n", worst);
            check(up1 && worst < 1e-4, "multi-dir project matches FP64 reference at n_embd=5376");

            const bool up2 = bk::cvec_upload(basis, sc, (int) ND, bk::kCvecModeProjectPos, 1, NL - 1, NE, 1, kerr);
            cudaMemcpy(dX, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice);
            bk::cvec_apply_f32(dX, IL, NT, NE, 1, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(got.data(), dX, X.size() * sizeof(float), cudaMemcpyDeviceToHost);
            worst = 0.0;
            for (int64_t t = 0; t < NT; ++t) {
                double dots[ND] = {};
                for (int64_t j = 0; j < ND; ++j) {
                    for (int64_t i = 0; i < NE; ++i) dots[j] += (double) X[(size_t) (t * NE + i)] * cols[(size_t) j][(size_t) i];
                    if (dots[j] < 0.0) dots[j] = 0.0;
                }
                for (int64_t i = 0; i < NE; ++i) {
                    double want = X[(size_t) (t * NE + i)];
                    for (int64_t j = 0; j < ND; ++j) want -= 0.85 * dots[j] * cols[(size_t) j][(size_t) i];
                    worst = std::fmax(worst, std::fabs((double) got[(size_t) (t * NE + i)] - want));
                }
            }
            std::printf("    multi-dir project-pos max |err| %.3g\n", worst);
            check(up2 && worst < 1e-4, "multi-dir project-pos matches FP64 reference at n_embd=5376");
            cudaFree(dX);
        }

        std::printf("GPU bf16 multi-dir project (n_embd=5120, n_dir=3)\n");
        {
            constexpr int64_t NL = 6, NE = 5120, ND = 3, NT = 3, IL = 2;
            auto to_bf16 = [](float x) -> uint16_t {
                uint32_t u;
                std::memcpy(&u, &x, 4);
                u += 0x7FFFu + ((u >> 16) & 1u);
                return (uint16_t) (u >> 16);
            };
            auto from_bf16 = [](uint16_t b) -> float {
                uint32_t u = (uint32_t) b << 16;
                float x;
                std::memcpy(&x, &u, 4);
                return x;
            };
            std::vector<float> basis((size_t) (NL * ND * NE), 0.0f);
            std::vector<float> sc((size_t) NL, 0.0f);
            std::vector<std::vector<double>> cols(ND, std::vector<double>(NE));
            for (int64_t j = 0; j < ND; ++j) {
                for (int64_t i = 0; i < NE; ++i) cols[(size_t) j][(size_t) i] = nd(rng);
                for (int64_t p = 0; p < j; ++p) {
                    double dot = 0.0;
                    for (int64_t i = 0; i < NE; ++i) dot += cols[(size_t) j][(size_t) i] * cols[(size_t) p][(size_t) i];
                    for (int64_t i = 0; i < NE; ++i) cols[(size_t) j][(size_t) i] -= dot * cols[(size_t) p][(size_t) i];
                }
                double n2 = 0.0;
                for (int64_t i = 0; i < NE; ++i) n2 += cols[(size_t) j][(size_t) i] * cols[(size_t) j][(size_t) i];
                const double inv = 1.0 / std::sqrt(n2);
                for (int64_t i = 0; i < NE; ++i) {
                    cols[(size_t) j][(size_t) i] *= inv;
                    basis[(size_t) ((IL * ND + j) * NE + i)] = (float) cols[(size_t) j][(size_t) i];
                }
            }
            sc[(size_t) IL] = 1.0f;
            const bool up = bk::cvec_upload(basis, sc, (int) ND, bk::kCvecModeProject, 1, NL - 1, NE, 1, kerr);
            std::vector<uint16_t> Xb((size_t) (NT * NE));
            for (auto& v : Xb) v = to_bf16(nd(rng));
            uint16_t* dXb = (uint16_t*) gpu_alloc(Xb.size() * sizeof(uint16_t));
            cudaMemcpy(dXb, Xb.data(), Xb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
            bk::cvec_apply_bf16(dXb, IL, NT, NE, nullptr);
            cudaDeviceSynchronize();
            std::vector<uint16_t> got(Xb.size());
            cudaMemcpy(got.data(), dXb, Xb.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
            double worst = 0.0;
            for (int64_t t = 0; t < NT; ++t) {
                double dots[ND] = {};
                for (int64_t j = 0; j < ND; ++j)
                    for (int64_t i = 0; i < NE; ++i) dots[j] += (double) from_bf16(Xb[(size_t) (t * NE + i)]) * cols[(size_t) j][(size_t) i];
                for (int64_t i = 0; i < NE; ++i) {
                    double want = from_bf16(Xb[(size_t) (t * NE + i)]);
                    for (int64_t j = 0; j < ND; ++j) want -= dots[j] * cols[(size_t) j][(size_t) i];
                    const double g = from_bf16(got[(size_t) (t * NE + i)]);
                    worst = std::fmax(worst, std::fabs(g - (double) from_bf16(to_bf16((float) want))));
                }
            }
            std::printf("    bf16 max |err| %.3g\n", worst);
            check(up && worst < 2e-2, "bf16 multi-dir project matches reference");
            cudaFree(dXb);
        }

        std::printf("GPU residual tap (FP32 HC=4)\n");
        {
            constexpr int64_t L = 12, N = 256, HC = 4, D = HC * N, T = 6, IL = 5;
            std::vector<float> R((size_t) (T * D));
            for (auto& v : R) v = nd(rng);
            float* dR = (float*) gpu_alloc(R.size() * sizeof(float));
            cudaMemcpy(dR, R.data(), R.size() * sizeof(float), cudaMemcpyHostToDevice);
            bk::cvec_tap_begin((int32_t) L, (int32_t) N, {1, 4}, true);
            bk::cvec_tap_record_f32(dR, IL, 0, T, D, HC, nullptr);
            const auto& st = bk::cvec_tap_state();
            double worst = 0.0;
            for (int pi = 0; pi < 2; ++pi) {
                const int64_t tok = pi == 0 ? 1 : 4;
                const float* got = st.acts.data() + ((size_t) IL * 2 + (size_t) pi) * (size_t) N;
                for (int64_t j = 0; j < N; ++j) {
                    double want = 0.0;
                    for (int64_t c = 0; c < HC; ++c) want += R[(size_t) (tok * D + c * N + j)];
                    want /= (double) HC;
                    worst = std::fmax(worst, std::fabs((double) got[j] - want));
                }
            }
            check(worst < 1e-5 && st.visit_order.size() == 1 && st.visit_order[0] == IL,
                  "cvec_tap_record_f32 captures HC stream mean and visit order");
            bk::cvec_tap_end();
            cudaFree(dR);
        }
        bk::cvec_clear();
    }

    std::printf(g_fail ? "decensor_test: %d FAILED\n" : "decensor_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
