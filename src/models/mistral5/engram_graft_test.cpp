// src/models/mistral5/engram_graft_test.cpp - unit tests for Engram graft hashing, dequantization, and CUDA kernel.
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/engram_graft.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace basalt::models::mistral5;

int g_fail = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_hash_and_shuffle() {
    // DeepSeek-V4.1 Slot-0 multipliers & first 24 primes/offsets (spot-check exact rolling XOR arithmetic)
    const uint64_t mult[4] = {76632096046245ULL, 4839876093313ULL, 35959672319349ULL, 73987337458391ULL};
    uint32_t primes[24];
    uint32_t offsets[24];
    uint32_t cur = 0;
    for (int i = 0; i < 24; ++i) {
        primes[i] = 16000057u + (uint32_t) i * 2u;
        offsets[i] = cur;
        cur += primes[i];
    }
    std::vector<int64_t> tmap(100);
    for (int i = 0; i < 100; ++i) tmap[(size_t) i] = i;
    tmap[50] = -1;   // unmapped/dead token

    // 1. Current token unmapped -> returns false
    const int32_t dead_seq[3] = {10, 20, 50};
    uint32_t out[24] = {};
    expect(!engram_graft_hash_ids(mult, offsets, primes, tmap.data(), tmap.size(), 2, dead_seq, 3,
                                  EngramGraftMode::TrueHash, 42, out),
           "unmapped current token must be dead");

    // 2. Unmapped previous token causes earlier positions to pad to pad_mapped (2)
    const int32_t blocked_seq[4] = {7, 50, 11, 12};
    uint32_t out_a[24] = {}, out_b[24] = {};
    const int32_t padded_seq[4] = {2, 2, 11, 12};
    expect(engram_graft_hash_ids(mult, offsets, primes, tmap.data(), tmap.size(), 2, blocked_seq, 4,
                                 EngramGraftMode::TrueHash, 42, out_a),
           "blocked_seq should hash");
    expect(engram_graft_hash_ids(mult, offsets, primes, tmap.data(), tmap.size(), 2, padded_seq, 4,
                                 EngramGraftMode::TrueHash, 42, out_b),
           "padded_seq should hash");
    expect(std::memcmp(out_a, out_b, sizeof(out_a)) == 0, "blocked previous token must pad all earlier slots");

    // 3. Exact rolling hash formula verification
    uint64_t r = 12ULL * mult[0];
    r ^= 11ULL * mult[1];
    expect(out_a[0] == (uint32_t) (r % primes[0]) + offsets[0], "2-gram head 0 hash mismatch");
    r ^= 2ULL * mult[2];
    expect(out_a[8] == (uint32_t) (r % primes[8]) + offsets[8], "3-gram head 0 hash mismatch");
    r ^= 2ULL * mult[3];
    expect(out_a[23] == (uint32_t) (r % primes[23]) + offsets[23], "4-gram head 7 hash mismatch");

    // 4. Shuffled hash stays strictly inside each head's bucket and differs from true hash
    uint32_t out_shuf[24] = {};
    expect(engram_graft_hash_ids(mult, offsets, primes, tmap.data(), tmap.size(), 2, padded_seq, 4,
                                 EngramGraftMode::ShuffledHash, 42, out_shuf),
           "shuffled hash should succeed");
    int diffs = 0;
    for (int c = 0; c < 24; ++c) {
        expect(out_shuf[c] >= offsets[c] && out_shuf[c] < offsets[c] + primes[c], "shuffled row out of bucket");
        if (out_shuf[c] != out_a[c]) ++diffs;
    }
    expect(diffs == 24, "shuffled hash should differ across heads");
}

void test_dequant_sizes() {
    expect(engram_graft_row_bytes(14, 256) == 210, "Q6_K row_bytes == 210");
    expect(engram_graft_row_bytes(20, 256) == 144, "IQ4_NL row_bytes == 144");
    expect(engram_graft_row_bytes(8, 256) == 272, "Q8_0 row_bytes == 272");
    expect(engram_graft_row_bytes(99, 256) == 0, "unknown type returns 0");
}

void cpu_ref_apply(const std::vector<float>& kv, const std::vector<float>& gw, const std::vector<float>& keep,
                   int n_tokens, const EngramGraftArgs& a, std::vector<float>& streams, uint64_t& active_out) {
    const int E = a.n_embd;
    active_out = 0;
    for (int t = 0; t < n_tokens; ++t) {
        for (int s = 0; s < kStreams; ++s) {
            const float sm = a.stream_mask[s];
            if (sm == 0.f || a.alpha == 0.f || keep[(size_t) t] == 0.f) continue;
            const float* x = streams.data() + ((size_t) t * kStreams + s) * E;
            const float* k = kv.data() + ((size_t) t * (kStreams + 1) + s) * E;
            const float* v = kv.data() + ((size_t) t * (kStreams + 1) + kStreams) * E;
            const float* g = gw.data() + (size_t) s * E;
            double xx = 0.0, kk = 0.0, xkg = 0.0;
            for (int i = 0; i < E; ++i) {
                xx += (double) x[i] * x[i];
                kk += (double) k[i] * k[i];
                xkg += (double) x[i] * k[i] * g[i];
            }
            const double rx = 1.0 / std::sqrt(xx / E + a.rms_eps);
            const double rk = 1.0 / std::sqrt(kk / E + a.rms_eps);
            const double dot = xkg * rx * rk / std::sqrt((double) E);
            const double mag = std::sqrt(std::max(std::abs(dot), 1e-6));
            const double signed_mag = dot < 0.0 ? -mag : mag;
            const double raw_gate = 1.0 / (1.0 + std::exp(-signed_mag));
            const double thresh = std::min(1.0, std::max(0.0, raw_gate - (double) a.tau));
            const double eff = thresh * sm * keep[(size_t) t] * a.alpha;
            if (eff == 0.0) continue;
            ++active_out;
            float* xw = streams.data() + ((size_t) t * kStreams + s) * E;
            for (int i = 0; i < E; ++i) xw[i] = (float) ((double) xw[i] + eff * (double) v[i]);
        }
    }
}

void test_cuda_kernel() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return;
    }

    const int E = 3072;
    const int T = 5;
    std::vector<float> h_streams((size_t) T * kStreams * E);
    std::vector<float> h_kv((size_t) T * (kStreams + 1) * E);
    std::vector<float> h_gw((size_t) kStreams * E);
    std::vector<float> h_keep = {1.0f, 0.0f, 1.0f, 1.0f, 1.0f};

    auto fill = [](std::vector<float>& v, uint32_t seed) {
        uint32_t s = seed;
        for (float& x : v) {
            s = s * 1664525u + 1013904223u;
            x = ((float) (int32_t) s / 2147483648.0f) * 0.5f;
        }
    };
    fill(h_streams, 123);
    fill(h_kv, 456);
    fill(h_gw, 789);
    // Token 2: force strong positive alignment on stream 2 so gate > tau clearly fires
    for (int i = 0; i < E; ++i) {
        h_kv[((size_t) 2 * (kStreams + 1) + 2) * E + i] = h_streams[((size_t) 2 * kStreams + 2) * E + i];
        h_gw[(size_t) 2 * E + i] = 2.5f;
    }
    // Token 3: force exact zero dot on all streams (dot == 0 -> sigmoid(+1e-3) ~= 0.50025; streams 0,1 must stay untouched!)
    for (int s = 0; s < kStreams; ++s) {
        std::memset(h_kv.data() + ((size_t) 3 * (kStreams + 1) + s) * E, 0, (size_t) E * sizeof(float));
    }
    // Token 4: force strong negative dot so raw_gate < tau -> silenced to 0
    for (int i = 0; i < E; ++i) {
        h_kv[((size_t) 4 * (kStreams + 1) + 2) * E + i] = -h_streams[((size_t) 4 * kStreams + 2) * E + i];
    }

    float *d_streams = nullptr, *d_kv = nullptr, *d_gw = nullptr, *d_keep = nullptr;
    unsigned long long* d_act = nullptr;
    cudaMalloc(&d_streams, h_streams.size() * sizeof(float));
    cudaMalloc(&d_kv, h_kv.size() * sizeof(float));
    cudaMalloc(&d_gw, h_gw.size() * sizeof(float));
    cudaMalloc(&d_keep, h_keep.size() * sizeof(float));
    cudaMalloc(&d_act, sizeof(unsigned long long));
    cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gw, h_gw.data(), h_gw.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_keep, h_keep.data(), h_keep.size() * sizeof(float), cudaMemcpyHostToDevice);

    // Case A: alpha == 0 -> bit-exact identity
    {
        cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice);
        EngramGraftArgs a;
        a.alpha = 0.0f;
        engram_graft_apply(d_kv, d_gw, d_keep, T, a, d_streams, nullptr, nullptr);
        std::vector<float> got(h_streams.size());
        cudaMemcpy(got.data(), d_streams, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        expect(std::memcmp(got.data(), h_streams.data(), got.size() * sizeof(float)) == 0,
               "alpha=0 must be bit-exact identity");
    }

    // Case B: production M4-Sparse params (alpha=0.80, tau=0.05, smask={0,0,1}) vs FP64 reference
    {
        cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(d_act, 0, sizeof(unsigned long long));
        EngramGraftArgs a;
        a.n_embd = E;
        a.rms_eps = 1e-5f;
        a.alpha = 0.80f;
        a.tau = 0.05f;
        a.stream_mask[0] = 0.f;
        a.stream_mask[1] = 0.f;
        a.stream_mask[2] = 1.f;
        engram_graft_apply(d_kv, d_gw, d_keep, T, a, d_streams, nullptr, d_act);

        std::vector<float> got(h_streams.size());
        unsigned long long got_act = 0;
        cudaMemcpy(got.data(), d_streams, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&got_act, d_act, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

        std::vector<float> ref = h_streams;
        uint64_t ref_act = 0;
        cpu_ref_apply(h_kv, h_gw, h_keep, T, a, ref, ref_act);

        // Streams 0 and 1 must be bit-exact untouched across all tokens (including token 3 where dot == 0!)
        bool s01_exact = true;
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < 2; ++s) {
                const size_t off = ((size_t) t * kStreams + s) * E;
                if (std::memcmp(got.data() + off, h_streams.data() + off, (size_t) E * sizeof(float)) != 0) s01_exact = false;
            }
        }
        expect(s01_exact, "masked streams 0 & 1 must be bit-exact untouched");

        // Token 1 (keep == 0) must be bit-exact untouched on all streams
        expect(std::memcmp(got.data() + (size_t) 1 * kStreams * E, h_streams.data() + (size_t) 1 * kStreams * E,
                           (size_t) kStreams * E * sizeof(float)) == 0,
               "keep=0 token must be bit-exact untouched");

        // Overall numerical parity vs FP64 reference
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i) max_err = std::max(max_err, std::abs((double) got[i] - (double) ref[i]));
        std::printf("engram_graft_apply max_abs_err=%.3e active_gates=%llu (ref=%llu)\n", max_err,
                    (unsigned long long) got_act, (unsigned long long) ref_act);
        expect(max_err < 1e-5, "CUDA kernel must match FP64 reference within 1e-5");
        expect(got_act == ref_act && got_act >= 2, "active gate count mismatch");
    }

    cudaFree(d_act);
    cudaFree(d_keep);
    cudaFree(d_gw);
    cudaFree(d_kv);
    cudaFree(d_streams);
}

}  // namespace

int main() {
    test_hash_and_shuffle();
    test_dequant_sizes();
    test_cuda_kernel();
    if (g_fail) {
        std::fprintf(stderr, "%d test(s) failed\n", g_fail);
        return 1;
    }
    std::printf("mistral5_engram_graft_test: OK\n");
    return 0;
}
