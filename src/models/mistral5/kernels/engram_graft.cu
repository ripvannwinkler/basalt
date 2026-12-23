// src/models/mistral5/kernels/engram_graft.cu - cross-model Engram graft injection into Mistral 5's 3-stream residual.
//
// For each (token t, stream s):
//   rx = rsqrt(mean(x^2) + rms_eps), rk = rsqrt(mean(k^2) + rms_eps)
//   dot = (sum_i x_i * k_i * gate_w[s,i]) * rx * rk / sqrt(n_embd)
//   g   = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
//   eff = clamp(g - tau, 0, 1) * stream_mask[s] * keep[t] * alpha
//   x  += eff * val
//
// Streams with stream_mask[s] == 0 or alpha == 0 return before touching `streams`, guaranteeing bit-exact identity.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) r += red[i];
    __syncthreads();
    return r;
}

__global__ void engram_graft_kernel(const float* __restrict__ kv, const float* __restrict__ gate_w,
                                    const float* __restrict__ keep, int n_embd, float rms_eps, float alpha, float tau,
                                    float sm0, float sm1, float sm2, float* __restrict__ streams,
                                    unsigned long long* __restrict__ active_count) {
    const int t = blockIdx.x / kStreams;
    const int s = blockIdx.x % kStreams;
    const float sm = s == 0 ? sm0 : (s == 1 ? sm1 : sm2);
    if (sm == 0.f || alpha == 0.f) return;

    const float kp = keep ? keep[t] : 1.f;
    if (kp == 0.f) return;

    __shared__ float red[kThreads / 32];
    const float* kvt = kv + (size_t) t * (kStreams + 1) * n_embd;
    const float* key = kvt + (size_t) s * n_embd;
    const float* val = kvt + (size_t) kStreams * n_embd;
    const float* gw = gate_w + (size_t) s * n_embd;
    float* x = streams + ((size_t) t * kStreams + s) * n_embd;

    const int n4 = n_embd >> 2;
    float xx = 0.f, kk = 0.f, xkg = 0.f;
    for (int i = threadIdx.x; i < n4; i += kThreads) {
        const float4 a = reinterpret_cast<const float4*>(x)[i];
        const float4 b = reinterpret_cast<const float4*>(key)[i];
        const float4 g = reinterpret_cast<const float4*>(gw)[i];
        xx = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, xx))));
        kk = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, kk))));
        xkg = fmaf(a.x * b.x, g.x, fmaf(a.y * b.y, g.y, fmaf(a.z * b.z, g.z, fmaf(a.w * b.w, g.w, xkg))));
    }
    xx = block_sum(xx, red);
    kk = block_sum(kk, red);
    xkg = block_sum(xkg, red);

    const float rx = rsqrtf(xx / (float) n_embd + rms_eps);
    const float rk = rsqrtf(kk / (float) n_embd + rms_eps);
    const float dot = xkg * rx * rk * rsqrtf((float) n_embd);
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float raw_gate = 1.f / (1.f + expf(-copysignf(mag, dot)));
    const float thresh = fminf(1.f, fmaxf(0.f, raw_gate - tau));
    const float eff = thresh * sm * kp * alpha;
    if (eff == 0.f) return;

    if (active_count && threadIdx.x == 0) atomicAdd(active_count, 1ULL);
    for (int i = threadIdx.x; i < n4; i += kThreads) {
        float4 a = reinterpret_cast<const float4*>(x)[i];
        const float4 v = reinterpret_cast<const float4*>(val)[i];
        a.x = fmaf(v.x, eff, a.x);
        a.y = fmaf(v.y, eff, a.y);
        a.z = fmaf(v.z, eff, a.z);
        a.w = fmaf(v.w, eff, a.w);
        reinterpret_cast<float4*>(x)[i] = a;
    }
}

}  // namespace

void engram_graft_apply(const float* kv, const float* gate_w, const float* keep, int n_tokens,
                        const EngramGraftArgs& a, float* streams, void* stream,
                        unsigned long long* active_count) {
    if (n_tokens <= 0) return;
    if (a.n_embd <= 0 || (a.n_embd % 4) != 0) throw std::invalid_argument("mistral5 engram_graft_apply: n_embd");
    if (a.alpha == 0.f) return;
    if (a.stream_mask[0] == 0.f && a.stream_mask[1] == 0.f && a.stream_mask[2] == 0.f) return;
    engram_graft_kernel<<<n_tokens * kStreams, kThreads, 0, (cudaStream_t) stream>>>(
        kv, gate_w, keep, a.n_embd, a.rms_eps, a.alpha, a.tau, a.stream_mask[0], a.stream_mask[1], a.stream_mask[2],
        streams, active_count);
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace basalt::models::mistral5
