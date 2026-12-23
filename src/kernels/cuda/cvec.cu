// src/kernels/cuda/cvec.cu - shared multi-direction control-vector CUDA kernels (FP32, BF16, qwen4exp fused write)
// and opt-in residual-activation tap kernels for runtime refusal-direction extraction.
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/cvec.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

namespace basalt::kernels {

bool g_cvec_tap_active = false;

namespace {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int MAXK = 24;      // register-cached fast path up to n_embd = 6144 (covers all shipped Basalt models)
constexpr int MAX_FAST_DIR = 8;

Cvec g_cvec;                  // description; device pointers belong to the uploading device
bool g_on_host = false;
constexpr int kDevices = 64;
struct DevTables {
    float* dir = nullptr;
    float* s = nullptr;
    int* on = nullptr;
};
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_s_host;

struct TapDevBuf {
    float* out = nullptr;
    int32_t* pos = nullptr;
    size_t out_floats = 0;
    size_t pos_cap = 0;
};
TapDevBuf g_tap_dev[kDevices];
CvecTapState g_tap;

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}

bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.dir != nullptr) return true;
    const int flag = g_on_host ? 1 : 0;
    if (cudaMalloc(&t.dir, g_dir_host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.s, g_s_host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.on, sizeof(int)) != cudaSuccess ||
        basalt::core::device_copy(t.dir, g_dir_host.data(), g_dir_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        basalt::core::device_copy(t.s, g_s_host.data(), g_s_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        basalt::core::device_copy(t.on, &flag, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (t.dir != nullptr) cudaFree(t.dir);
        if (t.s != nullptr) cudaFree(t.s);
        if (t.on != nullptr) cudaFree(t.on);
        err = "control vector: device allocation failed";
        t = DevTables{};
        return false;
    }
    return true;
}

// qwen4exp's fused hyper-connection read gate (fused_gr.cu), bitwise identical
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float block_sum(float val, float* smem) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) val += __shfl_xor_sync(0xffffffffu, val, o);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = val;
    __syncthreads();
    if (threadIdx.x < 32) {
        float p = threadIdx.x < WARPS ? smem[threadIdx.x] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
        if (threadIdx.x == 0) smem[0] = p;
    }
    __syncthreads();
    return smem[0];
}

// Single-pass register-cached FP32 kernel: handles n <= 6144 and n_dir <= 8 in one read + one write of R.
// Also supports qwen4exp's folded FFN residual write (write != 0).
__global__ void cvec_f32_fast_kernel(float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                                     const int* __restrict__ on, int mode, int64_t layer, int n, int n_dir, int hc,
                                     int64_t r_ld, const float* __restrict__ bo, int64_t bo_ld,
                                     const float* __restrict__ inj, int64_t inj_ld, int write) {
    const int64_t t = blockIdx.x;
    const int c = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float s = s_l[layer];
    const bool steer = *on != 0 && s != 0.0f;
    if (!steer && !write) return;
    const float* vbase = dir + (layer * (int64_t) n_dir) * (int64_t) n;
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;

    float x[MAXK];
    float dot[MAX_FAST_DIR];
#pragma unroll
    for (int j = 0; j < MAX_FAST_DIR; ++j) dot[j] = 0.0f;

    const bool do_proj = steer && mode != kCvecModeAdd;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = r[d];
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if (do_proj) {
                for (int j = 0; j < n_dir; ++j) {
                    dot[j] = fmaf(xv, vbase[(int64_t) j * n + d], dot[j]);
                }
            }
        }
    }

    __shared__ float smem[WARPS];
    if (do_proj) {
        for (int j = 0; j < n_dir; ++j) {
            float sum = block_sum(dot[j], smem);
            if (mode == kCvecModeProjectPos && sum < 0.0f) sum = 0.0f;
            dot[j] = sum * s;
        }
    }

#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = x[k];
            if (steer) {
                if (mode == kCvecModeAdd) {
                    xv += vbase[d];
                } else {
                    for (int j = 0; j < n_dir; ++j) {
                        xv = fmaf(-dot[j], vbase[(int64_t) j * n + d], xv);
                    }
                }
            }
            r[d] = xv;
        }
    }
}

// General fallback FP32 kernel for arbitrary n_embd or n_dir > MAX_FAST_DIR.
__global__ void cvec_f32_gen_kernel(float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                                    const int* __restrict__ on, int mode, int64_t layer, int n, int n_dir, int hc,
                                    int64_t r_ld, const float* __restrict__ bo, int64_t bo_ld,
                                    const float* __restrict__ inj, int64_t inj_ld, int write) {
    const int64_t t = blockIdx.x;
    const int c = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float s = s_l[layer];
    const bool steer = *on != 0 && s != 0.0f;
    if (!steer && !write) return;
    if (write) {
        const float w = 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc);
        const float* b = bo + t * bo_ld;
        for (int d = threadIdx.x; d < n; d += THREADS) r[d] = fmaf(b[d], w, r[d]);
        __syncthreads();
    }
    if (!steer) return;
    const float* vbase = dir + (layer * (int64_t) n_dir) * (int64_t) n;
    if (mode == kCvecModeAdd) {
        for (int d = threadIdx.x; d < n; d += THREADS) r[d] += vbase[d];
        return;
    }
    // Basis columns are orthonormal (D^T D = I), so sequential projection along each column equals simultaneous projection.
    __shared__ float smem[WARPS];
    for (int j = 0; j < n_dir; ++j) {
        const float* vj = vbase + (int64_t) j * n;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < n; d += THREADS) dot = fmaf(r[d], vj[d], dot);
        float sum = block_sum(dot, smem);
        if (mode == kCvecModeProjectPos && sum < 0.0f) sum = 0.0f;
        const float coeff = sum * s;
        if (coeff != 0.0f) {
            for (int d = threadIdx.x; d < n; d += THREADS) r[d] = fmaf(-coeff, vj[d], r[d]);
            __syncthreads();
        }
    }
}

// Single-pass register-cached BF16 kernel (for basalt::dense / qwen35 / qwen35moe).
__global__ void cvec_bf16_fast_kernel(uint16_t* __restrict__ R, const float* __restrict__ dir,
                                      const float* __restrict__ s_l, const int* __restrict__ on, int mode,
                                      int64_t layer, int n, int n_dir, int64_t r_ld) {
    const int64_t t = blockIdx.x;
    uint16_t* r = R + t * r_ld;
    const float s = s_l[layer];
    if (*on == 0 || s == 0.0f) return;
    const float* vbase = dir + (layer * (int64_t) n_dir) * (int64_t) n;

    float x[MAXK];
    float dot[MAX_FAST_DIR];
#pragma unroll
    for (int j = 0; j < MAX_FAST_DIR; ++j) dot[j] = 0.0f;

    const bool do_proj = mode != kCvecModeAdd;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            const float xv = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(r)[d]);
            x[k] = xv;
            if (do_proj) {
                for (int j = 0; j < n_dir; ++j) {
                    dot[j] = fmaf(xv, vbase[(int64_t) j * n + d], dot[j]);
                }
            }
        }
    }

    __shared__ float smem[WARPS];
    if (do_proj) {
        for (int j = 0; j < n_dir; ++j) {
            float sum = block_sum(dot[j], smem);
            if (mode == kCvecModeProjectPos && sum < 0.0f) sum = 0.0f;
            dot[j] = sum * s;
        }
    }

#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = x[k];
            if (mode == kCvecModeAdd) {
                xv += vbase[d];
            } else {
                for (int j = 0; j < n_dir; ++j) {
                    xv = fmaf(-dot[j], vbase[(int64_t) j * n + d], xv);
                }
            }
            reinterpret_cast<__nv_bfloat16*>(r)[d] = __float2bfloat16(xv);
        }
    }
}

__global__ void cvec_bf16_gen_kernel(uint16_t* __restrict__ R, const float* __restrict__ dir,
                                     const float* __restrict__ s_l, const int* __restrict__ on, int mode,
                                     int64_t layer, int n, int n_dir, int64_t r_ld) {
    const int64_t t = blockIdx.x;
    __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(R + t * r_ld);
    const float s = s_l[layer];
    if (*on == 0 || s == 0.0f) return;
    const float* vbase = dir + (layer * (int64_t) n_dir) * (int64_t) n;
    if (mode == kCvecModeAdd) {
        for (int d = threadIdx.x; d < n; d += THREADS) {
            r[d] = __float2bfloat16(__bfloat162float(r[d]) + vbase[d]);
        }
        return;
    }
    __shared__ float smem[WARPS];
    for (int j = 0; j < n_dir; ++j) {
        const float* vj = vbase + (int64_t) j * n;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < n; d += THREADS) dot = fmaf(__bfloat162float(r[d]), vj[d], dot);
        float sum = block_sum(dot, smem);
        if (mode == kCvecModeProjectPos && sum < 0.0f) sum = 0.0f;
        const float coeff = sum * s;
        if (coeff != 0.0f) {
            for (int d = threadIdx.x; d < n; d += THREADS) {
                r[d] = __float2bfloat16(fmaf(-coeff, vj[d], __bfloat162float(r[d])));
            }
            __syncthreads();
        }
    }
}

// ---- Tap gather kernels ----

__global__ void tap_gather_f32_kernel(const float* __restrict__ R, const int32_t* __restrict__ local_idx,
                                      int n_hits, int n, int hc, int64_t r_ld, const float* __restrict__ bo,
                                      int64_t bo_ld, const float* __restrict__ inj, int64_t inj_ld, int write,
                                      float* __restrict__ out) {
    const int hi = blockIdx.x;
    if (hi >= n_hits) return;
    const int64_t t = local_idx[hi];
    const float inv_hc = 1.0f / (float) hc;
    float* dst = out + (int64_t) hi * n;
    for (int d = threadIdx.x; d < n; d += THREADS) {
        float acc = 0.0f;
        const float bd = write ? bo[t * bo_ld + d] : 0.0f;
        for (int c = 0; c < hc; ++c) {
            float v = R[t * r_ld + (int64_t) c * n + d];
            if (write) {
                const float w = 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc);
                v = fmaf(bd, w, v);
            }
            acc += v;
        }
        dst[d] = acc * inv_hc;
    }
}

__global__ void tap_gather_bf16_kernel(const uint16_t* __restrict__ R, const int32_t* __restrict__ local_idx,
                                       int n_hits, int n, int64_t r_ld, float* __restrict__ out) {
    const int hi = blockIdx.x;
    if (hi >= n_hits) return;
    const int64_t t = local_idx[hi];
    const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(R + t * r_ld);
    float* dst = out + (int64_t) hi * n;
    for (int d = threadIdx.x; d < n; d += THREADS) {
        dst[d] = __bfloat162float(src[d]);
    }
}

bool ensure_tap_dev(TapDevBuf& tb, size_t n_hits, size_t n_embd) {
    const size_t need_out = n_hits * n_embd;
    if (tb.out_floats < need_out) {
        if (tb.out) cudaFree(tb.out);
        tb.out = nullptr;
        tb.out_floats = 0;
        if (cudaMalloc(&tb.out, need_out * sizeof(float)) != cudaSuccess) return false;
        tb.out_floats = need_out;
    }
    if (tb.pos_cap < n_hits) {
        if (tb.pos) cudaFree(tb.pos);
        tb.pos = nullptr;
        tb.pos_cap = 0;
        if (cudaMalloc(&tb.pos, n_hits * sizeof(int32_t)) != cudaSuccess) return false;
        tb.pos_cap = n_hits;
    }
    return true;
}

void tap_collect_hits(int64_t layer, int64_t p0, int64_t T, std::vector<int32_t>& hit_slots,
                      std::vector<int32_t>& hit_local) {
    hit_slots.clear();
    hit_local.clear();
    if (!g_tap.active || layer < 0 || layer >= g_tap.n_layers || T <= 0) return;
    const size_t n_pos = g_tap.positions.size();
    for (size_t pi = 0; pi < n_pos; ++pi) {
        const int64_t want = g_tap.positions[pi];
        if (want < p0 || want >= p0 + T) continue;
        const size_t flag_idx = (size_t) layer * n_pos + pi;
        if (g_tap.seen_pos[flag_idx]) continue;
        hit_slots.push_back((int32_t) pi);
        hit_local.push_back((int32_t) (want - p0));
    }
}

void tap_finish_copy(int64_t layer, const std::vector<int32_t>& hit_slots, const TapDevBuf& tb, void* stream) {
    const size_t n_hits = hit_slots.size();
    const size_t n_embd = (size_t) g_tap.n_embd;
    const size_t n_pos = g_tap.positions.size();
    std::vector<float> tmp(n_hits * n_embd);
    if (cudaMemcpyAsync(tmp.data(), tb.out, tmp.size() * sizeof(float), cudaMemcpyDeviceToHost, (cudaStream_t) stream) !=
            cudaSuccess ||
        cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) {
        throw std::runtime_error("cvec_tap: device-to-host copy failed");
    }
    for (size_t hi = 0; hi < n_hits; ++hi) {
        const size_t pi = (size_t) hit_slots[hi];
        float* dst = g_tap.acts.data() + ((size_t) layer * n_pos + pi) * n_embd;
        std::copy(tmp.begin() + (ptrdiff_t) (hi * n_embd), tmp.begin() + (ptrdiff_t) ((hi + 1) * n_embd), dst);
        g_tap.seen_pos[(size_t) layer * n_pos + pi] = 1;
    }
    if (!g_tap.seen_layer[(size_t) layer]) {
        g_tap.seen_layer[(size_t) layer] = 1;
        if (g_tap.record_order) g_tap.visit_order.push_back((int32_t) layer);
    }
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

void cvec_clear() {
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].dir == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaFree(g_dev[d].dir);
        cudaFree(g_dev[d].s);
        cudaFree(g_dev[d].on);
        g_dev[d] = DevTables{};
    }
    cudaSetDevice(prev);
    g_cvec = Cvec{};
    g_dir_host.clear();
    g_s_host.clear();
    g_on_host = false;
}

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int n_dir, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1) {
        err = "control vector: unsupported n_embd";
        return false;
    }
    if (n_dir < 1) {
        err = "control vector: n_dir must be >= 1";
        return false;
    }
    if (s.empty() || dir.size() != s.size() * (size_t) n_dir * (size_t) n_embd) {
        err = "control vector: bad table sizes";
        return false;
    }
    cvec_clear();
    g_dir_host = dir;
    g_s_host = s;
    g_on_host = true;
    if (!upload_here(err)) {
        g_dir_host.clear();
        g_s_host.clear();
        g_on_host = false;
        return false;
    }
    const DevTables& t = g_dev[cur_device()];
    g_cvec.dir = t.dir;
    g_cvec.s = t.s;
    g_cvec.on = t.on;
    g_cvec.mode = mode;
    g_cvec.first = first;
    g_cvec.last = last;
    g_cvec.n_dir = n_dir;
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc > 0 ? hc : 1;
    g_cvec.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) g_cvec.steered[l] = s[l] != 0.0f;
    g_cvec.identity = cvec_identity(dir, s, mode, first, last, n_embd, hc);
    return true;
}

bool cvec_replicate(std::string& err) { return !g_cvec.loaded() || upload_here(err); }

bool cvec_replicate_devices(const std::vector<int>& devices, std::string& err) {
    if (!g_cvec.loaded()) return true;
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (int d : devices) {
        if (d < 0 || d >= kDevices) continue;
        if (cudaSetDevice(d) != cudaSuccess || !upload_here(err)) {
            ok = false;
            break;
        }
    }
    cudaSetDevice(prev);
    return ok;
}

void cvec_set_enabled(bool on) {
    if (!g_cvec.loaded() || on == g_on_host) return;
    int prev = 0;
    cudaGetDevice(&prev);
    const int v = on ? 1 : 0;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].on == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        basalt::core::device_copy(g_dev[d].on, &v, sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_on_host = on;
}

bool cvec_enabled() { return g_cvec.loaded() && g_on_host; }

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    const dim3 grid((unsigned) T, (unsigned) g_cvec.hc);
    if (g_cvec.n_embd <= (int64_t) THREADS * MAXK && g_cvec.n_dir <= MAX_FAST_DIR) {
        cvec_f32_fast_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(
            R, t.dir, t.s, t.on, g_cvec.mode, layer, (int) g_cvec.n_embd, g_cvec.n_dir, (int) g_cvec.hc, r_ld, bo,
            bo_ld, inj, inj_ld, write ? 1 : 0);
    } else {
        cvec_f32_gen_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(
            R, t.dir, t.s, t.on, g_cvec.mode, layer, (int) g_cvec.n_embd, g_cvec.n_dir, (int) g_cvec.hc, r_ld, bo,
            bo_ld, inj, inj_ld, write ? 1 : 0);
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_apply: launch failed");
}

void cvec_apply_f32(float* R, int64_t layer, int64_t T, int64_t r_ld, int64_t hc, void* stream) {
    if (!g_cvec.loaded() || T < 1 || !g_cvec.covers(layer)) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply_f32: the control vector is not on this device (cvec_replicate)");
    const int use_hc = hc > 0 ? (int) hc : 1;
    const dim3 grid((unsigned) T, (unsigned) use_hc);
    if (g_cvec.n_embd <= (int64_t) THREADS * MAXK && g_cvec.n_dir <= MAX_FAST_DIR) {
        cvec_f32_fast_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(
            R, t.dir, t.s, t.on, g_cvec.mode, layer, (int) g_cvec.n_embd, g_cvec.n_dir, use_hc, r_ld, nullptr, 0,
            nullptr, 0, 0);
    } else {
        cvec_f32_gen_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(
            R, t.dir, t.s, t.on, g_cvec.mode, layer, (int) g_cvec.n_embd, g_cvec.n_dir, use_hc, r_ld, nullptr, 0,
            nullptr, 0, 0);
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_apply_f32: launch failed");
}

void cvec_apply_bf16(uint16_t* R, int64_t layer, int64_t T, int64_t r_ld, void* stream) {
    if (!g_cvec.loaded() || T < 1 || !g_cvec.covers(layer)) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply_bf16: the control vector is not on this device (cvec_replicate)");
    const dim3 grid((unsigned) T, 1u);
    if (g_cvec.n_embd <= (int64_t) THREADS * MAXK && g_cvec.n_dir <= MAX_FAST_DIR) {
        cvec_bf16_fast_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(
            R, t.dir, t.s, t.on, g_cvec.mode, layer, (int) g_cvec.n_embd, g_cvec.n_dir, r_ld);
    } else {
        cvec_bf16_gen_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(
            R, t.dir, t.s, t.on, g_cvec.mode, layer, (int) g_cvec.n_embd, g_cvec.n_dir, r_ld);
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_apply_bf16: launch failed");
}

// ---- Universal residual tap ----

void cvec_tap_begin(int32_t n_layers, int32_t n_embd, const std::vector<int32_t>& positions, bool record_order) {
    g_tap.active = true;
    g_tap.record_order = record_order;
    g_tap.n_layers = n_layers;
    g_tap.n_embd = n_embd;
    g_tap.positions = positions;
    g_tap.acts.assign((size_t) n_layers * positions.size() * (size_t) n_embd, 0.0f);
    g_tap.seen_pos.assign((size_t) n_layers * positions.size(), 0);
    g_tap.seen_layer.assign((size_t) n_layers, 0);
    if (record_order) g_tap.visit_order.clear();
    g_cvec_tap_active = true;
}

const CvecTapState& cvec_tap_state() { return g_tap; }

void cvec_tap_end() {
    g_cvec_tap_active = false;
    g_tap.active = false;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_tap_dev[d].out == nullptr && g_tap_dev[d].pos == nullptr) continue;
        cudaSetDevice(d);
        if (g_tap_dev[d].out) cudaFree(g_tap_dev[d].out);
        if (g_tap_dev[d].pos) cudaFree(g_tap_dev[d].pos);
        g_tap_dev[d] = TapDevBuf{};
    }
    cudaSetDevice(prev);
}

void cvec_tap_record_f32(const float* R, int64_t layer, int64_t p0, int64_t T, int64_t r_ld, int64_t hc, void* stream) {
    cvec_tap_record_qwen4_fused(R, layer, p0, T, r_ld, hc, nullptr, 0, nullptr, 0, false, stream);
}

void cvec_tap_record_qwen4_fused(const float* R, int64_t layer, int64_t p0, int64_t T, int64_t r_ld, int64_t hc,
                                 const float* bo, int64_t bo_ld, const float* inj, int64_t inj_ld, bool write,
                                 void* stream) {
    if (!g_cvec_tap_active) return;
    std::vector<int32_t> hit_slots, hit_local;
    tap_collect_hits(layer, p0, T, hit_slots, hit_local);
    if (hit_slots.empty()) return;
    TapDevBuf& tb = g_tap_dev[cur_device()];
    if (!ensure_tap_dev(tb, hit_slots.size(), (size_t) g_tap.n_embd)) {
        throw std::runtime_error("cvec_tap: device scratch allocation failed");
    }
    if (cudaMemcpyAsync(tb.pos, hit_local.data(), hit_local.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                        (cudaStream_t) stream) != cudaSuccess) {
        throw std::runtime_error("cvec_tap: failed to upload hit indices");
    }
    const int use_hc = hc > 0 ? (int) hc : 1;
    tap_gather_f32_kernel<<<(unsigned) hit_slots.size(), THREADS, 0, (cudaStream_t) stream>>>(
        R, tb.pos, (int) hit_slots.size(), g_tap.n_embd, use_hc, r_ld, bo, bo_ld, inj, inj_ld, write ? 1 : 0, tb.out);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_tap: gather f32 launch failed");
    tap_finish_copy(layer, hit_slots, tb, stream);
}

void cvec_tap_record_bf16(const uint16_t* R, int64_t layer, int64_t p0, int64_t T, int64_t r_ld, void* stream) {
    if (!g_cvec_tap_active) return;
    std::vector<int32_t> hit_slots, hit_local;
    tap_collect_hits(layer, p0, T, hit_slots, hit_local);
    if (hit_slots.empty()) return;
    TapDevBuf& tb = g_tap_dev[cur_device()];
    if (!ensure_tap_dev(tb, hit_slots.size(), (size_t) g_tap.n_embd)) {
        throw std::runtime_error("cvec_tap: device scratch allocation failed");
    }
    if (cudaMemcpyAsync(tb.pos, hit_local.data(), hit_local.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                        (cudaStream_t) stream) != cudaSuccess) {
        throw std::runtime_error("cvec_tap: failed to upload hit indices");
    }
    tap_gather_bf16_kernel<<<(unsigned) hit_slots.size(), THREADS, 0, (cudaStream_t) stream>>>(
        R, tb.pos, (int) hit_slots.size(), g_tap.n_embd, r_ld, tb.out);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_tap: gather bf16 launch failed");
    tap_finish_copy(layer, hit_slots, tb, stream);
}

}  // namespace basalt::kernels
