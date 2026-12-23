// src/models/mistral5/vision.cpp - Mistral 5 image input: the release's preprocessing (mistral_common's image encoder)
// and the image encoder on the card, its products on cuBLAS (BF16 in, fp32 out), its weights streamed a layer at a time
// from page-locked RAM.
#include "models/mistral5/vision.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/pack.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace basalt::models::mistral5 {

namespace {

constexpr int kTypeF32 = 0, kTypeBF16 = 30;
constexpr int kCell = 28;                 // pixels a merged cell spans (14-pixel patches, 2x2)
constexpr int kQueryBlock = 256;          // the attention's query rows a pass
constexpr uint64_t kCublasWorkspace = 32ull << 20;
constexpr uint64_t kIoChunk = 4ull << 20;   // 4 MiB aligned bounce chunk for unbuffered disk reads
constexpr uint64_t kCacheHeadroom = 1ull << 30;   // keep at least 1 GiB above ram_reserve before caching whole encoder in RAM
// mistral_common's DATASET_MEAN and DATASET_STD
constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

uint64_t align(uint64_t v) { return (v + 255) & ~255ull; }

// cv2's cubic weights (a = -0.75), in float as cv2 computes them for float pictures
void cubic_weights(float x, float w[4]) {
    const float A = -0.75f;
    w[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    w[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    w[3] = 1.f - w[0] - w[1] - w[2];
}

struct Taps {
    std::vector<int> at;      // 4 source indices an output index, clamped (cv2's replicated border)
    std::vector<float> w;     // their weights
};

Taps taps(int src, int dst) {
    Taps t;
    t.at.resize((size_t) dst * 4);
    t.w.resize((size_t) dst * 4);
    const double scale = (double) src / (double) dst;
    for (int d = 0; d < dst; ++d) {
        float f = (float) ((d + 0.5) * scale - 0.5);
        const int s = (int) std::floor(f);
        f -= (float) s;
        cubic_weights(f, &t.w[(size_t) d * 4]);
        for (int k = 0; k < 4; ++k) t.at[(size_t) d * 4 + k] = std::clamp(s - 1 + k, 0, src - 1);
    }
    return t;
}

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

bool blas_ok(cublasStatus_t s, const char* what, std::string& err) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    err = std::string(what) + ": cuBLAS status " + std::to_string((int) s);
    return false;
}

}  // namespace

ImagePlan plan_image(int w, int h, int image_size) {
    double fw = w, fh = h;
    const double ratio = std::max(fh / image_size, fw / image_size);
    if (ratio > 1) {   // Python's round: half to even
        fw = std::max(std::nearbyint(fw / ratio), 1.0);
        fh = std::max(std::nearbyint(fh / ratio), 1.0);
    }
    ImagePlan p;
    p.cols = ((int) fw - 1) / kCell + 1;
    p.rows = ((int) fh - 1) / kCell + 1;
    return p;
}

void preprocess(const vision::Image& src, const ImagePlan& p, std::vector<float>& planar) {
    const int W = p.w(), H = p.h(), sw = src.w, sh = src.h;
    planar.assign((size_t) 3 * W * H, 0.f);
    std::vector<float> rows((size_t) sh * W * 3);   // the picture resized across, every source row
    if (W == sw && H == sh) {   // cv2 copies a picture already at its size
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = (float) src.rgb[i];
    } else {
        const Taps tx = taps(sw, W);
        for (int y = 0; y < sh; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) {
                    const size_t b = (size_t) x * 4;
                    float v = 0.f;
                    for (int k = 0; k < 4; ++k) v += (float) src.rgb[((size_t) y * sw + tx.at[b + k]) * 3 + c] * tx.w[b + k];
                    rows[((size_t) y * W + x) * 3 + c] = v;
                }
    }
    const Taps ty = taps(sh, H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c) {
                float v = 0.f;
                if (H == sh && W == sw) {
                    v = rows[((size_t) y * W + x) * 3 + c];
                } else {   // cv2 resizes both ways once either side changes
                    const size_t b = (size_t) y * 4;
                    for (int k = 0; k < 4; ++k) v += rows[((size_t) ty.at[b + k] * W + x) * 3 + c] * ty.w[b + k];
                }
                float n = v / 255.f;
                n -= kMean[c];
                n /= kStd[c];
                planar[((size_t) c * H + y) * W + x] = n;
            }
}

// ---- the encoder

struct LayerSlices {
    uint64_t qkv = 0, out = 0, gate_up = 0, down = 0, attn_norm = 0, ffn_norm = 0, bytes = 0;
};

struct DiskSlice {
    uint64_t file_off = 0;
    uint64_t bytes = 0;
    uint64_t dst_off = 0;
    bool widen_bf16 = false;
};

struct ImageEncoder::Impl {
    int W = 0, F = 0, heads = 0, hd = 0, patch = 0, image = 0, layers = 0, E = 0;
    float theta = 1e4f, eps = 1e-5f, text_eps = 1e-5f;
    LayerSlices ls;
    // the global tensors' offsets in `globals`
    uint64_t g_patch = 0, g_ln_pre = 0, g_pre_proj = 0, g_merger = 0, g_ad_in = 0, g_ad_out = 0, g_bytes = 0;
    uint8_t* host = nullptr;         // --vision-io ram: page-locked globals + all layers
    uint8_t* cache_host = nullptr;   // --vision-io disk: temporary pageable cache when headroom allows (freed on TTL/pressure)
    bool disk_io = false;
    bool allow_cache = false;
    int fd = -1;                     // borrowed from Mistral5Model (stays open for its lifetime)
    int unbuf_fd = -1;               // OS-cache-bypassing descriptor, owned by Impl
    std::vector<DiskSlice> global_slices;
    std::vector<std::vector<DiskSlice>> layer_slices;
    uint64_t host_bytes = 0;

    void release_cache() {
        if (cache_host) {
            std::free(cache_host);
            cache_host = nullptr;
        }
    }
    ~Impl() {
        release_cache();
        if (host) cudaFreeHost(host);
        if (unbuf_fd >= 0) platform::close_fd(unbuf_fd);
    }
    int max_patches() const {
        const int side = (image - 1) / kCell + 1;
        return side * side * 4;
    }
    // the work buffers of n patches, carved in order
    struct Region {
        float* x;
        uint16_t *h, *q, *k, *v;
        uint8_t* big;
        uint64_t big_bytes;
        uint8_t* globals;
        uint8_t* layer[2];
        void* ws;
        uint64_t bytes;
    };
    Region carve(uint8_t* base, int n) const {
        Region r{};
        uint64_t o = 0;
        auto take = [&](uint64_t b) {
            uint8_t* p = base ? base + o : nullptr;
            o += align(b);
            return p;
        };
        r.x = (float*) take((uint64_t) n * W * 4);
        r.h = (uint16_t*) take((uint64_t) n * W * 2);
        r.q = (uint16_t*) take((uint64_t) n * W * 2);
        r.k = (uint16_t*) take((uint64_t) n * W * 2);
        r.v = (uint16_t*) take((uint64_t) n * W * 2);
        r.big_bytes = std::max<uint64_t>((uint64_t) n * 3 * W * 4, (uint64_t) heads * std::min(n, kQueryBlock) * n * 6);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * 3 * patch * patch * 4 * 2);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * (E + 1024) * 4);
        r.big = take(r.big_bytes);
        r.globals = take(g_bytes);
        r.layer[0] = take(ls.bytes);
        r.layer[1] = take(ls.bytes);
        r.ws = take(kCublasWorkspace);
        r.bytes = o;
        return r;
    }
};

ImageEncoder::ImageEncoder() = default;
ImageEncoder::~ImageEncoder() = default;

uint64_t ImageEncoder::weights_bytes() const { return impl_ ? impl_->host_bytes : 0; }

void ImageEncoder::release_cache() {
    if (impl_) impl_->release_cache();
}

uint64_t ImageEncoder::region_bytes() const { return impl_ ? impl_->carve(nullptr, impl_->max_patches()).bytes : 0; }

uint64_t ImageEncoder::staged_bytes(const Geometry& g) {
    const uint64_t W = (uint64_t) g.v_width, F = (uint64_t) g.v_ff, E = (uint64_t) g.n_embd, pp = 3ull * g.v_patch * g.v_patch;
    // the globals as stage() lays them (the patch embedding widened to fp32), then every layer's slices
    const uint64_t globals = align(W * pp * 2 * 2) + align(W * 4) + align(W * 4) + align(W * W * 4 * 2) + align(E * W * 2) + align(E * E * 2);
    const uint64_t layer = align(3 * W * W * 2) + align(W * W * 2) + align(2 * F * W * 2) + align(W * F * 2) + align(W * 4) + align(W * 4);
    return globals + (uint64_t) g.v_layers * layer;
}

bool ImageEncoder::stage(const Pack& pack, int fd, std::string& err, bool disk_io, bool allow_cache) {
    const Geometry& g = pack.geo;
    auto m = std::make_unique<Impl>();
    m->W = g.v_width;
    m->F = g.v_ff;
    m->heads = g.v_heads;
    m->hd = g.v_width / g.v_heads;
    m->patch = g.v_patch;
    m->image = g.v_image;
    m->layers = g.v_layers;
    m->E = g.n_embd;
    m->theta = g.v_theta;
    m->text_eps = g.rms_eps;
    if (m->patch * g.v_merge != kCell || m->hd % 4) {
        err = "an image encoder of another patch or head size";
        return false;
    }
    const int W = m->W, F = m->F, E = m->E, pp = 3 * m->patch * m->patch;
    struct Want {
        std::string name;
        int type;
        uint64_t bytes;
        uint64_t* at;
    };
    std::vector<Want> globals = {
        {"v.patch_embd", kTypeBF16, (uint64_t) W * pp * 2, &m->g_patch},
        {"v.ln_pre", kTypeF32, (uint64_t) W * 4, &m->g_ln_pre},
        {"v.pre_proj_norm", kTypeF32, (uint64_t) W * 4, &m->g_pre_proj},
        {"v.merger", kTypeBF16, (uint64_t) W * W * 4 * 2, &m->g_merger},
        {"v.adapter_in", kTypeBF16, (uint64_t) E * W * 2, &m->g_ad_in},
        {"v.adapter_out", kTypeBF16, (uint64_t) E * E * 2, &m->g_ad_out},
    };
    // the patch embedding widened to fp32 (the pixels stay fp32), the rest as stored
    uint64_t o = 0;
    for (Want& w : globals) {
        *w.at = o;
        o += align(w.name == "v.patch_embd" ? w.bytes * 2 : w.bytes);
    }
    m->g_bytes = o;
    LayerSlices& ls = m->ls;
    o = 0;
    auto slice = [&](uint64_t b) {
        const uint64_t at = o;
        o += align(b);
        return at;
    };
    ls.qkv = slice((uint64_t) 3 * W * W * 2);
    ls.out = slice((uint64_t) W * W * 2);
    ls.gate_up = slice((uint64_t) 2 * F * W * 2);
    ls.down = slice((uint64_t) W * F * 2);
    ls.attn_norm = slice((uint64_t) W * 4);
    ls.ffn_norm = slice((uint64_t) W * 4);
    ls.bytes = o;
    m->host_bytes = m->g_bytes + (uint64_t) m->layers * ls.bytes;
    if (m->host_bytes != staged_bytes(g)) {
        err = "the encoder's staged size differs from its plan";
        return false;
    }
    m->fd = fd;
    m->disk_io = disk_io;
    m->allow_cache = allow_cache;
    auto record = [&](const std::string& name, int type, uint64_t bytes, uint64_t dst_off, bool widen_bf16,
                      std::vector<DiskSlice>& out_slices) {
        const TensorRef* t = pack.find(name);
        if (!t || t->type != type || t->bytes != bytes) {
            err = name + ": missing or not of the encoder's shape";
            return false;
        }
        out_slices.push_back(DiskSlice{t->offset, bytes, dst_off, widen_bf16});
        return true;
    };
    m->global_slices.reserve(globals.size());
    for (const Want& w : globals) {
        if (!record(w.name, w.type, w.bytes, *w.at, w.name == "v.patch_embd", m->global_slices)) return false;
    }
    m->layer_slices.resize((size_t) m->layers);
    for (int l = 0; l < m->layers; ++l) {
        auto& v = m->layer_slices[(size_t) l];
        v.reserve(6);
        const std::string b = "v.blk." + std::to_string(l) + ".";
        if (!record(b + "attn_qkv", kTypeBF16, (uint64_t) 3 * W * W * 2, ls.qkv, false, v) ||
            !record(b + "attn_out", kTypeBF16, (uint64_t) W * W * 2, ls.out, false, v) ||
            !record(b + "ffn_gate_up", kTypeBF16, (uint64_t) 2 * F * W * 2, ls.gate_up, false, v) ||
            !record(b + "ffn_down", kTypeBF16, (uint64_t) W * F * 2, ls.down, false, v) ||
            !record(b + "attn_norm", kTypeF32, (uint64_t) W * 4, ls.attn_norm, false, v) ||
            !record(b + "ffn_norm", kTypeF32, (uint64_t) W * 4, ls.ffn_norm, false, v))
            return false;
    }
    if (disk_io) {
        m->unbuf_fd = platform::open_unbuffered(fd);
    } else {
        if (!cuda_ok(cudaHostAlloc((void**) &m->host, m->host_bytes, cudaHostAllocPortable), "pinning the encoder's weights", err))
            return false;
        auto fill = [&](const std::vector<DiskSlice>& slices, uint8_t* dst_base) {
            for (const DiskSlice& sl : slices) {
                uint8_t* dst = dst_base + sl.dst_off;
                if (!platform::pread_all(fd, dst, sl.bytes, sl.file_off)) {
                    err = "reading image encoder weights failed";
                    return false;
                }
                if (sl.widen_bf16) {   // widen in place, from the end
                    const uint64_t cnt = sl.bytes / 2;
                    const uint16_t* s = (const uint16_t*) dst;
                    float* d = (float*) dst;
                    for (uint64_t i = cnt; i-- > 0;) {
                        const uint32_t u = (uint32_t) s[i] << 16;
                        std::memcpy(d + i, &u, 4);
                    }
                }
            }
            return true;
        };
        if (!fill(m->global_slices, m->host)) return false;
        for (int l = 0; l < m->layers; ++l)
            if (!fill(m->layer_slices[(size_t) l], m->host + m->g_bytes + (uint64_t) l * ls.bytes)) return false;
    }
    impl_ = std::move(m);
    return true;
}

bool ImageEncoder::encode(const uint8_t* data, size_t bytes, const float* brk, const float* end, std::vector<float>& rows,
                          int& n_rows, int& w, int& h, std::string& err) {
    if (!impl_) {
        err = "no image encoder";
        return false;
    }
    vision::Image img;
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, img, err, vision::kMaxImagePixels, &alpha)) return false;
    if (!alpha.empty()) {   // a transparent picture over white, as PIL's paste with its alpha as the mask
        for (size_t i = 0; i < alpha.size(); ++i)
            for (int c = 0; c < 3; ++c) {
                const int a = alpha[i], s = img.rgb[i * 3 + c];
                const int t = 255 * (255 - a) + s * a + 128;
                img.rgb[i * 3 + c] = (uint8_t) (((t >> 8) + t) >> 8);
            }
    }
    const ImagePlan p = plan_image(img.w, img.h, impl_->image);
    std::vector<float> planar;
    preprocess(img, p, planar);
    std::vector<float> cells;
    if (!run(planar, p, cells, err)) return false;
    const int E = impl_->E;
    w = p.w();
    h = p.h();
    n_rows = p.block_rows();
    rows.resize((size_t) n_rows * E);
    float* o = rows.data();
    for (int y = 0; y < p.rows; ++y) {
        std::memcpy(o, cells.data() + (size_t) y * p.cols * E, (size_t) p.cols * E * 4);
        o += (size_t) p.cols * E;
        std::memcpy(o, y + 1 == p.rows ? end : brk, (size_t) E * 4);
        o += E;
    }
    return true;
}

bool ImageEncoder::run(const std::vector<float>& planar, const ImagePlan& p, std::vector<float>& out, std::string& err) {
    Impl& m = *impl_;
    const int gx = p.cols * 2, gy = p.rows * 2, n = gx * gy, W = m.W, F = m.F, E = m.E, H = m.heads, hd = m.hd;
    const int pp = 3 * m.patch * m.patch, nm = n / 4;
    if (p.cols < 1 || p.rows < 1 || n > m.max_patches() || planar.size() != (size_t) 3 * p.w() * p.h()) {
        err = "a picture outside the encoder's plan";
        return false;
    }
    Impl::Region r = m.carve(nullptr, n);
    uint8_t* base = nullptr;
    uint8_t* h_stage = nullptr;
    bool h_pinned = false;
    std::vector<uint8_t> h_fallback;
    std::vector<uint8_t> io_raw;
    uint8_t* io_buf = nullptr;
    uint8_t* build_cache = nullptr;
    const uint8_t* resident = m.host ? m.host : m.cache_host;
    const bool from_disk = (resident == nullptr);
    const uint64_t slot_bytes = std::max(m.g_bytes, m.ls.bytes);
    const uint64_t stage_bytes = 2 * slot_bytes;
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t ready[2] = {}, freed[2] = {};
    cublasHandle_t blas = nullptr;
    bool ok = cuda_ok(cudaMalloc((void**) &base, r.bytes), "the encoder's buffers", err) &&
              cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream", err) &&
              cuda_ok(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream", err);
    for (int i = 0; ok && i < 2; ++i)
        ok = cuda_ok(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming), "event", err) &&
             cuda_ok(cudaEventCreateWithFlags(&freed[i], cudaEventDisableTiming), "event", err);
    ok = ok && blas_ok(cublasCreate(&blas), "cublasCreate", err);
    if (ok) {
        r = m.carve(base, n);
        cublasSetStream(blas, s);
        cublasSetWorkspace(blas, r.ws, kCublasWorkspace);
        cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH);
    }
    const float one = 1.f, zero = 0.f;
    // Y[rows][out] (+)= X[rows][in] . Wt[out][in]^T; X, Wt of type `in_t`, Y of type `out_t`
    auto linear = [&](const void* X, const void* Wt, void* Y, int rows_, int in, int outn, cudaDataType in_t,
                      cudaDataType out_t, bool accumulate) {
        return ok && blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, outn, rows_, in, &one, Wt, in_t, in, X, in_t, in,
                                          accumulate ? &one : &zero, Y, out_t, outn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                             "an encoder product", err);
    };
    auto read_bytes = [&](uint8_t* dst, uint64_t bytes, uint64_t file_off) -> bool {
        if (m.unbuf_fd >= 0) {
            uint64_t done = 0;
            while (done < bytes) {
                const uint64_t cur_off = file_off + done;
                const uint64_t aligned_off = cur_off & ~4095ull;
                const uint64_t lead = cur_off - aligned_off;
                const uint64_t take = std::min<uint64_t>(bytes - done, kIoChunk);
                const uint64_t want_aligned = (lead + take + 4095ull) & ~4095ull;
                const int64_t got = platform::pread(m.unbuf_fd, io_buf, (size_t) want_aligned, aligned_off);
                if (got < (int64_t) (lead + take))
                    return platform::pread_all(m.fd, dst + done, bytes - done, cur_off);
                std::memcpy(dst + done, io_buf + lead, (size_t) take);
                done += take;
            }
            return true;
        }
        return platform::pread_all(m.fd, dst, bytes, file_off);
    };
    auto read_slices = [&](const std::vector<DiskSlice>& slices, uint8_t* dst_base) -> bool {
        for (const DiskSlice& sl : slices) {
            uint8_t* dst = dst_base + sl.dst_off;
            if (!read_bytes(dst, sl.bytes, sl.file_off)) {
                err = "reading image encoder weights from disk failed";
                return false;
            }
            if (sl.widen_bf16) {
                const uint64_t cnt = sl.bytes / 2;
                const uint16_t* src16 = (const uint16_t*) dst;
                float* dst32 = (float*) dst;
                for (uint64_t i = cnt; i-- > 0;) {
                    const uint32_t u = (uint32_t) src16[i] << 16;
                    std::memcpy(dst32 + i, &u, 4);
                }
            }
        }
        return true;
    };
    uint8_t* h_slot[2] = {nullptr, nullptr};
    auto fetch = [&](int l) {   // layer l into buffer l % 2 on the copy stream, once the layer before it there is done
        if (!ok) return;
        const int b = l & 1;
        if (from_disk) {
            if (l >= 2) {
                ok = ok && cuda_ok(cudaEventSynchronize(ready[b]), "syncing host layer buffer", err);
                if (!ok) return;
            }
            if (!read_slices(m.layer_slices[(size_t) l], h_slot[b])) {
                ok = false;
                return;
            }
            if (l >= 2) cudaStreamWaitEvent(cs, freed[b], 0);
            ok = ok && cuda_ok(cudaMemcpyAsync(r.layer[b], h_slot[b], m.ls.bytes, cudaMemcpyHostToDevice, cs),
                               "streaming a layer", err);
            if (ok) cudaEventRecord(ready[b], cs);
            if (ok && build_cache)
                std::memcpy(build_cache + m.g_bytes + (uint64_t) l * m.ls.bytes, h_slot[b], m.ls.bytes);
        } else {
            const uint8_t* host_layers = resident + m.g_bytes;
            if (l >= 2) cudaStreamWaitEvent(cs, freed[b], 0);
            ok = ok && cuda_ok(cudaMemcpyAsync(r.layer[b], host_layers + (uint64_t) l * m.ls.bytes, m.ls.bytes,
                                               cudaMemcpyHostToDevice, cs), "streaming a layer", err);
            if (ok) cudaEventRecord(ready[b], cs);
        }
    };
    try {
        if (ok) {
            if (from_disk) {
                if (cudaHostAlloc((void**) &h_stage, stage_bytes, cudaHostAllocPortable) == cudaSuccess) {
                    h_pinned = true;
                } else {
                    (void) cudaGetLastError();
                    h_fallback.resize((size_t) stage_bytes);
                    h_stage = h_fallback.data();
                }
                io_raw.resize((size_t) (kIoChunk + 8192 + 4096));
                io_buf = (uint8_t*) (((std::uintptr_t) io_raw.data() + 4095u) & ~(std::uintptr_t) 4095u);
                h_slot[0] = h_stage;
                h_slot[1] = h_stage + slot_bytes;
                if (m.allow_cache) {
                    const uint64_t avail = platform::available_memory();
                    const uint64_t need_avail = m.host_bytes + platform::ram_reserve() + kCacheHeadroom;
                    if (avail >= need_avail) build_cache = (uint8_t*) std::malloc(m.host_bytes);
                }
                if (!read_slices(m.global_slices, h_slot[0])) ok = false;
                if (ok && build_cache) std::memcpy(build_cache, h_slot[0], m.g_bytes);
                ok = ok && cuda_ok(cudaMemcpyAsync(r.globals, h_slot[0], m.g_bytes, cudaMemcpyHostToDevice, s),
                                   "the encoder's weights", err);
                ok = ok && cuda_ok(cudaStreamSynchronize(s), "syncing encoder globals", err);
            } else {
                ok = cuda_ok(cudaMemcpyAsync(r.globals, resident, m.g_bytes, cudaMemcpyHostToDevice, s),
                             "the encoder's weights", err);
            }
            if (ok && m.layers > 0) fetch(0);
            if (ok && m.layers > 1) fetch(1);
            // the patches: planar in the big buffer's second half, its rows in the first
            float* rowsf = (float*) r.big;
            float* pl = rowsf + (size_t) n * pp;
            ok = ok && cuda_ok(cudaMemcpyAsync(pl, planar.data(), planar.size() * 4, cudaMemcpyHostToDevice, s), "the picture", err);
            if (ok) v_patches(pl, gx, gy, m.patch, rowsf, s);
            ok = ok && blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, W, n, pp, &one, r.globals + m.g_patch, CUDA_R_32F, pp,
                                            rowsf, CUDA_R_32F, pp, &zero, pl, CUDA_R_32F, W, CUBLAS_COMPUTE_32F,
                                            CUBLAS_GEMM_DEFAULT),
                               "the patch embedding", err);
            if (ok) kernels::rms_norm_rows(pl, (const float*) (r.globals + m.g_ln_pre), r.x, n, W, m.eps, s);
        }
        for (int l = 0; ok && l < m.layers; ++l) {
            const int b = l & 1;
            cudaStreamWaitEvent(s, ready[b], 0);
            const uint8_t* L = r.layer[b];
            const uint16_t* qkv_w = (const uint16_t*) (L + m.ls.qkv);
            float* qkv = (float*) r.big;
            v_rms_bf16(r.x, (const float*) (L + m.ls.attn_norm), n, W, m.eps, r.h, s);
            if (!linear(r.h, qkv_w, qkv, n, W, 3 * W, CUDA_R_16BF, CUDA_R_32F, false)) break;
            v_qkv_rope(qkv, n, gx, H, hd, m.theta, r.q, r.k, r.v, s);
            // attention a block of queries at a time: scores [H][qb][n] fp32, then probabilities BF16 after them
            for (int q0 = 0; ok && q0 < n; q0 += kQueryBlock) {
                const int qb = std::min(kQueryBlock, n - q0);
                float* sc = (float*) r.big;
                uint16_t* pr = (uint16_t*) (r.big + (uint64_t) H * qb * n * 4);
                const float scale = 1.f / std::sqrt((float) hd);
                ok = blas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, qb, hd, &scale, r.k, CUDA_R_16BF, W,
                                                        hd, r.q + (size_t) q0 * W, CUDA_R_16BF, W, hd, &zero, sc, CUDA_R_32F, n,
                                                        (long long) qb * n, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                             "the encoder's scores", err);
                if (!ok) break;
                v_softmax_bf16(sc, (int64_t) H * qb, n, pr, s);
                ok = blas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, qb, n, &one, r.v, CUDA_R_16BF, W, hd,
                                                        pr, CUDA_R_16BF, n, (long long) qb * n, &zero, r.h + (size_t) q0 * W,
                                                        CUDA_R_16BF, W, hd, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                             "the encoder's attention", err);
            }
            if (!linear(r.h, L + m.ls.out, r.x, n, W, W, CUDA_R_16BF, CUDA_R_32F, true)) break;
            v_rms_bf16(r.x, (const float*) (L + m.ls.ffn_norm), n, W, m.eps, r.h, s);
            // the MLP a chunk of rows at a time: gate|up fp32, then the gated product BF16 after it
            const int chunk = (int) std::max<uint64_t>(1, std::min<uint64_t>(n, r.big_bytes / ((uint64_t) F * 10)));
            for (int r0 = 0; ok && r0 < n; r0 += chunk) {
                const int rc = std::min(chunk, n - r0);
                float* gu = (float*) r.big;
                uint16_t* act = (uint16_t*) (r.big + (uint64_t) rc * 2 * F * 4);
                if (!linear(r.h + (size_t) r0 * W, L + m.ls.gate_up, gu, rc, W, 2 * F, CUDA_R_16BF, CUDA_R_32F, false)) break;
                v_swiglu(gu, rc, F, act, s);
                if (!linear(act, L + m.ls.down, r.x + (size_t) r0 * W, rc, F, W, CUDA_R_16BF, CUDA_R_32F, true)) break;
            }
            cudaEventRecord(freed[b], s);
            if (ok && l + 2 < m.layers) fetch(l + 2);
        }
        if (ok) {
            // the 2x2 merge, then the adapter: gelu(x . in^T) . out^T
            v_rms_bf16(r.x, (const float*) (r.globals + m.g_pre_proj), n, W, m.text_eps, r.h, s);
            v_unfold2(r.h, gx, gy, W, r.q, s);
            linear(r.q, r.globals + m.g_merger, r.k, nm, 4 * W, W, CUDA_R_16BF, CUDA_R_16BF, false);
            float* a = (float*) r.big;
            linear(r.k, r.globals + m.g_ad_in, a, nm, W, E, CUDA_R_16BF, CUDA_R_32F, false);
            if (ok) v_gelu_bf16(a, (int64_t) nm * E, r.v, s);
            float* y = a + (size_t) nm * E;
            linear(r.v, r.globals + m.g_ad_out, y, nm, E, E, CUDA_R_16BF, CUDA_R_32F, false);
            out.resize((size_t) nm * E);
            ok = ok && cuda_ok(cudaMemcpyAsync(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost, s), "the rows", err) &&
                 cuda_ok(cudaStreamSynchronize(s), "the encoder", err);
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    if (s) cudaStreamSynchronize(s);
    if (cs) cudaStreamSynchronize(cs);
    if (blas) cublasDestroy(blas);
    for (int i = 0; i < 2; ++i) {
        if (ready[i]) cudaEventDestroy(ready[i]);
        if (freed[i]) cudaEventDestroy(freed[i]);
    }
    if (s) cudaStreamDestroy(s);
    if (cs) cudaStreamDestroy(cs);
    if (base) cudaFree(base);
    if (h_pinned && h_stage) cudaFreeHost(h_stage);
    if (build_cache) {
        if (ok && !m.cache_host) m.cache_host = build_cache;
        else std::free(build_cache);
    }
    return ok;
}

}  // namespace basalt::models::mistral5
