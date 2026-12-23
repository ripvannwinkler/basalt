// include/basalt/kernels/cvec.hpp - shared residual-stream control vector (additive and multi-direction orthogonal
// subspace projection) and opt-in residual-activation tap for runtime refusal-direction extraction.
//
// After layer l's FFN write, every residual stream h of every token becomes:
//
//   Project (0):     h <- h - s_l * sum_{j=0}^{n_dir-1} (h . d_{l,j}) d_{l,j}
//   Add (1):         h <- h + d_{l,0}
//   ProjectPos (2):  h <- h - s_l * sum_{j=0}^{n_dir-1} max(0, h . d_{l,j}) d_{l,j}
//
// where {d_{l,j}} are orthonormal FP32 unit directions per layer (orthonormalized on load in FP64) and s_l is the
// layer's linear projection scale (0 = inactive layer, paying zero kernel launches). A loaded vector is toggled per
// request through a device flag so captured CUDA graphs stay unchanged and `*on == 0` is bit-identical to stock.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels {

constexpr int kCvecModeProject    = 0;
constexpr int kCvecModeAdd        = 1;
constexpr int kCvecModeProjectPos = 2;

struct Cvec {
    const float* dir = nullptr;   ///< device, [n_layers, n_dir, n_embd] F32
    const float* s = nullptr;     ///< device, [n_layers] F32 scale (0 = inactive)
    const int* on = nullptr;      ///< device int: 0 = this request runs the stock model
    int mode = kCvecModeProject;  ///< 0 = project, 1 = add, 2 = project-pos
    int first = 0, last = -1;     ///< steered layers, inclusive
    int n_dir = 1;                ///< number of basis directions per layer (>= 1)
    int64_t n_embd = 0, hc = 1;
    bool loaded() const { return dir != nullptr; }
    /// Layer l's FFN write is followed by the vector (with a real direction there). Decided at load time, never
    /// per request: it changes graph topology where a model folds residual writes.
    bool covers(int64_t l) const {
        return loaded() && l >= first && l <= last && l < (int64_t) steered.size() && steered[(size_t) l];
    }
    std::vector<bool> steered;    ///< host copy of s_l != 0
    std::string identity;         ///< deterministic identity of the loaded direction and scale buffers
};

/// Deterministic disk-cache identity derived directly from loaded control-vector buffers and parameters.
/// Empty when buffer sizes are invalid.
inline std::string cvec_identity(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first,
                                 int last, int64_t n_embd, int64_t hc) {
    if (s.empty() || n_embd < 1 || dir.empty() || dir.size() % (s.size() * (size_t) n_embd) != 0) return {};
    auto mix = [](uint64_t h, uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 31;
        return h;
    };
    auto fbits = [](float f) -> uint32_t {
        if (f == 0.0f) f = 0.0f;   // normalize -0.0f to +0.0f
        uint32_t u = 0;
        for (size_t i = 0; i < sizeof u; ++i) u |= (uint32_t) reinterpret_cast<const uint8_t*>(&f)[i] << (i * 8);
        return u;
    };
    uint64_t h1 = 0xcbf29ce484222325ULL;
    uint64_t h2 = 0x84222325cbf29ce4ULL;
    const uint64_t meta[] = {(uint64_t) (uint32_t) mode, (uint64_t) (uint32_t) first, (uint64_t) (uint32_t) last,
                             (uint64_t) n_embd, (uint64_t) hc, (uint64_t) s.size(), (uint64_t) dir.size()};
    for (uint64_t m : meta) { h1 = mix(h1, m); h2 = mix(h2, m ^ 0x517cc1b727220a95ULL); }
    for (float v : s) {
        const uint64_t b = fbits(v);
        h1 = mix(h1, b);
        h2 = mix(h2, b ^ 0x94d049bb133111ebULL);
    }
    for (float v : dir) {
        const uint64_t b = fbits(v);
        h1 = mix(h1, b);
        h2 = mix(h2, b ^ 0x2545f4914f6cdd1dULL);
    }
    return std::to_string(mode) + ":" + std::to_string(first) + ":" + std::to_string(last) + ":" +
           std::to_string(n_embd) + ":" + std::to_string(hc) + ":" + std::to_string(h1) + ":" + std::to_string(h2);
}

/// The loaded vector (empty until `cvec_upload`).
const Cvec& cvec();

/// Upload a multi-direction control vector: `dir` is [n_layers * n_dir * n_embd], `s` is [n_layers]. Starts ON.
bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int n_dir, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err);

/// Convenience overload for single-direction vectors (`n_dir = 1`).
inline bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                        int64_t n_embd, int64_t hc, std::string& err) {
    return cvec_upload(dir, s, 1, mode, first, last, n_embd, hc, err);
}

/// Free all device tables and reset the loaded vector to empty.
void cvec_clear();

/// Put the loaded vector's tables on the CURRENT CUDA device too (no-op without a vector or when already present).
bool cvec_replicate(std::string& err);

/// Replicate the loaded vector's tables onto every listed CUDA device id (restores current device).
bool cvec_replicate_devices(const std::vector<int>& devices, std::string& err);

/// The per-request switch, on every device that holds the vector. Synchronizes them when it changes.
void cvec_set_enabled(bool on);
bool cvec_enabled();

/// Layer `layer`'s vector on T tokens' residual stacks (`R + t * r_ld`, hc streams of n_embd). With `write`, the
/// pending FFN write `R += bo * 2 sigmoid(inj / hc)` (qwen4exp's fused read arithmetic) is applied first.
void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream);

/// Generic FP32 residual projection/addition over T tokens x `hc` streams (`R + t * r_ld + c * n_embd`).
void cvec_apply_f32(float* R, int64_t layer, int64_t T, int64_t r_ld, int64_t hc, void* stream);

/// Generic BF16 residual projection/addition over T tokens (`R + t * r_ld`, single stream, FP32 accumulation).
void cvec_apply_bf16(uint16_t* R, int64_t layer, int64_t T, int64_t r_ld, void* stream);

// ---- Universal opt-in residual tap for runtime extraction (zero overhead when inactive) ----

struct CvecTapState {
    bool active = false;
    bool record_order = false;
    int32_t n_layers = 0;
    int32_t n_embd = 0;
    std::vector<int32_t> positions;    ///< requested absolute token positions for the current prompt
    std::vector<float> acts;           ///< [n_layers, positions.size(), n_embd] captured FP32 vectors
    std::vector<uint8_t> seen_pos;     ///< [n_layers * positions.size()] 1 once captured
    std::vector<uint8_t> seen_layer;   ///< [n_layers] 1 once layer recorded in visit_order
    std::vector<int32_t> visit_order;  ///< execution order of layer indices on prompt 0
};

/// Fast inline guard checked on model hot paths (predicted not-taken during all normal inference).
extern bool g_cvec_tap_active;
inline bool cvec_tap_active() { return g_cvec_tap_active; }

/// Arm the tap for one prompt run capturing `positions` across `n_layers` x `n_embd`.
void cvec_tap_begin(int32_t n_layers, int32_t n_embd, const std::vector<int32_t>& positions, bool record_order);

/// Read the captured state after a prompt run.
const CvecTapState& cvec_tap_state();

/// Disarm the tap and release temporary device scratch.
void cvec_tap_end();

/// Capture any requested positions in `[p0, p0 + T)` from an FP32 residual `[T, hc, n_embd]` (stride `r_ld`).
/// For `hc > 1`, averages across the `hc` streams into one `[n_embd]` vector per captured position.
void cvec_tap_record_f32(const float* R, int64_t layer, int64_t p0, int64_t T, int64_t r_ld, int64_t hc, void* stream);

/// Capture any requested positions in `[p0, p0 + T)` from a BF16 residual `[T, n_embd]` (stride `r_ld`).
void cvec_tap_record_bf16(const uint16_t* R, int64_t layer, int64_t p0, int64_t T, int64_t r_ld, void* stream);

/// Capture with qwen4exp's folded FFN residual write `R + bo * 2 * sigmoid(inj / hc)` (when `write` is true).
void cvec_tap_record_qwen4_fused(const float* R, int64_t layer, int64_t p0, int64_t T, int64_t r_ld, int64_t hc,
                                 const float* bo, int64_t bo_ld, const float* inj, int64_t inj_ld, bool write,
                                 void* stream);

}  // namespace basalt::kernels
