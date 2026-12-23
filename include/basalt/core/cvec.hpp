// include/basalt/core/cvec.hpp - shared control-vector loader (1D/2D GGUF), FP64 orthonormalization,
// freeweights-compatible runtime refusal-direction extraction (prose_pc32_gs_v1), GGUF v3 writer, and local cache.
#pragma once

#include "basalt/kernels/cvec.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::core {

class ModelFile;

struct CvecConfig {
    std::vector<std::pair<std::string, float>> files;   ///< --control-vector / --control-vector-scaled
    int first = 0;                                      ///< --control-vector-layer-range start (<=0: 1)
    int last = 0;                                       ///< --control-vector-layer-range end (<=0: n_layers-1)
    int mode = kernels::kCvecModeAdd;                   ///< 0 = project, 1 = add, 2 = project-pos
    int single = -1;                                    ///< --cvec-dir single:L (-1: per-layer)

    std::string decensor_spec;                          ///< --decensor: "", "auto", "pull[:family]", "hf:repo:file", or path.gguf
    std::string decensor_dir;                           ///< --decensor-dir override
    std::string decensor_repo;                          ///< --decensor-repo owner/repo
    float decensor_strength = 1.0f;                     ///< --decensor-strength linear projection scale

    bool active() const { return !files.empty() || !decensor_spec.empty(); }
};

/// FP64 modified Gram-Schmidt orthonormalization of `n_dir` contiguous length-`n_embd` columns in `src` -> `out_d`.
/// Returns number of valid non-zero orthonormal directions written.
int32_t orthonormalize_layer(const float* src, int32_t n_embd, int32_t n_dir, float* out_d);

/// Pure C++ FP64 prose-protected orthogonal refusal basis computation for a single layer (`prose_pc32_gs_v1`):
///   - harmless_all: [n_harmless, n_embd] row-major harmless + prose activations
///   - mode_diffs:   [n_modes, n_embd] mean(harmful) - mean(harmless) per mode
///   - n_pc:         top-k harmless principal components to project out (up to 32)
///   - out_basis:    [n_modes, n_embd] F32 orthonormal output directions
int32_t compute_decensor_layer_basis(const float* harmless_all, int32_t n_harmless, const float* mode_diffs,
                                     int32_t n_modes, int32_t n_embd, int32_t n_pc, float* out_basis);

/// Resolve platform cache directory (`dir_override` > `LLAMA_DECENSOR_CACHE` > `$XDG_CACHE_HOME/llama-decensor` > `$HOME/.cache/llama-decensor`).
std::string decensor_cache_dir(const std::string& dir_override);

/// Deterministic 16-hex-char FNV-1a fingerprint for a `.basalt` pack.
std::string decensor_model_hash(const ModelFile& file, const std::string& model_path, int64_t n_layers, int64_t n_embd,
                                int64_t n_vocab);

/// Normalized lowercase model family slug (e.g. "qwen4-35b-a3b", "qwen3.8-27b", "inkling-2-mini", "gemma-4-31b-it").
std::string decensor_model_family(const ModelFile& file, const std::string& model_path);

/// Write a freeweights-compatible v1 GGUF control-vector map atomically.
bool write_decensor_gguf(const std::string& path, const std::string& family, const std::string& arch,
                         const std::string& model_hash, const std::string& modes_csv, int32_t n_layer, int32_t n_embd,
                         int32_t n_dir, const std::vector<int32_t>& active_layers,
                         const std::vector<std::vector<float>>& layer_bases, std::string& err);

/// Host-side prepared control-vector buffers and their deterministic disk-cache identity.
struct PreparedCvec {
    std::vector<float> dir;
    std::vector<float> s;
    int n_dir = 1;
    int mode = 0;
    int first = 0, last = -1;
    int single = -1;
    int steered = 0;
    std::string identity;
};

/// Load explicit 1D or 2D control-vector GGUF files on the host, orthonormalize in projection modes and compute the
/// loaded-buffer identity. Does not touch CUDA.
bool prepare_cvec_files(const std::vector<std::pair<std::string, float>>& files, int64_t n_layers, int64_t n_embd,
                        int64_t hc, int first_in, int last_in, int mode, int single_in, const std::string& arch,
                        PreparedCvec& out, std::string& err);

/// Load explicit 1D or 2D control-vector GGUF files, orthonormalize in projection modes, upload to GPU and replicate
/// across `devices`.
bool load_cvec_files(const std::vector<std::pair<std::string, float>>& files, int64_t n_layers, int64_t n_embd,
                     int64_t hc, int first, int last, int mode, int single, const std::vector<int>& devices,
                     const std::string& arch, std::string& summary, std::string& err);

using DecensorTokenizeFn =
    std::function<bool(std::string_view text, bool parse_special, std::vector<int32_t>& out, std::string& err)>;
using DecensorRunPromptFn = std::function<bool(const std::vector<int32_t>& tokens, std::string& err)>;

/// Apply either explicit `--control-vector*` files or `--decensor` (cache hit, remote pull, explicit file, or one-time
/// built-in extraction using `tokenize_fn` + `run_prompt_fn`), then upload & replicate across `devices`.
bool apply_cvec_or_decensor(const CvecConfig& cfg, const ModelFile& file, const std::string& model_path,
                            const std::string& arch, int64_t n_layers, int64_t n_embd, int64_t n_vocab, int64_t hc,
                            const std::vector<int>& devices, const DecensorTokenizeFn& tokenize_fn,
                            const DecensorRunPromptFn& run_prompt_fn, std::string& summary, std::string& err);

}  // namespace basalt::core
