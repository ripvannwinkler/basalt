// src/models/mistral5/engram_graft.hpp - optional cross-tokenizer Engram graft (NemoSand) for Mistral 5 packs.
//
// When a mistral5 .basalt pack contains `meta["engram_graft"]` and its `engram`, `engram/kv`, `engram/gate`,
// `engram/token_map`, and `engram/donor_tokenizer/*` sections, EngramBridge bridges Mistral 5's Tekken token stream to
// the donor's canonical 24-head 4-gram Engram table via a causal UTF-8 suffix retokenizer, fetches rows through
// basalt::ngram::PleReader (direct SSD I/O + LRU row cache, or --ple-io ram), and dequantizes them into FP32 rows for
// injection right before `insert_block` (block 2, immediately after the first M- pair commits).
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/ram_table.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/program/tokenizer.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

struct Geometry;

inline constexpr int kEngramGraftNGram = 4;
inline constexpr int kEngramGraftHeadsPer = 8;
inline constexpr int kEngramGraftCols = (kEngramGraftNGram - 1) * kEngramGraftHeadsPer;   // 24
inline constexpr int kEngramGraftHeadDim = 256;
inline constexpr int kEngramGraftRowDim = kEngramGraftCols * kEngramGraftHeadDim;         // 6144

enum class EngramGraftMode : int {
    TrueHash = 0,
    ShuffledHash = 1,
    Off = 2,
};

struct EngramGraftInfo {
    bool present = false;
    std::string table_path;
    uint64_t table_offset = 0;
    uint64_t table_bytes = 0;
    uint64_t rows = 0;
    int type_id = 0;
    std::string type_name;
    int row_values = kEngramGraftHeadDim;
    int row_bytes = 0;

    int insert_block = 2;
    int window_tokens = 8;
    int control_token_cutoff = 1000;
    int pad_token_id = 2;
    uint64_t multipliers[kEngramGraftNGram] = {};
    uint32_t head_offsets[kEngramGraftCols] = {};
    uint32_t head_primes[kEngramGraftCols] = {};

    std::string token_map_section;
    uint64_t token_map_count = 0;
    std::string donor_tok_prefix;
    std::string kv_section;
    uint64_t kv_offset = 0;
    uint64_t kv_bytes = 0;
    int kv_type_id = 30;   // BF16
    std::string gate_section;
    uint64_t gate_offset = 0;
    uint64_t gate_bytes = 0;

    float alpha = 0.80f;
    float tau = 0.05f;
    float stream_mask[kStreams] = {0.0f, 0.0f, 1.0f};
};

/// Parses optional `meta["engram_graft"]` from an open mistral5 ModelFile. If absent, leaves `out.present = false` and
/// returns true. If present and malformed, returns false with `err`.
bool parse_engram_graft(const core::ModelFile& file, const Geometry& geo, EngramGraftInfo& out, std::string& err);

/// Byte size of one quantized Engram row of ggml `type_id` holding `row_values` floats (0 if unsupported).
size_t engram_graft_row_bytes(int type_id, int row_values);

/// Dequantize one quantized Engram row (`Q6_K`, `IQ4_NL`, `Q5_K`, `Q8_0`, `MXFP4`, `MXFP8`) into `row_values` floats.
void engram_graft_dequant_row(int type_id, int row_values, const uint8_t* raw, float* out);

/// Deterministic SplitMix64 within-bucket shuffle matching NemoSand's `SHUFFLED_HASH` negative control.
uint32_t engram_graft_shuffle_row(uint32_t row_id, uint32_t offset, uint32_t prime, uint64_t seed, int col);

/// Compute 24-head 4-gram row IDs from donor token IDs `ds_ids[0..n_ds)`. Returns false if the current token is unmapped
/// (dead); otherwise writes 24 row IDs to `out_rows` and returns true.
bool engram_graft_hash_ids(const uint64_t multipliers[kEngramGraftNGram],
                           const uint32_t head_offsets[kEngramGraftCols],
                           const uint32_t head_primes[kEngramGraftCols], const int64_t* token_map,
                           size_t token_map_size, int64_t pad_mapped, const int32_t* ds_ids, int n_ds,
                           EngramGraftMode mode, uint64_t shuffle_seed, uint32_t out_rows[kEngramGraftCols]);

/// Runtime Engram bridge owned by Mistral5Model (one per loaded pack with an engram graft).
class EngramBridge {
public:
    EngramBridge() = default;
    ~EngramBridge();
    EngramBridge(const EngramBridge&) = delete;
    EngramBridge& operator=(const EngramBridge&) = delete;

    /// Loads both tokenizers + token_map from `file`, applies runtime env overrides (`BASALT_ENGRAM_*`), and opens
    /// PleReader (`ple_io` = "direct" or "ram", `cache_rows` LRU row cache).
    bool open(const core::ModelFile& file, const EngramGraftInfo& info, const std::string& ple_io,
              uint64_t cache_rows, core::LoadPlan& load_plan, std::string& err);

    bool active() const { return open_ && mode_ != EngramGraftMode::Off && args_.alpha != 0.f; }
    EngramGraftMode mode() const { return mode_; }
    const EngramGraftArgs& args() const { return args_; }
    int insert_block() const { return info_.insert_block; }
    bool stats_enabled() const { return stats_enabled_; }
    uint64_t ram_bytes() const { return reader_.ram_bytes(); }
    const ngram::PleReader& reader() const { return reader_; }

    /// Fetches and dequantizes Engram rows for `rows` tokens of a single sequence whose committed prefix is
    /// `prefix[0..prefix_len)` and current window is `tokens[0..rows)` (null `tokens` -> all dead, e.g., vision embeds).
    /// Writes `[rows][kEngramGraftRowDim]` FP32 into `out_rows` and `[rows]` in `{0.0f, 1.0f}` into `out_keep`.
    bool fetch_seq(const int32_t* prefix, int64_t prefix_len, const int32_t* tokens, int rows, float* out_rows,
                   float* out_keep, std::string& err);

    /// Multi-segment variant for batched decode windows: each segment provides its own prefix and window slice placed at
    /// `seg.row0 .. seg.row0 + seg.rows - 1`.
    struct SeqSlice {
        const int32_t* prefix = nullptr;
        int64_t prefix_len = 0;
        const int32_t* tokens = nullptr;
        int row0 = 0;
        int rows = 0;
    };
    bool fetch_batch(const SeqSlice* segs, int n_segs, int total_rows, float* out_rows, float* out_keep,
                     std::string& err);

    void log_stats(uint64_t gpu_active_gates) const;

private:
    bool is_control_tok(int32_t tok) const;
    bool hash_one(const int32_t* prefix, int64_t prefix_len, const int32_t* win, int idx,
                  uint32_t out_rows[kEngramGraftCols], std::string& utf8_buf, std::vector<int32_t>& ds_buf);
    bool read_and_dequant(const std::vector<uint32_t>& row_ids, const std::vector<int>& live_rows, int total_rows,
                          float* out_rows, std::string& err);

    bool open_ = false;
    EngramGraftInfo info_;
    EngramGraftArgs args_;
    EngramGraftMode mode_ = EngramGraftMode::TrueHash;
    uint64_t shuffle_seed_ = 42;
    bool stats_enabled_ = false;
    int64_t pad_mapped_ = 2;

    program::Tokenizer nano_tok_;
    program::Tokenizer donor_tok_;
    std::vector<int64_t> token_map_;
    core::RamTable ram_table_;
    ngram::PleReader reader_;

    std::mutex mu_;   // guards donor_tok_.encode() and scratch vectors
    std::vector<uint8_t> raw_scratch_;
    std::atomic<uint64_t> tokens_seen_{0};
    std::atomic<uint64_t> tokens_live_{0};
};

}  // namespace basalt::models::mistral5
