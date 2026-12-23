// src/models/mistral5/engram_graft.cpp - cross-tokenizer Engram graft metadata, hashing, dequantization, and PleReader I/O.
#include "models/mistral5/engram_graft.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
#include "models/mistral5/pack.hpp"
#include "unicode_flags.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace basalt::models::mistral5 {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ5K = 13;
constexpr int kTypeQ6K = 14;
constexpr int kTypeIq4Nl = 20;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMxfp4 = 39;
constexpr int kTypeMxfp8 = 43;

void pretok_donor_joyai(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cjk_words(text, size, ends, program::tokenizer::CjkWordMode::Left3Resplit);
}

void dequantize_mxfp8_scaled(const uint8_t* block, float* out) {
    const float sc = ue8m0_to_fp32(block[0]);
    for (int j = 0; j < 32; ++j) out[j] = e4m3_to_fp32(block[1 + j]) * sc;
}

bool read_section_str(const core::ModelFile& file, const std::string& name, std::string& out, std::string& err) {
    std::vector<uint8_t> buf;
    if (!file.read(name, buf, err)) return false;
    out.assign(reinterpret_cast<const char*>(buf.data()), buf.size());
    return true;
}

}  // namespace

size_t engram_graft_row_bytes(int type_id, int row_values) {
    if (row_values <= 0) return 0;
    int bv = 0;
    size_t bb = 0;
    switch (type_id) {
        case kTypeQ8_0: bv = 32; bb = 34; break;
        case kTypeQ5K: bv = 256; bb = 176; break;
        case kTypeQ6K: bv = 256; bb = 210; break;
        case kTypeIq4Nl: bv = 32; bb = 18; break;
        case kTypeMxfp4: bv = 32; bb = 17; break;
        case kTypeMxfp8: bv = 32; bb = 33; break;
        default: return 0;
    }
    if (row_values % bv != 0) return 0;
    return (size_t) (row_values / bv) * bb;
}

void engram_graft_dequant_row(int type_id, int row_values, const uint8_t* raw, float* out) {
    int bv = 0;
    size_t bb = 0;
    switch (type_id) {
        case kTypeQ8_0: bv = 32; bb = 34; break;
        case kTypeQ5K: bv = 256; bb = 176; break;
        case kTypeQ6K: bv = 256; bb = 210; break;
        case kTypeIq4Nl: bv = 32; bb = 18; break;
        case kTypeMxfp4: bv = 32; bb = 17; break;
        case kTypeMxfp8: bv = 32; bb = 33; break;
        default: return;
    }
    const int n_blk = row_values / bv;
    for (int i = 0; i < n_blk; ++i) {
        const uint8_t* blk = raw + (size_t) i * bb;
        float* dst = out + (size_t) i * bv;
        switch (type_id) {
            case kTypeQ8_0: dequantize_q8_0(blk, dst); break;
            case kTypeQ5K: dequantize_q5_K(blk, dst); break;
            case kTypeQ6K: dequantize_q6_K(blk, dst); break;
            case kTypeIq4Nl: dequantize_iq4_nl(blk, dst); break;
            case kTypeMxfp4: dequantize_mxfp4(blk, dst); break;
            case kTypeMxfp8: dequantize_mxfp8_scaled(blk, dst); break;
        }
    }
}

uint32_t engram_graft_shuffle_row(uint32_t row_id, uint32_t offset, uint32_t prime, uint64_t seed, int col) {
    const uint64_t r = (uint64_t) (row_id - offset);
    uint64_t x = r + 0x9e3779b97f4a7c15ULL * (seed * 64ULL + (uint64_t) col + 1ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return offset + (uint32_t) (x % (uint64_t) prime);
}

bool engram_graft_hash_ids(const uint64_t multipliers[kEngramGraftNGram],
                           const uint32_t head_offsets[kEngramGraftCols],
                           const uint32_t head_primes[kEngramGraftCols], const int64_t* token_map,
                           size_t token_map_size, int64_t pad_mapped, const int32_t* ds_ids, int n_ds,
                           EngramGraftMode mode, uint64_t shuffle_seed, uint32_t out_rows[kEngramGraftCols]) {
    if (n_ds <= 0 || !ds_ids || !token_map) return false;
    auto cid = [&](int32_t t) -> int64_t {
        if (t < 0 || (size_t) t >= token_map_size) return -1;
        return token_map[(size_t) t];
    };
    const int64_t c0 = cid(ds_ids[n_ds - 1]);
    if (c0 < 0) return false;

    uint64_t toks[kEngramGraftNGram];
    toks[0] = (uint64_t) c0;
    bool blocked = false;
    for (int s = 1; s < kEngramGraftNGram; ++s) {
        const int idx = n_ds - 1 - s;
        const int64_t c = idx < 0 ? -1 : cid(ds_ids[idx]);
        blocked = blocked || (c < 0);
        toks[s] = blocked ? (uint64_t) pad_mapped : (uint64_t) c;
    }

    uint64_t rolling = toks[0] * multipliers[0];
    for (int o = 1; o < kEngramGraftNGram; ++o) {
        rolling ^= toks[o] * multipliers[o];
        for (int h = 0; h < kEngramGraftHeadsPer; ++h) {
            const int col = (o - 1) * kEngramGraftHeadsPer + h;
            uint32_t rid = (uint32_t) (rolling % (uint64_t) head_primes[col]) + head_offsets[col];
            if (mode == EngramGraftMode::ShuffledHash)
                rid = engram_graft_shuffle_row(rid, head_offsets[col], head_primes[col], shuffle_seed, col);
            out_rows[col] = rid;
        }
    }
    return true;
}

bool parse_engram_graft(const core::ModelFile& file, const Geometry& geo, EngramGraftInfo& out, std::string& err) {
    out = {};
    const Json* ej = file.meta().get("engram_graft");
    if (!ej) return true;
    if (!ej->is_object()) {
        err = "meta.engram_graft is not an object";
        return false;
    }
    const auto str_field = [&](const char* k, const char* def = "") -> std::string {
        const Json* v = ej->get(k);
        return v && v->is_string() ? v->s : std::string(def);
    };

    const std::string sec_name = str_field("section", "engram");
    const core::ModelFile::Section* sec = file.find(sec_name);
    if (!sec) {
        err = "engram_graft: missing section '" + sec_name + "'";
        return false;
    }
    out.table_path = sec->path;
    out.table_offset = sec->offset;
    out.table_bytes = sec->bytes;
    out.type_id = (int) num_or(ej->get("type_id"), 0);
    out.type_name = str_field("type", "unknown");
    out.row_values = (int) num_or(ej->get("row_values"), kEngramGraftHeadDim);
    out.row_bytes = (int) num_or(ej->get("row_bytes"), 0);
    const Json* rows_j = ej->get("rows");
    out.rows = (rows_j && rows_j->type == Json::Type::Int && !rows_j->neg) ? rows_j->u64() : 0;

    if (out.row_values != kEngramGraftHeadDim || out.rows == 0 ||
        (size_t) out.row_bytes != engram_graft_row_bytes(out.type_id, out.row_values)) {
        err = "engram_graft: unsupported row geometry (type_id=" + std::to_string(out.type_id) +
              ", row_values=" + std::to_string(out.row_values) + ", row_bytes=" + std::to_string(out.row_bytes) + ")";
        return false;
    }
    if (out.rows * (uint64_t) out.row_bytes > out.table_bytes) {
        err = "engram_graft: engram section truncated";
        return false;
    }

    const int n_gram = (int) num_or(ej->get("n_gram"), kEngramGraftNGram);
    const int heads_per = (int) num_or(ej->get("heads_per_ngram"), kEngramGraftHeadsPer);
    if (n_gram != kEngramGraftNGram || heads_per != kEngramGraftHeadsPer) {
        err = "engram_graft: only 4-gram x 8-head tables are supported";
        return false;
    }

    out.insert_block = (int) num_or(ej->get("insert_block"), 2);
    if (out.insert_block <= 0 || out.insert_block >= (int) geo.blocks.size()) {
        err = "engram_graft: invalid insert_block " + std::to_string(out.insert_block);
        return false;
    }
    out.window_tokens = std::max(1, (int) num_or(ej->get("window_tokens"), 8));
    out.control_token_cutoff = (int) num_or(ej->get("control_token_cutoff"), 1000);
    out.pad_token_id = (int) num_or(ej->get("pad_token_id"), 2);

    const Json* mj = ej->get("layer_multipliers");
    const Json* oj = ej->get("head_offsets");
    const Json* pj = ej->get("head_vocab_sizes");
    if (!mj || !mj->is_array() || mj->items.size() != kEngramGraftNGram || !oj || !oj->is_array() ||
        oj->items.size() != kEngramGraftCols || !pj || !pj->is_array() || pj->items.size() != kEngramGraftCols) {
        err = "engram_graft: invalid hash metadata arrays";
        return false;
    }
    for (int i = 0; i < kEngramGraftNGram; ++i) out.multipliers[i] = mj->items[(size_t) i].u64();
    for (int c = 0; c < kEngramGraftCols; ++c) {
        out.head_offsets[c] = (uint32_t) oj->items[(size_t) c].u64();
        out.head_primes[c] = (uint32_t) pj->items[(size_t) c].u64();
        if (out.head_primes[c] == 0 || (uint64_t) out.head_offsets[c] + (uint64_t) out.head_primes[c] > out.rows) {
            err = "engram_graft: head offset/prime out of table bounds at col " + std::to_string(c);
            return false;
        }
    }

    out.token_map_section = str_field("token_map_section", "engram/token_map");
    out.donor_tok_prefix = str_field("donor_tokenizer_prefix", "engram/donor_tokenizer/");
    out.kv_section = str_field("kv_section", "engram/kv");
    out.kv_type_id = (int) num_or(ej->get("kv_type_id"), kTypeBF16);
    out.gate_section = str_field("gate_section", "engram/gate");

    const core::ModelFile::Section* tm = file.find(out.token_map_section);
    const core::ModelFile::Section* kv = file.find(out.kv_section);
    const core::ModelFile::Section* gt = file.find(out.gate_section);
    if (!tm || tm->bytes == 0 || (tm->bytes % sizeof(int64_t)) != 0) {
        err = "engram_graft: missing or invalid token_map section '" + out.token_map_section + "'";
        return false;
    }
    out.token_map_count = tm->bytes / sizeof(int64_t);

    const uint64_t expect_kv = (uint64_t) (kStreams + 1) * (uint64_t) geo.n_embd * kEngramGraftRowDim * sizeof(uint16_t);
    const uint64_t expect_gt = (uint64_t) kStreams * (uint64_t) geo.n_embd * sizeof(float);
    if (out.kv_type_id != kTypeBF16 || !kv || kv->bytes != expect_kv) {
        err = "engram_graft: engram/kv must be BF16 [" + std::to_string((kStreams + 1) * geo.n_embd) + " x " +
              std::to_string(kEngramGraftRowDim) + "]";
        return false;
    }
    if (!gt || gt->bytes != expect_gt) {
        err = "engram_graft: engram/gate must be F32 [" + std::to_string(kStreams) + " x " +
              std::to_string(geo.n_embd) + "]";
        return false;
    }
    out.kv_offset = kv->offset;
    out.kv_bytes = kv->bytes;
    out.gate_offset = gt->offset;
    out.gate_bytes = gt->bytes;

    out.alpha = (float) num_or(ej->get("alpha"), 0.80);
    out.tau = std::max(0.f, (float) num_or(ej->get("tau"), 0.05));
    if (const Json* sm = ej->get("stream_mask"); sm && sm->is_array() && sm->items.size() == kStreams) {
        for (int s = 0; s < kStreams; ++s) out.stream_mask[s] = (float) sm->items[(size_t) s].num();
    }
    out.present = true;
    return true;
}

EngramBridge::~EngramBridge() { reader_.close(); }

bool EngramBridge::open(const core::ModelFile& file, const EngramGraftInfo& info, const std::string& ple_io,
                        uint64_t cache_rows, core::LoadPlan& load_plan, std::string& err) {
    info_ = info;
    args_ = {};
    args_.alpha = info.alpha;
    args_.tau = info.tau;
    for (int s = 0; s < kStreams; ++s) args_.stream_mask[s] = info.stream_mask[s];

    mode_ = EngramGraftMode::TrueHash;
    shuffle_seed_ = 42;
    stats_enabled_ = false;

    if (const char* m = std::getenv("BASALT_ENGRAM_MODE")) {
        if (std::strcmp(m, "off") == 0 || std::strcmp(m, "0") == 0) mode_ = EngramGraftMode::Off;
        else if (std::strcmp(m, "shuffled") == 0 || std::strcmp(m, "shuffle") == 0) mode_ = EngramGraftMode::ShuffledHash;
        else if (std::strcmp(m, "true") == 0) mode_ = EngramGraftMode::TrueHash;
    }
    if (const char* a = std::getenv("BASALT_ENGRAM_ALPHA")) args_.alpha = std::strtof(a, nullptr);
    if (const char* t = std::getenv("BASALT_ENGRAM_TAU")) args_.tau = std::max(0.f, std::strtof(t, nullptr));
    if (const char* sd = std::getenv("BASALT_ENGRAM_SHUFFLE_SEED")) shuffle_seed_ = std::strtoull(sd, nullptr, 10);
    if (const char* st = std::getenv("BASALT_ENGRAM_STATS")) stats_enabled_ = (std::strcmp(st, "1") == 0);

    // Load recipient Tekken tokenizer (only token_bytes + is_special needed; still loads cleanly from pack)
    {
        std::string v, mg, ty;
        if (!read_section_str(file, "tokenizer/vocab.json", v, err) ||
            !read_section_str(file, "tokenizer/merges.txt", mg, err) ||
            !read_section_str(file, "tokenizer/token_type.json", ty, err)) {
            err = "engram_graft recipient tokenizer: " + err;
            return false;
        }
        nano_tok_.set_ignore_merges(true);
        if (!nano_tok_.load(v, mg, ty, err)) {
            err = "engram_graft recipient tokenizer load: " + err;
            return false;
        }
    }

    // Load donor DeepSeek-V4.1 tokenizer (joyai-llm pre-tokenizer)
    {
        std::string v, mg, ty;
        const std::string& pre = info.donor_tok_prefix;
        if (!read_section_str(file, pre + "vocab.json", v, err) ||
            !read_section_str(file, pre + "merges.txt", mg, err) ||
            !read_section_str(file, pre + "token_type.json", ty, err)) {
            err = "engram_graft donor tokenizer: " + err;
            return false;
        }
        donor_tok_.set_pretokenize(pretok_donor_joyai);
        if (!donor_tok_.load(v, mg, ty, err)) {
            err = "engram_graft donor tokenizer load: " + err;
            return false;
        }
    }

    // Load donor canonical token map
    {
        std::vector<uint8_t> raw;
        if (!file.read(info.token_map_section, raw, err)) {
            err = "engram_graft token_map: " + err;
            return false;
        }
        if (raw.size() != info.token_map_count * sizeof(int64_t)) {
            err = "engram_graft token_map: size mismatch";
            return false;
        }
        token_map_.resize((size_t) info.token_map_count);
        std::memcpy(token_map_.data(), raw.data(), raw.size());
        pad_mapped_ = (info.pad_token_id >= 0 && (size_t) info.pad_token_id < token_map_.size())
                          ? token_map_[(size_t) info.pad_token_id]
                          : 2;
    }

    // Open Engram table through PleReader (direct SSD + LRU cache, or RAM table)
    if (ple_io == "ram") {
        if (!ram_table_.open(info.table_path, info.table_offset, info.rows * (uint64_t) info.row_bytes,
                             core::RamTable::kNgramPart, load_plan, err) ||
            !reader_.open_ram(ram_table_.data(), info.rows, err, (uint32_t) info.row_bytes)) {
            err = "engram_graft PleReader (ram): " + err;
            return false;
        }
    } else {
        if (!reader_.open(info.table_path, info.table_offset, info.rows, 256, cache_rows, err,
                          (uint32_t) info.row_bytes)) {
            err = "engram_graft PleReader (direct): " + err;
            return false;
        }
    }

    open_ = true;
    const char* mode_s = mode_ == EngramGraftMode::Off ? "off"
                       : (mode_ == EngramGraftMode::ShuffledHash ? "shuffled" : "true");
    basalt::log::info("basalt mistral5",
                      "engram graft: %s (%llu rows x %dB = %.2f GiB, %s, cache %llu rows), insert block %d, "
                      "mode=%s alpha=%.2f tau=%.3f smask=[%.1f,%.1f,%.1f]",
                      info.type_name.c_str(), (unsigned long long) info.rows, info.row_bytes,
                      (double) (info.rows * (uint64_t) info.row_bytes) / (1024.0 * 1024.0 * 1024.0),
                      ple_io.c_str(), (unsigned long long) reader_.cache_capacity(), info.insert_block, mode_s,
                      args_.alpha, args_.tau, args_.stream_mask[0], args_.stream_mask[1], args_.stream_mask[2]);
    return true;
}

bool EngramBridge::is_control_tok(int32_t tok) const {
    if (tok < 0 || tok < info_.control_token_cutoff) return true;
    return nano_tok_.is_special(tok);
}

bool EngramBridge::hash_one(const int32_t* prefix, int64_t prefix_len, const int32_t* win, int idx,
                            uint32_t out_rows[kEngramGraftCols], std::string& utf8_buf, std::vector<int32_t>& ds_buf) {
    const int32_t cur = win[idx];
    if (is_control_tok(cur)) return false;

    const int64_t total_pos = prefix_len + idx;
    const int64_t start_pos = std::max<int64_t>(0, total_pos - (info_.window_tokens - 1));
    auto tok_at = [&](int64_t p) -> int32_t {
        return p < prefix_len ? prefix[p] : win[p - prefix_len];
    };

    int64_t first = start_pos;
    for (int64_t p = total_pos; p >= start_pos; --p) {
        if (is_control_tok(tok_at(p))) {
            first = p + 1;
            break;
        }
        if (p == 0) break;
    }

    utf8_buf.clear();
    const size_t n_vocab = nano_tok_.vocab_size();
    for (int64_t p = first; p <= total_pos; ++p) {
        const int32_t tk = tok_at(p);
        if (tk < 0 || (size_t) tk >= n_vocab) return false;
        const std::string& piece = nano_tok_.token_bytes(tk);
        utf8_buf.append(piece.data(), piece.size());
    }
    if (utf8_buf.empty()) return false;

    ds_buf.clear();
    std::string tok_err;
    // Mark entire suffix as a plain span so no special/added token literals fire inside the suffix.
    const std::vector<program::Tokenizer::Span> plain{{0, utf8_buf.size()}};
    if (!donor_tok_.encode(utf8_buf, false, plain, {}, ds_buf, tok_err) || ds_buf.empty()) return false;

    return engram_graft_hash_ids(info_.multipliers, info_.head_offsets, info_.head_primes, token_map_.data(),
                                 token_map_.size(), pad_mapped_, ds_buf.data(), (int) ds_buf.size(), mode_,
                                 shuffle_seed_, out_rows);
}

bool EngramBridge::read_and_dequant(const std::vector<uint32_t>& row_ids, const std::vector<int>& live_rows,
                                    int total_rows, float* out_rows, std::string& err) {
    const size_t n_live = live_rows.size();
    if (n_live == 0) {
        std::memset(out_rows, 0, (size_t) total_rows * kEngramGraftRowDim * sizeof(float));
        return true;
    }
    const size_t n_fetch = n_live * kEngramGraftCols;
    const size_t raw_bytes = n_fetch * (size_t) info_.row_bytes;
    if (raw_scratch_.size() < raw_bytes) raw_scratch_.resize(raw_bytes);

    ngram::PleReader::Ticket ticket = reader_.issue(row_ids.data(), n_fetch, raw_scratch_.data());
    if (!reader_.collect(ticket, err)) return false;

    if ((int) n_live < total_rows) std::memset(out_rows, 0, (size_t) total_rows * kEngramGraftRowDim * sizeof(float));

    for (size_t li = 0; li < n_live; ++li) {
        const int r = live_rows[li];
        float* dst = out_rows + (size_t) r * kEngramGraftRowDim;
        const uint8_t* src_base = raw_scratch_.data() + li * (size_t) kEngramGraftCols * (size_t) info_.row_bytes;
        for (int col = 0; col < kEngramGraftCols; ++col) {
            engram_graft_dequant_row(info_.type_id, info_.row_values,
                                     src_base + (size_t) col * (size_t) info_.row_bytes,
                                     dst + (size_t) col * kEngramGraftHeadDim);
        }
    }
    return true;
}

bool EngramBridge::fetch_seq(const int32_t* prefix, int64_t prefix_len, const int32_t* tokens, int rows,
                             float* out_rows, float* out_keep, std::string& err) {
    const SeqSlice s{prefix, prefix_len, tokens, 0, rows};
    return fetch_batch(&s, 1, rows, out_rows, out_keep, err);
}

bool EngramBridge::fetch_batch(const SeqSlice* segs, int n_segs, int total_rows, float* out_rows, float* out_keep,
                               std::string& err) {
    if (total_rows <= 0) return true;
    std::fill(out_keep, out_keep + total_rows, 0.0f);
    if (!active()) {
        std::memset(out_rows, 0, (size_t) total_rows * kEngramGraftRowDim * sizeof(float));
        return true;
    }

    std::lock_guard<std::mutex> lk(mu_);
    std::vector<uint32_t> row_ids;
    std::vector<int> live_rows;
    row_ids.reserve((size_t) total_rows * kEngramGraftCols);
    live_rows.reserve((size_t) total_rows);

    std::string utf8_buf;
    utf8_buf.reserve(512);
    std::vector<int32_t> ds_buf;
    ds_buf.reserve(64);
    uint32_t tmp_ids[kEngramGraftCols];

    for (int si = 0; si < n_segs; ++si) {
        const SeqSlice& sg = segs[si];
        if (!sg.tokens) continue;   // vision embeds or synthetic rows -> keep = 0
        for (int i = 0; i < sg.rows; ++i) {
            const int r = sg.row0 + i;
            if (r < 0 || r >= total_rows) continue;
            if (hash_one(sg.prefix, sg.prefix_len, sg.tokens, i, tmp_ids, utf8_buf, ds_buf)) {
                out_keep[r] = 1.0f;
                live_rows.push_back(r);
                row_ids.insert(row_ids.end(), tmp_ids, tmp_ids + kEngramGraftCols);
            }
        }
    }

    tokens_seen_.fetch_add((uint64_t) total_rows, std::memory_order_relaxed);
    tokens_live_.fetch_add((uint64_t) live_rows.size(), std::memory_order_relaxed);
    return read_and_dequant(row_ids, live_rows, total_rows, out_rows, err);
}

void EngramBridge::log_stats(uint64_t gpu_active_gates) const {
    if (!stats_enabled_ || !open_) return;
    const uint64_t seen = tokens_seen_.load(std::memory_order_relaxed);
    const uint64_t live = tokens_live_.load(std::memory_order_relaxed);
    const ngram::ReaderStats st = reader_.snapshot();
    const double hit_pct = st.requests > 0 ? 100.0 * (double) st.cache_hits / (double) st.requests : 0.0;
    const double fire_pct = live > 0 ? 100.0 * (double) gpu_active_gates / (double) live : 0.0;
    basalt::log::info("basalt mistral5",
                      "engram graft stats: tokens=%llu live=%llu active_gates=%llu (%.2f%% of live) "
                      "rows=%llu cache_hits=%.1f%% ssd_reads=%llu wait=%.2fms",
                      (unsigned long long) seen, (unsigned long long) live, (unsigned long long) gpu_active_gates,
                      fire_pct, (unsigned long long) st.requests, hit_pct, (unsigned long long) st.reads,
                      st.wait_us / 1000.0);
}

}  // namespace basalt::models::mistral5
