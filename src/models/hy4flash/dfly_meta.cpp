// src/models/hy4flash/dfly_meta.cpp - the host side of the DFly2/DFly2.1 drafter that needs no device: the pack's record,
// the tensors it must hold, the draft loop, and the flags.
#include "models/hy4flash/dfly.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/pack_json.hpp"

#include <cstdlib>

namespace basalt::models::hy4flash {

uint64_t DflySpec::elems() const {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    return n;
}

namespace {

using core::Json;
using namespace basalt::model::pack_json;

}  // namespace

bool parse_dfly_meta(const Json& d, uint64_t section_offset, DflyPack& out, std::string& err) {
    out = DflyPack{};
    if (!d.is_object()) return true;
    auto num = [&](const char* k, double dflt) {
        const Json* j = d.get(k);
        return j && j->is_number() ? j->num() : dflt;
    };
    auto boolean = [&](const char* k, bool dflt) {
        const Json* j = d.get(k);
        return j && j->type == Json::Type::Bool ? j->b : dflt;
    };
    DflyDims& m = out.dims;
    m.layers = (int) num("layers", 0);
    m.mask_id = (int) num("mask_token_id", -1);
    m.topk = (int) num("target_index_topk", 2048);
    m.kv_layers = ints(d.get("target_kv_layers"));
    m.idx_layers = ints(d.get("target_index_layers"));
    if (num("context_local_window", 0) != 0) {
        err = "meta.dfly2: a local window of the context is not run";
        return false;
    }
    if (m.layers < 1 || m.layers > kDflyMaxLayers || (int) m.kv_layers.size() != m.layers || (int) m.idx_layers.size() != m.layers ||
        m.mask_id < 0) {
        err = "meta.dfly2: layers, target_kv_layers, target_index_layers or mask_token_id are missing or disagree";
        return false;
    }
    // DFly2.1 settings; a DFly2 record (no such keys) keeps the defaults
    m.block = (int) num("block_size", kDflyBlock);
    m.sample_from_anchor = boolean("sample_from_anchor", false);
    m.hidden_correction = boolean("enable_hidden_correction", true);
    m.logit_correction = boolean("enable_logit_correction", false);
    m.conf_with_lc = boolean("confidence_head_with_lc", false);
    if (const Json* fj = d.get("mtp_fusion")) {
        if (!fj->is_string() || (fj->s != "slot0" && fj->s != "fuse012")) {
            err = "meta.dfly2: mtp_fusion is neither slot0 nor fuse012";
            return false;
        }
        m.fuse012 = fj->s == "fuse012";
    }
    if (m.block < 2 || m.block > kDflyMaxBlock) {
        err = "meta.dfly2: block_size is outside [2, " + std::to_string(kDflyMaxBlock) + "]";
        return false;
    }
    if (m.logit_correction) {
        m.lc_rank = (int) num("logit_correction_rank", 0);
        m.lc_ffn = (int) num("logit_correction_intermediate_size", 0);
        m.lc_slots = (int) num("logit_correction_num_slots", 0);
        if (m.lc_rank < 1 || m.lc_ffn < 1 || m.lc_slots < 1) {
            err = "meta.dfly2: logit correction without a rank, intermediate size or slot count";
            return false;
        }
    }
    if (m.conf_with_lc && !m.logit_correction) {
        err = "meta.dfly2: confidence_head_with_lc needs the logit correction";
        return false;
    }
    const Json* tj = d.get("tensors");
    if (!tj || !tj->is_object()) {
        err = "meta.dfly2 has no tensors";
        return false;
    }
    for (const auto& [name, t] : tj->members) {
        const Json* dt = t.get("dtype");
        if (!dt || dt->s != "BF16") {
            err = "meta.dfly2: " + name + " is not BF16";
            return false;
        }
        DflyTensor r;
        const Json *off = t.get("offset"), *by = t.get("bytes"), *sh = t.get("shape");
        if (!off || !by || !sh || !sh->is_array()) {
            err = "meta.dfly2: " + name + " has no offset, bytes or shape";
            return false;
        }
        r.offset = section_offset + off->u64();
        r.bytes = by->u64();
        for (const Json& x : sh->items) r.shape.push_back(x.u64());
        out.tensors.emplace(name, std::move(r));
    }
    out.present = true;
    return true;
}

std::vector<DflySpec> dfly_specs(const DflyDims& d) {
    const uint64_t E = (uint64_t) d.E, H = (uint64_t) d.heads, F = (uint64_t) d.ffn, Q = (uint64_t) d.q_lora, C = (uint64_t) d.hc_ffn;
    const uint64_t L = (uint64_t) d.lc_ffn, R = (uint64_t) d.lc_rank;
    std::vector<DflySpec> v;
    auto add = [&](std::string n, std::vector<uint64_t> s, bool f32 = false) { v.push_back({std::move(n), std::move(s), f32, false}); };
    auto q8 = [&](std::string n, std::vector<uint64_t> s) { v.push_back({std::move(n), std::move(s), false, true}); };
    auto q4 = [&](std::string n, std::vector<uint64_t> s) { v.push_back({std::move(n), std::move(s), false, false, true}); };
    for (int i = 0; i < d.layers; ++i) {
        const std::string p = std::to_string(i) + ".";
        add(p + "input_layernorm.weight", {E}, true);
        add(p + "post_attention_layernorm.weight", {E}, true);
        q4(p + "mlp.gate_proj.weight", {F, E});
        q4(p + "mlp.up_proj.weight", {F, E});
        q4(p + "mlp.down_proj.weight", {E, F});
        q8(p + "self_attn.q_a_proj.weight", {Q, E});
        add(p + "self_attn.q_a_layernorm.weight", {Q}, true);
        q8(p + "self_attn.q_b_proj.weight", {H * 256, Q});
        q8(p + "self_attn.kv_a_proj_with_mqa.weight", {576, E});
        add(p + "self_attn.kv_a_layernorm.weight", {512}, true);
        add(p + "self_attn.kv_b_proj.weight", {H * 448, 512});
        q4(p + "self_attn.linear_gate.weight", {H * 256, E});
        q4(p + "self_attn.o_proj.weight", {E, H * 256});
        add(p + "self_attn.post_proj_norm.weight", {E}, true);
        add(p + "self_attn.learnable_sink_param", {H}, true);
    }
    add("final_norm.weight", {E}, true);
    q8("mtp_fusion.eh_proj.weight", {E, 2 * E});
    add("mtp_fusion.enorm.weight", {E}, true);
    add("mtp_fusion.hnorm.weight", {E}, true);
    add("mtp_fusion.gate", {E}, true);
    if (d.fuse012) {
        add("mtp_fusion.gate1", {E}, true);
        add("mtp_fusion.gate2", {E}, true);
    }
    if (d.hidden_correction) {
        q8("hidden_correction.gate_proj.weight", {C, 2 * E});
        q8("hidden_correction.up_proj.weight", {C, 2 * E});
        q8("hidden_correction.down_proj.weight", {E, C});
        add("hidden_correction.hidden_norm.weight", {E}, true);
        add("hidden_correction.embed_norm.weight", {E}, true);
    }
    if (d.logit_correction) {
        q8("logit_correction.gate_proj.weight", {L, 2 * E});
        q8("logit_correction.up_proj.weight", {L, 2 * E});
        q8("logit_correction.down_proj.weight", {R, L});
        q8("logit_correction.out_proj.weight", {(uint64_t) d.vocab, R});
        add("logit_correction.hidden_norm.weight", {E}, true);
        add("logit_correction.embed_norm.weight", {E}, true);
        add("logit_correction.slot_scale", {(uint64_t) d.lc_slots}, true);
    }
    add("confidence_head.proj.weight", {1, E + (d.conf_with_lc ? R : 0)}, true);
    add("confidence_head.proj.bias", {1}, true);
    return v;
}

bool dfly_check_shapes(const std::map<std::string, DflyTensor>& tensors, DflyDims& d, std::string& err) {
    auto shape = [&](const char* n) -> const std::vector<uint64_t>* {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second.shape;
    };
    const auto *fn = shape("final_norm.weight"), *gp = shape("0.mlp.gate_proj.weight"), *qa = shape("0.self_attn.q_a_proj.weight"),
               *lg = shape("0.self_attn.linear_gate.weight");
    if (!fn || fn->size() != 1 || !gp || gp->size() != 2 || !qa || qa->size() != 2 || !lg || lg->size() != 2) {
        err = "dfly: tensors final_norm, 0.mlp.gate_proj, 0.self_attn.q_a_proj or 0.self_attn.linear_gate are missing";
        return false;
    }
    if ((*fn)[0] == 0 || (*gp)[0] == 0 || (*qa)[0] == 0 || (*lg)[0] == 0 || (*lg)[0] % 256 != 0) {
        err = "dfly: one or more drafter dimensions are zero or not aligned";
        return false;
    }
    d.E = (int) (*fn)[0];
    d.ffn = (int) (*gp)[0];
    d.q_lora = (int) (*qa)[0];
    d.heads = (int) ((*lg)[0] / 256);
    if (d.hidden_correction) {
        const auto* hg = shape("hidden_correction.gate_proj.weight");
        if (!hg || hg->size() != 2 || (*hg)[0] == 0) {
            err = "dfly: no hidden_correction.gate_proj.weight to size the hidden correction from";
            return false;
        }
        d.hc_ffn = (int) (*hg)[0];
    } else {
        d.hc_ffn = 0;
    }
    if (d.logit_correction) {
        const auto *lgq = shape("logit_correction.gate_proj.weight"), *ldown = shape("logit_correction.down_proj.weight"),
                   *ls = shape("logit_correction.slot_scale"), *lo = shape("logit_correction.out_proj.weight");
        if (!lgq || lgq->size() != 2 || !ldown || ldown->size() != 2 || !ls || ls->size() != 1 || !lo || lo->size() != 2) {
            err = "dfly: the logit correction's tensors are missing";
            return false;
        }
        const int ffn = (int) (*lgq)[0], rank = (int) (*ldown)[0], slots = (int) (*ls)[0];
        if (ffn < 1 || rank < 1 || slots < 1 || (d.lc_ffn > 0 && d.lc_ffn != ffn) || (d.lc_rank > 0 && d.lc_rank != rank) ||
            (d.lc_slots > 0 && d.lc_slots != slots)) {
            err = "dfly: the record's logit correction sizes disagree with its tensors";
            return false;
        }
        d.lc_ffn = ffn;
        d.lc_rank = rank;
        d.lc_slots = slots;
        if (d.vocab == 0) d.vocab = (int) (*lo)[0];
    }
    if (d.conf_with_lc && !d.logit_correction) {
        err = "dfly: confidence_head_with_lc needs the logit correction";
        return false;
    }
    for (const DflySpec& s : dfly_specs(d)) {
        auto it = tensors.find(s.name);
        if (it == tensors.end()) {
            err = "dfly: no tensor " + s.name;
            return false;
        }
        if (it->second.shape != s.shape || it->second.bytes != s.elems() * 2) {
            err = "dfly: tensor " + s.name + " has another shape than the drafter's";
            return false;
        }
    }
    return true;
}

bool dfly_draft_loop(int n, int32_t anchor, const std::function<bool(int, int32_t, int32_t&, float&, bool&)>& step, int32_t* ids,
                     float* conf, int& made) {
    int32_t prev = anchor;
    for (made = 0; made < n; ++made) {
        bool go = true;
        if (!step(made, prev, ids[made], conf[made], go)) return false;
        if (!go) break;
        prev = ids[made];
    }
    return true;
}

void dfly_finish_flags(program::CommonOptions& o) {
    core::ModelFile file;
    std::string err;
    const bool opened = !o.model.empty() && file.open(o.model, err);
    const bool drafter = opened && file.find("dfly") != nullptr;
    // the pack's block size: DFly2's 6 unless meta.dfly2 says otherwise (DFly2.1: 8)
    int block = kDflyBlock;
    if (drafter && file.load_meta(err)) {
        const core::Json* d2 = file.meta().get("dfly2");
        const core::Json* b = d2 && d2->is_object() ? d2->get("block_size") : nullptr;
        if (b && b->is_number() && b->num() >= 2 && b->num() <= kDflyMaxBlock) block = (int) b->num();
    }
    // the pack's drafter offers a whole block (the window policy takes the rows that pay) unless --spec caps it;
    // prompt lookup (suffix_draft) can fill up to kDflyMaxWindow rows even when the pack carries no drafter
    if (!o.spec_given) {
        o.spec = drafter ? (o.suffix_draft > 0 ? kDflyMaxWindow : block) : (o.suffix_draft > 0 ? kDflyMaxWindow : 0);
        if (opened && !drafter)
            basalt::log::info("basalt hy4flash", "no dfly section: %s", o.spec >= 2 ? "prompt lookup" : "plain decode");
    }
    if (o.spec >= 2 && o.spec_oracle.empty() && !drafter && o.suffix_draft <= 0) {
        basalt::log::warn("basalt hy4flash", "--spec %d off: the pack has no dfly section", o.spec);
        o.spec = 0;
    }
}

}  // namespace basalt::models::hy4flash
