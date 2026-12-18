// include/basalt/program/cvec_extract.hpp - shared tokenizer + session glue for --decensor extraction.
#pragma once

#include "basalt/core/cvec.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/tokenizer.hpp"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::program {

/// Returns a lazy tokenizer callback bound to `model_file`'s embedded tokenizer and `adapter`'s pre-tokenizer rules.
inline basalt::core::DecensorTokenizeFn make_cvec_tokenizer(const basalt::core::ModelFile& model_file,
                                                        const basalt::model::ModelAdapter* adapter) {
    struct State {
        Tokenizer tok;
        bool loaded = false;
    };
    auto st = std::make_shared<State>();
    return [&model_file, adapter, st](std::string_view text, bool parse_special, std::vector<int32_t>& out,
                                      std::string& terr) -> bool {
        if (!st->loaded) {
            std::vector<uint8_t> vj, mj, tj, cj;
            if (!basalt::core::read_range(model_file.range("tokenizer/vocab.json"), vj, terr) ||
                !basalt::core::read_range(model_file.range("tokenizer/merges.txt"), mj, terr) ||
                !basalt::core::read_range(model_file.range("tokenizer/token_type.json"), tj, terr))
                return false;
            basalt::model::ModelAdapter::PreTokenizer pre =
                adapter ? adapter->pretokenizer() : basalt::model::ModelAdapter::PreTokenizer{};
            if (adapter && basalt::core::read_range(model_file.range("tokenizer/tokenizer.json"), cj, terr)) {
                const std::string_view json((const char*) cj.data(), cj.size());
                for (const auto& p : adapter->pretokenizers()) {
                    if (p.name != nullptr && json.find("\"pre\": \"" + std::string(p.name) + "\"") != std::string_view::npos) {
                        pre = p;
                        break;
                    }
                }
            }
            st->tok.set_pretokenize(pre.split);
            st->tok.set_ignore_merges(pre.ignore_merges);
            st->tok.set_sentencepiece(pre.sentencepiece);
            if (!st->tok.load(std::string_view((const char*) vj.data(), vj.size()),
                              std::string_view((const char*) mj.data(), mj.size()),
                              std::string_view((const char*) tj.data(), tj.size()), terr))
                return false;
            st->loaded = true;
        }
        return st->tok.encode(text, parse_special, {}, {}, out, terr);
    };
}

/// Applies control vectors / `--decensor` using `sess` as the extraction runner on a cold cache miss.
inline bool apply_cvec_with_session(const basalt::core::CvecConfig& cfg, const basalt::core::ModelFile& model_file,
                                    const std::string& model_path, const basalt::model::ModelAdapter* adapter,
                                    const std::string& arch, int64_t n_layers, int64_t n_embd, int64_t n_vocab,
                                    int64_t hc, const std::vector<int>& devs, basalt::model::ModelSession& sess,
                                    bool& ran_extract, std::string& summary, std::string& err) {
    ran_extract = false;
    auto tok_fn = make_cvec_tokenizer(model_file, adapter);
    auto run_fn = [&](const std::vector<int32_t>& toks, std::string& perr) -> bool {
        ran_extract = true;
        if (const basalt::model::Result kb = sess.kv_back((int64_t) toks.size() + 2); !kb.ok()) {
            perr = kb.message;
            return false;
        }
        std::vector<int32_t> padded = toks;
        padded.push_back(0);
        basalt::model::PrefillRequest pr;
        pr.tokens = padded.data();
        pr.n_tokens = (int) toks.size();
        pr.pos = 0;
        pr.total_tokens = (int) toks.size();
        pr.rows_after = 0;
        pr.more = true;
        const basalt::model::Result pr_res = sess.prefill_chunk(pr);
        if (!pr_res.ok()) {
            perr = pr_res.message;
            return false;
        }
        return true;
    };
    return basalt::core::apply_cvec_or_decensor(cfg, model_file, model_path, arch, n_layers, n_embd, n_vocab, hc, devs,
                                                tok_fn, run_fn, summary, err);
}

}  // namespace basalt::program
