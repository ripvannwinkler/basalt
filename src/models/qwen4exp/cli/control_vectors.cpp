#include "basalt/models/qwen4exp/shared_names.hpp"
#include "control_vectors.hpp"

#include "basalt/core/cvec.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <vector>

namespace basalt::models::qwen4exp::cli {

bool load_control_vectors(const Options& o, const basalt::core::ModelGeometry& g, std::string& summary, std::string& err) {
    std::vector<int> devs;
    for (const auto& c : o.gpus.cards) devs.push_back(c.device);
    if (devs.empty()) devs.push_back(0);
    return basalt::core::load_cvec_files(o.cvec.files, g.n_layers, g.n_embd, g.hc, o.cvec.first, o.cvec.last,
                                         o.cvec.mode, o.cvec.single, devs, "qwen4exp", summary, err);
}

}  // namespace basalt::models::qwen4exp::cli
