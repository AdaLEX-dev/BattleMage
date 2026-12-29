#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace battlemage {

// Data-driven architecture seams shared across Qwen4, NemoChonk/BattleTendency,
// and future sibling models (see docs/architecture-seams.md).

struct ResidualSpec {
    int streams = 4;       // 4 = Qwen4 Hyper-Connections, 3 = NemoChonk, 1 = plain residual
    int low_rank = 256;
    bool has_hc = true;
    // NemoChonk static-logit wide residual: read = sum_s sigmoid(read_logit[s]) * R_s,
    // write: R_s = (1 - max_forget * sigmoid(-retention_logit[s])) * R_s + 2*sigmoid(write_logit[s]) * u.
    double retention_init = 0.0;
    double max_forget = 0.0;
    double write_init_scale = 0.0;
    bool wide_embedding = false;
};

enum class MixerKind : std::uint8_t {
    GDN_1STEP = 0,     // Qwen4 Gated DeltaNet (1-step recurrence)
    GDP_3STEP = 1,     // NemoChonk 3-step GDP mixer
    SPARSE_MQA = 2,    // NemoChonk sparse multi-query full attention + DSA indexer
    NONE = 3,
};

struct RecurrentSpec {
    MixerKind kind = MixerKind::NONE;
    int state_size = 128;
    int group_count = 16;
    int dt_rank = 32;
    int conv_kernel = 4;
    int layers = 0;
    // GDP-3 geometry / parameterization (NemoChonk)
    int num_householder = 0;
    int n_qk_heads = 0;
    int n_v_heads = 0;
    int qk_head_dim = 0;
    int v_head_dim = 0;
    bool mamba2_output_gate = false;
    bool softplus_decay = true;
    bool has_decay_lower_bound = false;
    double decay_lower_bound = 0.0;
};

struct AttnSpec {
    int n_heads = 0;
    int n_kv = 0;
    int head_dim = 0;
    int indexer_heads = 0;
    int indexer_dim = 0;
    int indexer_top_k = 0;
    int indexer_kpool = 0;
    int rope_dim = 0;
    bool use_nope = false;
    int layers = 0;
    // DSA / sparse MQA details (NemoChonk)
    int indexer_rope_dim = 0;
    double indexer_norm_eps = 0.0;
    bool fp8_indexer = false;
    bool fp8_kv_cache = false;
    int kv_group_size = 128;
    bool match_nope = false;
};

struct MoeSpec {
    int n_expert = 0;
    int n_used = 8;
    int ffn_dim = 512;
    int shexp_dim = 512;
    int latent_dim = 0;    // 0 = direct, 768 = NemoChonk shortcut latent
    int block_count = 0;
    int dense_mlp_count = 0;
    // NemoChonk shortcut latent MoE (direct ffn_dim/expert_hidden_dim = 4096)
    int moe_layer_count = 0;
    int mixer_only_count = 0;
    int n_shared = 0;
    double routed_scale = 1.0;
    double clamp_scale = 0.0;
    bool latent_rms_norm = false;
    bool dual_input_shortcut = false;
    bool normalized_sigmoid_router = false;
    std::string router_bias_space;
};

struct PleSpec {
    bool enabled = false;
    int layers = 0;
    int ngram_size = 3;
    int n_heads = 16;
    int head_dim = 128;
    std::vector<std::int64_t> ple_layers;
};

struct SpecDecodeSpec {
    bool has_mtp = false;
    int mtp_block = 40;
    bool use_suffix_ngram = true;
    int draft_max = 4;
    // NemoChonk sequential MTP head
    int mtp_layers = 0;
    int mtp_depth = 0;
    bool mtp_is_moe = false;
    bool mtp_shortcut_moe = false;
    int draft_head_vocab = 0;
};

struct ModelSeams {
    std::string family = "qwen4exp";
    int n_layers = 0;
    int n_blocks = 0;
    int n_sublayers = 0;
    int embd_dim = 0;
    int vocab_size = 0;
    ResidualSpec residual;
    RecurrentSpec recurrent;
    AttnSpec attention;
    MoeSpec moe;
    PleSpec ple;
    SpecDecodeSpec spec;
    bool tied_embeddings = false;
    double norm_eps = 0.0;

    std::string summary() const {
        return "family=" + family + " layers=" + std::to_string(n_layers) +
               " blocks=" + std::to_string(n_blocks) +
               " hc_streams=" + std::to_string(residual.streams) +
               " mixer=" + (recurrent.kind == MixerKind::GDN_1STEP ? "gdn_1step" :
                            recurrent.kind == MixerKind::GDP_3STEP ? "gdp_3step" :
                            recurrent.kind == MixerKind::SPARSE_MQA ? "sparse_mqa" : "none") +
               " moe=" + std::to_string(moe.n_expert) + "x" + std::to_string(moe.n_used) +
               (moe.latent_dim > 0 ? ("(latent=" + std::to_string(moe.latent_dim) + ")") : "") +
               " ple=" + std::to_string(ple.enabled ? 1 : 0) +
               " mtp=" + std::to_string(spec.has_mtp ? 1 : 0);
    }
};

} // namespace battlemage
