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
};

enum class MixerKind : std::uint8_t {
    GDN_1STEP = 0,     // Qwen4 Gated DeltaNet (1-step recurrence)
    GDP_3STEP = 1,     // NemoChonk 3-step GDP mixer
    NONE = 2,
};

struct RecurrentSpec {
    MixerKind kind = MixerKind::NONE;
    int state_size = 128;
    int group_count = 16;
    int dt_rank = 32;
    int conv_kernel = 4;
    int layers = 0;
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
};

struct MoeSpec {
    int n_expert = 0;
    int n_used = 8;
    int ffn_dim = 512;
    int shexp_dim = 512;
    int latent_dim = 0;    // 0 = direct, 768 = NemoChonk shortcut latent
    int block_count = 0;
    int dense_mlp_count = 0;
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
};

struct ModelSeams {
    std::string family = "qwen4exp";
    int n_layers = 0;
    int embd_dim = 0;
    int vocab_size = 0;
    ResidualSpec residual;
    RecurrentSpec recurrent;
    AttnSpec attention;
    MoeSpec moe;
    PleSpec ple;
    SpecDecodeSpec spec;

    std::string summary() const {
        return "family=" + family + " layers=" + std::to_string(n_layers) +
               " hc_streams=" + std::to_string(residual.streams) +
               " mixer=" + (recurrent.kind == MixerKind::GDN_1STEP ? "gdn_1step" :
                            recurrent.kind == MixerKind::GDP_3STEP ? "gdp_3step" : "none") +
               " moe=" + std::to_string(moe.n_expert) + "x" + std::to_string(moe.n_used) +
               (moe.latent_dim > 0 ? ("(latent=" + std::to_string(moe.latent_dim) + ")") : "") +
               " ple=" + std::to_string(ple.enabled ? 1 : 0) +
               " mtp=" + std::to_string(spec.has_mtp ? 1 : 0);
    }
};

} // namespace battlemage
