#pragma once

#include <battlemage/architecture_seams.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace battlemage {

// Verified NemoChonk / BattleTendency configuration (native Mistral `params.json` or
// HF-style aliases). This is a pure data parser: no weights are loaded here.
//
// Important layout fact from upstream `params.json`:
//   `n_layers` = 72 sublayers, laid out by `hybrid_layer_pattern` (one symbol per
//   sublayer). Mixer symbols 'M' (GDP-3) / '*' (sparse MQA) start a decoder block
//   (40 blocks total). An FFN symbol following a mixer attaches to that block:
//     '-' = dense clamped-ReLU2 MLP (its own sublayer tensor index)
//     'E' = shortcut latent MoE (fused into the mixer's tensor index)
//   No FFN symbol => mixer-only block.

enum class NemoMixerType : std::uint8_t {
    GDP3 = 0,       // 'M'
    SparseMQA = 1,  // '*'
};

enum class NemoFfnType : std::uint8_t {
    None = 0,
    DenseClampedReLU2 = 1,  // '-'
    ShortcutLatentMoE = 2,  // 'E'
};

enum class NemoDsaSharing : std::uint8_t {
    Off = 0,
    Full = 1,
    Shared = 2,
};

struct NemoDsaSpec {
    int topk = 2048;
    int n_heads = 4;
    int head_dim = 128;
    int rope_head_dim = 0;
    bool match_nope = true;
    bool ssmax_scaling = false;
    double norm_eps = 1e-6;
    bool fp8_indexer = true;
    bool fp8_kv_cache = true;
    std::string sharing_raw;
    std::vector<NemoDsaSharing> sharing;
};

struct NemoGdpSpec {
    int n_qk_heads = 24;
    int n_v_heads = 24;
    int qk_head_dim = 128;
    int v_head_dim = 64;
    int conv_kernel_size = 4;
    int num_householder = 3;
    std::string output_gate = "mamba2";
    std::string decay_activation = "softplus";
    bool has_decay_lower_bound = false;
    double decay_lower_bound = 0.0;
};

struct NemoResidualSpec {
    int num_residuals = 3;
    bool wide_embedding = false;
    double write_init_scale = 0.01;
    double retention_init = 0.999;
    double max_forget = 0.1;
    bool has_residual_discount = false;
    double residual_discount = 0.0;
};

struct NemoMoeSpec {
    int num_experts = 512;
    int num_experts_per_tok = 10;
    int num_expert_groups = 1;
    int num_expert_groups_per_tok = 1;
    double routed_scale = 3.16;
    int expert_hidden_dim = 4096;
    int num_shared_experts = 1;
    int expert_latent_dim = 768;
    bool expert_latent_rms_norm = true;
    bool shortcut_moe_pos1 = true;
    bool use_load_balancing_bias = true;
    std::string experts_fake_quant = "mxfp4";
    std::string renorm_strategy = "NORMALIZED_SIGMOID";
    std::string router_bias_space = "score";
};

struct NemoMtpSpec {
    bool present = false;
    int n_layers = 1;
    int depth = 3;
    std::string target_activation_layers = "-1";
    std::string norm_strategy = "megatron";
    std::string nope = "nope";
    bool is_moe = true;
    bool shortcut_moe = true;
    NemoDsaSpec dsa;
};

struct NemoVisionSpec {
    bool present = false;
    int image_token_id = 10;
    int image_break_token_id = 12;
    int image_end_token_id = 13;
    int intermediate_size = 6144;
    int num_hidden_layers = 30;
    int num_attention_heads = 16;
    int hidden_size = 2048;
    int num_channels = 3;
    int image_size = 1540;
    int max_image_size = 1540;
    int patch_size = 14;
    int spatial_merge_size = 2;
    double rope_theta = 10000.0;
    std::string mm_projector_id = "patch_merge";
    bool add_pre_mm_projector_layer_norm = true;
    bool adapter_bias = false;
    bool projector_gelu_tanh_approximate = true;
};

struct NemoQuantSpec {
    std::string qscheme_act = "BLOCK";
    std::string qformat_weight = "fp8_e4m3";
    std::string qscheme_weight = "BLOCK";
    std::string qformat_act = "fp8_e4m3";
    bool qdynamic_act = true;
    bool use_ue8m0_for_qscales = true;
    int block_size_out = 1;
    int block_size_in = 32;
    bool quantize_kv_a = false;
    bool quantize_attn_projections = true;
    bool quantize_indexer_q_projection = true;
    bool pack_mxfp4_routed_experts = true;
};

struct NemoBlockSpec {
    int block_index = -1;
    // Pattern symbol indices (0 .. num_sublayers-1).
    int mixer_sublayer = -1;
    int ffn_symbol_sublayer = -1;
    // Index used by checkpoint tensor names `layers.<idx>.*`:
    //   GDP / sparse MQA: mixer_sublayer
    //   dense FFN:        ffn_symbol_sublayer (its own tensor layer index)
    //   shortcut MoE:     mixer_sublayer (fused in the mixer's tensor layer index)
    //   no FFN:           -1
    int ffn_tensor_sublayer = -1;
    NemoMixerType mixer = NemoMixerType::GDP3;
    NemoFfnType ffn = NemoFfnType::None;
    NemoDsaSharing dsa_sharing = NemoDsaSharing::Off;
    bool use_sparse_mqa = false;
    bool has_indexer = false;

    bool is_moe() const { return ffn == NemoFfnType::ShortcutLatentMoE; }
    bool is_dense_ffn() const { return ffn == NemoFfnType::DenseClampedReLU2; }
    bool has_ffn() const { return ffn != NemoFfnType::None; }
};

struct NemoChonkConfig {
    bool valid = false;
    std::string error;

    // Core dimensions.
    int dim = 3072;
    int n_sublayers = 0;  // pattern length (72)
    int n_blocks = 0;     // mixer blocks (40)
    int declared_n_layers = 0;
    int head_dim = 256;
    int hidden_dim = 12288;
    int n_heads = 16;
    int n_kv_heads = 1;
    double rope_theta = 10000.0;
    double norm_eps = 1e-5;
    int vocab_size = 262144;
    bool tied_embeddings = false;
    int max_position_embeddings = 1048576;
    std::string nope = "nope";
    bool ssmax_scaling = false;
    bool lerope = false;
    bool unemb_logits_in_fp32 = true;
    bool ffn_squared_relu = true;
    double squared_relu_tanh_clamp_scale = 16.0;
    std::string layer_naming_convention = "megatron";
    std::string ffn_type = "squared_relu";

    NemoDsaSpec dsa;
    NemoGdpSpec gdp;
    NemoResidualSpec residual;
    NemoMoeSpec moe;
    NemoMtpSpec mtp;
    NemoVisionSpec vision;
    NemoQuantSpec quant;

    // Verified hybrid layout.
    std::string hybrid_layer_pattern;
    std::vector<int> sublayer_to_block;           // size n_sublayers -> block index
    std::vector<NemoBlockSpec> blocks;            // size n_blocks (40)

    // Assigned sublayer indices for the checkpoint traversal order.
    std::vector<int> block_tensor_sublayers;      // tensor layer index per block (mixer)

    // Convenience counts (derived, validated in parse).
    int count_mixers(NemoMixerType kind) const;
    int count_ffns(NemoFfnType kind) const;
    int mixer_only_count() const;
    int moe_layers() const;
    int dense_ffn_layers() const;

    // Project onto the shared runtime seams (`architecture_seams.h`).
    ModelSeams to_model_seams() const;
    std::string summary() const;
};

// Strict parse of native `params.json` (or HF-style config with equivalent fields).
bool parse_nemochonk_config_json(std::string_view json_text, NemoChonkConfig& out,
                                 std::string* error = nullptr);

// Reads a `params.json` / `config.json` file (no weights, no directory search).
bool load_nemochonk_config_file(const std::string& path, NemoChonkConfig& out,
                                std::string* error = nullptr);

} // namespace battlemage
