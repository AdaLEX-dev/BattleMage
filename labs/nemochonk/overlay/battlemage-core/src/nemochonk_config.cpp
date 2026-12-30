#include <battlemage/nemochonk.h>

#include <battlemage/json.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

namespace battlemage {

namespace {

struct Ctx {
    std::string& err;
    bool ok = true;

    void fail(std::string msg) {
        if (ok) {
            ok = false;
            err = std::move(msg);
        }
    }
};

int int_field(Ctx& c, const JsonValue& o, std::string_view key, int def, const std::string& path) {
    const JsonValue* v = o.find(key);
    if (!v) return def;
    if (!v->is_number()) {
        c.fail(path + ": expected integer");
        return def;
    }
    const double d = v->number;
    if (!std::isfinite(d) || std::floor(d) != d ||
        d < static_cast<double>(std::numeric_limits<int>::min()) ||
        d > static_cast<double>(std::numeric_limits<int>::max())) {
        c.fail(path + ": expected int32 range integer");
        return def;
    }
    return static_cast<int>(d);
}

int int_alias(Ctx& c, const JsonValue& o, std::string_view key, std::string_view alias, int def,
              const std::string& path) {
    if (o.contains(key)) return int_field(c, o, key, def, path);
    if (o.contains(alias)) return int_field(c, o, alias, def, path);
    return def;
}

double double_field(Ctx& c, const JsonValue& o, std::string_view key, double def, const std::string& path) {
    const JsonValue* v = o.find(key);
    if (!v) return def;
    if (!v->is_number()) {
        c.fail(path + ": expected number");
        return def;
    }
    return v->number;
}

double double_alias(Ctx& c, const JsonValue& o, std::string_view key, std::string_view alias, double def,
                    const std::string& path) {
    if (o.contains(key)) return double_field(c, o, key, def, path);
    if (o.contains(alias)) return double_field(c, o, alias, def, path);
    return def;
}

bool bool_field(Ctx& c, const JsonValue& o, std::string_view key, bool def, const std::string& path) {
    const JsonValue* v = o.find(key);
    if (!v) return def;
    if (!v->is_bool()) {
        c.fail(path + ": expected boolean");
        return def;
    }
    return v->boolean;
}

bool bool_alias(Ctx& c, const JsonValue& o, std::string_view key, std::string_view alias, bool def,
                const std::string& path) {
    if (o.contains(key)) return bool_field(c, o, key, def, path);
    if (o.contains(alias)) return bool_field(c, o, alias, def, path);
    return def;
}

std::string string_field(Ctx& c, const JsonValue& o, std::string_view key, std::string def,
                         const std::string& path) {
    const JsonValue* v = o.find(key);
    if (!v) return def;
    if (!v->is_string()) {
        c.fail(path + ": expected string");
        return def;
    }
    return v->string;
}

// Returns nullptr when missing or null; an existing non-object value is an error.
const JsonValue* object_field(Ctx& c, const JsonValue& o, std::string_view key, const std::string& path) {
    const JsonValue* v = o.find(key);
    if (!v || v->is_null()) return nullptr;
    if (!v->is_object()) {
        c.fail(path + ": expected object");
        return nullptr;
    }
    return v;
}

bool parse_dsa(Ctx& c, const JsonValue& o, const std::string& path, NemoDsaSpec& dsa, bool expect_sharing) {
    dsa.topk = int_field(c, o, "topk", dsa.topk, path + ".topk");
    dsa.n_heads = int_field(c, o, "n_heads", dsa.n_heads, path + ".n_heads");
    dsa.head_dim = int_field(c, o, "head_dim", dsa.head_dim, path + ".head_dim");
    dsa.rope_head_dim = int_field(c, o, "rope_head_dim", dsa.rope_head_dim, path + ".rope_head_dim");
    dsa.match_nope = bool_field(c, o, "match_nope", dsa.match_nope, path + ".match_nope");
    dsa.ssmax_scaling = bool_field(c, o, "ssmax_scaling", dsa.ssmax_scaling, path + ".ssmax_scaling");
    dsa.norm_eps = double_field(c, o, "norm_eps", dsa.norm_eps, path + ".norm_eps");
    dsa.fp8_indexer = bool_field(c, o, "fp8_indexer", dsa.fp8_indexer, path + ".fp8_indexer");
    dsa.fp8_kv_cache = bool_field(c, o, "fp8_kv_cache", dsa.fp8_kv_cache, path + ".fp8_kv_cache");

    const JsonValue* sharing = o.find("sharing");
    dsa.sharing_raw.clear();
    dsa.sharing.clear();
    if (sharing && !sharing->is_null()) {
        if (!sharing->is_string()) {
            c.fail(path + ".sharing: expected string or null");
            return false;
        }
        dsa.sharing_raw = sharing->string;
        std::size_t start = 0;
        while (start <= dsa.sharing_raw.size()) {
            const std::size_t comma = dsa.sharing_raw.find(',', start);
            const std::string tok = dsa.sharing_raw.substr(
                start, comma == std::string::npos ? std::string::npos : comma - start);
            if (tok == "off") dsa.sharing.push_back(NemoDsaSharing::Off);
            else if (tok == "full") dsa.sharing.push_back(NemoDsaSharing::Full);
            else if (tok == "shared") dsa.sharing.push_back(NemoDsaSharing::Shared);
            else {
                c.fail(path + ".sharing: unknown token '" + tok + "'");
                return false;
            }
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    } else if (expect_sharing) {
        dsa.sharing_raw = "";
    }
    return c.ok;
}

}  // namespace

bool parse_nemochonk_config_json(std::string_view json_text, NemoChonkConfig& out, std::string* error) {
    std::string err;
    Ctx c{err, true};
    out = NemoChonkConfig{};

    JsonValue root;
    if (!JsonValue::parse(json_text, root, &err)) {
        if (error) *error = err;
        return false;
    }
    if (!root.is_object()) {
        if (error) *error = "root: expected JSON object";
        return false;
    }

    out.dim = int_alias(c, root, "dim", "hidden_size", out.dim, "dim");
    out.head_dim = int_field(c, root, "head_dim", out.head_dim, "head_dim");
    out.hidden_dim = int_alias(c, root, "hidden_dim", "intermediate_size", out.hidden_dim, "hidden_dim");
    out.n_heads = int_alias(c, root, "n_heads", "num_attention_heads", out.n_heads, "n_heads");
    out.n_kv_heads = int_alias(c, root, "n_kv_heads", "num_key_value_heads", out.n_kv_heads, "n_kv_heads");
    out.rope_theta = double_field(c, root, "rope_theta", out.rope_theta, "rope_theta");
    out.norm_eps = double_alias(c, root, "norm_eps", "rms_norm_eps", out.norm_eps, "norm_eps");
    out.vocab_size = int_field(c, root, "vocab_size", out.vocab_size, "vocab_size");
    out.tied_embeddings = bool_alias(c, root, "tied_embeddings", "tie_word_embeddings", out.tied_embeddings,
                                     "tied_embeddings");
    out.max_position_embeddings =
        int_field(c, root, "max_position_embeddings", out.max_position_embeddings, "max_position_embeddings");
    out.nope = string_field(c, root, "nope", out.nope, "nope");
    out.ssmax_scaling = bool_field(c, root, "ssmax_scaling", out.ssmax_scaling, "ssmax_scaling");
    out.lerope = bool_field(c, root, "lerope", out.lerope, "lerope");
    out.unemb_logits_in_fp32 =
        bool_field(c, root, "unemb_logits_in_fp32", out.unemb_logits_in_fp32, "unemb_logits_in_fp32");
    out.squared_relu_tanh_clamp_scale = double_field(c, root, "squared_relu_tanh_clamp_scale",
                                                     out.squared_relu_tanh_clamp_scale,
                                                     "squared_relu_tanh_clamp_scale");
    out.layer_naming_convention =
        string_field(c, root, "layer_naming_convention", out.layer_naming_convention, "layer_naming_convention");
    out.ffn_type = string_field(c, root, "ffn_type", out.ffn_type, "ffn_type");
    out.ffn_squared_relu = (out.ffn_type == "squared_relu");
    out.hybrid_layer_pattern = string_field(c, root, "hybrid_layer_pattern", "", "hybrid_layer_pattern");
    out.declared_n_layers = int_field(c, root, "n_layers", -1, "n_layers");

    if (!root.contains("dim") && !root.contains("hidden_size")) c.fail("dim: missing required field");
    if (!root.contains("vocab_size")) c.fail("vocab_size: missing required field");

    if (!c.ok) {
        if (error) *error = err;
        return false;
    }

    // ---- Nested config sections ----
    if (const JsonValue* dsa = object_field(c, root, "dsa", "dsa")) {
        parse_dsa(c, *dsa, "dsa", out.dsa, true);
    }

    if (const JsonValue* gdp = object_field(c, root, "gdp", "gdp")) {
        out.gdp.n_qk_heads = int_field(c, *gdp, "n_qk_heads", out.gdp.n_qk_heads, "gdp.n_qk_heads");
        out.gdp.n_v_heads = int_field(c, *gdp, "n_v_heads", out.gdp.n_v_heads, "gdp.n_v_heads");
        out.gdp.qk_head_dim = int_field(c, *gdp, "qk_head_dim", out.gdp.qk_head_dim, "gdp.qk_head_dim");
        out.gdp.v_head_dim = int_field(c, *gdp, "v_head_dim", out.gdp.v_head_dim, "gdp.v_head_dim");
        out.gdp.conv_kernel_size =
            int_field(c, *gdp, "conv_kernel_size", out.gdp.conv_kernel_size, "gdp.conv_kernel_size");
        out.gdp.num_householder =
            int_field(c, *gdp, "num_householder", out.gdp.num_householder, "gdp.num_householder");
        out.gdp.output_gate = string_field(c, *gdp, "output_gate", out.gdp.output_gate, "gdp.output_gate");
        if (const JsonValue* decay = object_field(c, *gdp, "decay", "gdp.decay")) {
            out.gdp.decay_activation =
                string_field(c, *decay, "activation", out.gdp.decay_activation, "gdp.decay.activation");
            const JsonValue* lb = decay->find("lower_bound");
            if (lb && !lb->is_null()) {
                if (!lb->is_number()) {
                    c.fail("gdp.decay.lower_bound: expected number or null");
                } else {
                    out.gdp.has_decay_lower_bound = true;
                    out.gdp.decay_lower_bound = lb->number;
                }
            }
        }
    }

    if (const JsonValue* residual = object_field(c, root, "residual", "residual")) {
        const JsonValue* discount = residual->find("residual_discount");
        if (discount && !discount->is_null()) {
            if (!discount->is_number()) {
                c.fail("residual.residual_discount: expected number or null");
            } else {
                out.residual.has_residual_discount = true;
                out.residual.residual_discount = discount->number;
            }
        }
        if (const JsonValue* wide = object_field(c, *residual, "wide_residual", "residual.wide_residual")) {
            out.residual.num_residuals =
                int_field(c, *wide, "num_residuals", out.residual.num_residuals, "residual.wide_residual.num_residuals");
            out.residual.wide_embedding =
                bool_field(c, *wide, "wide_embedding", out.residual.wide_embedding, "residual.wide_residual.wide_embedding");
            out.residual.write_init_scale = double_field(c, *wide, "write_init_scale",
                                                         out.residual.write_init_scale,
                                                         "residual.wide_residual.write_init_scale");
            if (const JsonValue* ret = object_field(c, *wide, "retention", "residual.wide_residual.retention")) {
                out.residual.retention_init =
                    double_field(c, *ret, "init", out.residual.retention_init, "residual.wide_residual.retention.init");
                out.residual.max_forget = double_field(c, *ret, "max_forget", out.residual.max_forget,
                                                       "residual.wide_residual.retention.max_forget");
            }
        }
    }

    if (const JsonValue* moe = object_field(c, root, "moe", "moe")) {
        out.moe.num_experts = int_field(c, *moe, "num_experts", out.moe.num_experts, "moe.num_experts");
        out.moe.num_experts_per_tok =
            int_field(c, *moe, "num_experts_per_tok", out.moe.num_experts_per_tok, "moe.num_experts_per_tok");
        out.moe.num_expert_groups =
            int_field(c, *moe, "num_expert_groups", out.moe.num_expert_groups, "moe.num_expert_groups");
        out.moe.num_expert_groups_per_tok = int_field(c, *moe, "num_expert_groups_per_tok",
                                                      out.moe.num_expert_groups_per_tok, "moe.num_expert_groups_per_tok");
        out.moe.routed_scale = double_field(c, *moe, "routed_scale", out.moe.routed_scale, "moe.routed_scale");
        out.moe.expert_hidden_dim =
            int_field(c, *moe, "expert_hidden_dim", out.moe.expert_hidden_dim, "moe.expert_hidden_dim");
        out.moe.num_shared_experts =
            int_field(c, *moe, "num_shared_experts", out.moe.num_shared_experts, "moe.num_shared_experts");
        out.moe.expert_latent_dim =
            int_field(c, *moe, "expert_latent_dim", out.moe.expert_latent_dim, "moe.expert_latent_dim");
        out.moe.expert_latent_rms_norm = bool_field(c, *moe, "expert_latent_rms_norm",
                                                    out.moe.expert_latent_rms_norm, "moe.expert_latent_rms_norm");
        out.moe.shortcut_moe_pos1 =
            bool_field(c, *moe, "shortcut_moe_pos1", out.moe.shortcut_moe_pos1, "moe.shortcut_moe_pos1");
        out.moe.use_load_balancing_bias = bool_field(c, *moe, "use_load_balancing_bias",
                                                     out.moe.use_load_balancing_bias, "moe.use_load_balancing_bias");
        out.moe.experts_fake_quant =
            string_field(c, *moe, "experts_fake_quant", out.moe.experts_fake_quant, "moe.experts_fake_quant");
        out.moe.renorm_strategy =
            string_field(c, *moe, "renorm_strategy", out.moe.renorm_strategy, "moe.renorm_strategy");
        out.moe.router_bias_space =
            string_field(c, *moe, "router_bias_space", out.moe.router_bias_space, "moe.router_bias_space");
    }

    if (const JsonValue* mtp = object_field(c, root, "mtp", "mtp")) {
        out.mtp.present = true;
        out.mtp.n_layers = int_field(c, *mtp, "n_layers", out.mtp.n_layers, "mtp.n_layers");
        out.mtp.depth = int_field(c, *mtp, "depth", out.mtp.depth, "mtp.depth");
        out.mtp.target_activation_layers = string_field(c, *mtp, "target_activation_layers",
                                                        out.mtp.target_activation_layers,
                                                        "mtp.target_activation_layers");
        out.mtp.norm_strategy = string_field(c, *mtp, "norm_strategy", out.mtp.norm_strategy, "mtp.norm_strategy");
        out.mtp.nope = string_field(c, *mtp, "nope", out.mtp.nope, "mtp.nope");
        out.mtp.is_moe = bool_field(c, *mtp, "is_moe", out.mtp.is_moe, "mtp.is_moe");
        out.mtp.shortcut_moe = bool_field(c, *mtp, "shortcut_moe", out.mtp.shortcut_moe, "mtp.shortcut_moe");
        out.mtp.dsa.fp8_kv_cache = false;
        if (const JsonValue* mdsa = object_field(c, *mtp, "dsa", "mtp.dsa")) {
            parse_dsa(c, *mdsa, "mtp.dsa", out.mtp.dsa, false);
        }
    }

    if (const JsonValue* vis = object_field(c, root, "vision_encoder", "vision_encoder")) {
        out.vision.present = true;
        out.vision.image_token_id = int_field(c, *vis, "image_token_id", out.vision.image_token_id,
                                              "vision_encoder.image_token_id");
        out.vision.image_break_token_id = int_field(c, *vis, "image_break_token_id", out.vision.image_break_token_id,
                                                    "vision_encoder.image_break_token_id");
        out.vision.image_end_token_id = int_field(c, *vis, "image_end_token_id", out.vision.image_end_token_id,
                                                  "vision_encoder.image_end_token_id");
        out.vision.intermediate_size =
            int_field(c, *vis, "intermediate_size", out.vision.intermediate_size, "vision_encoder.intermediate_size");
        out.vision.num_hidden_layers = int_field(c, *vis, "num_hidden_layers", out.vision.num_hidden_layers,
                                                "vision_encoder.num_hidden_layers");
        out.vision.num_attention_heads = int_field(c, *vis, "num_attention_heads", out.vision.num_attention_heads,
                                                   "vision_encoder.num_attention_heads");
        out.vision.hidden_size =
            int_field(c, *vis, "hidden_size", out.vision.hidden_size, "vision_encoder.hidden_size");
        out.vision.num_channels =
            int_field(c, *vis, "num_channels", out.vision.num_channels, "vision_encoder.num_channels");
        out.vision.image_size = int_field(c, *vis, "image_size", out.vision.image_size, "vision_encoder.image_size");
        out.vision.max_image_size =
            int_field(c, *vis, "max_image_size", out.vision.max_image_size, "vision_encoder.max_image_size");
        out.vision.patch_size = int_field(c, *vis, "patch_size", out.vision.patch_size, "vision_encoder.patch_size");
        out.vision.spatial_merge_size =
            int_field(c, *vis, "spatial_merge_size", out.vision.spatial_merge_size, "vision_encoder.spatial_merge_size");
        out.vision.rope_theta = double_field(c, *vis, "rope_theta", out.vision.rope_theta, "vision_encoder.rope_theta");
        out.vision.mm_projector_id =
            string_field(c, *vis, "mm_projector_id", out.vision.mm_projector_id, "vision_encoder.mm_projector_id");
        out.vision.add_pre_mm_projector_layer_norm = bool_field(c, *vis, "add_pre_mm_projector_layer_norm",
                                                                out.vision.add_pre_mm_projector_layer_norm,
                                                                "vision_encoder.add_pre_mm_projector_layer_norm");
        out.vision.adapter_bias = bool_field(c, *vis, "adapter_bias", out.vision.adapter_bias,
                                             "vision_encoder.adapter_bias");
        out.vision.projector_gelu_tanh_approximate =
            bool_field(c, *vis, "projector_gelu_tanh_approximate", out.vision.projector_gelu_tanh_approximate,
                       "vision_encoder.projector_gelu_tanh_approximate");
    }

    if (const JsonValue* q = object_field(c, root, "quantization", "quantization")) {
        out.quant.qscheme_act = string_field(c, *q, "qscheme_act", out.quant.qscheme_act, "quantization.qscheme_act");
        out.quant.qformat_weight =
            string_field(c, *q, "qformat_weight", out.quant.qformat_weight, "quantization.qformat_weight");
        out.quant.qscheme_weight =
            string_field(c, *q, "qscheme_weight", out.quant.qscheme_weight, "quantization.qscheme_weight");
        out.quant.qformat_act = string_field(c, *q, "qformat_act", out.quant.qformat_act, "quantization.qformat_act");
        out.quant.qdynamic_act = bool_field(c, *q, "qdynamic_act", out.quant.qdynamic_act, "quantization.qdynamic_act");
        out.quant.use_ue8m0_for_qscales = bool_field(c, *q, "use_ue8m0_for_qscales", out.quant.use_ue8m0_for_qscales,
                                                     "quantization.use_ue8m0_for_qscales");
        out.quant.block_size_out =
            int_field(c, *q, "block_size_out", out.quant.block_size_out, "quantization.block_size_out");
        out.quant.block_size_in =
            int_field(c, *q, "block_size_in", out.quant.block_size_in, "quantization.block_size_in");
        out.quant.quantize_kv_a = bool_field(c, *q, "quantize_kv_a", out.quant.quantize_kv_a,
                                             "quantization.quantize_kv_a");
        out.quant.quantize_attn_projections = bool_field(c, *q, "quantize_attn_projections",
                                                         out.quant.quantize_attn_projections,
                                                         "quantization.quantize_attn_projections");
        out.quant.quantize_indexer_q_projection =
            bool_field(c, *q, "quantize_indexer_q_projection", out.quant.quantize_indexer_q_projection,
                       "quantization.quantize_indexer_q_projection");
    }
    if (const JsonValue* conv = object_field(c, root, "converted", "converted")) {
        out.quant.pack_mxfp4_routed_experts =
            bool_field(c, *conv, "PackMxfp4RoutedExperts", out.quant.pack_mxfp4_routed_experts,
                       "converted.PackMxfp4RoutedExperts");
    }

    // ---- Validation of scalar dimensions ----
    if (out.hybrid_layer_pattern.empty()) c.fail("hybrid_layer_pattern: missing or empty");
    if (out.dim <= 0) c.fail("dim: must be positive");
    if (out.vocab_size <= 0) c.fail("vocab_size: must be positive");
    if (out.n_heads <= 0) c.fail("n_heads: must be positive");
    if (out.n_kv_heads <= 0) c.fail("n_kv_heads: must be positive");
    if (out.head_dim <= 0) c.fail("head_dim: must be positive");
    if (out.norm_eps <= 0.0) c.fail("norm_eps: must be positive");
    if (out.gdp.n_qk_heads <= 0 || out.gdp.n_v_heads <= 0) c.fail("gdp: heads must be positive");
    if (out.gdp.qk_head_dim <= 0 || out.gdp.v_head_dim <= 0) c.fail("gdp: head dims must be positive");
    if (out.gdp.conv_kernel_size <= 0) c.fail("gdp.conv_kernel_size: must be positive");
    if (out.gdp.num_householder <= 0) c.fail("gdp.num_householder: must be positive");
    if (out.residual.num_residuals <= 0) c.fail("residual.wide_residual.num_residuals: must be positive");
    if (out.moe.num_experts <= 0 || out.moe.num_experts_per_tok <= 0 ||
        out.moe.num_experts_per_tok > out.moe.num_experts) {
        c.fail("moe: require 0 < num_experts_per_tok <= num_experts");
    }
    if (out.moe.expert_hidden_dim <= 0 || out.moe.expert_latent_dim <= 0) {
        c.fail("moe: expert dims must be positive");
    }
    if (out.mtp.present && (out.mtp.n_layers <= 0 || out.mtp.depth <= 0)) {
        c.fail("mtp: n_layers and depth must be positive");
    }

    const std::string& pat = out.hybrid_layer_pattern;
    out.n_sublayers = static_cast<int>(pat.size());
    if (out.declared_n_layers > 0 && out.declared_n_layers != out.n_sublayers) {
        c.fail("n_layers (" + std::to_string(out.declared_n_layers) + ") does not match hybrid_layer_pattern length (" +
               std::to_string(out.n_sublayers) + ")");
    }
    if (out.declared_n_layers < 0) out.declared_n_layers = out.n_sublayers;

    if (!c.ok) {
        if (error) *error = err;
        return false;
    }

    // ---- Expand hybrid_layer_pattern (same semantics as Mistral/TandemEngine) ----
    int block = -1;
    out.sublayer_to_block.reserve(pat.size());
    for (std::size_t i = 0; i < pat.size(); ++i) {
        const char ch = pat[i];
        if (ch == 'M' || ch == '*') {
            ++block;
            NemoBlockSpec b;
            b.block_index = block;
            b.mixer_sublayer = static_cast<int>(i);
            b.mixer = (ch == 'M') ? NemoMixerType::GDP3 : NemoMixerType::SparseMQA;
            b.ffn = NemoFfnType::None;
            out.blocks.push_back(b);
            out.sublayer_to_block.push_back(block);
        } else if (ch == '-' || ch == 'E') {
            if (out.blocks.empty() || out.blocks.back().ffn != NemoFfnType::None) {
                c.fail(std::string("hybrid_layer_pattern: unexpected FFN symbol '") + ch + "' at index " +
                       std::to_string(i));
                break;
            }
            NemoBlockSpec& b = out.blocks.back();
            b.ffn_symbol_sublayer = static_cast<int>(i);
            if (ch == '-') {
                b.ffn = NemoFfnType::DenseClampedReLU2;
                b.ffn_tensor_sublayer = static_cast<int>(i);
            } else {
                b.ffn = NemoFfnType::ShortcutLatentMoE;
                // MoE tensors live in the mixer's tensor layer index (fused dual-input sublayer).
                b.ffn_tensor_sublayer = b.mixer_sublayer;
            }
            out.sublayer_to_block.push_back(block);
        } else {
            c.fail(std::string("hybrid_layer_pattern: unknown symbol '") + ch + "' at index " +
                   std::to_string(i));
            break;
        }
    }
    if (out.blocks.empty()) c.fail("hybrid_layer_pattern: no mixer blocks");
    out.n_blocks = static_cast<int>(out.blocks.size());

    // ---- DSA sharing list (72 entries -> block modes, per TandemEngine) ----
    if (!out.dsa.sharing.empty()) {
        if (out.dsa.sharing.size() != pat.size()) {
            c.fail("dsa.sharing: expected " + std::to_string(pat.size()) + " entries, got " +
                   std::to_string(out.dsa.sharing.size()));
        } else {
            std::vector<NemoDsaSharing> block_sharing(out.blocks.size(), NemoDsaSharing::Off);
            std::vector<bool> block_has_sharing(out.blocks.size(), false);
            for (std::size_t i = 0; i < out.dsa.sharing.size(); ++i) {
                const int bi = out.sublayer_to_block[i];
                if (bi < 0 || bi >= out.n_blocks) continue;
                if (out.dsa.sharing[i] == NemoDsaSharing::Full || out.dsa.sharing[i] == NemoDsaSharing::Shared) {
                    block_sharing[static_cast<std::size_t>(bi)] = out.dsa.sharing[i];
                    block_has_sharing[static_cast<std::size_t>(bi)] = true;
                }
            }
            for (NemoBlockSpec& b : out.blocks) {
                if (b.mixer != NemoMixerType::SparseMQA) continue;
                // Matches reference behavior: full-attention blocks default to "full" unless the
                // sharing list marks them full/shared.
                NemoDsaSharing mode = NemoDsaSharing::Full;
                if (block_has_sharing[static_cast<std::size_t>(b.block_index)]) {
                    mode = block_sharing[static_cast<std::size_t>(b.block_index)];
                }
                b.dsa_sharing = mode;
            }
        }
    } else {
        // No sharing metadata: every sparse MQA block gets full sparse attention + indexer.
        for (NemoBlockSpec& b : out.blocks) {
            if (b.mixer == NemoMixerType::SparseMQA) b.dsa_sharing = NemoDsaSharing::Full;
        }
    }

    for (NemoBlockSpec& b : out.blocks) {
        b.use_sparse_mqa = (b.mixer == NemoMixerType::SparseMQA &&
                            (b.dsa_sharing == NemoDsaSharing::Full || b.dsa_sharing == NemoDsaSharing::Shared));
        b.has_indexer = (b.mixer == NemoMixerType::SparseMQA && b.dsa_sharing == NemoDsaSharing::Full);
        if (b.is_moe() && !out.moe.shortcut_moe_pos1) {
            // The actual model is dual-input; keep parsed flag but note unsupported combination.
            c.fail("moe.shortcut_moe_pos1=false is not supported by the NemoChonk layout");
        }
    }

    // Per-block mixer tensor layer index (checkpoint `layers.<idx>`).
    out.block_tensor_sublayers.reserve(out.blocks.size());
    for (const NemoBlockSpec& b : out.blocks) out.block_tensor_sublayers.push_back(b.mixer_sublayer);

    if (!c.ok) {
        if (error) *error = err;
        out.valid = false;
        return false;
    }
    out.valid = true;
    if (error) error->clear();
    return true;
}

bool load_nemochonk_config_file(const std::string& path, NemoChonkConfig& out, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error) *error = "unable to open config file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    if (!in.good() && !in.eof()) {
        if (error) *error = "failed reading config file: " + path;
        return false;
    }
    return parse_nemochonk_config_json(ss.str(), out, error);
}

int NemoChonkConfig::count_mixers(NemoMixerType kind) const {
    int n = 0;
    for (const auto& b : blocks) {
        if (b.mixer == kind) ++n;
    }
    return n;
}

int NemoChonkConfig::count_ffns(NemoFfnType kind) const {
    int n = 0;
    for (const auto& b : blocks) {
        if (b.ffn == kind) ++n;
    }
    return n;
}

int NemoChonkConfig::mixer_only_count() const { return count_ffns(NemoFfnType::None); }
int NemoChonkConfig::moe_layers() const { return count_ffns(NemoFfnType::ShortcutLatentMoE); }
int NemoChonkConfig::dense_ffn_layers() const { return count_ffns(NemoFfnType::DenseClampedReLU2); }

ModelSeams NemoChonkConfig::to_model_seams() const {
    ModelSeams s;
    s.family = "nemochonk";
    s.n_layers = n_blocks;
    s.n_blocks = n_blocks;
    s.n_sublayers = n_sublayers;
    s.embd_dim = dim;
    s.vocab_size = vocab_size;
    s.tied_embeddings = tied_embeddings;
    s.norm_eps = norm_eps;

    s.residual.streams = residual.num_residuals;
    s.residual.low_rank = 0;
    s.residual.has_hc = false;
    s.residual.retention_init = residual.retention_init;
    s.residual.max_forget = residual.max_forget;
    s.residual.write_init_scale = residual.write_init_scale;
    s.residual.wide_embedding = residual.wide_embedding;

    s.recurrent.kind = MixerKind::GDP_3STEP;  // primary recurrent mixer; sparse MQA is counted separately
    s.recurrent.layers = count_mixers(NemoMixerType::GDP3);
    s.recurrent.state_size = gdp.qk_head_dim;
    s.recurrent.group_count = gdp.n_v_heads;
    s.recurrent.dt_rank = 0;
    s.recurrent.conv_kernel = gdp.conv_kernel_size;
    s.recurrent.num_householder = gdp.num_householder;
    s.recurrent.n_qk_heads = gdp.n_qk_heads;
    s.recurrent.n_v_heads = gdp.n_v_heads;
    s.recurrent.qk_head_dim = gdp.qk_head_dim;
    s.recurrent.v_head_dim = gdp.v_head_dim;
    s.recurrent.mamba2_output_gate = (gdp.output_gate == "mamba2");
    s.recurrent.softplus_decay = (gdp.decay_activation == "softplus");
    s.recurrent.has_decay_lower_bound = gdp.has_decay_lower_bound;
    s.recurrent.decay_lower_bound = gdp.decay_lower_bound;

    s.attention.n_heads = n_heads;
    s.attention.n_kv = n_kv_heads;
    s.attention.head_dim = head_dim;
    s.attention.indexer_heads = dsa.n_heads;
    s.attention.indexer_dim = dsa.head_dim;
    s.attention.indexer_top_k = dsa.topk;
    s.attention.indexer_kpool = 0;
    s.attention.rope_dim = dsa.rope_head_dim;
    s.attention.use_nope = (nope == "nope" || dsa.rope_head_dim == 0);
    s.attention.indexer_rope_dim = dsa.rope_head_dim;
    s.attention.indexer_norm_eps = dsa.norm_eps;
    s.attention.fp8_indexer = dsa.fp8_indexer;
    s.attention.fp8_kv_cache = dsa.fp8_kv_cache;
    s.attention.kv_group_size = 128;
    s.attention.match_nope = dsa.match_nope;
    s.attention.layers = 0;
    for (const auto& b : blocks) {
        if (b.mixer == NemoMixerType::SparseMQA && b.use_sparse_mqa) ++s.attention.layers;
    }

    s.moe.n_expert = moe.num_experts;
    s.moe.n_used = moe.num_experts_per_tok;
    s.moe.ffn_dim = moe.expert_hidden_dim;
    s.moe.shexp_dim = moe.expert_hidden_dim;
    s.moe.latent_dim = moe.expert_latent_dim;
    s.moe.block_count = n_blocks;
    s.moe.dense_mlp_count = dense_ffn_layers();
    s.moe.moe_layer_count = moe_layers();
    s.moe.mixer_only_count = mixer_only_count();
    s.moe.n_shared = moe.num_shared_experts;
    s.moe.routed_scale = moe.routed_scale;
    s.moe.clamp_scale = squared_relu_tanh_clamp_scale;
    s.moe.latent_rms_norm = moe.expert_latent_rms_norm;
    s.moe.dual_input_shortcut = moe.shortcut_moe_pos1;
    s.moe.normalized_sigmoid_router = (moe.renorm_strategy == "NORMALIZED_SIGMOID");
    s.moe.router_bias_space = moe.router_bias_space;

    // PLE is a Qwen4-only feature.
    s.ple = PleSpec{};

    s.spec.has_mtp = mtp.present;
    s.spec.mtp_block = n_blocks;
    s.spec.use_suffix_ngram = true;
    s.spec.draft_max = mtp.present ? std::max(1, mtp.depth) : 4;
    s.spec.mtp_layers = mtp.present ? mtp.n_layers : 0;
    s.spec.mtp_depth = mtp.present ? mtp.depth : 0;
    s.spec.mtp_is_moe = mtp.present && mtp.is_moe;
    s.spec.mtp_shortcut_moe = mtp.present && mtp.shortcut_moe;
    s.spec.draft_head_vocab = mtp.present ? 49152 : 0;  // 48k NVFP4 draft head documented upstream
    return s;
}

std::string NemoChonkConfig::summary() const {
    if (!valid) return "nemochonk(invalid: " + error + ")";
    std::ostringstream os;
    os << "nemochonk blocks=" << n_blocks << " sublayers=" << n_sublayers << " dim=" << dim
       << " gdp=" << count_mixers(NemoMixerType::GDP3) << " sparse_mqa=" << count_mixers(NemoMixerType::SparseMQA)
       << " moe=" << moe_layers() << " dense_ffn=" << dense_ffn_layers() << " mixer_only=" << mixer_only_count()
       << " experts=" << moe.num_experts << "x" << moe.num_experts_per_tok << "(latent=" << moe.expert_latent_dim
       << ") streams=" << residual.num_residuals << " mtp=" << (mtp.present ? 1 : 0);
    return os.str();
}

} // namespace battlemage
