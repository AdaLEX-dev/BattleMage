#include <battlemage/nemochonk.h>

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>

using namespace battlemage;

namespace {

bool near(double a, double b, double eps = 1e-12) { return std::fabs(a - b) <= eps; }

const char* kTinyConfig = R"({
  "dim": 64,
  "n_layers": 5,
  "head_dim": 8,
  "hidden_dim": 256,
  "n_heads": 4,
  "n_kv_heads": 1,
  "vocab_size": 128,
  "hybrid_layer_pattern": "M*EM-",
  "dsa": {"topk": 4, "n_heads": 2, "head_dim": 8, "fp8_indexer": true, "fp8_kv_cache": true},
  "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 8, "v_head_dim": 4, "conv_kernel_size": 4, "num_householder": 3},
  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"init": 0.9, "max_forget": 0.2}}},
  "moe": {"num_experts": 8, "num_experts_per_tok": 2, "expert_hidden_dim": 32, "expert_latent_dim": 16},
  "mtp": {"n_layers": 1, "depth": 2, "is_moe": true, "shortcut_moe": true, "dsa": {"topk": 4, "n_heads": 2, "head_dim": 8, "fp8_kv_cache": false}}
})";

}  // namespace

int main(int argc, char** argv) {
    std::cout << "=== Test: NemoChonk config ===\n";

    // Tiny synthetic config: 3 blocks from "M*EM-":
    //   block 0: GDP, mixer-only
    //   block 1: sparse MQA + shortcut MoE (fused tensor sublayer)
    //   block 2: GDP + dense FFN
    {
        NemoChonkConfig cfg;
        std::string err;
        assert(parse_nemochonk_config_json(kTinyConfig, cfg, &err));
        assert(cfg.valid && err.empty());
        assert(cfg.n_blocks == 3 && cfg.n_sublayers == 5);
        assert(cfg.count_mixers(NemoMixerType::GDP3) == 2);
        assert(cfg.count_mixers(NemoMixerType::SparseMQA) == 1);
        assert(cfg.moe_layers() == 1 && cfg.dense_ffn_layers() == 1 && cfg.mixer_only_count() == 1);
        assert(cfg.blocks.size() == 3);
        assert(cfg.blocks[0].mixer == NemoMixerType::GDP3 && cfg.blocks[0].ffn == NemoFfnType::None);
        assert(cfg.blocks[0].mixer_sublayer == 0 && cfg.blocks[0].ffn_tensor_sublayer == -1);
        assert(cfg.blocks[1].mixer == NemoMixerType::SparseMQA &&
               cfg.blocks[1].ffn == NemoFfnType::ShortcutLatentMoE);
        assert(cfg.blocks[1].mixer_sublayer == 1 && cfg.blocks[1].ffn_symbol_sublayer == 2 &&
               cfg.blocks[1].ffn_tensor_sublayer == 1);
        assert(cfg.blocks[1].use_sparse_mqa && cfg.blocks[1].has_indexer);
        assert(cfg.blocks[1].dsa_sharing == NemoDsaSharing::Full);
        assert(cfg.blocks[2].mixer == NemoMixerType::GDP3 &&
               cfg.blocks[2].ffn == NemoFfnType::DenseClampedReLU2);
        assert(cfg.blocks[2].mixer_sublayer == 3 && cfg.blocks[2].ffn_tensor_sublayer == 4);
        assert(cfg.sublayer_to_block == std::vector<int>({0, 1, 1, 2, 2}));
        assert(cfg.mtp.present && cfg.mtp.depth == 2 && !cfg.mtp.dsa.fp8_kv_cache);
        assert(!cfg.vision.present);

        const ModelSeams seams = cfg.to_model_seams();
        assert(seams.family == "nemochonk");
        assert(seams.n_blocks == 3 && seams.n_sublayers == 5 && seams.n_layers == 3);
        assert(seams.residual.streams == 3 && !seams.residual.has_hc);
        assert(near(seams.residual.retention_init, 0.9) && near(seams.residual.max_forget, 0.2));
        assert(seams.recurrent.kind == MixerKind::GDP_3STEP && seams.recurrent.layers == 2);
        assert(seams.recurrent.num_householder == 3 && seams.recurrent.state_size == 8 &&
               seams.recurrent.group_count == 2 && seams.recurrent.conv_kernel == 4);
        assert(seams.recurrent.mamba2_output_gate && seams.recurrent.softplus_decay);
        assert(seams.attention.layers == 1 && seams.attention.n_heads == 4 && seams.attention.n_kv == 1 &&
               seams.attention.head_dim == 8);
        assert(seams.attention.indexer_top_k == 4 && seams.attention.fp8_indexer &&
               seams.attention.fp8_kv_cache && seams.attention.use_nope && seams.attention.kv_group_size == 128);
        assert(seams.moe.n_expert == 8 && seams.moe.n_used == 2 && seams.moe.ffn_dim == 32 &&
               seams.moe.latent_dim == 16 && seams.moe.n_shared == 1);
        assert(seams.moe.moe_layer_count == 1 && seams.moe.dense_mlp_count == 1 && seams.moe.mixer_only_count == 1);
        assert(seams.moe.dual_input_shortcut && seams.moe.latent_rms_norm && seams.moe.normalized_sigmoid_router);
        assert(!seams.ple.enabled);
        assert(seams.spec.has_mtp && seams.spec.mtp_layers == 1 && seams.spec.mtp_depth == 2 &&
               seams.spec.mtp_is_moe && seams.spec.mtp_shortcut_moe);
    }

    // Full verified upstream params fixture (passed by CTest).
    if (argc < 2) {
        std::cerr << "missing fixture path argument\n";
        return 1;
    }
    {
        NemoChonkConfig cfg;
        std::string err;
        if (!load_nemochonk_config_file(argv[1], cfg, &err)) {
            std::cerr << "failed to load fixture: " << err << "\n";
            return 1;
        }
        assert(cfg.valid);
        assert(cfg.dim == 3072 && cfg.hidden_dim == 12288 && cfg.head_dim == 256);
        assert(cfg.n_heads == 16 && cfg.n_kv_heads == 1);
        assert(cfg.vocab_size == 262144 && cfg.max_position_embeddings == 1048576);
        assert(!cfg.tied_embeddings && cfg.unemb_logits_in_fp32);
        assert(near(cfg.rope_theta, 10000.0) && near(cfg.norm_eps, 1e-5));
        assert(cfg.nope == "nope" && cfg.ffn_type == "squared_relu" && cfg.ffn_squared_relu);
        assert(near(cfg.squared_relu_tanh_clamp_scale, 16.0));

        // Hybrid layout: 40 blocks / 72 sublayers.
        assert(cfg.n_sublayers == 72 && cfg.n_blocks == 40 && cfg.declared_n_layers == 72);
        assert(cfg.blocks.size() == 40 && cfg.sublayer_to_block.size() == 72);
        assert(cfg.count_mixers(NemoMixerType::GDP3) == 32);
        assert(cfg.count_mixers(NemoMixerType::SparseMQA) == 8);
        assert(cfg.moe_layers() == 28);
        assert(cfg.dense_ffn_layers() == 4);
        assert(cfg.mixer_only_count() == 8);
        assert(cfg.gdp.n_qk_heads == 24 && cfg.gdp.n_v_heads == 24);
        assert(cfg.gdp.qk_head_dim == 128 && cfg.gdp.v_head_dim == 64);
        assert(cfg.gdp.conv_kernel_size == 4 && cfg.gdp.num_householder == 3);
        assert(cfg.gdp.output_gate == "mamba2" && cfg.gdp.decay_activation == "softplus");
        assert(!cfg.gdp.has_decay_lower_bound);

        // Wide residual.
        assert(cfg.residual.num_residuals == 3 && !cfg.residual.wide_embedding);
        assert(near(cfg.residual.write_init_scale, 0.01));
        assert(near(cfg.residual.retention_init, 0.999) && near(cfg.residual.max_forget, 0.1));
        assert(!cfg.residual.has_residual_discount);

        // DSA + sparse MQA.
        assert(cfg.dsa.topk == 2048 && cfg.dsa.n_heads == 4 && cfg.dsa.head_dim == 128);
        assert(cfg.dsa.rope_head_dim == 0 && cfg.dsa.match_nope && !cfg.dsa.ssmax_scaling);
        assert(near(cfg.dsa.norm_eps, 1e-6) && cfg.dsa.fp8_indexer && cfg.dsa.fp8_kv_cache);
        assert(cfg.dsa.sharing.size() == 72);

        // Shortcut latent MoE.
        assert(cfg.moe.num_experts == 512 && cfg.moe.num_experts_per_tok == 10);
        assert(cfg.moe.num_expert_groups == 1 && cfg.moe.num_expert_groups_per_tok == 1);
        assert(near(cfg.moe.routed_scale, 3.16));
        assert(cfg.moe.expert_hidden_dim == 4096 && cfg.moe.expert_latent_dim == 768);
        assert(cfg.moe.num_shared_experts == 1 && cfg.moe.expert_latent_rms_norm);
        assert(cfg.moe.shortcut_moe_pos1 && cfg.moe.use_load_balancing_bias);
        assert(cfg.moe.experts_fake_quant == "mxfp4");
        assert(cfg.moe.renorm_strategy == "NORMALIZED_SIGMOID" && cfg.moe.router_bias_space == "score");

        // Spot-check key blocks and sublayer indices.
        const NemoBlockSpec& b0 = cfg.blocks[0];
        assert(b0.mixer == NemoMixerType::GDP3 && b0.ffn == NemoFfnType::DenseClampedReLU2);
        assert(b0.mixer_sublayer == 0 && b0.ffn_symbol_sublayer == 1 && b0.ffn_tensor_sublayer == 1);
        assert(!b0.use_sparse_mqa && !b0.has_indexer);

        const NemoBlockSpec& b2 = cfg.blocks[2];
        assert(b2.mixer == NemoMixerType::GDP3 && b2.ffn == NemoFfnType::None);
        assert(b2.mixer_sublayer == 4 && b2.ffn_symbol_sublayer == -1 && b2.ffn_tensor_sublayer == -1);

        const NemoBlockSpec& b3 = cfg.blocks[3];
        assert(b3.mixer == NemoMixerType::SparseMQA && b3.ffn == NemoFfnType::ShortcutLatentMoE);
        assert(b3.mixer_sublayer == 5 && b3.ffn_symbol_sublayer == 6 && b3.ffn_tensor_sublayer == 5);
        assert(b3.dsa_sharing == NemoDsaSharing::Full && b3.use_sparse_mqa && b3.has_indexer);

        const NemoBlockSpec& b4 = cfg.blocks[4];
        assert(b4.mixer == NemoMixerType::GDP3 && b4.ffn == NemoFfnType::ShortcutLatentMoE);
        assert(b4.mixer_sublayer == 7 && b4.ffn_symbol_sublayer == 8 && b4.ffn_tensor_sublayer == 7);
        assert(!b4.use_sparse_mqa && !b4.has_indexer);

        const NemoBlockSpec& b7 = cfg.blocks[7];
        assert(b7.mixer == NemoMixerType::SparseMQA && b7.mixer_sublayer == 12 && b7.ffn_tensor_sublayer == 12);

        const NemoBlockSpec& b38 = cfg.blocks[38];
        assert(b38.mixer == NemoMixerType::GDP3 && b38.ffn == NemoFfnType::DenseClampedReLU2);
        assert(b38.mixer_sublayer == 68 && b38.ffn_tensor_sublayer == 69);
        const NemoBlockSpec& b39 = cfg.blocks[39];
        assert(b39.mixer == NemoMixerType::GDP3 && b39.ffn == NemoFfnType::DenseClampedReLU2);
        assert(b39.mixer_sublayer == 70 && b39.ffn_tensor_sublayer == 71);

        // Sublayer -> block mapping.
        assert(cfg.sublayer_to_block[0] == 0 && cfg.sublayer_to_block[1] == 0);
        assert(cfg.sublayer_to_block[2] == 1 && cfg.sublayer_to_block[3] == 1);
        assert(cfg.sublayer_to_block[4] == 2 && cfg.sublayer_to_block[5] == 3);
        assert(cfg.sublayer_to_block[6] == 3 && cfg.sublayer_to_block[7] == 4);
        assert(cfg.sublayer_to_block[71] == 39);

        int idx_blocks = 0, moe_blocks = 0;
        for (int i = 0; i < cfg.n_blocks; ++i) {
            const NemoBlockSpec& b = cfg.blocks[static_cast<std::size_t>(i)];
            assert(b.block_index == i);
            assert(cfg.block_tensor_sublayers[static_cast<std::size_t>(i)] == b.mixer_sublayer);
            if (b.mixer == NemoMixerType::GDP3) {
                assert(!b.has_indexer && !b.use_sparse_mqa && b.dsa_sharing == NemoDsaSharing::Off);
            } else {
                assert(b.dsa_sharing == NemoDsaSharing::Full && b.has_indexer && b.use_sparse_mqa);
                ++idx_blocks;
            }
            if (b.is_moe()) {
                ++moe_blocks;
                assert(b.ffn_tensor_sublayer == b.mixer_sublayer);
            } else if (b.is_dense_ffn()) {
                assert(b.ffn_tensor_sublayer == b.ffn_symbol_sublayer);
            } else {
                assert(b.ffn_tensor_sublayer == -1);
            }
        }
        assert(idx_blocks == 8 && moe_blocks == 28);

        // MTP: 1-layer sparse MQA MoE head, depth 3, FP8 indexer on, KV cache BF16/false.
        assert(cfg.mtp.present && cfg.mtp.n_layers == 1 && cfg.mtp.depth == 3);
        assert(cfg.mtp.is_moe && cfg.mtp.shortcut_moe);
        assert(cfg.mtp.norm_strategy == "megatron" && cfg.mtp.target_activation_layers == "-1");
        assert(cfg.mtp.nope == "nope" && cfg.mtp.dsa.topk == 2048);
        assert(cfg.mtp.dsa.n_heads == 4 && cfg.mtp.dsa.head_dim == 128 && cfg.mtp.dsa.fp8_indexer);
        assert(!cfg.mtp.dsa.fp8_kv_cache && cfg.mtp.dsa.sharing.empty());

        // Vision (present upstream; omitted from the BattleTendency text-only bake later).
        assert(cfg.vision.present && cfg.vision.num_hidden_layers == 30 && cfg.vision.hidden_size == 2048);
        assert(cfg.vision.intermediate_size == 6144 && cfg.vision.num_attention_heads == 16);
        assert(cfg.vision.patch_size == 14 && cfg.vision.spatial_merge_size == 2 &&
               cfg.vision.image_size == 1540 && cfg.vision.max_image_size == 1540);
        assert(cfg.vision.mm_projector_id == "patch_merge" && cfg.vision.projector_gelu_tanh_approximate);

        // Quantization metadata.
        assert(cfg.quant.qformat_weight == "fp8_e4m3" && cfg.quant.qformat_act == "fp8_e4m3");
        assert(cfg.quant.block_size_in == 32 && cfg.quant.block_size_out == 1);
        assert(cfg.quant.use_ue8m0_for_qscales && cfg.quant.quantize_attn_projections &&
               cfg.quant.quantize_indexer_q_projection && cfg.quant.pack_mxfp4_routed_experts);

        // Seam bridge.
        const ModelSeams s = cfg.to_model_seams();
        assert(s.family == "nemochonk");
        assert(s.n_layers == 40 && s.n_blocks == 40 && s.n_sublayers == 72);
        assert(s.embd_dim == 3072 && s.vocab_size == 262144 && !s.tied_embeddings && near(s.norm_eps, 1e-5));
        assert(s.residual.streams == 3 && !s.residual.has_hc && near(s.residual.retention_init, 0.999) &&
               near(s.residual.max_forget, 0.1) && near(s.residual.write_init_scale, 0.01));
        assert(s.recurrent.kind == MixerKind::GDP_3STEP && s.recurrent.layers == 32);
        assert(s.recurrent.num_householder == 3 && s.recurrent.n_qk_heads == 24 && s.recurrent.n_v_heads == 24);
        assert(s.recurrent.qk_head_dim == 128 && s.recurrent.v_head_dim == 64 && s.recurrent.conv_kernel == 4);
        assert(s.recurrent.state_size == 128 && s.recurrent.group_count == 24);
        assert(s.recurrent.mamba2_output_gate && s.recurrent.softplus_decay && !s.recurrent.has_decay_lower_bound);
        assert(s.attention.n_heads == 16 && s.attention.n_kv == 1 && s.attention.head_dim == 256);
        assert(s.attention.indexer_heads == 4 && s.attention.indexer_dim == 128 && s.attention.indexer_top_k == 2048);
        assert(s.attention.use_nope && s.attention.fp8_indexer && s.attention.fp8_kv_cache);
        assert(s.attention.kv_group_size == 128 && s.attention.indexer_norm_eps == 1e-6 && s.attention.layers == 8);
        assert(s.moe.n_expert == 512 && s.moe.n_used == 10 && s.moe.ffn_dim == 4096 && s.moe.latent_dim == 768);
        assert(s.moe.dense_mlp_count == 4 && s.moe.moe_layer_count == 28 && s.moe.mixer_only_count == 8);
        assert(s.moe.n_shared == 1 && near(s.moe.routed_scale, 3.16) && near(s.moe.clamp_scale, 16.0));
        assert(s.moe.latent_rms_norm && s.moe.dual_input_shortcut && s.moe.normalized_sigmoid_router);
        assert(s.moe.router_bias_space == "score" && s.moe.block_count == 40);
        assert(!s.ple.enabled && s.spec.has_mtp && s.spec.mtp_layers == 1 && s.spec.mtp_depth == 3);
        assert(s.spec.mtp_is_moe && s.spec.mtp_shortcut_moe && s.spec.draft_head_vocab == 49152);
        assert(s.summary().find("family=nemochonk") != std::string::npos);
        assert(s.summary().find("blocks=40") != std::string::npos);
        assert(cfg.summary().find("gdp=32") != std::string::npos);
        assert(cfg.summary().find("sparse_mqa=8") != std::string::npos);
        std::cout << "  " << cfg.summary() << "\n";
        std::cout << "  seams: " << s.summary() << "\n";
    }

    // Negative tests.
    {
        NemoChonkConfig cfg;
        std::string err;
        assert(!parse_nemochonk_config_json("{", cfg, &err) && !err.empty());
        assert(!parse_nemochonk_config_json("[]", cfg, &err) && !err.empty());

        auto bad = [&](const std::string& json) {
            NemoChonkConfig c;
            std::string e;
            const bool ok = parse_nemochonk_config_json(json, c, &e);
            if (ok) {
                std::cerr << "expected failure for: " << json << "\n";
                return false;
            }
            return !e.empty();
        };

        std::string tiny = kTinyConfig;
        auto replace = [](std::string s, const std::string& from, const std::string& to) {
            const auto pos = s.find(from);
            assert(pos != std::string::npos);
            s.replace(pos, from.size(), to);
            return s;
        };
        // Candidate examples of malformed/unsupported patterns and mismatched metadata.
        std::string patched = kTinyConfig;
        {
            const auto pos = patched.find("\"hybrid_layer_pattern\": \"M*EM-\"");
            assert(pos != std::string::npos);
            patched.replace(pos, std::string("\"hybrid_layer_pattern\": \"M*EM-\"").size(),
                            "\"hybrid_layer_pattern\": \"M?EM-\"");
            assert(bad(patched));
        }
        assert(bad(replace(tiny, "\"M*EM-\"", "\"-M*E\"")));            // FFN before mixer
        assert(bad(replace(tiny, "\"M*EM-\"", "\"ME-M-\"")));           // two FFNs on one block
        assert(bad(replace(tiny, "\"n_layers\": 5", "\"n_layers\": 6"))); // n_layers mismatch
        assert(bad(replace(tiny, "\"dim\": 64", "\"dim\": \"64\"")));   // wrong type
        assert(bad(replace(tiny, "\"dim\": 64,", "")));                 // missing dim
        assert(bad(replace(tiny, "\"hybrid_layer_pattern\": \"M*EM-\",", ""))); // missing pattern
        assert(bad(replace(tiny, "\"dim\": 64", "\"dim\": -1")));       // non-positive
        assert(bad(replace(tiny, "\"vocab_size\": 128,", "")));         // missing vocab
        // Wrong sharing list length (dsa.sharing has one entry per sublayer).
        {
            std::string with_sharing = replace(tiny, "\"fp8_kv_cache\": true}",
                                               "\"fp8_kv_cache\": true, \"sharing\": \"full,off,off,off,off,off\"}");
            assert(bad(with_sharing));
        }
        // Valid full sharing list of the right length parses and marks the sparse block full.
        {
            NemoChonkConfig c;
            std::string e;
            std::string with_sharing = replace(tiny, "\"fp8_kv_cache\": true}",
                                               "\"fp8_kv_cache\": true, \"sharing\": \"off,full,off,off,off\"}");
            assert(parse_nemochonk_config_json(with_sharing, c, &e));
            assert(c.blocks[1].dsa_sharing == NemoDsaSharing::Full && c.blocks[1].has_indexer);
        }
    }

    std::cout << "NemoChonk config test passed.\n";
    return 0;
}
