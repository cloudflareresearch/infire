use std::fs;
use std::path::Path;

use half::bf16;
use infire_model_bundle::{
    ActivationType, DType, Llama3SpecificConfig, Llama4SpecificConfig, ModelBundle, ModelConfig,
    ModelType, RopeScalingConfig, RopeScalingLLama3,
};

fn open(path: &str) -> ModelBundle {
    let path = fs::canonicalize(Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap();
    let bundle = ModelBundle::open(path).unwrap();

    assert_tensor(&bundle, "tensor1", &[2, 2], &[1, 2, 3, 4]);
    assert_tensor(&bundle, "tensor2", &[2, 3], &[5, 6, 7, 8, 9, 10]);
    assert_tensor(&bundle, "tensor3", &[1, 2], &[1, 2]);

    bundle
}

fn assert_tensor(bundle: &ModelBundle, tensor_name: &str, shape: &[usize], expected_values: &[u8]) {
    let tensor = bundle.get_checked_tensor(tensor_name, shape).unwrap();
    let tensor_data: &[bf16] = tensor.data().unwrap();

    assert_eq!(
        tensor_data,
        expected_values
            .iter()
            .copied()
            .map(Into::<bf16>::into)
            .collect::<Vec<_>>()
    );
}

#[test]
fn open_llama3_bundle() {
    let bundle = open("tests/llama3-mock-bundle");

    assert_eq!(
        bundle.config(),
        &ModelConfig {
            model_type: ModelType::Llama,
            attention_dropout: 0.0,
            bos_token_id: 128000,
            eos_token_id: vec![128001, 128008, 128009],
            hidden_act: ActivationType::Silu,
            hidden_size: 4096,
            initializer_range: 0.02,
            intermediate_size: 14336,
            max_position_embeddings: 131072,
            mlp_bias: Some(false),
            num_attention_heads: 32,
            num_hidden_layers: 32,
            num_key_value_heads: 8,
            rms_norm_eps: 1e-05,
            rope_scaling: Some(RopeScalingConfig::Llama3(RopeScalingLLama3 {
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 8192,
            })),
            rope_theta: 500000.0,
            torch_dtype: DType::Bfloat16,
            use_cache: true,
            vocab_size: 128256,
            head_dim: None,
            llama3_specific: Some(Llama3SpecificConfig {
                tie_word_embeddings: false
            }),
            llama4_specific: None,
            kimik2_specific: None,
        }
    )
}

#[test]
fn open_llama4_bundle() {
    let bundle = open("tests/llama4-mock-bundle");

    assert_eq!(
        bundle.config(),
        &ModelConfig {
            model_type: ModelType::Llama4Text,
            attention_dropout: 0.0,
            bos_token_id: 200000,
            eos_token_id: vec![200001, 200007, 200008],
            head_dim: Some(128),
            hidden_act: ActivationType::Silu,
            hidden_size: 5120,
            initializer_range: 0.02,
            intermediate_size: 8192,
            max_position_embeddings: 10485760,
            mlp_bias: None,
            num_attention_heads: 40,
            num_hidden_layers: 48,
            num_key_value_heads: 8,
            rms_norm_eps: 1e-5,
            rope_scaling: Some(RopeScalingConfig::Llama3(RopeScalingLLama3 {
                factor: 16.0,
                low_freq_factor: 1.0,
                high_freq_factor: 1.0,
                original_max_position_embeddings: 8192
            })),
            rope_theta: 500000.0,
            torch_dtype: DType::Bfloat16,
            use_cache: true,
            vocab_size: 202048,
            llama3_specific: None,
            llama4_specific: Some(Llama4SpecificConfig {
                attention_chunk_size: 8192,
                interleave_moe_layer_step: 1,
                intermediate_size_mlp: 16384,
                num_experts_per_tok: 1,
                num_local_experts: 16,
                output_router_logits: false,
                router_aux_loss_coef: 0.001,
                router_jitter_noise: 0.0,
                use_qk_norm: true
            }),
            kimik2_specific: None,
        }
    )
}
