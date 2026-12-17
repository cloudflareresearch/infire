use std::path::Path;
use std::{fs, io};

use serde::{Deserialize, Deserializer};

use crate::DType;

#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub model_type: ModelType,
    pub attention_dropout: f32,
    pub bos_token_id: usize,
    #[serde(deserialize_with = "VecOrSingle::deserialize")]
    pub eos_token_id: Vec<u32>,
    pub head_dim: Option<usize>,
    pub hidden_act: ActivationType,
    pub hidden_size: usize,
    pub initializer_range: f32,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub mlp_bias: Option<bool>,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f32,
    pub rope_scaling: Option<RopeScalingConfig>,
    pub rope_theta: f32,
    #[serde(alias = "dtype")]
    pub torch_dtype: DType,
    pub use_cache: bool,
    pub vocab_size: usize,
    #[serde(flatten)]
    pub llama3_specific: Option<Llama3SpecificConfig>,
    #[serde(flatten)]
    pub llama4_specific: Option<Llama4SpecificConfig>,
    // Kimi-K2 (DeepseekV3-style) config lives in a nested object and shares
    // field names with the top-level config, so it is parsed separately in
    // `parse` rather than via `#[serde(flatten)]`.
    #[serde(default, skip_deserializing)]
    pub kimik2_specific: Option<Kimi2SpecificConfig>,
}

impl ModelConfig {
    pub(crate) fn parse(path: impl AsRef<Path>) -> io::Result<Self> {
        let data = fs::read(path)?;
        let json = serde_json::from_slice::<serde_json::Value>(&data).map_err(io::Error::from)?;

        // Both Llama-4 and Kimi-K2 nest the language-model config under
        // `text_config`; fall back to a flat config for Llama-3/Mistral.
        let mut cfg = serde_json::from_slice::<NestedTextConfig>(&data)
            .map(|c| c.text_config)
            .or_else(|_| serde_json::from_slice::<ModelConfig>(&data))
            .map_err(io::Error::from)?;

        if cfg.is_kimi_k2() {
            let kimi_json = json.get("text_config").unwrap_or(&json).clone();
            cfg.kimik2_specific = serde_json::from_value::<Kimi2SpecificConfig>(kimi_json).ok();
        }
        if cfg.model_type == ModelType::Qwen2 {
            let text_config = json.get("text_config").unwrap_or(&json);
            let unsupported = if text_config
                .get("use_sliding_window")
                .and_then(|v| v.as_bool())
                == Some(true)
            {
                Some("Qwen2 sliding-window attention is not supported")
            } else if text_config
                .get("rope_scaling")
                .is_some_and(|v| !v.is_null())
            {
                Some("Qwen2 requires unscaled RoPE")
            } else if text_config
                .get("quantization_config")
                .is_some_and(|v| !v.is_null())
            {
                Some("Qwen2 quantized checkpoints are not supported")
            } else if cfg.torch_dtype != DType::Bfloat16 {
                Some("Qwen2 requires BF16 weights")
            } else {
                None
            };
            if let Some(message) = unsupported {
                return Err(io::Error::new(io::ErrorKind::InvalidData, message));
            }
        }

        Ok(cfg)
    }

    pub fn is_llama4(&self) -> bool {
        self.model_type == ModelType::Llama4Text
    }

    pub fn is_llama3(&self) -> bool {
        self.model_type == ModelType::Llama
    }

    pub fn is_kimi_k2(&self) -> bool {
        self.model_type == ModelType::KimiK2
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Dimensionality of the rotary (RoPE) portion of the query/key. For Kimi
    /// MLA only the `qk_rope_head_dim` slice is rotated; everything else uses
    /// the full per-head dimension.
    pub fn rotary_dim(&self) -> usize {
        match self.model_type {
            ModelType::KimiK2 => self.kimik2_specific.as_ref().unwrap().qk_rope_head_dim,
            _ => self.head_dim(),
        }
    }

    pub fn is_eos(&self, token: u32) -> bool {
        self.eos_token_id.contains(&token)
    }

    pub fn nope_layer_interval(&self) -> Option<usize> {
        // NOTE: HF config for NoPE layers intervals is basically broken and doesn't specify
        // any values. It seems for all llama4 models it's 4, so we just hardcode it here.
        match self.model_type {
            ModelType::Llama4Text => Some(4),
            ModelType::Llama => None,
            ModelType::Mistral => None,
            ModelType::Qwen2 => None,
            ModelType::KimiK2 => None,
        }
    }

    pub fn use_qk_norm(&self) -> bool {
        self.llama4_specific.map(|c| c.use_qk_norm).unwrap_or(false)
    }

    pub fn num_local_experts(&self) -> Option<usize> {
        if let Some(llama4) = self.llama4_specific {
            Some(llama4.num_local_experts)
        } else {
            self.kimik2_specific.map(|c| c.n_routed_experts)
        }
    }

    pub fn num_experts_per_tok(&self) -> Option<usize> {
        if let Some(llama4) = self.llama4_specific {
            Some(llama4.num_experts_per_tok)
        } else {
            self.kimik2_specific.map(|c| c.num_experts_per_tok)
        }
    }

    /// Width of the gate+up fused MLP intermediate (i.e. `2 * intermediate`).
    pub fn intermediate_size_mlp(&self) -> Option<usize> {
        if let Some(llama4) = self.llama4_specific {
            Some(llama4.intermediate_size_mlp)
        } else {
            self.kimik2_specific.map(|c| c.moe_intermediate_size)
        }
    }

    pub fn tie_word_embeddings(&self) -> bool {
        self.llama3_specific
            .map(|c| c.tie_word_embeddings)
            .unwrap_or(false)
    }

    pub fn qkv_bias(&self) -> bool {
        self.model_type == ModelType::Qwen2
    }
}

#[derive(Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Llama3SpecificConfig {
    pub tie_word_embeddings: bool,
}

#[derive(Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Llama4SpecificConfig {
    pub attention_chunk_size: usize,
    pub interleave_moe_layer_step: usize,
    pub intermediate_size_mlp: usize,
    pub num_experts_per_tok: usize,
    pub num_local_experts: usize,
    pub output_router_logits: bool,
    pub router_aux_loss_coef: f32,
    pub router_jitter_noise: f32,
    pub use_qk_norm: bool,
}

#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum MoeScoringFunction {
    Softmax,
    Sigmoid,
}

#[derive(Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Kimi2SpecificConfig {
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub v_head_dim: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub moe_intermediate_size: usize,
    pub num_experts_per_tok: usize,
    /// Number of leading layers that use a dense MLP instead of MoE.
    pub first_k_dense_replace: usize,
    pub scoring_func: MoeScoringFunction,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
}

fn default_routed_scaling_factor() -> f32 {
    1.0
}

fn default_norm_topk_prob() -> bool {
    true
}

#[derive(Deserialize, Clone, Debug, Copy, PartialEq)]
#[serde(untagged)]
pub enum RopeScalingConfig {
    Llama3(RopeScalingLLama3),
    Yarn(RopeScalingYarn),
}

#[derive(Deserialize, Clone, Debug, Copy, PartialEq)]
pub struct RopeScalingLLama3 {
    pub factor: f32,
    pub low_freq_factor: f32,
    pub high_freq_factor: f32,
    pub original_max_position_embeddings: usize,
}

#[derive(Deserialize, Clone, Debug, Copy, PartialEq)]
pub struct RopeScalingYarn {
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub factor: f32,
    pub mscale: f32,
    pub mscale_all_dim: f32,
    pub original_max_position_embeddings: usize,
}

#[derive(Deserialize, Copy, Clone, Debug, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ModelType {
    Llama,
    Llama4Text,
    Mistral,
    Qwen2,
    KimiK2,
}

#[derive(Deserialize, Copy, Clone, Debug, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum ActivationType {
    Silu,
}

#[derive(Deserialize)]
struct NestedTextConfig {
    text_config: ModelConfig,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum VecOrSingle<T> {
    Single(T),
    Vec(Vec<T>),
}

impl<'de, T> VecOrSingle<T>
where
    T: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> std::result::Result<Vec<T>, D::Error>
    where
        D: Deserializer<'de>,
    {
        match Deserialize::deserialize(deserializer)? {
            Self::Single(e) => Ok(vec![e]),
            Self::Vec(v) => Ok(v),
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    const QWEN2_CONFIG: &str = include_str!("../tests/qwen2_5-0_5b-config.json");

    fn parse_qwen2(value: &serde_json::Value) -> io::Result<ModelConfig> {
        let file = tempfile::NamedTempFile::new().unwrap();
        fs::write(file.path(), serde_json::to_vec(value).unwrap()).unwrap();
        ModelConfig::parse(file.path())
    }

    #[test]
    fn qwen2_5_checkpoint_config() {
        let value = serde_json::from_str(QWEN2_CONFIG).unwrap();
        let cfg = parse_qwen2(&value).unwrap();
        assert_eq!(cfg.model_type, ModelType::Qwen2);
        assert_eq!(cfg.head_dim(), 64);
        assert_eq!(cfg.num_attention_heads, 14);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert_eq!(cfg.max_position_embeddings, 32768);
        assert!(cfg.tie_word_embeddings());
        assert!(cfg.qkv_bias());
        assert!(cfg.is_eos(151645));
    }

    #[test]
    fn qwen2_rejects_unsupported_checkpoint_features() {
        for (key, value, message) in [
            (
                "use_sliding_window",
                serde_json::json!(true),
                "sliding-window",
            ),
            (
                "quantization_config",
                serde_json::json!({"quant_method": "gptq"}),
                "quantized",
            ),
            ("torch_dtype", serde_json::json!("float16"), "BF16"),
            (
                "rope_scaling",
                serde_json::json!({
                    "factor": 4.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                    "original_max_position_embeddings": 8192
                }),
                "unscaled RoPE",
            ),
        ] {
            let mut config: serde_json::Value = serde_json::from_str(QWEN2_CONFIG).unwrap();
            config[key] = value;
            let error = parse_qwen2(&config).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(error.to_string().contains(message), "{error}");
        }
    }
}
