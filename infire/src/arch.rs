use infire_model_bundle::ModelConfig;

use crate::TOKENS_PER_PAGE;

pub struct LLama3;
pub struct LLama4;
pub struct KimiK2;
pub struct Qwen2;

pub trait Architecture: KVCacheConfig {}

impl Architecture for LLama3 {}

impl Architecture for LLama4 {}

impl Architecture for KimiK2 {}

impl Architecture for Qwen2 {}

impl KVCacheConfig for Qwen2 {
    fn cache_page_layers(cfg: &ModelConfig) -> usize {
        cfg.num_hidden_layers
    }
}

pub trait KVCacheConfig {
    fn cache_page_layers(cfg: &ModelConfig) -> usize;

    /// Total number of Key elements stored per token per cache layer (summed
    /// over all cached heads). Defaults to the symmetric `kv_heads * head_dim`
    /// layout shared by Llama-3/4; MLA architectures may override this with a
    /// compact latent that can also supply the attention values.
    fn cache_key_width(cfg: &ModelConfig) -> usize {
        cfg.num_key_value_heads * cfg.head_dim()
    }

    /// Total number of Value elements stored per token per cache layer. An
    /// architecture whose values alias its Key storage may override this with 0.
    fn cache_value_width(cfg: &ModelConfig) -> usize {
        cfg.num_key_value_heads * cfg.head_dim()
    }

    fn cache_key_bytes_per_token(cfg: &ModelConfig) -> usize {
        Self::cache_key_width(cfg) * cfg.torch_dtype.byte_size()
    }

    fn cache_key_is_raw(_cfg: &ModelConfig) -> bool {
        false
    }

    fn cache_page_alignment(_cfg: &ModelConfig, _position: usize) -> usize {
        1
    }

    /// Extra per-cache-token scratch elements (per tensor-parallel rank) that the
    /// architecture allocates in the compute arena proportional to the KV cache
    /// token capacity. Kimi's non-absorbed MLA prefill fast path materializes
    /// dense per-head K/V into buffers sized to the whole cache (`page_cnt *
    /// TOKENS_PER_PAGE` rows), so their cost scales with the cache and must be
    /// folded into the per-page budget — otherwise the cache is sized to fill
    /// memory and the scratch then oversubscribes it. Zero for architectures
    /// without such cache-proportional scratch (Llama-3/4).
    fn cache_scratch_width_per_token(_cfg: &ModelConfig, _tp: usize) -> usize {
        0
    }

    fn cache_pages_required(_cfg: &ModelConfig, _position: usize, prompt_len: usize) -> usize {
        prompt_len.div_ceil(TOKENS_PER_PAGE)
    }

    /// Whether the KV cache is replicated on every tensor-parallel rank instead
    /// of head-sharded. Head-sharded MHA/GQA (Llama-3/4) splits the cache across
    /// ranks (`cache_*_width / tp` per GPU). MLA (Kimi-K2) caches a single shared
    /// latent (MQA, `kv_heads == 1`) that every query-head shard must read in
    /// full, so the latent cache is replicated: each GPU stores the whole
    /// `cache_*_width` and the loader/memory estimator must not divide by `tp`.
    fn kv_cache_replicated() -> bool {
        false
    }
}

impl KVCacheConfig for LLama3 {
    fn cache_page_layers(cfg: &ModelConfig) -> usize {
        cfg.num_hidden_layers
    }
}

fn kimi_cache_key_bytes_per_token(cfg: &ModelConfig, fp8: bool) -> usize {
    let kimi = cfg.kimik2_specific.unwrap();
    let elements = kimi.kv_lora_rank + kimi.qk_rope_head_dim;
    if fp8 {
        elements
    } else {
        elements * cfg.torch_dtype.byte_size()
    }
}

fn parse_kimi_fp8_cache(flag: Option<&str>) -> bool {
    match flag {
        None | Some("0") => false,
        Some("1") => true,
        Some(value) => panic!("INFIRE_KIMI_FP8_KV_CACHE must be 0 or 1, got {value:?}"),
    }
}

pub fn kimi_fp8_cache_enabled() -> bool {
    let flag = std::env::var("INFIRE_KIMI_FP8_KV_CACHE")
        .map(Some)
        .unwrap_or_else(|error| match error {
            std::env::VarError::NotPresent => None,
            std::env::VarError::NotUnicode(_) => {
                panic!("INFIRE_KIMI_FP8_KV_CACHE must contain valid Unicode")
            }
        });
    parse_kimi_fp8_cache(flag.as_deref())
}

impl KVCacheConfig for KimiK2 {
    fn cache_page_layers(cfg: &ModelConfig) -> usize {
        cfg.num_hidden_layers
    }

    // Phase B: cache only one compact MLA latent row (MQA, `kv_heads == 1`),
    // shared across all query heads, instead of decompressed per-head K/V. The
    // Key latent is `[kv_c (kv_lora_rank) | k_pe (qk_rope)]`; absorbed attention
    // uses the `kv_c` prefix as its value, so no separate Value cache is stored.
    // This is ~22x smaller than the Phase-A
    // `num_attention_heads * (qk_nope + qk_rope)` layout. The latent is not
    // head-sharded, so it is replicated per rank (see `kv_cache_replicated`).
    fn cache_key_width(cfg: &ModelConfig) -> usize {
        let kimi = cfg.kimik2_specific.unwrap();
        kimi.kv_lora_rank + kimi.qk_rope_head_dim
    }

    fn cache_key_bytes_per_token(cfg: &ModelConfig) -> usize {
        kimi_cache_key_bytes_per_token(cfg, kimi_fp8_cache_enabled())
    }

    fn cache_key_is_raw(_cfg: &ModelConfig) -> bool {
        kimi_fp8_cache_enabled()
    }

    // WGMMA2 decode and native-direct prefill read the latent exclusively from
    // the Key cache; absorbed values alias its `kv_c` prefix, so Kimi needs no
    // separate BF16 Value cache. Llama architectures retain the generic default.
    fn cache_value_width(_cfg: &ModelConfig) -> usize {
        0
    }

    // The MLA latent is a single shared vector (MQA); every query-head shard on
    // every rank reads it in full, so it is replicated rather than sharded.
    fn kv_cache_replicated() -> bool {
        true
    }

    // Mirrors the non-absorbed prefill fast-path scratch buffers in
    // `cuda/transforms/kimi_mla_attention.rs`, each shaped `[cache_tokens, W]`
    // (bf16, per rank): gather scratch kv_c_g=kv_lora, k_pe_g=qk_rope, plus
    // kv_up_g=heads*(qk_nope+v_head).
    fn cache_scratch_width_per_token(cfg: &ModelConfig, tp: usize) -> usize {
        let kimi = cfg.kimik2_specific.unwrap();
        let heads_per_rank = cfg.num_attention_heads / tp.max(1);
        kimi.kv_lora_rank
            + kimi.qk_rope_head_dim
            + heads_per_rank * kimi.qk_nope_head_dim
            + heads_per_rank * kimi.v_head_dim
    }
}

impl KVCacheConfig for LLama4 {
    fn cache_page_layers(cfg: &ModelConfig) -> usize {
        cfg.num_hidden_layers
            .div_ceil(cfg.nope_layer_interval().unwrap())
    }

    fn cache_page_alignment(cfg: &ModelConfig, position: usize) -> usize {
        if position >= cfg.llama4_specific.unwrap().attention_chunk_size {
            1
        } else {
            cfg.nope_layer_interval().unwrap()
        }
    }

    fn cache_pages_required(cfg: &ModelConfig, position: usize, prompt_len: usize) -> usize {
        let big_tokens = cfg
            .llama4_specific
            .unwrap()
            .attention_chunk_size
            .min(position + prompt_len)
            .saturating_sub(position);

        let small_tokens = prompt_len.saturating_sub(big_tokens);

        small_tokens.div_ceil(TOKENS_PER_PAGE)
            + big_tokens.div_ceil(TOKENS_PER_PAGE) * cfg.nope_layer_interval().unwrap()
    }
}

#[cfg(test)]
mod test {
    use infire_model_bundle::{Kimi2SpecificConfig, ModelType, MoeScoringFunction};

    use super::*;

    fn kimi_cfg() -> ModelConfig {
        let mut cfg = crate::test::llama_3_mock_cfg();
        cfg.model_type = ModelType::KimiK2;
        cfg.hidden_size = 7168;
        cfg.num_attention_heads = 64;
        cfg.num_hidden_layers = 61;
        cfg.num_key_value_heads = 1;
        cfg.llama3_specific = None;
        cfg.rope_scaling = None;
        cfg.kimik2_specific = Some(Kimi2SpecificConfig {
            q_lora_rank: 1536,
            kv_lora_rank: 512,
            qk_rope_head_dim: 64,
            qk_nope_head_dim: 128,
            v_head_dim: 128,
            n_routed_experts: 384,
            n_shared_experts: 1,
            moe_intermediate_size: 2048,
            num_experts_per_tok: 8,
            first_k_dense_replace: 1,
            scoring_func: MoeScoringFunction::Sigmoid,
            routed_scaling_factor: 2.5,
            norm_topk_prob: true,
        });
        cfg
    }

    #[test]
    fn kimi_fp8_cache_quantizes_full_latent() {
        let cfg = kimi_cfg();
        assert_eq!(kimi_cache_key_bytes_per_token(&cfg, false), 576 * 2);
        assert_eq!(kimi_cache_key_bytes_per_token(&cfg, true), 576);
        assert_eq!(
            kimi_cache_key_bytes_per_token(&cfg, true) * TOKENS_PER_PAGE * 61,
            2_248_704
        );
        assert_eq!(KimiK2::cache_value_width(&cfg), 0);
        assert!(KimiK2::kv_cache_replicated());
    }

    #[test]
    fn kimi_fp8_cache_configuration_is_strict() {
        assert!(!parse_kimi_fp8_cache(None));
        assert!(!parse_kimi_fp8_cache(Some("0")));
        assert!(parse_kimi_fp8_cache(Some("1")));
        assert!(std::panic::catch_unwind(|| parse_kimi_fp8_cache(Some("true"))).is_err());
    }

    #[test]
    fn llama_cache_accounting_stays_bf16() {
        let cfg = crate::test::llama_3_mock_cfg();
        assert_eq!(LLama3::cache_key_width(&cfg), 1024);
        assert_eq!(LLama3::cache_key_bytes_per_token(&cfg), 2048);
        assert_eq!(LLama3::cache_value_width(&cfg), 1024);
        assert!(!LLama3::cache_key_is_raw(&cfg));
    }
}
