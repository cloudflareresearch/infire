mod prefill;

pub(crate) use prefill::{ExportedPrefill, PendingDestination, PendingKvExport, transfer_pages};

use std::fmt::Write;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use infire::{KVCacheArena, TOKENS_PER_PAGE};
use infire_model_bundle::{ModelConfig, ModelType};
use tokio::sync::mpsc::Sender;

use crate::service::BatcherCommand;

#[derive(Clone)]
pub struct BatcherSenders {
    pub admission: Sender<BatcherCommand>,
    pub control: Sender<BatcherCommand>,
}

#[derive(Clone, Copy)]
pub(crate) struct KimiCacheLayout {
    pub(crate) layer_count: u32,
    pub(crate) row_width: u32,
}

impl KimiCacheLayout {
    pub(crate) fn from_model_config(config: &ModelConfig) -> Result<Self, String> {
        if config.model_type != ModelType::KimiK2 {
            return Err("disaggregated KV transfer requires a Kimi K2 model".to_string());
        }
        let kimi = config
            .kimik2_specific
            .ok_or_else(|| "Kimi MLA cache dimensions are missing".to_string())?;
        let row_width = kimi
            .kv_lora_rank
            .checked_add(kimi.qk_rope_head_dim)
            .and_then(|width| u32::try_from(width).ok())
            .filter(|&width| width != 0)
            .ok_or_else(|| "invalid Kimi FP8 cache row width".to_string())?;
        let layer_count = u32::try_from(config.num_hidden_layers)
            .ok()
            .filter(|&layers| layers != 0)
            .ok_or_else(|| "invalid Kimi layer count".to_string())?;
        Ok(Self {
            layer_count,
            row_width,
        })
    }
}

fn cache_page_bytes(
    layers: u32,
    row_bytes: u32,
    tokens_per_page: u32,
    stages: u32,
) -> Result<u64, String> {
    if stages == 0 {
        return Err("unsupported Kimi prefill cache topology".to_string());
    }
    u64::from(layers.div_ceil(stages))
        .checked_mul(u64::from(tokens_per_page))
        .and_then(|bytes| bytes.checked_mul(u64::from(row_bytes)))
        .ok_or_else(|| "Kimi cache page stride overflows u64".to_string())
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheDtype {
    Fp8E4m3,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct CacheLayout {
    pub protocol_version: u32,
    pub layout_version: u32,
    pub architecture: String,
    pub cache_dtype: CacheDtype,
    pub tokens_per_page: u32,
    pub layer_count: u32,
    pub row_width: u32,
    pub row_bytes: u32,
    pub page_bytes: u64,
    pub tensor_parallel_size: u32,
    pub pipeline_parallel_size: u32,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct DestinationPage {
    pub logical_page: u32,
    pub physical_page: u32,
    pub address: String,
    pub valid_tokens: u32,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct DestinationRank {
    pub rank: u32,
    pub pages: Vec<DestinationPage>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct MooncakeDestination {
    pub endpoint: String,
    pub ranks: Vec<DestinationRank>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Destination {
    pub prompt_token_count: usize,
    pub prefill_token_count: usize,
    pub prompt_token_digest: String,
    pub layout: CacheLayout,
    pub mooncake: MooncakeDestination,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct AttachDestinationRequest {
    pub version: u32,
    pub destination: Destination,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct TransferReceipt {
    pub version: u32,
    pub request_id: String,
    pub status: String,
    pub transferred_tokens: usize,
    pub transferred_bytes: u64,
    pub first_token: u32,
    pub finished: bool,
}

pub(crate) fn kimi_fp8_layout(
    kimi_layout: KimiCacheLayout,
    arenas: &[KVCacheArena],
    pipeline_parallel_size: usize,
) -> Result<CacheLayout, String> {
    if arenas.len() != 8 {
        return Err("Kimi disaggregated cache requires eight GPU arenas".to_string());
    }
    let tensor_parallel_size = match pipeline_parallel_size {
        1 => 8,
        2 => 4,
        _ => return Err("Kimi disaggregated cache requires PP1 or PP2".to_string()),
    };
    let expected_page_bytes = cache_page_bytes(
        kimi_layout.layer_count,
        kimi_layout.row_width,
        TOKENS_PER_PAGE as u32,
        pipeline_parallel_size as u32,
    )?;
    let page_bytes = arenas[0].page_bytes;
    if page_bytes as u64 != expected_page_bytes {
        return Err("unsupported Kimi FP8 cache page stride".to_string());
    }
    let page_count = arenas[0].page_count();
    if page_count == 0
        || arenas.iter().enumerate().any(|(rank, arena)| {
            arena.rank != rank
                || arena.page_bytes != page_bytes
                || arena.length % page_bytes != 0
                || arena.page_count() != page_count
        })
    {
        return Err("Kimi cache arenas have invalid rank ordering or page geometry".to_string());
    }
    Ok(CacheLayout {
        protocol_version: 1,
        layout_version: 1,
        architecture: "kimi_k2".to_string(),
        cache_dtype: CacheDtype::Fp8E4m3,
        tokens_per_page: TOKENS_PER_PAGE as u32,
        layer_count: kimi_layout.layer_count,
        row_width: kimi_layout.row_width,
        row_bytes: kimi_layout.row_width,
        page_bytes: expected_page_bytes,
        tensor_parallel_size,
        pipeline_parallel_size: pipeline_parallel_size as u32,
    })
}

impl CacheLayout {
    fn decode_layout(&self) -> Result<Self, String> {
        let mut layout = self.clone();
        let source_page_bytes = cache_page_bytes(
            self.layer_count,
            self.row_bytes,
            self.tokens_per_page,
            self.pipeline_parallel_size,
        )?;
        if self.page_bytes != source_page_bytes {
            return Err("unsupported Kimi prefill cache topology".to_string());
        }
        match (self.tensor_parallel_size, self.pipeline_parallel_size) {
            (8, 1) => {}
            (4, 2) => {
                layout.page_bytes =
                    cache_page_bytes(self.layer_count, self.row_bytes, self.tokens_per_page, 1)?;
                layout.tensor_parallel_size = 8;
                layout.pipeline_parallel_size = 1;
            }
            _ => return Err("unsupported Kimi prefill cache topology".to_string()),
        }
        Ok(layout)
    }
}

impl AttachDestinationRequest {
    pub fn validate(
        &self,
        prompt_tokens: &[u32],
        expected_layout: &CacheLayout,
    ) -> Result<(), String> {
        if self.version != 1 {
            return Err(format!("unsupported destination version {}", self.version));
        }

        let destination = &self.destination;
        let prefill_tokens = prompt_tokens.len();
        if destination.prompt_token_count != prompt_tokens.len()
            || destination.prefill_token_count != prefill_tokens
        {
            return Err("destination token counts do not match prefill request".to_string());
        }
        if destination.prompt_token_digest != prompt_token_digest(prompt_tokens) {
            return Err(
                "destination prompt token digest does not match prefill request".to_string(),
            );
        }
        if destination.layout != expected_layout.decode_layout()? {
            return Err("destination cache layout does not match prefill server".to_string());
        }
        if destination.mooncake.endpoint.is_empty() {
            return Err("destination Mooncake endpoint is empty".to_string());
        }

        let pages_required = prefill_tokens.div_ceil(destination.layout.tokens_per_page as usize);
        if destination.mooncake.ranks.len() != destination.layout.tensor_parallel_size as usize {
            return Err("destination rank count does not match cache layout".to_string());
        }

        for (expected_rank, rank) in destination.mooncake.ranks.iter().enumerate() {
            if rank.rank as usize != expected_rank {
                return Err("destination ranks must be unique and ordered".to_string());
            }
            if rank.pages.len() != pages_required {
                return Err(format!(
                    "destination rank {} has {} pages, expected {pages_required}",
                    rank.rank,
                    rank.pages.len()
                ));
            }

            let mut ranges = Vec::with_capacity(rank.pages.len());
            for (logical_page, page) in rank.pages.iter().enumerate() {
                if page.logical_page as usize != logical_page {
                    return Err("destination logical pages must be unique and ordered".to_string());
                }
                let remaining =
                    prefill_tokens - logical_page * destination.layout.tokens_per_page as usize;
                let valid_tokens =
                    remaining.min(destination.layout.tokens_per_page as usize) as u32;
                if page.valid_tokens != valid_tokens {
                    return Err(format!(
                        "destination rank {} page {logical_page} has {} valid tokens, expected {valid_tokens}",
                        rank.rank, page.valid_tokens
                    ));
                }

                let start = parse_address(&page.address)?;
                let end = start
                    .checked_add(destination.layout.page_bytes)
                    .ok_or_else(|| "destination page address range overflows u64".to_string())?;
                ranges.push((start, end));
            }
            ranges.sort_unstable_by_key(|&(start, _)| start);
            if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
                return Err(format!(
                    "destination rank {} page ranges overlap",
                    rank.rank
                ));
            }
        }

        Ok(())
    }
}

pub fn parse_address(address: &str) -> Result<u64, String> {
    let digits = address
        .strip_prefix("0x")
        .filter(|digits| !digits.is_empty())
        .ok_or_else(|| {
            "destination address must use 0x-prefixed lowercase hexadecimal".to_string()
        })?;
    if !digits
        .bytes()
        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err("destination address must use 0x-prefixed lowercase hexadecimal".to_string());
    }
    u64::from_str_radix(digits, 16).map_err(|error| format!("invalid destination address: {error}"))
}

pub fn prompt_token_digest(tokens: &[u32]) -> String {
    let mut digest = Sha256::new();
    for token in tokens {
        digest.update(token.to_le_bytes());
    }
    let mut encoded = String::with_capacity(71);
    encoded.push_str("sha256:");
    for byte in digest.finalize() {
        write!(encoded, "{byte:02x}").expect("writing to String cannot fail");
    }
    encoded
}

#[cfg(test)]
mod tests {
    use super::*;
    const TEST_LAYER_BYTES: u64 = TOKENS_PER_PAGE as u64 * 576;
    const TEST_FULL_PAGE_BYTES: u64 = 61 * TEST_LAYER_BYTES;
    const TEST_STAGE_PAGE_BYTES: u64 = 31 * TEST_LAYER_BYTES;

    fn kimi_layout() -> KimiCacheLayout {
        KimiCacheLayout {
            layer_count: 61,
            row_width: 576,
        }
    }

    #[test]
    fn token_digest_uses_ordered_little_endian_u32_values() {
        let digest = prompt_token_digest(&[1, 2]);

        assert!(digest.starts_with("sha256:"));
        assert_eq!(digest.len(), 71);
        assert_ne!(digest, prompt_token_digest(&[2, 1]));
        assert_ne!(digest, prompt_token_digest(&[1, 2, 0]));
    }

    fn arenas(page_bytes: usize) -> Vec<KVCacheArena> {
        (0..8)
            .map(|rank| KVCacheArena {
                rank,
                address: 0x1000 + rank as u64 * 0x10_0000_0000,
                length: 4 * page_bytes,
                page_bytes,
            })
            .collect()
    }

    fn layout() -> CacheLayout {
        kimi_fp8_layout(kimi_layout(), &arenas(TEST_FULL_PAGE_BYTES as usize), 1).unwrap()
    }

    fn destination(tokens: &[u32]) -> AttachDestinationRequest {
        let layout = layout();
        let prefill_tokens = tokens.len();
        let pages_required = prefill_tokens.div_ceil(layout.tokens_per_page as usize);
        AttachDestinationRequest {
            version: 1,
            destination: Destination {
                prompt_token_count: tokens.len(),
                prefill_token_count: tokens.len(),
                prompt_token_digest: prompt_token_digest(tokens),
                layout: layout.clone(),
                mooncake: MooncakeDestination {
                    endpoint: "10.0.0.2:15123".to_string(),
                    ranks: (0..layout.tensor_parallel_size)
                        .map(|rank| DestinationRank {
                            rank,
                            pages: (0..pages_required)
                                .map(|logical_page| DestinationPage {
                                    logical_page: logical_page as u32,
                                    physical_page: 42 + logical_page as u32,
                                    address: format!(
                                        "0x{:x}",
                                        0x1000
                                            + u64::from(rank) * 0x10_0000_0000
                                            + logical_page as u64 * layout.page_bytes
                                    ),
                                    valid_tokens: (prefill_tokens
                                        - logical_page * layout.tokens_per_page as usize)
                                        .min(layout.tokens_per_page as usize)
                                        as u32,
                                })
                                .collect(),
                        })
                        .collect(),
                },
            },
        }
    }

    #[test]
    fn destination_validation_checks_manifest_identity_and_ranges() {
        let tokens = vec![7; 64];
        let request = destination(&tokens);
        assert_eq!(request.validate(&tokens, &layout()), Ok(()));
        let mut invalid_source = layout();
        invalid_source.pipeline_parallel_size = 0;
        assert!(request.validate(&tokens, &invalid_source).is_err());

        let mut bad_digest = destination(&tokens);
        bad_digest.destination.prompt_token_digest.push('0');
        assert_eq!(
            bad_digest.validate(&tokens, &layout()),
            Err("destination prompt token digest does not match prefill request".to_string())
        );

        let overlap_tokens = vec![7; 129];
        let mut overlap = destination(&overlap_tokens);
        overlap.destination.mooncake.ranks[0].pages[1].address = "0x1001".to_string();
        assert_eq!(
            overlap.validate(&overlap_tokens, &layout()),
            Err("destination rank 0 page ranges overlap".to_string())
        );
    }

    #[test]
    fn destination_ranges_allow_reordering_and_touching_but_reject_distant_overlap() {
        let tokens = vec![7; 4 * TOKENS_PER_PAGE + 1];
        let mut request = destination(&tokens);
        let pages = &mut request.destination.mooncake.ranks[0].pages;
        pages[0].address = format!("0x{:x}", 0x1000 + 3 * TEST_FULL_PAGE_BYTES);
        pages[3].address = "0x1000".to_string();
        assert_eq!(request.validate(&tokens, &layout()), Ok(()));

        request.destination.mooncake.ranks[0].pages[4].address =
            format!("0x{:x}", 0x1000 + 3 * TEST_FULL_PAGE_BYTES + 1);
        assert_eq!(
            request.validate(&tokens, &layout()),
            Err("destination rank 0 page ranges overlap".to_string())
        );
    }

    #[test]
    fn tp4_pp2_source_accepts_only_matching_tp8_pp1_destination() {
        let source =
            kimi_fp8_layout(kimi_layout(), &arenas(TEST_STAGE_PAGE_BYTES as usize), 2).unwrap();
        assert_eq!(
            (source.tensor_parallel_size, source.pipeline_parallel_size),
            (4, 2)
        );
        assert_eq!(source.page_bytes, 31 * TEST_LAYER_BYTES);
        let tokens = vec![7; 65];
        let destination = destination(&tokens);
        assert_eq!(destination.validate(&tokens, &source), Ok(()));

        for changed in [
            CacheLayout {
                protocol_version: 2,
                ..layout()
            },
            CacheLayout {
                layout_version: 2,
                ..layout()
            },
            CacheLayout {
                architecture: "other".to_string(),
                ..layout()
            },
            CacheLayout {
                tokens_per_page: 32,
                ..layout()
            },
            CacheLayout {
                row_width: 288,
                ..layout()
            },
            CacheLayout {
                row_bytes: 288,
                ..layout()
            },
            CacheLayout {
                layer_count: 60,
                ..layout()
            },
            CacheLayout {
                page_bytes: TEST_STAGE_PAGE_BYTES,
                ..layout()
            },
            CacheLayout {
                tensor_parallel_size: 4,
                pipeline_parallel_size: 2,
                ..layout()
            },
        ] {
            let mut mismatch = destination.clone();
            mismatch.destination.layout = changed;
            assert_eq!(
                mismatch.validate(&tokens, &source),
                Err("destination cache layout does not match prefill server".to_string())
            );
        }

        let mut encoded = serde_json::to_value(&destination.destination.layout).unwrap();
        encoded["cache_dtype"] = serde_json::json!("bf16");
        assert!(serde_json::from_value::<CacheLayout>(encoded).is_err());

        let mut bad_rank = destination.clone();
        bad_rank.destination.mooncake.ranks[4].rank = 0;
        assert_eq!(
            bad_rank.validate(&tokens, &source),
            Err("destination ranks must be unique and ordered".to_string())
        );
        let mut bad_page = destination;
        bad_page.destination.mooncake.ranks[7].pages[1].valid_tokens = 64;
        assert!(bad_page.validate(&tokens, &source).is_err());
    }

    #[test]
    fn arena_layout_rejects_wrong_strides_ranks_and_page_counts() {
        for (stages, page_bytes) in [(1, TEST_FULL_PAGE_BYTES), (2, TEST_STAGE_PAGE_BYTES)] {
            let valid = arenas(page_bytes as usize);
            assert!(kimi_fp8_layout(kimi_layout(), &valid, stages).is_ok());

            let mut wrong_rank = valid.clone();
            wrong_rank[4].rank = 0;
            assert!(kimi_fp8_layout(kimi_layout(), &wrong_rank, stages).is_err());

            let mut wrong_stride = valid.clone();
            wrong_stride[4].page_bytes += TEST_LAYER_BYTES as usize;
            assert!(kimi_fp8_layout(kimi_layout(), &wrong_stride, stages).is_err());

            let mut wrong_page_count = valid;
            wrong_page_count[4].length += page_bytes as usize;
            assert!(kimi_fp8_layout(kimi_layout(), &wrong_page_count, stages).is_err());
        }
        assert!(kimi_fp8_layout(kimi_layout(), &arenas(1234), 1).is_err());
    }

    #[test]
    fn model_config_drives_kimi_cache_layout() {
        let mut config: ModelConfig = serde_json::from_value(serde_json::json!({
            "model_type": "kimi_k2", "attention_dropout": 0.0,
            "bos_token_id": 1, "eos_token_id": 2,
            "hidden_act": "silu", "hidden_size": 1024,
            "initializer_range": 0.02, "intermediate_size": 2048,
            "max_position_embeddings": 4096, "num_attention_heads": 8,
            "num_hidden_layers": 65, "num_key_value_heads": 1,
            "rms_norm_eps": 0.00001, "rope_theta": 10000.0,
            "torch_dtype": "bfloat16", "use_cache": true, "vocab_size": 128
        }))
        .unwrap();
        config.kimik2_specific = Some(
            serde_json::from_value(serde_json::json!({
                "q_lora_rank": 128, "kv_lora_rank": 576,
                "qk_rope_head_dim": 64, "qk_nope_head_dim": 128,
                "v_head_dim": 128, "n_routed_experts": 8,
                "n_shared_experts": 1, "moe_intermediate_size": 2048,
                "num_experts_per_tok": 2, "first_k_dense_replace": 1,
                "scoring_func": "sigmoid"
            }))
            .unwrap(),
        );

        let kimi_layout = KimiCacheLayout::from_model_config(&config).unwrap();
        let source_bytes = 33 * 64 * 640;
        let target_bytes = 65 * 64 * 640;
        let source = kimi_fp8_layout(kimi_layout, &arenas(source_bytes), 2).unwrap();
        let target = kimi_fp8_layout(kimi_layout, &arenas(target_bytes), 1).unwrap();
        assert_eq!(
            (source.layer_count, source.row_width, source.page_bytes),
            (65, 640, source_bytes as u64)
        );
        assert_eq!(source.decode_layout().unwrap(), target);

        let tokens = [7];
        let mut request = destination(&tokens);
        request.destination.layout = target;
        assert_eq!(request.validate(&tokens, &source), Ok(()));
        request.destination.layout = layout();
        assert!(request.validate(&tokens, &source).is_err());

        config.model_type = ModelType::Llama;
        assert!(KimiCacheLayout::from_model_config(&config).is_err());
    }

    #[test]
    fn address_parser_rejects_noncanonical_values() {
        assert_eq!(parse_address("0xabcdef"), Ok(0xabcdef));
        assert!(parse_address("abcdef").is_err());
        assert!(parse_address("0xABCDEF").is_err());
        assert!(parse_address("0x").is_err());
    }
}
