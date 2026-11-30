use std::time::Instant;

use infire::{KVCacheArena, KVCachePage, TOKENS_PER_PAGE};
use tokio::sync::oneshot;

use crate::batcher::TaskParams;
use crate::mooncake::TransferPage;

use super::{AttachDestinationRequest, CacheLayout, TransferReceipt};

/// Tracks a disaggregated prefill until its first token is sampled and KV export can begin.
pub(crate) struct PendingKvExport {
    pub(crate) request_id: String,
    pub(crate) completion: oneshot::Sender<Result<TransferReceipt, String>>,
    pub(crate) first_token: Option<u32>,
}

/// Keeps sampled prefill's source slot and KV pages alive through transfer.
pub(crate) struct ExportedPrefill {
    pub(crate) params: TaskParams,
    pub(crate) completion: oneshot::Sender<Result<TransferReceipt, String>>,
    pub(crate) first_token: u32,
    pub(crate) finished: bool,
    pub(crate) transfer_started: bool,
    pub(crate) expires_at: Instant,
}

/// Holds an early destination and its reply until the matching prefill exports.
pub(crate) struct PendingDestination {
    pub(crate) destination: AttachDestinationRequest,
    pub(crate) reply: oneshot::Sender<Result<TransferReceipt, String>>,
    pub(crate) expires_at: Instant,
}

// Both source stages reserve 31 layer slots per page; stage 0 owns layers
// 0..=29 and leaves slot 30 unused. Stage 1 owns full-page layers 30..=60.
pub(crate) fn transfer_pages(
    arenas: &[KVCacheArena],
    source_pages: &[KVCachePage],
    destination: &AttachDestinationRequest,
    source_layout: &CacheLayout,
) -> Result<Vec<TransferPage>, String> {
    let stages = source_layout.pipeline_parallel_size as usize;
    let ranks_per_stage = source_layout.tensor_parallel_size as usize;
    let stage_layers = source_layout
        .layer_count
        .div_ceil(source_layout.pipeline_parallel_size);
    let first_stage_layers = source_layout.layer_count - stage_layers * (stages as u32 - 1);
    let layer_bytes = source_layout.tokens_per_page as u64 * source_layout.row_bytes as u64;
    let mut transfers = Vec::with_capacity(
        destination.destination.mooncake.ranks.len()
            * destination
                .destination
                .prefill_token_count
                .div_ceil(TOKENS_PER_PAGE)
            * stages,
    );
    for rank in &destination.destination.mooncake.ranks {
        for destination_page in &rank.pages {
            let physical_page = source_pages
                .get(destination_page.logical_page as usize)
                .ok_or_else(|| "source cache page is missing".to_string())?
                .page();
            let target = crate::disaggregated::parse_address(&destination_page.address)?;
            let mut destination_layer = 0;
            for stage in 0..stages {
                let source_rank = stage * ranks_per_stage + rank.rank as usize % ranks_per_stage;
                let arena = arenas
                    .get(source_rank)
                    .ok_or_else(|| "source cache rank is missing".to_string())?;
                let layer_count = if stage == 0 {
                    first_stage_layers
                } else {
                    stage_layers
                };
                transfers.push(TransferPage {
                    source: arena
                        .page_address(physical_page)
                        .ok_or_else(|| "source cache page address is invalid".to_string())?,
                    target: target
                        .checked_add(destination_layer as u64 * layer_bytes)
                        .ok_or_else(|| "destination cache layer address overflows".to_string())?,
                    length: layer_count as u64 * layer_bytes,
                });
                destination_layer += layer_count;
            }
        }
    }
    Ok(transfers)
}

#[cfg(test)]
mod tests {
    use infire::KVPageManager;

    use super::*;
    use crate::disaggregated::{
        Destination, DestinationPage, DestinationRank, MooncakeDestination, prompt_token_digest,
    };

    const LAYER_BYTES: u64 = 64 * 576;
    const FULL_PAGE_BYTES: u64 = 61 * LAYER_BYTES;
    const STAGE_PAGE_BYTES: u64 = 31 * LAYER_BYTES;

    fn arenas(page_bytes: u64) -> Vec<KVCacheArena> {
        (0..8)
            .map(|rank| KVCacheArena {
                rank,
                address: 0x80_0000 + rank as u64 * 0x10_0000_0000,
                length: 4 * page_bytes as usize,
                page_bytes: page_bytes as usize,
            })
            .collect()
    }

    fn test_kimi_layout() -> crate::disaggregated::KimiCacheLayout {
        crate::disaggregated::KimiCacheLayout {
            layer_count: 61,
            row_width: 576,
        }
    }

    fn destination(tokens: &[u32]) -> AttachDestinationRequest {
        let layout =
            crate::disaggregated::kimi_fp8_layout(test_kimi_layout(), &arenas(FULL_PAGE_BYTES), 1)
                .unwrap();
        AttachDestinationRequest {
            version: 1,
            destination: Destination {
                prompt_token_count: tokens.len(),
                prefill_token_count: tokens.len(),
                prompt_token_digest: prompt_token_digest(tokens),
                layout,
                mooncake: MooncakeDestination {
                    endpoint: "127.0.0.1:1".to_string(),
                    ranks: (0..8)
                        .map(|rank| DestinationRank {
                            rank,
                            pages: (0..2)
                                .map(|logical_page| DestinationPage {
                                    logical_page,
                                    physical_page: 1 + logical_page * 2,
                                    address: format!(
                                        "0x{:x}",
                                        0x4000
                                            + rank as u64 * 0x10_0000_0000
                                            + (1 + logical_page * 2) as u64 * FULL_PAGE_BYTES
                                    ),
                                    valid_tokens: if logical_page == 0 { 64 } else { 1 },
                                })
                                .collect(),
                        })
                        .collect(),
                },
            },
        }
    }

    #[test]
    fn transfers_copy_correct_stage_rank_and_layer_at_every_page_boundary() {
        let tokens = vec![42; 65];
        let destination = destination(&tokens);
        let mut manager = KVPageManager::new(4, 6);
        let _occupied = [
            manager.reserve_page_with_alignment(1).unwrap(),
            manager.reserve_page_with_alignment(1).unwrap(),
        ];
        let source_pages = [
            manager.reserve_page_with_alignment(1).unwrap(),
            manager.reserve_page_with_alignment(1).unwrap(),
        ];
        assert_eq!((source_pages[0].page(), source_pages[1].page()), (2, 3));

        for (source_stride, stages) in [(FULL_PAGE_BYTES, 1), (STAGE_PAGE_BYTES, 2)] {
            let arenas = arenas(source_stride);
            let layout =
                crate::disaggregated::kimi_fp8_layout(test_kimi_layout(), &arenas, stages).unwrap();
            destination.validate(&tokens, &layout).unwrap();
            let transfers = transfer_pages(&arenas, &source_pages, &destination, &layout).unwrap();
            assert_eq!(transfers.len(), 8 * 2 * stages);

            for rank in 0..8 {
                for logical_page in 0..2 {
                    let target_page = crate::disaggregated::parse_address(
                        &destination.destination.mooncake.ranks[rank].pages[logical_page].address,
                    )
                    .unwrap();
                    for stage in 0..stages {
                        let transfer = &transfers[(rank * 2 + logical_page) * stages + stage];
                        let source_rank = if stages == 2 {
                            rank % 4 + stage * 4
                        } else {
                            rank
                        };
                        let source_page =
                            arenas[source_rank].address + (logical_page as u64 + 2) * source_stride;
                        let offset = if stage == 1 { 30 * LAYER_BYTES } else { 0 };
                        let length = if stages == 1 {
                            FULL_PAGE_BYTES
                        } else if stage == 0 {
                            30 * LAYER_BYTES
                        } else {
                            31 * LAYER_BYTES
                        };
                        assert_eq!(
                            (transfer.source, transfer.target, transfer.length),
                            (source_page, target_page + offset, length),
                            "rank {rank}, page {logical_page}, stage {stage}"
                        );
                        assert!(transfer.source + transfer.length <= source_page + source_stride);
                        assert!(transfer.target + transfer.length <= target_page + FULL_PAGE_BYTES);
                    }
                }
            }
            let transferred_bytes: u64 = transfers.iter().map(|transfer| transfer.length).sum();
            assert_eq!(transferred_bytes, 16 * FULL_PAGE_BYTES);
        }
    }
}
