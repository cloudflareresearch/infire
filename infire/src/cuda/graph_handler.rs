use std::collections::{BTreeMap, VecDeque};

use cuda_jit::{CapturedGraph, ExecutableGraph};

use crate::Result;
use crate::cuda::{BatchInfo, MlaSplitProfile};

pub(crate) const DEFAULT_GRAPH_CACHE_MAX_ENTRIES: usize = 256;

fn parse_max_entries(value: Option<&str>) -> usize {
    value
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_GRAPH_CACHE_MAX_ENTRIES)
}

fn configured_max_entries() -> usize {
    let value = std::env::var("INFIRE_GRAPH_CACHE_MAX_ENTRIES").ok();
    parse_max_entries(value.as_deref())
}

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy, Debug)]
struct GraphIndex {
    slot: usize,
    prev_slot: usize,
    size: usize,
    max_attn: usize,
    mla_split_profile: MlaSplitProfile,
}

impl GraphIndex {
    fn for_decode(value: BatchInfo) -> Option<Self> {
        value.graph_decode_eligible().then(|| value.into())
    }
}

impl From<BatchInfo> for GraphIndex {
    fn from(value: BatchInfo) -> Self {
        GraphIndex {
            slot: value.batch_slot,
            prev_slot: value.prev_slot,
            size: value.size,
            max_attn: value.max_attn,
            mla_split_profile: value.mla_split_profile,
        }
    }
}

/// Allocation-free-on-hit LRU bookkeeping, kept independent of CUDA resources
/// so its bound and recency semantics can be tested without a GPU.
struct LruPolicy<K> {
    max_entries: usize,
    recency: VecDeque<K>,
}

impl<K: Copy + Eq> LruPolicy<K> {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            recency: VecDeque::with_capacity(max_entries),
        }
    }

    fn enabled(&self) -> bool {
        self.max_entries > 0
    }

    fn len(&self) -> usize {
        self.recency.len()
    }

    fn is_full(&self) -> bool {
        self.len() >= self.max_entries
    }

    fn touch(&mut self, key: K) -> bool {
        let Some(position) = self.recency.iter().position(|candidate| *candidate == key) else {
            return false;
        };
        self.recency.remove(position);
        self.recency.push_back(key);
        true
    }

    fn insert_new(&mut self, key: K) {
        assert!(self.enabled(), "cannot insert into a disabled LRU");
        assert!(!self.is_full(), "LRU insertion requires available capacity");
        assert!(!self.recency.contains(&key), "LRU key already exists");
        self.recency.push_back(key);
    }

    fn pop_lru(&mut self) -> Option<K> {
        self.recency.pop_front()
    }
}

enum GraphEntry {
    Captured(Vec<CapturedGraph>),
    Executable(Vec<ExecutableGraph>),
}

/// CUDA graphs are kept per decode shape. NCCL paths use one captured
/// multi-device graph. Peer-collective paths normally keep one graph per rank;
/// bs1 wraps those independent graphs as parallel child nodes in one parent
/// graph, replayed with one root-stream launch.
///
/// Each distinct decode shape, params slots, and MLA profile gets its own
/// instantiated graph. The cache is a bounded LRU; callers synchronize all
/// stage contexts before asking it to destroy an evicted
/// executable, because graph launches are asynchronous.
pub(crate) struct GraphHandler {
    entries: BTreeMap<GraphIndex, GraphEntry>,
    policy: LruPolicy<GraphIndex>,
}

impl Default for GraphHandler {
    fn default() -> Self {
        Self::new(configured_max_entries())
    }
}

impl GraphHandler {
    fn new(max_entries: usize) -> Self {
        Self {
            entries: BTreeMap::new(),
            policy: LruPolicy::new(max_entries),
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.policy.enabled()
    }

    pub(crate) fn get_executable(
        &mut self,
        batch: BatchInfo,
    ) -> Result<Option<&[ExecutableGraph]>> {
        // Keep this guard local even though CudaPipeStage applies the same
        // eligibility check. Instruction kind is not represented by GraphIndex,
        // so Token or mixed submissions must never retrieve a decode graph.
        let Some(index) = GraphIndex::for_decode(batch) else {
            return Ok(None);
        };
        let Some(entry) = self.entries.get_mut(&index) else {
            return Ok(None);
        };
        assert!(self.policy.touch(index), "graph and LRU keys diverged");

        if let GraphEntry::Captured(graphs) = entry {
            let instances = graphs
                .iter()
                .map(|graph| graph.instantiate().map_err(crate::InfireError::from))
                .collect::<Result<Vec<_>>>()?;
            *entry = GraphEntry::Executable(instances);
        }
        let GraphEntry::Executable(graphs) = entry else {
            unreachable!()
        };
        Ok(Some(graphs))
    }

    pub(crate) fn needs_eviction(&self, batch: BatchInfo) -> bool {
        let Some(index) = GraphIndex::for_decode(batch) else {
            return false;
        };
        !self.entries.contains_key(&index) && self.policy.is_full()
    }

    /// Remove and destroy the least-recently-used entry. The caller must first
    /// synchronize every context that may have launched a cached executable.
    pub(crate) fn evict_lru_after_sync(&mut self) {
        let index = self
            .policy
            .pop_lru()
            .expect("full graph cache has an LRU entry");
        self.entries
            .remove(&index)
            .expect("graph and LRU keys diverged");
    }

    pub(crate) fn insert(&mut self, batch: BatchInfo, graphs: Vec<CapturedGraph>) {
        let index = GraphIndex::for_decode(batch).expect("only decode batches are graph cached");
        assert!(self.enabled(), "cannot insert into disabled graph cache");
        assert!(
            !self.entries.contains_key(&index),
            "capture path must not replace a live graph entry"
        );
        self.policy.insert_new(index);
        self.entries.insert(index, GraphEntry::Captured(graphs));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn admit(policy: &mut LruPolicy<u16>, key: u16) -> Option<u16> {
        if policy.touch(key) {
            return None;
        }
        let evicted = policy.is_full().then(|| policy.pop_lru().unwrap());
        policy.insert_new(key);
        evicted
    }

    #[test]
    fn lru_policy_enforces_bound_and_recency() {
        let mut policy = LruPolicy::new(3);
        assert_eq!(admit(&mut policy, 1), None);
        assert_eq!(admit(&mut policy, 2), None);
        assert_eq!(admit(&mut policy, 3), None);
        assert_eq!(policy.len(), 3);

        assert!(policy.touch(1));
        assert_eq!(admit(&mut policy, 4), Some(2));
        assert_eq!(policy.len(), 3);
        assert_eq!(policy.recency, VecDeque::from([3, 1, 4]));

        for key in 5..=512 {
            admit(&mut policy, key);
            assert!(policy.len() <= 3);
        }
    }

    #[test]
    fn cache_bound_configuration_uses_documented_default_and_zero_disables() {
        assert_eq!(DEFAULT_GRAPH_CACHE_MAX_ENTRIES, 256);
        assert_eq!(parse_max_entries(None), 256);
        assert_eq!(parse_max_entries(Some("invalid")), 256);
        assert_eq!(parse_max_entries(Some("7")), 7);
        assert_eq!(parse_max_entries(Some("0")), 0);

        let mut default_policy = LruPolicy::new(DEFAULT_GRAPH_CACHE_MAX_ENTRIES);
        for key in 0..DEFAULT_GRAPH_CACHE_MAX_ENTRIES as u16 {
            assert_eq!(admit(&mut default_policy, key), None);
        }
        assert_eq!(default_policy.len(), 256);
        assert_eq!(admit(&mut default_policy, 256), Some(0));
        assert_eq!(default_policy.len(), 256);

        let policy = LruPolicy::<u16>::new(0);
        assert!(!policy.enabled());
        assert!(policy.is_full());
    }

    #[test]
    fn graph_index_distinguishes_mla_profiles_and_params_slots() {
        let base = BatchInfo {
            batch_slot: 1,
            prev_slot: 0,
            size: 16,
            all_continue: true,
            max_attn: 16,
            mla_split_profile: MlaSplitProfile::Fixed,
            ..Default::default()
        };
        let base_index = GraphIndex::for_decode(base).unwrap();

        assert_ne!(
            base_index,
            GraphIndex::from(BatchInfo {
                mla_split_profile: MlaSplitProfile::DominantPrefix(1),
                ..base
            })
        );
        assert_ne!(
            base_index,
            GraphIndex::from(BatchInfo {
                prev_slot: 2,
                ..base
            })
        );
        assert_ne!(
            base_index,
            GraphIndex::from(BatchInfo {
                batch_slot: 2,
                ..base
            })
        );
    }

    #[test]
    fn only_all_continue_batches_receive_decode_cache_keys() {
        let decode = BatchInfo {
            size: 16,
            all_continue: true,
            max_attn: 16,
            ..Default::default()
        };
        let decode_index = GraphIndex::for_decode(decode).unwrap();

        let sampling = BatchInfo {
            all_continue: false,
            max_attn: 0,
            ..decode
        };
        assert!(GraphIndex::for_decode(sampling).is_none());

        // A mixed batch ending in Continue can have every coarse GraphIndex
        // field in common with true decode. The guarded construction still
        // rejects it, so it can neither retrieve nor populate the decode entry.
        let mixed = BatchInfo {
            all_continue: false,
            ..decode
        };
        assert_eq!(GraphIndex::from(mixed), decode_index);
        assert!(GraphIndex::for_decode(mixed).is_none());

        let grouped_prefill = BatchInfo {
            all_continue: false,
            prefill_groups: 1,
            ..decode
        };
        assert!(GraphIndex::for_decode(grouped_prefill).is_none());
        assert!(GraphIndex::for_decode(BatchInfo::default()).is_none());

        // Exercise the retrieval guard against a populated true-decode entry.
        // Empty graph vectors keep this policy regression independent of CUDA.
        let mut cache = GraphHandler::new(4);
        cache.insert(decode, Vec::new());
        assert!(cache.get_executable(sampling).unwrap().is_none());
        assert!(cache.get_executable(mixed).unwrap().is_none());
        assert!(cache.get_executable(grouped_prefill).unwrap().is_none());
        assert!(cache.get_executable(decode).unwrap().is_some());
    }
}
