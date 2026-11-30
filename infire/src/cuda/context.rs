use std::ops::{Deref, Index, IndexMut};

use cuda_jit::{Device, Event, NcclComm, Stream};

use crate::Result;
pub(crate) use crate::cuda::work_stream_set::WorkStreamSet;

/// Encapsulates one cuda device, and its "main" stream.
pub struct CudaContext<T, K> {
    device: Device,

    pub work_streams: WorkStreamSet<'static>,
    // The stream on which parameters are copied into this context
    pub param_stream: Stream,
    // Notifies when the previous batch was merged
    pub ready_for_params: Event,
    // Notifies when the parameters are fully copied to the device
    pub params_ready: Event,

    // The stream on which tokens are copied from this context
    output_stream: Stream,
    // The stream on which hidden state is copied between contexts
    pub hs_stream: Stream,

    // Notifies when the previous batch was copied
    pub ready_for_output: Event,
    // Notifies when sample is finished
    pub output_ready: Event,

    pub ready_for_hs_in: Event,
    pub hs_in_ready: Event,

    pub hs_out_ready: Event,
    pub ready_for_hs_out: Event,

    // Notifies when MoE expert routing metadata is ready on expert stream
    pub expert_route_ready: Event,

    pub tensors: T,
    pub kernels: K,
}

unsafe impl<T: Send, K: Send> Send for CudaContext<T, K> {}
unsafe impl<T, K> Sync for CudaContext<T, K> {}

#[allow(clippy::large_enum_variant)]
pub enum CudaContextSet<T, K> {
    Single(CudaContext<T, K>),
    Parallel {
        contexts: Box<[CudaContext<T, K>]>,
        ncclcomms: Box<[NcclComm]>,
        /// Lazily-built device-side peer-collective state (see
        /// `kernels::peer_allreduce`); None once peer access is known-broken.
        peer_ar: std::cell::OnceCell<Option<crate::cuda::kernels::peer_allreduce::PeerAllreduce>>,
        peer_bc: std::cell::OnceCell<Option<crate::cuda::kernels::peer_allreduce::PeerBroadcast>>,
        /// All TP pairs have peer access (enabled before tensor allocation).
        peers: bool,
        peer_gather: std::cell::OnceCell<Option<crate::cuda::kernels::peer_allreduce::PeerGather>>,
        /// Lazily-built fused allreduce+RMSNorm barrier state over the
        /// double-buffered residual (hidden_state / hidden_state_b).
        peer_ar_rms: std::cell::OnceCell<Option<crate::cuda::kernels::peer_allreduce::PeerArRms>>,
        /// Lazily-built push-based (Lamport-marker) fused allreduce+RMSNorm
        /// state (see `kernels::peer_allreduce::PeerArRmsPush`); independent
        /// of the double-buffered residual (its mailbox is a dedicated
        /// buffer, not `hidden_state`/`hidden_state_b`), so only needs
        /// `width` to build, not the parity pointer tables.
        peer_ar_rms_push:
            std::cell::OnceCell<Option<crate::cuda::kernels::peer_allreduce::PeerArRmsPush>>,
        /// Lazily-built two-shot PULL allreduce+RMSNorm round-2 barrier
        /// state (`PeerArRms2sp`; round 1 reuses `peer_ar_rms`).
        peer_ar_2sp:
            std::cell::OnceCell<Option<crate::cuda::kernels::peer_allreduce::PeerArRms2sp>>,
    },
}

impl<T, K> CudaContextSet<T, K> {
    pub fn new(contexts: Box<[CudaContext<T, K>]>) -> Result<Self> {
        assert!(!contexts.is_empty());

        let mut contexts = contexts.into_vec();

        if contexts.len() == 1 {
            Ok(Self::Single(contexts.pop().unwrap()))
        } else {
            // Enable peer access BEFORE any shared buffer is allocated: pool
            // memory allocated pre-enable is not peer-mappable.
            let peers =
                crate::cuda::kernels::peer_allreduce::PeerAllreduce::enable_peers(&contexts)?;
            let ncclcomms = NcclComm::for_ordinals(contexts.iter().map(|ctx| ctx.ordinal()))?;
            let contexts = contexts.into_boxed_slice();

            Ok(Self::Parallel {
                contexts,
                ncclcomms,
                peer_ar: std::cell::OnceCell::new(),
                peer_bc: std::cell::OnceCell::new(),
                peer_gather: std::cell::OnceCell::new(),
                peer_ar_rms: std::cell::OnceCell::new(),
                peer_ar_rms_push: std::cell::OnceCell::new(),
                peer_ar_2sp: std::cell::OnceCell::new(),
                peers,
            })
        }
    }

    fn contexts(&self) -> &[CudaContext<T, K>] {
        match self {
            Self::Single(context) => std::slice::from_ref(context),
            Self::Parallel { contexts, .. } => contexts,
        }
    }

    fn contexts_mut(&mut self) -> &mut [CudaContext<T, K>] {
        match self {
            Self::Single(context) => std::slice::from_mut(context),
            Self::Parallel { contexts, .. } => contexts,
        }
    }

    pub fn len(&self) -> usize {
        self.contexts().len()
    }

    pub fn is_empty(&self) -> bool {
        self.contexts().is_empty()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, CudaContext<T, K>> {
        self.contexts().iter()
    }

    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, CudaContext<T, K>> {
        self.contexts_mut().iter_mut()
    }

    /// The device-side peer allreduce state for the per-rank `hidden_state`
    /// buffers, built on first use (probe + peer-enable + pointer tables).
    /// None when peer access is unsupported (callers fall back to NCCL).
    pub fn peer_allreduce(
        &self,
        max_rows: usize,
        width: usize,
        tensor_vas: impl Fn() -> Vec<u64>,
    ) -> Option<&crate::cuda::kernels::peer_allreduce::PeerAllreduce> {
        match self {
            Self::Single(_) => None,
            Self::Parallel {
                contexts, peer_ar, ..
            } => {
                let vas = tensor_vas();
                peer_ar
                    .get_or_init(|| {
                        crate::cuda::kernels::peer_allreduce::PeerAllreduce::build(
                            contexts, &vas, max_rows, width,
                        )
                        .ok()
                        .flatten()
                    })
                    .as_ref()
            }
        }
    }

    /// Peer token-broadcast state (sampler), built lazily over `token_vas`.
    pub fn peer_broadcast(
        &self,
        token_vas: impl Fn() -> Vec<u64>,
    ) -> Option<&crate::cuda::kernels::peer_allreduce::PeerBroadcast> {
        match self {
            Self::Single(_) => None,
            Self::Parallel {
                contexts, peer_bc, ..
            } => peer_bc
                .get_or_init(|| {
                    crate::cuda::kernels::peer_allreduce::PeerBroadcast::build(
                        contexts,
                        &token_vas(),
                        0,
                    )
                    .ok()
                    .flatten()
                })
                .as_ref(),
        }
    }

    /// The fused allreduce+RMSNorm barrier state for the double-buffered
    /// residual: `vas_a`/`vas_b` are the per-rank VAs of the parity-A/B
    /// buffers. None when peer access is unavailable (callers fall back to
    /// NCCL + unfused norms).
    pub fn peer_ar_rms(
        &self,
        vas_a: impl Fn() -> Vec<u64>,
        vas_b: impl Fn() -> Vec<u64>,
    ) -> Option<&crate::cuda::kernels::peer_allreduce::PeerArRms> {
        match self {
            Self::Single(_) => None,
            Self::Parallel {
                contexts,
                peer_ar_rms,
                ..
            } => peer_ar_rms
                .get_or_init(|| {
                    crate::cuda::kernels::peer_allreduce::PeerArRms::build(
                        contexts,
                        &vas_a(),
                        &vas_b(),
                    )
                    .ok()
                    .flatten()
                })
                .as_ref(),
        }
    }

    /// The two-shot pull collective's round-2 barrier state (see
    /// `PeerArRms2sp`). None when peer access is unavailable. Same
    /// capture-safety constraint as `peer_ar_rms_push` (allocates device
    /// memory), hence the same skip-while-capturing behavior.
    pub fn peer_ar_2sp(&self) -> Option<&crate::cuda::kernels::peer_allreduce::PeerArRms2sp> {
        match self {
            Self::Single(_) => None,
            Self::Parallel {
                contexts,
                peer_ar_2sp,
                ..
            } => {
                if let Some(v) = peer_ar_2sp.get() {
                    return v.as_ref();
                }
                if contexts
                    .iter()
                    .any(|c| c.main_stream().is_capturing().unwrap_or(true))
                {
                    return None;
                }
                peer_ar_2sp
                    .get_or_init(|| {
                        crate::cuda::kernels::peer_allreduce::PeerArRms2sp::build(contexts)
                            .inspect_err(|e| eprintln!("PeerArRms2sp::build failed: {e:?}"))
                            .ok()
                            .flatten()
                    })
                    .as_ref()
            }
        }
    }

    /// The push-based (Lamport-marker) fused allreduce+RMSNorm state (see
    /// `PeerArRmsPush`): `width` is the model's fixed hidden size. None when
    /// peer access is unavailable.
    pub fn peer_ar_rms_push(
        &self,
        width: usize,
    ) -> Option<&crate::cuda::kernels::peer_allreduce::PeerArRmsPush> {
        match self {
            Self::Single(_) => None,
            Self::Parallel {
                contexts,
                peer_ar_rms_push,
                ..
            } => {
                if let Some(v) = peer_ar_rms_push.get() {
                    return v.as_ref();
                }
                // The build allocates device memory (the mailbox), which
                // CUDA does not permit while a stream is actively capturing
                // a graph. Skip populating the cell on THIS call (falls back
                // to the pull-based/plain path just for this call) rather
                // than caching a permanent None; a later call outside
                // capture builds and caches it for good.
                if contexts
                    .iter()
                    .any(|c| c.main_stream().is_capturing().unwrap_or(true))
                {
                    return None;
                }
                peer_ar_rms_push
                    .get_or_init(|| {
                        crate::cuda::kernels::peer_allreduce::PeerArRmsPush::build(contexts, width)
                            .inspect_err(|e| eprintln!("PeerArRmsPush::build failed: {e:?}"))
                            .ok()
                            .flatten()
                    })
                    .as_ref()
            }
        }
    }

    /// True when TP peer collectives (allreduce + token broadcast) cover the
    /// decode path and no NCCL collective will be captured for decode shapes.
    pub(crate) fn peer_collectives(&self) -> bool {
        match self {
            Self::Single(_) => false,
            Self::Parallel { peers, .. } => *peers,
        }
    }

    /// Peer candidate-gather state for the TP sampler.
    pub fn peer_gather(
        &self,
        root_logits_va: u64,
        root_indices_va: u64,
    ) -> Option<&crate::cuda::kernels::peer_allreduce::PeerGather> {
        match self {
            Self::Single(_) => None,
            Self::Parallel {
                contexts,
                peer_gather,
                ..
            } => peer_gather
                .get_or_init(|| {
                    crate::cuda::kernels::peer_allreduce::PeerGather::build(
                        contexts,
                        root_logits_va,
                        root_indices_va,
                        0,
                    )
                    .ok()
                    .flatten()
                })
                .as_ref(),
        }
    }

    pub fn ncclcomms(&self) -> Option<&[NcclComm]> {
        match self {
            Self::Single(_) => None,
            Self::Parallel { ncclcomms, .. } => Some(ncclcomms),
        }
    }

    pub fn into_vec(self) -> Vec<CudaContext<T, K>> {
        match self {
            Self::Single(context) => vec![context],
            Self::Parallel { contexts, .. } => contexts.into_vec(),
        }
    }

    /// Runs `f` once per shard/context, each on its own scoped thread with that
    /// thread's CUDA device set current, and collects the results in shard
    /// order. Used to parallelize model loading so every shard copies its
    /// weights to its own GPU concurrently instead of sequentially.
    ///
    /// `f` must not touch `!Sync` resources (e.g. `ModelBundle`); hoist any
    /// bundle reads out and pass the extracted `&[T]` slices in.
    pub fn try_par_map<R, F>(&self, f: F) -> Result<Vec<R>>
    where
        R: Send,
        F: Fn(usize, &CudaContext<T, K>) -> Result<R> + Sync,
    {
        let contexts = self.contexts();

        // Single shard: no need to spawn a thread.
        if contexts.len() == 1 {
            contexts[0].set_current()?;
            return Ok(vec![f(0, &contexts[0])?]);
        }

        std::thread::scope(|scope| {
            let f = &f;
            let handles: Vec<_> = contexts
                .iter()
                .enumerate()
                .map(|(idx, ctx)| {
                    scope.spawn(move || -> Result<R> {
                        ctx.set_current()?;
                        f(idx, ctx)
                    })
                })
                .collect();

            handles
                .into_iter()
                .map(|h| h.join().expect("shard load thread panicked"))
                .collect::<Result<Vec<R>>>()
        })
    }
}

impl<T, K> Index<usize> for CudaContextSet<T, K> {
    type Output = CudaContext<T, K>;

    fn index(&self, index: usize) -> &Self::Output {
        &self.contexts()[index]
    }
}

impl<T, K> IndexMut<usize> for CudaContextSet<T, K> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.contexts_mut()[index]
    }
}

impl<'a, T, K> IntoIterator for &'a CudaContextSet<T, K> {
    type Item = &'a CudaContext<T, K>;
    type IntoIter = std::slice::Iter<'a, CudaContext<T, K>>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T, K> IntoIterator for &'a mut CudaContextSet<T, K> {
    type Item = &'a mut CudaContext<T, K>;
    type IntoIter = std::slice::IterMut<'a, CudaContext<T, K>>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<T, K> IntoIterator for CudaContextSet<T, K> {
    type Item = CudaContext<T, K>;
    type IntoIter = std::vec::IntoIter<CudaContext<T, K>>;

    fn into_iter(self) -> Self::IntoIter {
        self.into_vec().into_iter()
    }
}

impl<T, K> CudaContext<T, K> {
    pub fn with_tensors<T2>(self, tensors: T2) -> CudaContext<T2, K> {
        CudaContext {
            device: self.device,
            work_streams: self.work_streams,
            param_stream: self.param_stream,
            ready_for_params: self.ready_for_params,
            params_ready: self.params_ready,
            output_stream: self.output_stream,
            hs_stream: self.hs_stream,
            ready_for_output: self.ready_for_output,
            output_ready: self.output_ready,
            ready_for_hs_in: self.ready_for_hs_in,
            hs_in_ready: self.hs_in_ready,
            hs_out_ready: self.hs_out_ready,
            ready_for_hs_out: self.ready_for_hs_out,
            expert_route_ready: self.expert_route_ready,
            kernels: self.kernels,
            tensors,
        }
    }

    pub fn with_kernels<K2>(self, kernels: K2) -> CudaContext<T, K2> {
        CudaContext {
            device: self.device,
            work_streams: self.work_streams,
            param_stream: self.param_stream,
            ready_for_params: self.ready_for_params,
            params_ready: self.params_ready,
            output_stream: self.output_stream,
            hs_stream: self.hs_stream,
            ready_for_output: self.ready_for_output,
            output_ready: self.output_ready,
            ready_for_hs_in: self.ready_for_hs_in,
            hs_in_ready: self.hs_in_ready,
            hs_out_ready: self.hs_out_ready,
            ready_for_hs_out: self.ready_for_hs_out,
            expert_route_ready: self.expert_route_ready,
            tensors: self.tensors,
            kernels,
        }
    }

    pub fn output_stream(&self) -> &Stream {
        &self.output_stream
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn main_stream(&self) -> &Stream {
        &self.work_streams[0]
    }
}

impl CudaContext<(), ()> {
    pub fn new(ordinal: usize) -> Result<Self> {
        let device = Device::get(ordinal)?;

        let ctx = Self {
            work_streams: WorkStreamSet::new(&device)?,

            param_stream: device.new_stream()?,
            ready_for_params: device.new_event()?,
            params_ready: device.new_event()?,

            output_stream: device.new_stream()?,
            ready_for_output: device.new_event()?,
            output_ready: device.new_event()?,

            hs_stream: device.new_stream()?,
            ready_for_hs_in: device.new_event()?,
            hs_in_ready: device.new_event()?,
            hs_out_ready: device.new_event()?,
            ready_for_hs_out: device.new_event()?,
            expert_route_ready: device.new_event()?,

            device,

            tensors: (),
            kernels: (),
        };

        Ok(ctx)
    }
}

impl<T, K> Deref for CudaContext<T, K> {
    type Target = Device;

    fn deref(&self) -> &Self::Target {
        &self.device
    }
}
