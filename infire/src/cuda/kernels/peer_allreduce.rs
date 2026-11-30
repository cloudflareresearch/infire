//! Device-side peer allreduce for the decode path: one block per rank reads
//! every peer's tensor through the peer mapping and sums in f32. On hosts
//! where NCCL's intra-node transports stall the captured decode graph on
//! CPU-proxy progress, this removes the proxy from the hot path entirely.
//!
//! Synchronization uses phase-counter barriers for pull collectives and
//! triple-buffered Lamport mailboxes for push collectives. TP8/width7168 uses
//! four-block rows1 and eight-block rows2..8 SM90 clusters.

use cuda_jit::{DevicePtr, Stream, gpu};

use crate::Result;
use crate::cuda::context::CudaContext;
use crate::cuda::kernels::CudaKernels;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

/// Per-rank barrier state for one shared buffer: two barrier-round flags plus
/// the pointer tables (peer data + peer flag VAs) read by every rank's kernel.
pub struct PeerSync {
    pub flags: TensorView<u32>,
    pub data_ptrs: TensorView<u64>,
    pub flag_ptrs: TensorView<u64>,
    /// Local reduce output, copied back after both barrier rounds complete.
    pub out: TensorView<u8>,
}

/// Cross-rank peer-collective state for a fixed buffer (one per shared
/// tensor). `None` everywhere means peer access is unavailable and callers
/// fall back to NCCL.
pub struct PeerAllreduce {
    pub per_rank: Vec<PeerSync>,
}

impl PeerAllreduce {
    /// Probe + enable peer access for every pair. MUST be called before any
    /// buffer that the kernel will touch is allocated: pool (`cuMemAllocAsync`)
    /// memory allocated before the enable is not peer-mapped on hosts with
    /// virtualized NVLink (reading it faults with ILLEGAL_ADDRESS).
    pub fn enable_peers<T, K>(ctxs: &[CudaContext<T, K>]) -> Result<bool> {
        if !peer_allreduce_enabled() {
            return Ok(false);
        }
        for (i, ctx) in ctxs.iter().enumerate() {
            for (j, other) in ctxs.iter().enumerate() {
                if i != j && !ctx.device().enable_peer_access_runtime(other.device())? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    pub fn build<T, K>(
        ctxs: &[CudaContext<T, K>],
        data_vas: &[u64],
        max_rows: usize,
        width: usize,
    ) -> Result<Option<Self>> {
        if !peer_allreduce_enabled() {
            return Ok(None);
        }
        let ranks = ctxs.len();
        assert_eq!(data_vas.len(), ranks);

        let mut flags = Vec::with_capacity(ranks);
        for ctx in ctxs {
            ctx.set_current()?;
            // Plain device memory: peers read these flags; pool allocations
            // are not peer-mappable on hosts with virtualized NVLink.
            flags.push(TensorView::<u32>::calloc_device(ctx.main_stream(), [2])?);
        }
        let flag_vas: Vec<u64> = flags.iter().map(|f| f.device_ptr()).collect();
        let data_table: Vec<u64> = data_vas.to_vec();

        let mut per_rank = Vec::with_capacity(ranks);
        for ctx in ctxs {
            ctx.set_current()?;
            per_rank.push(PeerSync {
                flags: flags.remove(0),
                data_ptrs: TensorView::load(ctx.main_stream(), &data_table, [ranks])?,
                flag_ptrs: TensorView::load(ctx.main_stream(), &flag_vas, [ranks])?,
                out: TensorView::<u8>::calloc_device(ctx.main_stream(), [max_rows * width * 2])?,
            });
        }
        Ok(Some(Self { per_rank }))
    }
}

/// Peer collectives use NVRTC kernels, device-backed buffers, per-rank decode
/// graphs, and fused allreduce/RMSNorm. They are disabled when pipeline depth
/// is greater than one because PP handoff keeps hidden state host-mapped.
pub fn peer_allreduce_enabled() -> bool {
    !PEER_DISABLED.load(std::sync::atomic::Ordering::Relaxed)
}

static PEER_DISABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Permanently disable the peer collectives (PP>1 keeps hidden_state
/// host-mapped, which peer kernels cannot read).
pub fn disable_peer_allreduce() {
    PEER_DISABLED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Per-rank barrier state for the fused one-round allreduce+RMSNorm
/// (`peer_allreduce_rms_k`): one flag word per row-block plus the pointer
/// tables (peer data + peer arrive-counter VAs) read by every rank's kernel.
pub struct PeerArRmsSync {
    pub flags: TensorView<u32>,
    /// Per-block arrive counters: every rank remote-adds into every rank's
    /// word; each block spins on its LOCAL word (push-model barrier).
    pub arrive: TensorView<u32>,
    pub data_ptrs: TensorView<u64>,
    pub arrive_ptrs: TensorView<u64>,
}

/// Fused allreduce+RMSNorm barrier state for the double-buffered residual:
/// `a` reads the primary `hidden_state` copies (post-attention collective),
/// `b` reads `hidden_state_b` (post-FFN collective).
pub struct PeerArRms {
    pub a: Vec<PeerArRmsSync>,
    pub b: Vec<PeerArRmsSync>,
}

/// Max rows a fused allreduce covers (the decode peer-collective cap).
pub const PEER_AR_RMS_MAX_ROWS: usize = 256;
/// Decode batch size at which the two-shot pull replaces the one-shot push.
pub const PEER_AR_2SP_MIN_ROWS: usize = 48;

const PEER_AR_RMS_PUSH_SLOTS: usize = 3;
const PEER_AR_RMS_ROWS1_TP: usize = 8;
const PEER_AR_RMS_ROWS1_WIDTH: usize = 7168;
const PEER_AR_RMS_ROWS1_BLOCKS: usize = 4;
const PEER_AR_RMS_ROWS1_THREADS: usize = 224;
const PEER_AR_RMS_ROWS1_SLOTS: usize = 3;
const PEER_AR_RMS_ROWS1_VALUES_PER_THREAD: usize = 8;
const PEER_AR_RMS_CLUSTER8_BLOCKS: usize = 8;
const PEER_AR_RMS_CLUSTER8_MAX_ROWS: usize = 8;
const PEER_AR_RMS_ROWS1_METADATA_U64S: usize =
    PEER_AR_RMS_ROWS1_BLOCKS + PEER_AR_RMS_ROWS1_BLOCKS * size_of::<f32>() / size_of::<u64>();
const _: () = assert!(
    PEER_AR_RMS_ROWS1_SLOTS == PEER_AR_RMS_PUSH_SLOTS
        && PEER_AR_RMS_ROWS1_BLOCKS
            * PEER_AR_RMS_ROWS1_THREADS
            * PEER_AR_RMS_ROWS1_VALUES_PER_THREAD
            == PEER_AR_RMS_ROWS1_WIDTH
        && (PEER_AR_RMS_ROWS1_BLOCKS * size_of::<f32>()).is_multiple_of(size_of::<u64>())
);

impl PeerArRms {
    /// Build both parities' barrier state. Peer access must already be
    /// enabled and every buffer must be plain device memory.
    pub fn build<T, K>(
        ctxs: &[CudaContext<T, K>],
        data_vas_a: &[u64],
        data_vas_b: &[u64],
    ) -> Result<Option<Self>> {
        if !peer_allreduce_enabled() {
            return Ok(None);
        }
        let ranks = ctxs.len();
        assert_eq!(data_vas_a.len(), ranks);
        assert_eq!(data_vas_b.len(), ranks);

        let build_side = |data_vas: &[u64]| -> Result<Vec<PeerArRmsSync>> {
            let mut flags = Vec::with_capacity(ranks);
            let mut arrives = Vec::with_capacity(ranks);
            for ctx in ctxs {
                ctx.set_current()?;
                // Plain device memory: peers read/remote-add these; pool
                // allocations are not peer-mappable on some hosts.
                flags.push(TensorView::<u32>::calloc_device(
                    ctx.main_stream(),
                    [PEER_AR_RMS_MAX_ROWS],
                )?);
                arrives.push(TensorView::<u32>::calloc_device(
                    ctx.main_stream(),
                    [PEER_AR_RMS_MAX_ROWS],
                )?);
            }
            let arrive_vas: Vec<u64> = arrives.iter().map(|f| f.device_ptr()).collect();
            let mut per_rank = Vec::with_capacity(ranks);
            for ctx in ctxs {
                ctx.set_current()?;
                per_rank.push(PeerArRmsSync {
                    flags: flags.remove(0),
                    arrive: arrives.remove(0),
                    data_ptrs: TensorView::load(ctx.main_stream(), data_vas, [ranks])?,
                    arrive_ptrs: TensorView::load(ctx.main_stream(), &arrive_vas, [ranks])?,
                });
            }
            Ok(per_rank)
        };

        let a = build_side(data_vas_a)?;
        let b = build_side(data_vas_b)?;
        Ok(Some(Self { a, b }))
    }
}

/// Per-rank round-2 (exit) barrier state for the two-shot pull fused
/// allreduce+RMSNorm (`peer_allreduce_rms_2sp_k`). Round 1 (entry) reuses the
/// pull kernel's `PeerArRmsSync` of the INPUT side (flags + arrive +
/// data_ptrs); the broadcast targets are the OUTPUT side's `data_ptrs` (both
/// sides' `PeerArRms` state already exists). Both rounds share the per-block
/// phase from `flags` (one atomicAdd per launch).
pub struct PeerArRms2spSync {
    /// Per-block exit arrive counters: every rank remote-adds into every
    /// rank's word; each block spins on its LOCAL word.
    pub arrive2: TensorView<u32>,
    pub arrive2_ptrs: TensorView<u64>,
}

pub struct PeerArRms2sp {
    pub a: Vec<PeerArRms2spSync>,
    pub b: Vec<PeerArRms2spSync>,
}

impl PeerArRms2sp {
    /// Build both parities' round-2 state. Peer access must already be
    /// enabled; plain device memory (peers remote-add these).
    pub fn build<T, K>(ctxs: &[CudaContext<T, K>]) -> Result<Option<Self>> {
        if !peer_allreduce_enabled() {
            return Ok(None);
        }
        let ranks = ctxs.len();
        let build_side = || -> Result<Vec<PeerArRms2spSync>> {
            let mut arrives = Vec::with_capacity(ranks);
            for ctx in ctxs {
                ctx.set_current()?;
                arrives.push(TensorView::<u32>::calloc_device(
                    ctx.main_stream(),
                    [PEER_AR_RMS_MAX_ROWS],
                )?);
            }
            let arrive_vas: Vec<u64> = arrives.iter().map(|f| f.device_ptr()).collect();
            let mut per_rank = Vec::with_capacity(ranks);
            for ctx in ctxs {
                ctx.set_current()?;
                per_rank.push(PeerArRms2spSync {
                    arrive2: arrives.remove(0),
                    arrive2_ptrs: TensorView::load(ctx.main_stream(), &arrive_vas, [ranks])?,
                });
            }
            Ok(per_rank)
        };
        Ok(Some(Self {
            a: build_side()?,
            b: build_side()?,
        }))
    }
}

/// Rank `rank`'s two-shot pull allreduce launch (the RMSNorm is NOT fused --
/// run the standalone rmsnorm on the residual right after; see the kernel's
/// note on why): `sync_in` is the pull-kernel state of the INPUT parity side
/// (its `data_ptrs` table addresses every rank's input buffer); `out_ptrs`
/// is the OUTPUT parity side's data-pointer table (broadcast targets for the
/// reduced chunk); `sync2` supplies the round-2 barrier state. Writes the
/// reduced residual to `residual` (this rank's copy of the output parity
/// buffer) -- the write to MY copy comes from ALL ranks' broadcasts.
#[allow(clippy::too_many_arguments)]
pub unsafe fn peer_allreduce_rms_2sp_launch<T: GpuDTypeSupport>(
    kernels: &CudaKernels,
    stream: &Stream,
    sync_in: &PeerArRmsSync,
    out_ptrs: &TensorView<u64>,
    sync2: &PeerArRms2spSync,
    residual: &TensorView<T>,
    rank: usize,
    ranks: usize,
    rows: usize,
) -> Result<()> {
    assert!(rows > 0 && rows <= PEER_AR_RMS_MAX_ROWS);
    assert!(
        ranks <= 8,
        "peer_allreduce_rms_2sp_k supports at most 8 ranks"
    );
    let width = residual.stride()[0] as u32;
    let rank = rank as u32;
    let ranks = ranks as u32;
    let rows_arg = rows as u32;
    gpu!(
    kernels,
    "peer_allreduce_rms_2sp_k",
        args: (
            residual,
            &sync_in.data_ptrs,
            out_ptrs,
            &sync_in.flags,
            &sync_in.arrive,
            &sync_in.arrive_ptrs,
            &sync2.arrive2,
            &sync2.arrive2_ptrs,
            &rank,
            &ranks,
            &rows_arg,
            &width
        )
    )
    .grid_x(rows)
    .block_x(512)
    .call_in(stream)?;
    Ok(())
}

/// Per-rank state for the push-based (Lamport-marker) fused
/// allreduce+RMSNorm (`peer_allreduce_rms_push_k` and low-row cluster). Matches sglang/
/// FlashInfer's "oneshot" collective: every rank pushes its row into a
/// dedicated slot of every peer's mailbox (remote writes, no round-trip
/// needed to "complete"), then reads ONLY its own mailbox (local memory) --
/// no separate atomic barrier at all. See the kernel doc comment for the
/// full design (triple-buffered rotating slots, why 3 not 2).
pub struct PeerArRmsPushSync {
    /// Per-row u64 self-incrementing phase counter (selects the rotating slot).
    pub phase: TensorView<u64>,
    /// Read-side local VA of MY mailbox copy ([rows, 3 slots, ranks, width]
    /// bf16): every other rank's push lands here (via unicast stores into
    /// `mailbox_ptrs`, or one `multimem.st` into `mailbox_mc`).
    pub mailbox_va: u64,
    /// Unicast fallback: every rank's mailbox base VA (push targets).
    pub mailbox_ptrs: Option<TensorView<u64>>,
    /// Multicast VA of the shared mailbox object (NVLS), when the host
    /// supports it: the push becomes ONE `multimem.st` per vector instead of
    /// `ranks` unicast stores. 0 when unavailable.
    pub mailbox_mc: u64,
    cluster8_partials: Option<TensorView<f32>>,

    /// Allocated only for the fixed TP8/width7168 rows=1 specialization.
    rows1: Option<PeerArRmsPushRows1Sync>,

    /// Keeps the fallback unicast mailbox allocation alive.
    _mailbox: Option<TensorView<half::bf16>>,
}

struct PeerArRmsPushRows1Sync {
    /// Dedicated triple slots keep shape switching off the generic chain.
    mailbox_va: u64,
    mailbox_ptrs: Option<TensorView<u64>>,
    mailbox_mc: u64,
    /// Four u64 phase counters followed by four f32 deterministic RMS partials.
    metadata: TensorView<u64>,
}

impl PeerArRmsPushRows1Sync {
    fn partials_va(&self) -> u64 {
        self.metadata.device_ptr() + (PEER_AR_RMS_ROWS1_BLOCKS * size_of::<u64>()) as u64
    }
}

pub struct PeerArRmsPush {
    pub a: Vec<PeerArRmsPushSync>,
    pub b: Vec<PeerArRmsPushSync>,
    /// Keeps the multicast arenas alive for the sync structs' lifetimes.
    _arenas: Vec<cuda_jit::MulticastArena>,
}

impl PeerArRmsPush {
    /// Build both parities' push-collective state. `width` is the model's
    /// hidden size (fixed at model-config time, unlike `rows` which varies
    /// per call up to `PEER_AR_RMS_MAX_ROWS`). Peer access must already be
    /// enabled; the mailbox must be plain device memory (peers write it).
    pub fn build<T, K>(ctxs: &[CudaContext<T, K>], width: usize) -> Result<Option<Self>> {
        if !peer_allreduce_enabled() {
            return Ok(None);
        }
        let ranks = ctxs.len();
        let mailbox_elems = PEER_AR_RMS_MAX_ROWS * PEER_AR_RMS_PUSH_SLOTS * ranks * width;
        let mailbox_bytes = mailbox_elems * size_of::<half::bf16>();
        let rows1_enabled = ranks == PEER_AR_RMS_ROWS1_TP && width == PEER_AR_RMS_ROWS1_WIDTH;
        // The fixed-shape mailbox is appended to the generic allocation to
        // avoid another multicast-granularity round-up. Other shapes allocate
        // no specialized mailbox, pointer table, phase, or partial state.
        let rows1_mailbox_elems = if rows1_enabled {
            PEER_AR_RMS_ROWS1_SLOTS * PEER_AR_RMS_ROWS1_TP * PEER_AR_RMS_ROWS1_WIDTH
        } else {
            0
        };
        let allocation_elems = mailbox_elems + rows1_mailbox_elems;
        let allocation_bytes = allocation_elems * size_of::<half::bf16>();

        // Multicast (NVLS) mailbox, when the host supports it: one logical
        // buffer replicated across the team -- the push becomes ONE
        // multimem.st per vector instead of `ranks` unicast stores.
        let devices: Vec<cuda_jit::Device> = ctxs
            .iter()
            .map(|c| cuda_jit::Device::get(c.device().ordinal()))
            .collect::<cuda_jit::Result<Vec<_>>>()?;

        let mut arenas = Vec::new();
        let build_side =
            |arena: Option<&cuda_jit::MulticastArena>| -> Result<Vec<PeerArRmsPushSync>> {
                let mut phases = Vec::with_capacity(ranks);
                let mut cluster8_partials = Vec::with_capacity(ranks);
                let mut rows1_metadata = Vec::with_capacity(ranks);
                let mut mailboxes: Vec<Option<TensorView<half::bf16>>> = Vec::with_capacity(ranks);
                let mut mailbox_vas = Vec::with_capacity(ranks);
                let mut rows1_mailbox_vas = Vec::with_capacity(ranks);
                for (rank, ctx) in ctxs.iter().enumerate() {
                    ctx.set_current()?;
                    phases.push(TensorView::<u64>::calloc_device(
                        ctx.main_stream(),
                        [PEER_AR_RMS_MAX_ROWS],
                    )?);
                    cluster8_partials.push(if rows1_enabled {
                        Some(TensorView::<f32>::calloc_device(
                            ctx.main_stream(),
                            [PEER_AR_RMS_CLUSTER8_MAX_ROWS * PEER_AR_RMS_CLUSTER8_BLOCKS],
                        )?)
                    } else {
                        None
                    });
                    rows1_metadata.push(if rows1_enabled {
                        Some(TensorView::<u64>::calloc_device(
                            ctx.main_stream(),
                            [PEER_AR_RMS_ROWS1_METADATA_U64S],
                        )?)
                    } else {
                        None
                    });
                    let mailbox_va = if let Some(arena) = arena {
                        arena.local_ptrs()[rank]
                    } else {
                        let mailbox = TensorView::<half::bf16>::calloc_device(
                            ctx.main_stream(),
                            [allocation_elems],
                        )?;
                        let va = mailbox.device_ptr();
                        mailboxes.push(Some(mailbox));
                        va
                    };
                    if mailboxes.len() < rank + 1 {
                        mailboxes.push(None);
                    }
                    // Every rotating slot must start as the "not yet written"
                    // sentinel: round 1 reads slot 1, but the in-kernel clear
                    // only resets slot 0 on round 1 (the previous round's slot).
                    unsafe {
                        ctx.main_stream()
                            .memset_d16(mailbox_va, 0x8000, allocation_elems)?;
                    }
                    mailbox_vas.push(mailbox_va);
                    if rows1_enabled {
                        rows1_mailbox_vas.push(mailbox_va + mailbox_bytes as u64);
                    }
                }
                for ctx in ctxs {
                    ctx.set_current()?;
                    ctx.main_stream().sync()?;
                }
                // Unicast fallback needs each rank's own device copy of the
                // peer-VA table (TensorView::load uploads on the current device).
                let mut per_rank = Vec::with_capacity(ranks);
                for (rank, ctx) in ctxs.iter().enumerate() {
                    ctx.set_current()?;
                    let mailbox_ptrs = if arena.is_none() {
                        Some(TensorView::load(ctx.main_stream(), &mailbox_vas, [ranks])?)
                    } else {
                        None
                    };
                    let mailbox_mc = arena.map(|a| a.mc_ptr()).unwrap_or(0);
                    let rows1_rank_metadata = rows1_metadata.remove(0);
                    let rows1 = if rows1_enabled {
                        Some(PeerArRmsPushRows1Sync {
                            mailbox_va: rows1_mailbox_vas[rank],
                            mailbox_ptrs: if arena.is_none() {
                                Some(TensorView::load(
                                    ctx.main_stream(),
                                    &rows1_mailbox_vas,
                                    [ranks],
                                )?)
                            } else {
                                None
                            },
                            mailbox_mc: if mailbox_mc == 0 {
                                0
                            } else {
                                mailbox_mc + mailbox_bytes as u64
                            },
                            metadata: rows1_rank_metadata.expect("rows1 metadata"),
                        })
                    } else {
                        debug_assert!(rows1_rank_metadata.is_none());
                        None
                    };
                    per_rank.push(PeerArRmsPushSync {
                        phase: phases.remove(0),
                        mailbox_va: mailbox_vas[rank],
                        mailbox_ptrs,
                        mailbox_mc,
                        cluster8_partials: cluster8_partials.remove(0),
                        rows1,
                        _mailbox: mailboxes.remove(0),
                    });
                }
                Ok(per_rank)
            };

        let arena_a = cuda_jit::MulticastArena::new(&devices, allocation_bytes)?;
        let arena_b = cuda_jit::MulticastArena::new(&devices, allocation_bytes)?;
        let a = build_side(arena_a.as_ref())?;
        let b = build_side(arena_b.as_ref())?;
        for arena in [arena_a, arena_b].into_iter().flatten() {
            arenas.push(arena);
        }
        Ok(Some(Self {
            a,
            b,
            _arenas: arenas,
        }))
    }
}

/// Max __nanosleep quantum (ns) for the push kernel's mailbox poll backoff.
/// The first few failed sweeps never sleep (tight arrivals resolve
/// immediately); sustained waits (arrival skew) back off to this fixed cap,
/// capping the parked ranks' mailbox re-read traffic.
fn peer_ar_backoff_cap() -> u32 {
    512
}

/// Rank `rank`'s fused allreduce+RMSNorm launch: sum every peer's input
/// buffer (table in `sync.data_ptrs`), write the residual to `residual` and
/// the normed output to `normed`. Single barrier round (double-buffered
/// parity protocol; see the kernel).
#[allow(clippy::too_many_arguments)]
pub unsafe fn peer_allreduce_rms_launch<T: GpuDTypeSupport>(
    kernels: &CudaKernels,
    stream: &Stream,
    sync: &PeerArRmsSync,
    residual: &TensorView<T>,
    normed: &TensorView<T>,
    weight: &TensorView<T>,
    rank: usize,
    ranks: usize,
    rows: usize,
    eps: f32,
) -> Result<()> {
    assert!(rows > 0 && rows <= PEER_AR_RMS_MAX_ROWS);
    assert!(ranks <= 8, "peer_allreduce_rms_k supports at most 8 ranks");
    let width = residual.stride()[0];
    assert_eq!(normed.stride()[0], width);
    let width_arg = width as u32;
    let rank = rank as u32;
    let ranks = ranks as u32;
    gpu!(
    kernels,
    "peer_allreduce_rms_k",
        args: (
            residual,
            normed,
            &sync.data_ptrs,
            weight,
            &sync.flags,
            &sync.arrive,
            &sync.arrive_ptrs,
            &rank,
            &ranks,
            &width_arg,
            &eps
        )
    )
    .grid_x(rows)
    .block_x(512)
    .smem(width * size_of::<f32>())
    .call_in(stream)?;
    Ok(())
}

/// Rank `rank`'s push-based (Lamport-marker) fused allreduce+RMSNorm launch
/// ("oneshot", matches sglang/FlashInfer): `input` is MY OWN pre-collective
/// data (pushed into every peer's mailbox); the reduced residual and normed
/// output are written the same as the pull-based `peer_allreduce_rms_launch`.
/// See the `peer_allreduce.cuh` kernel documentation for the full design.
#[allow(clippy::too_many_arguments)]
pub unsafe fn peer_allreduce_rms_push_launch<T: GpuDTypeSupport>(
    kernels: &CudaKernels,
    stream: &Stream,
    sync: &PeerArRmsPushSync,
    input: &TensorView<T>,
    residual: &TensorView<T>,
    normed: &TensorView<T>,
    weight: &TensorView<T>,
    rank: usize,
    ranks: usize,
    rows: usize,
    eps: f32,
) -> Result<()> {
    let width = residual.stride()[0];
    if rows == 1 && ranks == PEER_AR_RMS_ROWS1_TP && width == PEER_AR_RMS_ROWS1_WIDTH {
        return unsafe {
            peer_allreduce_rms_push_rows1_4cta_launch(
                kernels, stream, sync, input, residual, normed, weight, rank, ranks, eps,
            )
        };
    }
    if (2..=PEER_AR_RMS_CLUSTER8_MAX_ROWS).contains(&rows)
        && ranks == PEER_AR_RMS_ROWS1_TP
        && width == PEER_AR_RMS_ROWS1_WIDTH
    {
        return unsafe {
            peer_allreduce_rms_push_cluster8_launch(
                kernels, stream, sync, input, residual, normed, weight, rank, ranks, rows, eps,
            )
        };
    }
    unsafe {
        peer_allreduce_rms_push_generic_launch(
            kernels, stream, sync, input, residual, normed, weight, rank, ranks, rows, eps,
        )
    }
}

/// Non-dispatching generic one-CTA-per-row launch, also used as the benchmark
/// baseline for the fixed rows=1 specialization.
#[allow(clippy::too_many_arguments)]
unsafe fn peer_allreduce_rms_push_generic_launch<T: GpuDTypeSupport>(
    kernels: &CudaKernels,
    stream: &Stream,
    sync: &PeerArRmsPushSync,
    input: &TensorView<T>,
    residual: &TensorView<T>,
    normed: &TensorView<T>,
    weight: &TensorView<T>,
    rank: usize,
    ranks: usize,
    rows: usize,
    eps: f32,
) -> Result<()> {
    let width = residual.stride()[0];
    assert!(rows > 0 && rows <= PEER_AR_RMS_MAX_ROWS);
    assert!(
        ranks <= 8,
        "peer_allreduce_rms_push_k supports at most 8 ranks"
    );
    assert!(
        width / 8 <= 2 * 512,
        "push kernel's register-staged norm path needs width/8 <= 2*blockDim"
    );
    assert_eq!(normed.stride()[0], width);
    assert_eq!(input.stride()[0], width);
    let mailbox_ptrs = sync
        .mailbox_ptrs
        .as_ref()
        .map(|p| p.device_ptr())
        .unwrap_or(0);
    let rank = rank as u32;
    let ranks = ranks as u32;
    let width_arg = width as u32;
    let backoff_cap = peer_ar_backoff_cap();
    gpu!(
    kernels,
    "peer_allreduce_rms_push_k",
        args: (
            residual,
            normed,
            input,
            &mailbox_ptrs,
            &sync.mailbox_va,
            &sync.phase,
            weight,
            &rank,
            &ranks,
            &width_arg,
            &eps,
            &sync.mailbox_mc,
            &backoff_cap
        )
    )
    .grid_x(rows)
    .block_x(512)
    .call_in(stream)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn peer_allreduce_rms_push_cluster8_launch<T: GpuDTypeSupport>(
    kernels: &CudaKernels,
    stream: &Stream,
    sync: &PeerArRmsPushSync,
    input: &TensorView<T>,
    residual: &TensorView<T>,
    normed: &TensorView<T>,
    weight: &TensorView<T>,
    rank: usize,
    ranks: usize,
    rows: usize,
    eps: f32,
) -> Result<()> {
    assert_eq!(ranks, PEER_AR_RMS_ROWS1_TP);
    assert!((1..=PEER_AR_RMS_CLUSTER8_MAX_ROWS).contains(&rows));
    let width = residual.stride()[0];
    assert_eq!(width, PEER_AR_RMS_ROWS1_WIDTH);
    assert_eq!(normed.stride()[0], width);
    assert_eq!(input.stride()[0], width);
    let mailbox_ptrs = sync
        .mailbox_ptrs
        .as_ref()
        .map(|p| p.device_ptr())
        .unwrap_or(0);
    let rank = rank as u32;
    let backoff_cap = peer_ar_backoff_cap();
    gpu!(
    kernels,
    "peer_allreduce_rms_push_cluster8_k",
        args: (
            residual,
            normed,
            input,
            &mailbox_ptrs,
            &sync.mailbox_va,
            &sync.phase,
            sync.cluster8_partials
                .as_ref()
                .expect("cluster8 partial state"),
            weight,
            &rank,
            &eps,
            &sync.mailbox_mc,
            &backoff_cap
        )
    )
    .grid_x(rows * PEER_AR_RMS_CLUSTER8_BLOCKS)
    .block_x(112)
    .cluster_x(PEER_AR_RMS_CLUSTER8_BLOCKS)
    .call_in(stream)?;
    Ok(())
}

/// TP8 rows=1/width7168 four-CTA cluster launch. Its mailbox, u64 phases, and
/// deterministic partials are dedicated state.
#[allow(clippy::too_many_arguments)]
pub unsafe fn peer_allreduce_rms_push_rows1_4cta_launch<T: GpuDTypeSupport>(
    kernels: &CudaKernels,
    stream: &Stream,
    sync: &PeerArRmsPushSync,
    input: &TensorView<T>,
    residual: &TensorView<T>,
    normed: &TensorView<T>,
    weight: &TensorView<T>,
    rank: usize,
    ranks: usize,
    eps: f32,
) -> Result<()> {
    assert_eq!(ranks, PEER_AR_RMS_ROWS1_TP, "rows1 kernel is TP8-only");
    let width = residual.stride()[0];
    assert_eq!(
        width, PEER_AR_RMS_ROWS1_WIDTH,
        "rows1 kernel is width7168-only"
    );
    assert_eq!(normed.stride()[0], width);
    assert_eq!(input.stride()[0], width);
    let rows1 = sync
        .rows1
        .as_ref()
        .expect("rows1 state must exist for TP8/width7168");
    let mailbox_ptrs = rows1
        .mailbox_ptrs
        .as_ref()
        .map(|p| p.device_ptr())
        .unwrap_or(0);
    let partials = rows1.partials_va();
    let rank = rank as u32;
    let backoff_cap = peer_ar_backoff_cap();
    gpu!(
    kernels,
    "peer_allreduce_rms_push_rows1_4cta_k",
        args: (
            residual,
            normed,
            input,
            &mailbox_ptrs,
            &rows1.mailbox_va,
            &rows1.metadata,
            &partials,
            weight,
            &rank,
            &eps,
            &rows1.mailbox_mc,
            &backoff_cap
        )
    )
    .grid_x(PEER_AR_RMS_ROWS1_BLOCKS)
    .block_x(PEER_AR_RMS_ROWS1_THREADS)
    .cluster_x(PEER_AR_RMS_ROWS1_BLOCKS)
    .call_in(stream)?;
    Ok(())
}

/// Rank `rank`'s block: spin until every peer published this phase, then
/// sum all peers' data into `data` (f32 accumulation, deterministic order).
pub unsafe fn peer_allreduce_launch<T: GpuDTypeSupport>(
    kernels: &CudaKernels,
    stream: &Stream,
    sync: &PeerSync,
    data: &TensorView<T>,
    rank: usize,
    ranks: usize,
    rows: usize,
) -> Result<()> {
    let width = data.stride()[0];
    let rank = rank as u32;
    let ranks = ranks as u32;
    let rows_arg = rows as u32;
    let width_arg = width as u32;
    let flags = sync.flags.slice(..2);
    let n_uint4 = (rows * width * size_of::<T>() / 16) as u32;
    gpu!(
        kernels,
        "peer_allreduce_k",
        args: (
            &sync.out,
            &sync.data_ptrs,
            &flags,
            &sync.flag_ptrs,
            &rank,
            &ranks,
            &rows_arg,
            &width_arg
        )
    )
    .grid_x(1)
    .block_x(512)
    .call_in(stream)?;
    gpu!(kernels, "copy_bf16_k", args: (data, &sync.out, &n_uint4))
        .grid_x(1)
        .block_x(512)
        .call_in(stream)?;
    Ok(())
}

/// Per-rank state for the peer token broadcast (sampler output).
pub struct PeerBroadcastSync {
    pub flags: TensorView<u32>,
    pub token_ptrs: TensorView<u64>,
    pub flag_ptrs: TensorView<u64>,
    pub root_ack: TensorView<u32>,
}

pub struct PeerBroadcast {
    pub per_rank: Vec<PeerBroadcastSync>,
    pub root: usize,
}

impl PeerBroadcast {
    /// Barrier state for broadcasting `token_vas[root]` to every rank. Peer
    /// access must already be enabled (see `PeerAllreduce::enable_peers`) and
    /// the token buffers must be plain device allocations.
    pub fn build<T, K>(
        ctxs: &[CudaContext<T, K>],
        token_vas: &[u64],
        root: usize,
    ) -> Result<Option<Self>> {
        if !peer_allreduce_enabled() {
            return Ok(None);
        }
        let ranks = ctxs.len();
        assert_eq!(token_vas.len(), ranks);
        let mut per_rank = Vec::with_capacity(ranks);
        for ctx in ctxs {
            ctx.set_current()?;
            per_rank.push(PeerBroadcastSync {
                flags: TensorView::<u32>::calloc_device(ctx.main_stream(), [2])?,
                token_ptrs: TensorView::load(ctx.main_stream(), token_vas, [ranks])?,
                // placeholder; the real flag table is built after all flags exist
                flag_ptrs: TensorView::load(ctx.main_stream(), &vec![0u64; ranks], [ranks])?,
                root_ack: TensorView::<u32>::calloc_device(ctx.main_stream(), [1])?,
            });
        }
        // Now that every rank's flags exist, build the flag VA tables.
        let flag_vas: Vec<u64> = per_rank.iter().map(|p| p.flags.device_ptr()).collect();
        for (p, ctx) in per_rank.iter_mut().zip(ctxs.iter()) {
            ctx.set_current()?;
            p.flag_ptrs = TensorView::load(ctx.main_stream(), &flag_vas, [ranks])?;
        }
        Ok(Some(Self { per_rank, root }))
    }

    /// Launch rank `rank`'s side of the broadcast of `tokens` ([n] u32).
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        tokens: &TensorView<u32>,
        rank: usize,
        n: usize,
    ) -> Result<()> {
        let ranks = self.per_rank.len() as u32;
        let sync = &self.per_rank[rank];
        let root_ack = &self.per_rank[self.root].root_ack;
        let flags = sync.flags.slice(..1);
        let phase = sync.flags.slice(1..);
        let rank = rank as u32;
        let root = self.root as u32;
        let n = n as u32;
        gpu!(
            kernels,
            "peer_broadcast_k",
            args: (
                tokens,
                &sync.token_ptrs,
                &flags,
                &phase,
                &sync.flag_ptrs,
                root_ack,
                &rank,
                &ranks,
                &root,
                &n
            )
        )
        .grid_x(1)
        .block_x(256)
        .call_in(stream)?;
        Ok(())
    }
}

/// Device-side candidate gather for the TP sampler: every rank writes its
/// per-rank top-k lists into the root's gathered buffers (plain device
/// memory), then the root samples. No NCCL in the decode graph.
pub struct PeerGather {
    /// [root's gathered logits VA, gathered indices VA] broadcast to all ranks.
    pub root_logits_va: u64,
    pub root_indices_va: u64,
    pub arrive: TensorView<u32>,
    pub phases: Vec<TensorView<u32>>,
    pub root: usize,
}

impl PeerGather {
    pub fn build<T, K>(
        ctxs: &[CudaContext<T, K>],
        root_logits_va: u64,
        root_indices_va: u64,
        root: usize,
    ) -> Result<Option<Self>> {
        if !peer_allreduce_enabled() {
            return Ok(None);
        }
        let mut phases = Vec::with_capacity(ctxs.len());
        let mut arrive = None;
        for (i, ctx) in ctxs.iter().enumerate() {
            ctx.set_current()?;
            phases.push(TensorView::<u32>::calloc_device(ctx.main_stream(), [1])?);
            if i == root {
                arrive = Some(TensorView::<u32>::calloc_device(ctx.main_stream(), [1])?);
            }
        }
        Ok(Some(Self {
            root_logits_va,
            root_indices_va,
            arrive: arrive.unwrap(),
            phases,
            root,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        my_logits: &TensorView<u32>,
        my_indices: &TensorView<u32>,
        rank: usize,
        rows: usize,
        k: usize,
        k_log: usize,
    ) -> Result<()> {
        let rank = rank as u32;
        let ranks = self.phases.len() as u32;
        let root = self.root as u32;
        let rows = rows as u32;
        let k = k as u32;
        let k_log = k_log as u32;
        gpu!(
            kernels,
            "peer_gather_k",
            args: (
                my_logits,
                my_indices,
                &self.root_logits_va,
                &self.root_indices_va,
                &self.arrive,
                &self.phases[rank as usize],
                &rank,
                &ranks,
                &root,
                &rows,
                &k,
                &k_log
            )
        )
        .grid_x(1)
        .block_x(128)
        .call_in(stream)?;
        Ok(())
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::cuda::kernels::KernelCompiler;
    use crate::cuda::{CudaContext, kernels::KernelLauncher};
    use half::bf16;

    fn contexts(n: usize) -> Vec<CudaContext<(), CudaKernels>> {
        let compiler = KernelCompiler::new(std::iter::empty::<&dyn KernelLauncher>())
            .compile()
            .unwrap();
        (0..n)
            .map(|ordinal| {
                let context = CudaContext::new(ordinal).unwrap();
                let kernels = compiler.load_onto_device(context.device()).unwrap();
                context.with_kernels(kernels)
            })
            .collect()
    }

    #[test]
    fn peer_allreduce_single_rank() {
        if !peer_allreduce_enabled() {
            eprintln!("peer_allreduce_single_rank: skipped (peer allreduce disabled)");
            return;
        }
        let ctxs = contexts(1);
        let n = 7168usize;
        let host = vec![bf16::from_f32(3.0); n];
        ctxs[0].set_current().unwrap();
        let data = TensorView::load(ctxs[0].main_stream(), &host, [1, n]).unwrap();
        let vas = vec![data.device_ptr()];
        let state = PeerAllreduce::build(&ctxs, &vas, 8, n)
            .unwrap()
            .expect("peers");
        unsafe {
            peer_allreduce_launch(
                &ctxs[0].kernels,
                ctxs[0].main_stream(),
                &state.per_rank[0],
                &data,
                0,
                1,
                1,
            )
            .unwrap();
        }
        ctxs[0].main_stream().sync().unwrap();
        let got = data.to_page_locked_vec(ctxs[0].main_stream()).unwrap();
        ctxs[0].main_stream().sync().unwrap();
        assert_eq!(got[50].to_f32(), 3.0);
    }

    #[test]
    fn peer_allreduce_two_ranks() {
        if !peer_allreduce_enabled() {
            eprintln!("peer_allreduce_two_ranks: skipped (peer allreduce disabled)");
            return;
        }
        let ctxs = contexts(2);

        // Peer access must be enabled BEFORE the pool-backed buffers it will
        // touch are allocated (mirrors the production enable at set setup).
        assert!(
            PeerAllreduce::enable_peers(&ctxs).unwrap(),
            "peer enable failed"
        );
        let n = 7168usize;
        // per-rank data: rank r holds all-r
        let mut datas = Vec::new();
        for (r, ctx) in ctxs.iter().enumerate() {
            ctx.set_current().unwrap();
            let host = vec![bf16::from_f32(r as f32); n];
            datas.push(TensorView::load_device(ctx.main_stream(), &host, [1, n]).unwrap());
        }
        let vas: Vec<u64> = datas.iter().map(|t| t.device_ptr()).collect();
        let state = PeerAllreduce::build(&ctxs, &vas, 8, n)
            .unwrap()
            .expect("peers");
        for (r, ctx) in ctxs.iter().enumerate() {
            ctx.set_current().unwrap();
            unsafe {
                peer_allreduce_launch(
                    &ctx.kernels,
                    ctx.main_stream(),
                    &state.per_rank[r],
                    &datas[r],
                    r,
                    2,
                    1,
                )
                .unwrap();
            }
        }
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            ctx.main_stream().sync().unwrap();
        }
        for (idx, ctx) in ctxs.iter().enumerate() {
            ctx.set_current().unwrap();
            let got = datas[idx].to_page_locked_vec(ctx.main_stream()).unwrap();
            ctx.main_stream().sync().unwrap();
            assert_eq!(got[50].to_f32(), 1.0, "sum of 0+1");
        }
    }

    #[test]
    fn peer_allreduce_two_ranks_eight_rows() {
        if !peer_allreduce_enabled() {
            eprintln!("peer_allreduce_two_ranks_eight_rows: skipped (peer allreduce disabled)");
            return;
        }
        let ctxs = contexts(2);
        assert!(
            PeerAllreduce::enable_peers(&ctxs).unwrap(),
            "peer enable failed"
        );
        let n = 7168usize;
        let rows = 8usize;
        let mut datas = Vec::new();
        for (r, ctx) in ctxs.iter().enumerate() {
            ctx.set_current().unwrap();
            let host = vec![bf16::from_f32(r as f32); rows * n];
            datas.push(TensorView::load_device(ctx.main_stream(), &host, [rows, n]).unwrap());
        }
        let vas: Vec<u64> = datas.iter().map(|t| t.device_ptr()).collect();
        let state = PeerAllreduce::build(&ctxs, &vas, 8, n)
            .unwrap()
            .expect("peers");
        for (r, ctx) in ctxs.iter().enumerate() {
            ctx.set_current().unwrap();
            unsafe {
                peer_allreduce_launch(
                    &ctx.kernels,
                    ctx.main_stream(),
                    &state.per_rank[r],
                    &datas[r],
                    r,
                    2,
                    rows,
                )
                .unwrap();
            }
        }
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            ctx.main_stream().sync().unwrap();
        }
        for (idx, ctx) in ctxs.iter().enumerate() {
            ctx.set_current().unwrap();
            let got = datas[idx].to_page_locked_vec(ctx.main_stream()).unwrap();
            ctx.main_stream().sync().unwrap();
            assert_eq!(got[50].to_f32(), 1.0, "sum of 0+1");
            assert_eq!(got[7 * n + 100].to_f32(), 1.0, "last row");
        }
    }

    #[test]
    fn peer_allreduce_eight_ranks() {
        if !peer_allreduce_enabled() {
            eprintln!("peer_allreduce_eight_ranks: skipped (peer allreduce disabled)");
            return;
        }
        let n_gpus = 8;
        let ctxs = contexts(n_gpus);
        assert!(
            PeerAllreduce::enable_peers(&ctxs).unwrap(),
            "peer enable failed"
        );
        let n = 7168usize;
        let rows = 8usize;
        let mut datas = Vec::new();
        for (r, ctx) in ctxs.iter().enumerate() {
            ctx.set_current().unwrap();
            let host = vec![bf16::from_f32(r as f32); rows * n];
            datas.push(TensorView::load_device(ctx.main_stream(), &host, [rows, n]).unwrap());
        }
        let vas: Vec<u64> = datas.iter().map(|t| t.device_ptr()).collect();
        let state = PeerAllreduce::build(&ctxs, &vas, 8, n)
            .unwrap()
            .expect("peers");
        for round in 0..3 {
            for (r, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                unsafe {
                    peer_allreduce_launch(
                        &ctx.kernels,
                        ctx.main_stream(),
                        &state.per_rank[r],
                        &datas[r],
                        r,
                        n_gpus,
                        rows,
                    )
                    .unwrap();
                }
            }
            for ctx in &ctxs {
                ctx.set_current().unwrap();
                ctx.main_stream().sync().unwrap();
            }
            // Each round re-sums the already-reduced values: 28 * 8^round.
            let want = 28.0 * 8f32.powi(round);
            for (idx, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let got = datas[idx].to_page_locked_vec(ctx.main_stream()).unwrap();
                ctx.main_stream().sync().unwrap();
                if got[50].to_f32() != want {
                    eprintln!(
                        "round {round} rank {idx}: got[0]={} got[50]={} got[last]={} want {want}",
                        got[0].to_f32(),
                        got[50].to_f32(),
                        got[7 * n + 100].to_f32()
                    );
                }
            }
            ctxs[0].set_current().unwrap();
            let got = datas[0].to_page_locked_vec(ctxs[0].main_stream()).unwrap();
            ctxs[0].main_stream().sync().unwrap();
            assert_eq!(got[50].to_f32(), want, "round {round}");
            assert_eq!(got[7 * n + 100].to_f32(), want, "round {round} last row");
        }
    }

    /// Fused one-round allreduce + RMSNorm over the double-buffered residual:
    /// two ranks, random rows, several alternating rounds (parity swap per
    /// round, exercising the phase protocol). Reference: f32 peer sum -> bf16
    /// round -> rmsnorm of the rounded values.
    #[test]
    fn peer_allreduce_rms_two_ranks() {
        if !peer_allreduce_enabled() {
            eprintln!("peer_allreduce_rms_two_ranks: skipped (peer allreduce disabled)");
            return;
        }
        use cuda_jit::test_utils::compare_vecs_relative;
        use rand::distr::{Distribution, Uniform};

        let ctxs = contexts(2);
        assert!(
            PeerAllreduce::enable_peers(&ctxs).unwrap(),
            "peer enable failed"
        );

        let n = 7168usize;
        let rows = 8usize;
        let eps = 1e-6f32;
        let rng = &mut rand::rng();
        let dist = Uniform::<f32>::new(-0.5, 0.5).unwrap();

        let mut bufs: Vec<Vec<TensorView<bf16>>> = Vec::new();
        let mut hosts: Vec<Vec<Vec<bf16>>> = Vec::new();
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            let mut rank_bufs = Vec::new();
            let mut rank_hosts = Vec::new();
            for _buf in 0..2 {
                let host: Vec<bf16> = (0..rows * n)
                    .map(|_| bf16::from_f32(dist.sample(rng)))
                    .collect();
                rank_bufs
                    .push(TensorView::load_device(ctx.main_stream(), &host, [rows, n]).unwrap());
                rank_hosts.push(host);
            }
            bufs.push(rank_bufs);
            hosts.push(rank_hosts);
        }
        let weights: Vec<bf16> = (0..n)
            .map(|_| bf16::from_f32(0.5 + dist.sample(rng)))
            .collect();
        let mut weight_ts = Vec::new();
        let mut normed = Vec::new();
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            weight_ts.push(TensorView::load(ctx.main_stream(), &weights, [n]).unwrap());
            normed.push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
        }

        let vas_a: Vec<u64> = bufs.iter().map(|b| b[0].device_ptr()).collect();
        let vas_b: Vec<u64> = bufs.iter().map(|b| b[1].device_ptr()).collect();
        let state = PeerArRms::build(&ctxs, &vas_a, &vas_b)
            .unwrap()
            .expect("peers");

        let rounds = 3;
        for round in 0..rounds {
            let parity = round % 2;
            for (r, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let sync = if parity == 0 {
                    &state.a[r]
                } else {
                    &state.b[r]
                };
                unsafe {
                    peer_allreduce_rms_launch(
                        &ctx.kernels,
                        ctx.main_stream(),
                        sync,
                        &bufs[r][1 - parity],
                        &normed[r],
                        &weight_ts[r],
                        r,
                        2,
                        rows,
                        eps,
                    )
                    .unwrap();
                }
            }
            for ctx in &ctxs {
                ctx.set_current().unwrap();
                ctx.main_stream().sync().unwrap();
            }

            // Reference: f32 sum over ranks of the parity input, rounded.
            let mut ref_res = vec![bf16::ZERO; rows * n];
            let mut ref_norm = vec![bf16::ZERO; rows * n];
            for row in 0..rows {
                let mut sumsq = 0f32;
                for col in 0..n {
                    let s = hosts[0][parity][row * n + col].to_f32()
                        + hosts[1][parity][row * n + col].to_f32();
                    let v = bf16::from_f32(s);
                    ref_res[row * n + col] = v;
                    sumsq += v.to_f32() * v.to_f32();
                }
                let scale = (sumsq / n as f32 + eps).sqrt().recip();
                for col in 0..n {
                    let vw = ref_res[row * n + col].to_f32() * weights[col].to_f32();
                    ref_norm[row * n + col] = bf16::from_f32(vw * scale);
                }
            }
            for (idx, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let got_res = bufs[idx][1 - parity]
                    .to_page_locked_vec(ctx.main_stream())
                    .unwrap();
                let got_norm = normed[idx].to_page_locked_vec(ctx.main_stream()).unwrap();
                ctx.main_stream().sync().unwrap();
                assert_eq!(*got_res, ref_res, "round {round} rank {idx} residual");
                compare_vecs_relative(&got_norm, &ref_norm);
            }
            // The kernel overwrote the output parity with the (identical on
            // both ranks) residual: mirror that for the next round's input.
            for h in hosts.iter_mut() {
                h[1 - parity].clone_from_slice(&ref_res);
            }
        }
    }

    /// Push-based (Lamport-marker) fused allreduce+RMSNorm: N ranks, several
    /// rounds of fresh random input (no ping-pong needed for the input side
    /// -- `input` is read once, copied into the mailbox immediately, so the
    /// NEXT round is free to overwrite it once this round's kernel has
    /// completed). Reference: f32 peer sum -> bf16 round -> rmsnorm of the
    /// rounded values (same math as the pull-based kernel).
    #[test]
    fn peer_allreduce_rms_push_correctness() {
        if !peer_allreduce_enabled() {
            eprintln!("peer_allreduce_rms_push_correctness: skipped (peer allreduce disabled)");
            return;
        }
        use cuda_jit::test_utils::compare_vecs_relative;
        use rand::distr::{Distribution, Uniform};

        let n_gpus = 8;
        let ctxs = contexts(n_gpus);
        assert!(
            PeerAllreduce::enable_peers(&ctxs).unwrap(),
            "peer enable failed"
        );

        let n = 7168usize;
        let rows = 4usize;
        let eps = 1e-6f32;
        let rng = &mut rand::rng();
        let dist = Uniform::<f32>::new(-0.5, 0.5).unwrap();

        let state = PeerArRmsPush::build(&ctxs, n).unwrap().expect("peers");

        let mut inputs = Vec::new();
        let mut residuals = Vec::new();
        let mut normed = Vec::new();
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            inputs.push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
            residuals
                .push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
            normed.push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
        }
        let weights: Vec<bf16> = (0..n)
            .map(|_| bf16::from_f32(0.5 + dist.sample(rng)))
            .collect();
        let mut weight_ts = Vec::new();
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            weight_ts.push(TensorView::load(ctx.main_stream(), &weights, [n]).unwrap());
        }

        let rounds = 5;
        for round in 0..rounds {
            let parity = round % 2;
            let sync_side = if parity == 0 { &state.a } else { &state.b };
            let mut hosts = Vec::new();
            for (r, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let host: Vec<bf16> = (0..rows * n)
                    .map(|_| bf16::from_f32(dist.sample(rng)))
                    .collect();
                inputs[r]
                    .view::<bf16, _>([rows * n])
                    .write(ctx.main_stream(), &host)
                    .unwrap();
                hosts.push(host);
            }
            for ctx in &ctxs {
                ctx.set_current().unwrap();
                ctx.main_stream().sync().unwrap();
            }

            for (r, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                unsafe {
                    peer_allreduce_rms_push_launch(
                        &ctx.kernels,
                        ctx.main_stream(),
                        &sync_side[r],
                        &inputs[r],
                        &residuals[r],
                        &normed[r],
                        &weight_ts[r],
                        r,
                        n_gpus,
                        rows,
                        eps,
                    )
                    .unwrap();
                }
            }
            for ctx in &ctxs {
                ctx.set_current().unwrap();
                ctx.main_stream().sync().unwrap();
            }

            let mut ref_res = vec![bf16::ZERO; rows * n];
            let mut ref_norm = vec![bf16::ZERO; rows * n];
            for row in 0..rows {
                let mut sumsq = 0f32;
                for col in 0..n {
                    let s: f32 = hosts.iter().map(|h| h[row * n + col].to_f32()).sum();
                    let v = bf16::from_f32(s);
                    ref_res[row * n + col] = v;
                    sumsq += v.to_f32() * v.to_f32();
                }
                let scale = (sumsq / n as f32 + eps).sqrt().recip();
                for col in 0..n {
                    let vw = ref_res[row * n + col].to_f32() * weights[col].to_f32();
                    ref_norm[row * n + col] = bf16::from_f32(vw * scale);
                }
            }
            for (idx, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let got_res = residuals[idx]
                    .to_page_locked_vec(ctx.main_stream())
                    .unwrap();
                let got_norm = normed[idx].to_page_locked_vec(ctx.main_stream()).unwrap();
                ctx.main_stream().sync().unwrap();
                assert_eq!(*got_res, ref_res, "round {round} rank {idx} residual");
                compare_vecs_relative(&got_norm, &ref_norm);
            }
        }
    }

    /// Rows=1/four-CTA path: TP8 width7168, alternating parity, bit-exact
    /// residual reference and tolerant RMSNorm reference.
    #[test]
    fn peer_allreduce_rms_push_rows1_4cta_correctness() {
        if !peer_allreduce_enabled() {
            eprintln!(
                "peer_allreduce_rms_push_rows1_4cta_correctness: skipped (peer collectives disabled)"
            );
            return;
        }
        use cuda_jit::test_utils::compare_vecs_relative;
        use rand::distr::{Distribution, Uniform};

        let n_gpus = PEER_AR_RMS_ROWS1_TP;
        let ctxs = contexts(n_gpus);
        assert!(PeerAllreduce::enable_peers(&ctxs).unwrap());

        let n = PEER_AR_RMS_ROWS1_WIDTH;
        let eps = 1e-6f32;
        let state = PeerArRmsPush::build(&ctxs, n).unwrap().expect("peers");
        let rng = &mut rand::rng();
        let dist = Uniform::<f32>::new(-0.5, 0.5).unwrap();
        let weights: Vec<bf16> = (0..n)
            .map(|_| bf16::from_f32(0.5 + dist.sample(rng)))
            .collect();
        let mut inputs = Vec::new();
        let mut residuals = Vec::new();
        let mut normed = Vec::new();
        let mut weight_ts = Vec::new();
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            inputs.push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [1, n]).unwrap());
            residuals.push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [1, n]).unwrap());
            normed.push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [1, n]).unwrap());
            weight_ts.push(TensorView::load(ctx.main_stream(), &weights, [n]).unwrap());
        }

        for round in 0..7 {
            let side = if round % 2 == 0 { &state.a } else { &state.b };
            let mut hosts = Vec::with_capacity(n_gpus);
            for (rank, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let mut host: Vec<bf16> =
                    (0..n).map(|_| bf16::from_f32(dist.sample(rng))).collect();
                // Exercise the sentinel canonicalization explicitly.
                host[(rank * 113) % n] = bf16::from_bits(0x8000);
                inputs[rank]
                    .view::<bf16, _>([n])
                    .write(ctx.main_stream(), &host)
                    .unwrap();
                hosts.push(host);
            }
            for ctx in &ctxs {
                ctx.set_current().unwrap();
                ctx.main_stream().sync().unwrap();
            }
            for (rank, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                unsafe {
                    peer_allreduce_rms_push_rows1_4cta_launch(
                        &ctx.kernels,
                        ctx.main_stream(),
                        &side[rank],
                        &inputs[rank],
                        &residuals[rank],
                        &normed[rank],
                        &weight_ts[rank],
                        rank,
                        n_gpus,
                        eps,
                    )
                    .unwrap();
                }
            }
            for ctx in &ctxs {
                ctx.set_current().unwrap();
                ctx.main_stream().sync().unwrap();
            }

            let mut ref_res = vec![bf16::ZERO; n];
            let mut ref_norm = vec![bf16::ZERO; n];
            let mut sumsq = 0f32;
            for col in 0..n {
                let mut sum = 0f32;
                for host in &hosts {
                    let v = host[col];
                    // The mailbox protocol maps the reserved -0 sentinel to
                    // +0 before summing.
                    sum += if v.to_bits() == 0x8000 {
                        0.0
                    } else {
                        v.to_f32()
                    };
                }
                let rounded = bf16::from_f32(sum);
                ref_res[col] = rounded;
                sumsq += rounded.to_f32() * rounded.to_f32();
            }
            let scale = (sumsq / n as f32 + eps).sqrt().recip();
            for col in 0..n {
                ref_norm[col] =
                    bf16::from_f32(ref_res[col].to_f32() * weights[col].to_f32() * scale);
            }
            for (rank, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let got_res = residuals[rank]
                    .to_page_locked_vec(ctx.main_stream())
                    .unwrap();
                let got_norm = normed[rank].to_page_locked_vec(ctx.main_stream()).unwrap();
                ctx.main_stream().sync().unwrap();
                assert_eq!(*got_res, ref_res, "round {round} rank {rank} residual");
                compare_vecs_relative(&got_norm, &ref_norm);
            }
        }
    }

    /// Two-shot pull (peer_allreduce_rms_2sp_k): N ranks, several rounds of
    /// fresh random input at various row counts. The kernel writes only the
    /// residual (the norm is a separate kernel by design); the residual must
    /// be BIT-exact (fixed per-rank reduce order), and the standalone
    /// rmsnorm on top matches the f32 reference within the documented
    /// tolerance (same pairing as the production 2sp path).
    #[test]
    fn peer_allreduce_rms_2sp_correctness() {
        if !peer_allreduce_enabled() {
            eprintln!("peer_allreduce_rms_2sp_correctness: skipped (peer allreduce disabled)");
            return;
        }
        use cuda_jit::test_utils::compare_vecs_relative;
        use rand::distr::{Distribution, Uniform};

        let n_gpus = 8;
        let n = 7168usize;
        let eps = 1e-6f32;
        let rmsnorm = crate::cuda::kernels::rmsnorm::RMSNormKernelLauncher::<bf16>::new(n, eps);
        let ctxs = contexts(n_gpus);
        let ctxs: Vec<_> = ctxs
            .into_iter()
            .map(|c| {
                let compiled = KernelCompiler::new(vec![&rmsnorm as &dyn KernelLauncher])
                    .compile()
                    .unwrap();
                let kernels = compiled.load_onto_device(&c).unwrap();
                c.with_kernels(kernels)
            })
            .collect();
        assert!(
            PeerAllreduce::enable_peers(&ctxs).unwrap(),
            "peer enable failed"
        );

        let rng = &mut rand::rng();
        let dist = Uniform::<f32>::new(-0.5, 0.5).unwrap();
        let weights: Vec<bf16> = (0..n)
            .map(|_| bf16::from_f32(0.5 + dist.sample(rng)))
            .collect();
        let mut weight_ts = Vec::new();
        let mut ins = Vec::new();
        let mut outs = Vec::new();
        let mut normed = Vec::new();
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            weight_ts.push(TensorView::load(ctx.main_stream(), &weights, [n]).unwrap());
            ins.push(
                TensorView::<bf16>::calloc_device(ctx.main_stream(), [PEER_AR_RMS_MAX_ROWS, n])
                    .unwrap(),
            );
            outs.push(
                TensorView::<bf16>::calloc_device(ctx.main_stream(), [PEER_AR_RMS_MAX_ROWS, n])
                    .unwrap(),
            );
            normed.push(
                TensorView::<bf16>::calloc_device(ctx.main_stream(), [PEER_AR_RMS_MAX_ROWS, n])
                    .unwrap(),
            );
        }

        let vas_in: Vec<u64> = ins.iter().map(|t| t.device_ptr()).collect();
        let vas_out: Vec<u64> = outs.iter().map(|t| t.device_ptr()).collect();
        // The pull state maps side a -> input buffers, side b -> output
        // buffers; the 2sp state carries the round-2 arrive words.
        let state = PeerArRms::build(&ctxs, &vas_in, &vas_out)
            .unwrap()
            .expect("peers");
        let sp2 = PeerArRms2sp::build(&ctxs).unwrap().expect("peers");

        for rows in [1usize, 4, 8, 32, 63, 64, 100, 256] {
            for (r, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let host: Vec<bf16> = (0..rows * n)
                    .map(|_| bf16::from_f32(dist.sample(rng)))
                    .collect();
                ins[r]
                    .slice(0..rows)
                    .view::<bf16, _>([rows * n])
                    .write(ctx.main_stream(), &host)
                    .unwrap();
            }
            for ctx in &ctxs {
                ctx.set_current().unwrap();
                ctx.main_stream().sync().unwrap();
            }
            for (r, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                unsafe {
                    peer_allreduce_rms_2sp_launch(
                        &ctx.kernels,
                        ctx.main_stream(),
                        &state.a[r],
                        &state.b[r].data_ptrs,
                        &sp2.a[r],
                        &outs[r].slice(0..rows),
                        r,
                        n_gpus,
                        rows,
                    )
                    .unwrap();
                    rmsnorm
                        .launch(
                            &ctx.kernels,
                            ctx.main_stream(),
                            &normed[r].slice(0..rows),
                            &outs[r].slice(0..rows),
                            &weight_ts[r],
                            rows,
                        )
                        .unwrap();
                }
            }
            for ctx in &ctxs {
                ctx.set_current().unwrap();
                ctx.main_stream().sync().unwrap();
            }

            let hosts: Vec<Vec<bf16>> = (0..n_gpus)
                .map(|r| {
                    ctxs[r].set_current().unwrap();
                    let v = ins[r]
                        .slice(0..rows)
                        .view::<bf16, _>([rows * n])
                        .to_page_locked_vec(ctxs[r].main_stream())
                        .unwrap();
                    ctxs[r].main_stream().sync().unwrap();
                    v.to_vec()
                })
                .collect();
            let mut ref_res = vec![bf16::ZERO; rows * n];
            let mut ref_norm = vec![bf16::ZERO; rows * n];
            for row in 0..rows {
                let mut sumsq = 0f32;
                for col in 0..n {
                    let s: f32 = hosts.iter().map(|h| h[row * n + col].to_f32()).sum();
                    let v = bf16::from_f32(s);
                    ref_res[row * n + col] = v;
                    sumsq += v.to_f32() * v.to_f32();
                }
                let scale = (sumsq / n as f32 + eps).sqrt().recip();
                for col in 0..n {
                    let vw = ref_res[row * n + col].to_f32() * weights[col].to_f32();
                    ref_norm[row * n + col] = bf16::from_f32(vw * scale);
                }
            }
            for (idx, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let got_res = outs[idx]
                    .slice(0..rows)
                    .to_page_locked_vec(ctx.main_stream())
                    .unwrap();
                let got_norm = normed[idx]
                    .slice(0..rows)
                    .to_page_locked_vec(ctx.main_stream())
                    .unwrap();
                ctx.main_stream().sync().unwrap();
                assert_eq!(*got_res, ref_res, "rows {rows} rank {idx} residual");
                compare_vecs_relative(&got_norm, &ref_norm);
            }
        }
    }

    /// Two-shot pull stress: 8 ranks, 244 back-to-back rounds without host
    /// syncs (the two-round barrier protocol under cross-rank skew), checking
    /// cross-rank agreement after each chunk of rounds. Values are reloaded
    /// per chunk to keep the repeated allreduce sums small.
    #[test]
    fn peer_allreduce_rms_2sp_eight_ranks_stress() {
        if !peer_allreduce_enabled() {
            eprintln!(
                "peer_allreduce_rms_2sp_eight_ranks_stress: skipped (peer allreduce disabled)"
            );
            return;
        }
        let n_gpus = 8;
        let ctxs = contexts(n_gpus);
        assert!(
            PeerAllreduce::enable_peers(&ctxs).unwrap(),
            "peer enable failed"
        );

        let n = 7168usize;
        let rows: usize = std::env::var("PEER_PUSH_STRESS_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let mut ins = Vec::new();
        let mut outs = Vec::new();
        let mut normed = Vec::new();
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            ins.push(
                TensorView::load_device(
                    ctx.main_stream(),
                    &vec![bf16::from_f32(0.001); rows * n],
                    [rows, n],
                )
                .unwrap(),
            );
            outs.push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
            normed.push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
        }
        let weights_host = vec![bf16::from_f32(0.5); n];
        let mut weight_ts = Vec::new();
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            weight_ts.push(TensorView::load(ctx.main_stream(), &weights_host, [n]).unwrap());
        }
        let vas_in: Vec<u64> = ins.iter().map(|t| t.device_ptr()).collect();
        let vas_out: Vec<u64> = outs.iter().map(|t| t.device_ptr()).collect();
        // Two directions of the pull state: fwd (a: ins -> outs) and rev
        // (a: outs -> ins); rounds alternate, chaining the previous round's
        // allreduced residual into the next round's input (the production
        // parity alternation). input and residual are always different
        // buffers within a round (the 2sp reduce reads while broadcasting).
        let state_fwd = PeerArRms::build(&ctxs, &vas_in, &vas_out)
            .unwrap()
            .expect("peers");
        let state_rev = PeerArRms::build(&ctxs, &vas_out, &vas_in)
            .unwrap()
            .expect("peers");
        let sp2 = PeerArRms2sp::build(&ctxs).unwrap().expect("peers");

        let rounds = 244;
        let mut round = 0;
        while round < rounds {
            let chunk = 8.min(rounds - round);
            for r in 0..chunk {
                let parity = (round + r) % 2;
                for (rank, ctx) in ctxs.iter().enumerate() {
                    ctx.set_current().unwrap();
                    let (sync_in, out_ptrs, sync2, residual) = if parity == 0 {
                        (
                            &state_fwd.a[rank],
                            &state_fwd.b[rank].data_ptrs,
                            &sp2.a[rank],
                            &outs[rank],
                        )
                    } else {
                        (
                            &state_rev.a[rank],
                            &state_rev.b[rank].data_ptrs,
                            &sp2.b[rank],
                            &ins[rank],
                        )
                    };
                    unsafe {
                        peer_allreduce_rms_2sp_launch(
                            &ctx.kernels,
                            ctx.main_stream(),
                            sync_in,
                            out_ptrs,
                            sync2,
                            residual,
                            rank,
                            n_gpus,
                            rows,
                        )
                        .unwrap();
                    }
                }
            }
            round += chunk;
            // chunk is even and starts even, so the last round had parity 1
            // -> its residual is in `ins`.
            let mut reference: Option<Vec<bf16>> = None;
            for (rank, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let got = ins[rank].to_page_locked_vec(ctx.main_stream()).unwrap();
                ctx.main_stream().sync().unwrap();
                assert!(
                    got[50].to_f32().is_finite(),
                    "round {round} rank {rank} non-finite"
                );
                if let Some(refv) = &reference {
                    assert_eq!(*got, *refv, "round {round} rank {rank} disagrees");
                } else {
                    reference = Some(got.to_vec());
                }
            }
            // Reload both buffers with fresh small values (the chained
            // allreduce would otherwise overflow bf16).
            for (rank, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let v = 0.0001 * (rank + round) as f32;
                for t in [&ins[rank], &outs[rank]] {
                    t.view::<bf16, _>([rows * n])
                        .write(ctx.main_stream(), &vec![bf16::from_f32(v); rows * n])
                        .unwrap();
                }
            }
            for ctx in &ctxs {
                ctx.set_current().unwrap();
                ctx.main_stream().sync().unwrap();
            }
        }
    }

    /// Production cluster push stress at rows=4: 8 ranks, many alternating-parity
    /// rounds back-to-back without host syncs between launches. This stresses
    /// independent per-row triple-buffer phase rotation while ranks can race
    /// ahead between rounds.
    #[test]
    fn peer_allreduce_rms_push_eight_ranks_stress() {
        if !peer_allreduce_enabled() {
            eprintln!(
                "peer_allreduce_rms_push_eight_ranks_stress: skipped (peer allreduce disabled)"
            );
            return;
        }
        let n_gpus = 8;
        let ctxs = contexts(n_gpus);
        assert!(
            PeerAllreduce::enable_peers(&ctxs).unwrap(),
            "peer enable failed"
        );

        let n = PEER_AR_RMS_ROWS1_WIDTH;
        let rows = 4usize;
        let eps = 1e-6f32;
        let state = PeerArRmsPush::build(&ctxs, n).unwrap().expect("peers");

        let mut inputs = Vec::new();
        let mut residuals = Vec::new();
        let mut normed = Vec::new();
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            let host = vec![bf16::from_f32(0.001); rows * n];
            inputs.push(TensorView::load_device(ctx.main_stream(), &host, [rows, n]).unwrap());
            residuals
                .push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
            normed.push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
        }
        let weights_host = vec![bf16::from_f32(0.5); n];
        let mut weight_ts = Vec::new();
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            weight_ts.push(TensorView::load(ctx.main_stream(), &weights_host, [n]).unwrap());
        }

        // 244 rounds in chunks of 8; after each chunk, sync, verify cross-rank
        // agreement, and change the next group's inputs so stale slots cannot
        // pass merely by reproducing the previous result.
        let rounds = 244;
        let mut round = 0;
        while round < rounds {
            let chunk = 8.min(rounds - round);
            for r in 0..chunk {
                let parity = (round + r) % 2;
                let sync_side = if parity == 0 { &state.a } else { &state.b };
                for (rank, ctx) in ctxs.iter().enumerate() {
                    ctx.set_current().unwrap();
                    unsafe {
                        peer_allreduce_rms_push_launch(
                            &ctx.kernels,
                            ctx.main_stream(),
                            &sync_side[rank],
                            &inputs[rank],
                            &residuals[rank],
                            &normed[rank],
                            &weight_ts[rank],
                            rank,
                            n_gpus,
                            rows,
                            eps,
                        )
                        .unwrap();
                    }
                }
            }
            round += chunk;
            let mut reference: Option<Vec<bf16>> = None;
            for (rank, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let got = residuals[rank]
                    .to_page_locked_vec(ctx.main_stream())
                    .unwrap();
                ctx.main_stream().sync().unwrap();
                assert!(
                    got[50].to_f32().is_finite(),
                    "round {round} rank {rank} non-finite"
                );
                if let Some(refv) = &reference {
                    assert_eq!(*got, *refv, "round {round} rank {rank} disagrees");
                } else {
                    reference = Some(got.to_vec());
                }
            }
            // Reload fresh small values as the next round's input.
            for (rank, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let v = 0.0001 * (rank + round) as f32;
                inputs[rank]
                    .view::<bf16, _>([rows * n])
                    .write(ctx.main_stream(), &vec![bf16::from_f32(v); rows * n])
                    .unwrap();
            }
            for ctx in &ctxs {
                ctx.set_current().unwrap();
                ctx.main_stream().sync().unwrap();
            }
        }
    }

    /// Cluster shape-switch stress: 244 rows=4/rows=1 pairs (488 launches per
    /// rank) in eight-pair groups with no host sync inside a group. Inputs
    /// change between groups; exact residual and tolerant norm references catch
    /// stale generic or specialized mailbox reuse, not just cross-rank agreement.
    #[test]
    fn peer_allreduce_rms_push_rows1_4cta_shape_switch_stress() {
        if !peer_allreduce_enabled() {
            eprintln!(
                "peer_allreduce_rms_push_rows1_4cta_shape_switch_stress: skipped (peer collectives disabled)"
            );
            return;
        }
        use cuda_jit::test_utils::compare_vecs_relative;

        let n_gpus = PEER_AR_RMS_ROWS1_TP;
        let ctxs = contexts(n_gpus);
        assert!(PeerAllreduce::enable_peers(&ctxs).unwrap());

        let n = PEER_AR_RMS_ROWS1_WIDTH;
        let rows = 4usize;
        let eps = 1e-6f32;
        let state = PeerArRmsPush::build(&ctxs, n).unwrap().expect("peers");
        let mut inputs = Vec::new();
        let mut residuals = Vec::new();
        let mut normed = Vec::new();
        let mut weight_ts = Vec::new();
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            inputs.push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
            residuals
                .push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
            normed.push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
            weight_ts.push(TensorView::load(ctx.main_stream(), &vec![bf16::ONE; n], [n]).unwrap());
        }

        let rounds = 244usize;
        let mut round = 0usize;
        while round < rounds {
            let group = round / 8;
            let mut hosts = Vec::with_capacity(n_gpus);
            for (rank, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let host: Vec<bf16> = (0..rows * n)
                    .map(|i| {
                        let row = i / n;
                        let col = i % n;
                        bf16::from_f32(
                            ((group + 1) * 17 + (rank + 1) * 11 + row * 5 + col % 13) as f32
                                * 0.0001,
                        )
                    })
                    .collect();
                inputs[rank]
                    .view::<bf16, _>([rows * n])
                    .write(ctx.main_stream(), &host)
                    .unwrap();
                hosts.push(host);
            }

            let mut ref_res = vec![bf16::ZERO; rows * n];
            let mut ref_norm = vec![bf16::ZERO; rows * n];
            for row in 0..rows {
                let mut sumsq = 0.0f32;
                for col in 0..n {
                    let mut sum = 0.0f32;
                    for host in &hosts {
                        sum += host[row * n + col].to_f32();
                    }
                    let rounded = bf16::from_f32(sum);
                    ref_res[row * n + col] = rounded;
                    sumsq += rounded.to_f32() * rounded.to_f32();
                }
                let scale = (sumsq / n as f32 + eps).sqrt().recip();
                for col in 0..n {
                    ref_norm[row * n + col] =
                        bf16::from_f32(ref_res[row * n + col].to_f32() * scale);
                }
            }

            let chunk = 8.min(rounds - round);
            for i in 0..chunk {
                let side = if (round + i).is_multiple_of(2) {
                    &state.a
                } else {
                    &state.b
                };
                for (rank, ctx) in ctxs.iter().enumerate() {
                    ctx.set_current().unwrap();
                    unsafe {
                        // Existing rows>1 state first, then the dedicated
                        // rows1 state on the same stream and parity.
                        peer_allreduce_rms_push_launch(
                            &ctx.kernels,
                            ctx.main_stream(),
                            &side[rank],
                            &inputs[rank],
                            &residuals[rank],
                            &normed[rank],
                            &weight_ts[rank],
                            rank,
                            n_gpus,
                            rows,
                            eps,
                        )
                        .unwrap();
                        peer_allreduce_rms_push_launch(
                            &ctx.kernels,
                            ctx.main_stream(),
                            &side[rank],
                            &inputs[rank],
                            &residuals[rank],
                            &normed[rank],
                            &weight_ts[rank],
                            rank,
                            n_gpus,
                            1,
                            eps,
                        )
                        .unwrap();
                    }
                }
            }
            round += chunk;
            for (rank, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let got_res = residuals[rank]
                    .to_page_locked_vec(ctx.main_stream())
                    .unwrap();
                let got_norm = normed[rank].to_page_locked_vec(ctx.main_stream()).unwrap();
                ctx.main_stream().sync().unwrap();
                assert_eq!(
                    *got_res, ref_res,
                    "group {group} round {round} rank {rank} residual"
                );
                compare_vecs_relative(&got_norm, &ref_norm);
            }
        }
    }

    /// The fused kernel's normed output must closely match the standalone
    /// rmsnorm applied to the fused residual: the RESIDUAL (the cross-rank
    /// sum) is bit-exact (same fixed per-rank loop order regardless of block
    /// size), but the two kernels sum the RMS reduction over different block
    /// sizes (512 in the fused kernel vs 256 in standalone rmsnorm), so the
    /// per-thread grouping of the 896 (width/8) vector elements differs --
    /// float summation is not associative, so the final bf16-rounded norm
    /// can occasionally differ by 1 ULP. Use a relative tolerance for the
    /// norm (matching every other numeric test in this file), bit-exact for
    /// the residual.
    #[test]
    fn peer_allreduce_rms_norm_bitexact() {
        if !peer_allreduce_enabled() {
            eprintln!("peer_allreduce_rms_norm_bitexact: skipped (peer allreduce disabled)");
            return;
        }
        use cuda_jit::test_utils::compare_vecs_relative;
        use rand::distr::{Distribution, Uniform};

        let ctxs = contexts(2);
        let ctxs: Vec<_> = ctxs
            .into_iter()
            .map(|c| {
                let compiled = KernelCompiler::new(vec![
                    &crate::cuda::kernels::rmsnorm::RMSNormKernelLauncher::<bf16>::new(7168, 1e-6)
                        as &dyn KernelLauncher,
                ])
                .compile()
                .unwrap();
                let kernels = compiled.load_onto_device(&c).unwrap();
                c.with_kernels(kernels)
            })
            .collect();
        assert!(
            PeerAllreduce::enable_peers(&ctxs).unwrap(),
            "peer enable failed"
        );

        let n = 7168usize;
        let rows = 4usize;
        let eps = 1e-6f32;
        let rng = &mut rand::rng();
        let dist = Uniform::<f32>::new(-0.5, 0.5).unwrap();

        let mut ins = Vec::new();
        let mut res_bufs = Vec::new();
        let mut normed = Vec::new();
        let mut normed_ref = Vec::new();
        let mut weight_ts = Vec::new();
        let weights: Vec<bf16> = (0..n)
            .map(|_| bf16::from_f32(0.5 + dist.sample(rng)))
            .collect();
        for (r, ctx) in ctxs.iter().enumerate() {
            ctx.set_current().unwrap();
            let host: Vec<bf16> = (0..rows * n)
                .map(|_| bf16::from_f32(dist.sample(rng) * (r + 1) as f32))
                .collect();
            ins.push(TensorView::load_device(ctx.main_stream(), &host, [rows, n]).unwrap());
            res_bufs.push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
            normed.push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
            normed_ref
                .push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
            weight_ts.push(TensorView::load(ctx.main_stream(), &weights, [n]).unwrap());
        }
        let vas: Vec<u64> = ins.iter().map(|t| t.device_ptr()).collect();
        let vas_b: Vec<u64> = res_bufs.iter().map(|t| t.device_ptr()).collect();
        let state = PeerArRms::build(&ctxs, &vas, &vas_b)
            .unwrap()
            .expect("peers");

        let rmsnorm = crate::cuda::kernels::rmsnorm::RMSNormKernelLauncher::<bf16>::new(n, eps);
        for (r, ctx) in ctxs.iter().enumerate() {
            ctx.set_current().unwrap();
            unsafe {
                peer_allreduce_rms_launch(
                    &ctx.kernels,
                    ctx.main_stream(),
                    &state.a[r],
                    &res_bufs[r],
                    &normed[r],
                    &weight_ts[r],
                    r,
                    2,
                    rows,
                    eps,
                )
                .unwrap();
                rmsnorm
                    .launch(
                        &ctx.kernels,
                        ctx.main_stream(),
                        &normed_ref[r],
                        &res_bufs[r],
                        &weight_ts[r],
                        rows,
                    )
                    .unwrap();
            }
        }
        for (r, ctx) in ctxs.iter().enumerate() {
            ctx.set_current().unwrap();
            let got = normed[r].to_page_locked_vec(ctx.main_stream()).unwrap();
            let want = normed_ref[r].to_page_locked_vec(ctx.main_stream()).unwrap();
            ctx.main_stream().sync().unwrap();
            compare_vecs_relative(&got, &want);
        }
    }

    /// Production-shaped stress: 8 ranks, rows=1, many alternating-parity
    /// rounds back-to-back WITHOUT host syncs between launches (mirrors the
    /// decode step's 122 fused collectives enqueued per rank per forward).
    #[test]
    fn peer_allreduce_rms_eight_ranks_stress() {
        if !peer_allreduce_enabled() {
            eprintln!("peer_allreduce_rms_eight_ranks_stress: skipped (peer allreduce disabled)");
            return;
        }
        let n_gpus = 8;
        let ctxs = contexts(n_gpus);
        assert!(
            PeerAllreduce::enable_peers(&ctxs).unwrap(),
            "peer enable failed"
        );

        let n = 7168usize;
        let rows: usize = std::env::var("PEER_STRESS_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let eps = 1e-6f32;
        let mut bufs: Vec<Vec<TensorView<bf16>>> = Vec::new();
        for (r, ctx) in ctxs.iter().enumerate() {
            ctx.set_current().unwrap();
            let mut rank_bufs = Vec::new();
            for buf in 0..2 {
                rank_bufs.push(
                    TensorView::load_device(
                        ctx.main_stream(),
                        &vec![bf16::from_f32(0.001 * (r + buf) as f32); rows * n],
                        [rows, n],
                    )
                    .unwrap(),
                );
            }
            bufs.push(rank_bufs);
        }
        let weights_host = vec![bf16::from_f32(0.5); n];
        let mut weight_ts = Vec::new();
        let mut normed = Vec::new();
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            weight_ts.push(TensorView::load(ctx.main_stream(), &weights_host, [n]).unwrap());
            normed.push(TensorView::<bf16>::calloc_device(ctx.main_stream(), [rows, n]).unwrap());
        }

        let vas_a: Vec<u64> = bufs.iter().map(|b| b[0].device_ptr()).collect();
        let vas_b: Vec<u64> = bufs.iter().map(|b| b[1].device_ptr()).collect();
        let state = PeerArRms::build(&ctxs, &vas_a, &vas_b)
            .unwrap()
            .expect("peers");

        // 244 rounds in chunks of 8; after each chunk, sync + verify cross-rank
        // agreement, then reload fresh small values (the geometric ×8 growth
        // would otherwise overflow bf16). The flag phases keep incrementing, so
        // the protocol is still stressed across reloads.
        let rounds = 244;
        let mut round = 0;
        while round < rounds {
            let chunk = 8.min(rounds - round);
            for r in 0..chunk {
                let parity = (round + r) % 2;
                for (rank, ctx) in ctxs.iter().enumerate() {
                    ctx.set_current().unwrap();
                    let sync = if parity == 0 {
                        &state.a[rank]
                    } else {
                        &state.b[rank]
                    };
                    unsafe {
                        peer_allreduce_rms_launch(
                            &ctx.kernels,
                            ctx.main_stream(),
                            sync,
                            &bufs[rank][1 - parity],
                            &normed[rank],
                            &weight_ts[rank],
                            rank,
                            n_gpus,
                            rows,
                            eps,
                        )
                        .unwrap();
                    }
                }
            }
            round += chunk;
            let parity = round % 2;
            let mut reference: Option<Vec<bf16>> = None;
            for (rank, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                let got = bufs[rank][1 - parity]
                    .to_page_locked_vec(ctx.main_stream())
                    .unwrap();
                ctx.main_stream().sync().unwrap();
                assert!(
                    got[50].to_f32().is_finite(),
                    "round {round} rank {rank} non-finite"
                );
                if let Some(refv) = &reference {
                    assert_eq!(*got, *refv, "round {round} rank {rank} disagrees");
                } else {
                    reference = Some(got.to_vec());
                }
            }
            // Reload both parity buffers with fresh small values.
            for (rank, ctx) in ctxs.iter().enumerate() {
                ctx.set_current().unwrap();
                for (buf, tensor) in bufs[rank].iter().enumerate() {
                    let v = 0.0001 * (rank + buf + round) as f32;
                    tensor
                        .view::<bf16, _>([rows * n])
                        .write(ctx.main_stream(), &vec![bf16::from_f32(v); rows * n])
                        .unwrap();
                }
            }
            for ctx in &ctxs {
                ctx.set_current().unwrap();
                ctx.main_stream().sync().unwrap();
            }
        }
    }

    #[test]
    fn peer_gather_two_ranks() {
        if !peer_allreduce_enabled() {
            eprintln!("peer_gather_two_ranks: skipped (peer allreduce disabled)");
            return;
        }
        let ctxs = contexts(2);
        assert!(
            PeerAllreduce::enable_peers(&ctxs).unwrap(),
            "peer enable failed"
        );
        // Logits contain packed BF16 words, so their word count differs from
        // the index count. Distinct nonzero payloads expose missed root stores
        // and stale slices; checking only the remote rank would miss those.
        let max_rows = 64usize;
        let k = 512usize;
        let k_log = k / 2;
        let mut logits = Vec::new();
        let mut indices = Vec::new();
        let mut gathered_l = Vec::new();
        let mut gathered_i = Vec::new();
        for ctx in &ctxs {
            ctx.set_current().unwrap();
            logits.push(
                TensorView::<u32>::calloc_device(ctx.main_stream(), [max_rows, k_log]).unwrap(),
            );
            indices
                .push(TensorView::<u32>::calloc_device(ctx.main_stream(), [max_rows, k]).unwrap());
            gathered_l.push(
                TensorView::<u32>::calloc_device(ctx.main_stream(), [2 * max_rows * k_log])
                    .unwrap(),
            );
            gathered_i.push(
                TensorView::<u32>::calloc_device(ctx.main_stream(), [2 * max_rows * k]).unwrap(),
            );
        }
        for root in 0..2 {
            let gather = PeerGather::build(
                &ctxs,
                gathered_l[root].device_ptr(),
                gathered_i[root].device_ptr(),
                root,
            )
            .unwrap()
            .expect("peer gather");
            for rows in [1, 4, 33, 64, 4] {
                for round in 0..3 {
                    let log_word =
                        |rank, i| ((round + 1) * 1_000_000 + rank * 100_000 + i + 11) as u32;
                    let index_word =
                        |rank, i| ((round + 1) * 2_000_000 + rank * 100_000 + i + 17) as u32;
                    for (rank, ctx) in ctxs.iter().enumerate() {
                        ctx.set_current().unwrap();
                        logits[rank]
                            .slice(..rows)
                            .view::<u32, _>([rows * k_log])
                            .write(
                                ctx.main_stream(),
                                &(0..rows * k_log)
                                    .map(|i| log_word(rank, i))
                                    .collect::<Vec<_>>(),
                            )
                            .unwrap();
                        indices[rank]
                            .slice(..rows)
                            .view::<u32, _>([rows * k])
                            .write(
                                ctx.main_stream(),
                                &(0..rows * k)
                                    .map(|i| index_word(rank, i))
                                    .collect::<Vec<_>>(),
                            )
                            .unwrap();
                    }
                    for (rank, ctx) in ctxs.iter().enumerate() {
                        ctx.set_current().unwrap();
                        unsafe {
                            gather
                                .launch(
                                    &ctx.kernels,
                                    ctx.main_stream(),
                                    &logits[rank].slice(..rows),
                                    &indices[rank].slice(..rows),
                                    rank,
                                    rows,
                                    k,
                                    k_log,
                                )
                                .unwrap();
                        }
                    }
                    ctxs[root].set_current().unwrap();
                    let got_l = gathered_l[root]
                        .slice(..2 * rows * k_log)
                        .to_page_locked_vec(ctxs[root].main_stream())
                        .unwrap();
                    let got_i = gathered_i[root]
                        .slice(..2 * rows * k)
                        .to_page_locked_vec(ctxs[root].main_stream())
                        .unwrap();
                    for ctx in &ctxs {
                        ctx.set_current().unwrap();
                        ctx.main_stream().sync().unwrap();
                    }
                    for rank in 0..2 {
                        for i in 0..rows * k_log {
                            assert_eq!(
                                got_l[rank * rows * k_log + i],
                                log_word(rank, i),
                                "root={root} rows={rows} round={round} rank={rank} log-word={i}"
                            );
                        }
                        for i in 0..rows * k {
                            assert_eq!(
                                got_i[rank * rows * k + i],
                                index_word(rank, i),
                                "root={root} rows={rows} round={round} rank={rank} index={i}"
                            );
                        }
                    }
                }
            }
        }
    }
}
