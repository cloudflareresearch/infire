//! Host-side support for the Infire-native SM90a
//! `fa3_native_exact_direct_192_128` kernel used by Kimi K2 MLA prefill.

use cuda_jit::{Stream, TensorMap, TensorMapSwizzle, gpu};
use half::bf16;
use infire_model_bundle::DTypeSupport;

use crate::InfireError;
use crate::Result;
use crate::TOKENS_PER_PAGE;
use crate::cuda::kernels::{CudaKernels, KernelLauncher, PrefillInstruction};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

fn direct_output_maps<C: GpuDTypeSupport>(
    attn: &TensorView<C>,
    heads: usize,
) -> Result<[TensorMap<C>; 64]> {
    let mut maps: [TensorMap<C>; 64] = std::array::from_fn(|_| TensorMap::default());
    for (i, map) in maps.iter_mut().enumerate() {
        *map = attn.tile_reshape(
            TensorMapSwizzle::None,
            &[attn.shape()[0], heads, 128],
            &[i + 1, 1, 128],
        )?;
    }
    Ok(maps)
}

fn validate_fp8_spill_size(spill_len: usize, heads: usize, seqlen_q: usize) -> Result<()> {
    let required = seqlen_q
        .div_ceil(128)
        .checked_mul(128)
        .and_then(|rows| rows.checked_mul(heads))
        .and_then(|elements| elements.checked_mul(128))
        .ok_or_else(|| {
            InfireError::Fa3DirectError("FP8 direct MLA prefill spill size overflows usize".into())
        })?;
    if spill_len < required {
        return Err(InfireError::Fa3DirectError(format!(
            "FP8 direct MLA prefill needs {required} f32 spill elements for {seqlen_q} query rows and {heads} heads, got {spill_len}"
        )));
    }
    Ok(())
}

/// Instruction-driven variant of the independent native kernel
/// (`fa3_native_exact_direct_192_128`) that reads the MLA up-projection
/// GEMM outputs DIRECTLY -- no scatter/dense-k/pack/unpack
/// materialization pipeline at all:
///
///   * Grid = num_instructions x kv_heads; an even instruction's CTA
///     cooperatively absorbs its successor (one 64-row page per consumer
///     warpgroup, sharing one K/V ring -- halving K/V traffic per page)
///     ONLY when both provably share a cache slot (runtime check);
///     otherwise it runs its instruction alone with the second warpgroup
///     duplicating the first (idempotent). Batches mixing multiple cache
///     slots are handled correctly with no special casing.
///   * Q is read directly from the batch-ordered query tensor via
///     `PrefillInstruction::batch_pos` -- no packing into a dense buffer.
///   * K is read dense from the up-projection output view `k_nope`
///     `[total, heads, 128]` plus the shared-rope `k_pe` `[total, 64]`
///     (broadcast to every head) -- exactly the interleave
///     `dense_interleave_mla_k` would have produced, read in place.
///   * V is read dense from `v` `[total, heads, 128]`; K and V may be strided
///     column views of one combined `[all K columns | all V columns]` tensor.
///   * The attention output is written directly via a length-indexed
///     `PretiledTmaMap` -- no unpacking step.
pub struct NativeExactMlaPrefillDirect {
    heads: usize,
    softmax_scale: f32,
    smem: usize,
}

impl NativeExactMlaPrefillDirect {
    pub fn new(heads: usize, qk_head_dim: usize, v_head_dim: usize) -> Self {
        assert_eq!(qk_head_dim, 192);
        assert_eq!(v_head_dim, 128);
        assert_eq!(
            TOKENS_PER_PAGE, 64,
            "fa3_native_exact_direct_192_128 is driven by 64-row \
             PrefillInstructions (the PAGE_TOKENS chunk quantum)"
        );
        // query/output union: per consumer warpgroup, max(Q = 64*192,
        // output = 128*64) bf16 elements.
        let query_output = 2 * (64 * qk_head_dim).max(v_head_dim * 64) * size_of::<bf16>();
        // Two-stage K/V ring.
        let key = 2 * 128 * qk_head_dim * size_of::<bf16>();
        let value = 2 * v_head_dim * 128 * size_of::<bf16>();
        // Barrier/mbarrier scratch plus generous alignment slack.
        let aux = 1024;
        let smem = query_output + key + value + aux;
        Self {
            heads,
            softmax_scale: (qk_head_dim as f32).sqrt().recip(),
            smem,
        }
    }

    pub fn with_softmax_scale(mut self, scale: f32) -> Self {
        self.softmax_scale = scale;
        self
    }

    /// Launch the direct kernel. `k_nope`/`k_pe`/`v` are the packed
    /// up-projection outputs (`[capacity, heads*128]` / `[capacity, 64]` /
    /// `[capacity, heads*128]`). `packed_key_rows` covers every distinct slot's
    /// full attended history packed in `params` order (see the kernel's
    /// `kv_base` computation), excluding unused allocation rows. K/V may
    /// preserve a wider combined row stride; `tile_reshape` retains that
    /// leading stride in their logically bounded TensorMaps.
    ///
    /// # Safety
    ///
    /// All views must be live BF16 device allocations on `stream`'s device.
    /// `params[..num_instructions]` must reference valid query rows and packed
    /// histories within `packed_key_rows` initialized K/V rows. `attn` must be
    /// large enough for every output row and must not overlap inputs. Keep all
    /// allocations alive until the asynchronous launch on `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch<C: GpuDTypeSupport>(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        attn: &TensorView<C>,
        q: &TensorView<C>,
        k_nope: &TensorView<C>,
        k_pe: &TensorView<C>,
        v: &TensorView<C>,
        params: &TensorView<PrefillInstruction>,
        num_instructions: usize,
        packed_key_rows: usize,
    ) -> Result<()> {
        if C::DTYPE != bf16::DTYPE {
            return Err(InfireError::Fa3DirectError(
                "native exact direct MLA prefill requires BF16 tensors".into(),
            ));
        }
        if packed_key_rows == 0
            || packed_key_rows > k_nope.shape()[0]
            || packed_key_rows > k_pe.shape()[0]
            || packed_key_rows > v.shape()[0]
        {
            return Err(InfireError::Fa3DirectError(format!(
                "native exact direct MLA prefill needs {packed_key_rows} initialized key rows, got K/K-pe/V capacities {}/{}/{}",
                k_nope.shape()[0],
                k_pe.shape()[0],
                v.shape()[0],
            )));
        }
        // TMA must zero-fill the partial last tile beyond initialized history,
        // rather than load unused GEMM scratch. Causal zero probabilities do
        // not prevent an unused NaN value from contaminating PV (0 * NaN).
        // Row slicing preserves production's fused K/V leading strides.
        let k_nope = k_nope.slice(..packed_key_rows);
        let k_pe = k_pe.slice(..packed_key_rows);
        let v = v.slice(..packed_key_rows);

        let q_tiled = q.tile_reshape(
            TensorMapSwizzle::Swizzle128B,
            &[q.shape()[0], self.heads, 192],
            &[64, 1, 64],
        )?;
        let key_nope_tiled = k_nope.tile_reshape(
            TensorMapSwizzle::Swizzle128B,
            &[k_nope.shape()[0], self.heads, 128],
            &[128, 1, 64],
        )?;
        let key_pe_tiled = k_pe.tile_reshape(
            TensorMapSwizzle::Swizzle128B,
            &[k_pe.shape()[0], 64],
            &[128, 64],
        )?;
        let value_tiled = v.tile_reshape(
            TensorMapSwizzle::Swizzle128B,
            &[v.shape()[0], self.heads, 128],
            &[128, 1, 64],
        )?;
        let attn_pretiled = direct_output_maps(attn, self.heads)?;
        let dense_seqlen = 0usize;

        gpu!(
            kernels,
            self.name(),
            args:(
                &attn_pretiled[0],
                &q_tiled,
                &key_nope_tiled,
                &key_pe_tiled,
                &value_tiled,
                &self.softmax_scale,
                params,
                &num_instructions,
                &dense_seqlen,
                &dense_seqlen
            )
        )
        .block_x(3 * 128)
        .grid_x(num_instructions)
        .grid_y(self.heads)
        .smem(self.smem)
        .call_in(stream)?;

        Ok(())
    }

    /// Dense, test-only version of the direct kernel.
    ///
    /// # Safety
    ///
    /// All views must be live BF16 allocations on `stream`'s device. The Q
    /// and K/V views must cover `seqlen_q` and `seqlen_k` rows respectively;
    /// `attn` must cover the query rows without aliasing inputs. Keep the
    /// allocations alive until the asynchronous launch completes.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_dense<C: GpuDTypeSupport>(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        attn: &TensorView<C>,
        q: &TensorView<C>,
        k_nope: &TensorView<C>,
        k_pe: &TensorView<C>,
        v: &TensorView<C>,
        seqlen_q: usize,
        seqlen_k: usize,
    ) -> Result<()> {
        if C::DTYPE != bf16::DTYPE {
            return Err(InfireError::Fa3DirectError(
                "native exact dense MLA prefill requires BF16 tensors".into(),
            ));
        }

        let q_tiled = q.tile_reshape(
            TensorMapSwizzle::Swizzle128B,
            &[q.shape()[0], self.heads, 192],
            &[64, 1, 64],
        )?;
        let key_nope_tiled = k_nope.tile_reshape(
            TensorMapSwizzle::Swizzle128B,
            &[k_nope.shape()[0], self.heads, 128],
            &[128, 1, 64],
        )?;
        let key_pe_tiled = k_pe.tile_reshape(
            TensorMapSwizzle::Swizzle128B,
            &[k_pe.shape()[0], 64],
            &[128, 64],
        )?;
        let value_tiled = v.tile_reshape(
            TensorMapSwizzle::Swizzle128B,
            &[v.shape()[0], self.heads, 128],
            &[128, 1, 64],
        )?;
        let attn_pretiled = direct_output_maps(attn, self.heads)?;
        let null_params = 0u64;
        let num_instructions = seqlen_q.div_ceil(128);

        gpu!(
            kernels,
            self.name(),
            args:(
                &attn_pretiled[0],
                &q_tiled,
                &key_nope_tiled,
                &key_pe_tiled,
                &value_tiled,
                &self.softmax_scale,
                &null_params,
                &num_instructions,
                &seqlen_q,
                &seqlen_k
            )
        )
        .block_x(3 * 128)
        .grid_x(num_instructions)
        .grid_y(self.heads)
        .smem(self.smem)
        .call_in(stream)?;

        Ok(())
    }
}

impl KernelLauncher for NativeExactMlaPrefillDirect {
    fn name(&self) -> &str {
        "fa3_native_exact_direct_192_128"
    }

    fn smem(&self) -> Option<usize> {
        Some(self.smem)
    }

    // This kernel is the prefill fast path, so it now provides the prefill
    // instruction length (tokens per PrefillInstruction == its 64-row Q
    // tile). This used to come from the removed custom prefill kernel; without
    // it `CudaKernels::prefill_batch()` falls back to 1 and the batcher groups
    // one instruction per token (64x the attention work).
    fn prefill_batch(&self) -> Option<usize> {
        Some(64)
    }
}

pub struct NativeFp8MlaPrefillDirect {
    heads: usize,
    softmax_scale: f32,
    smem: usize,
    batch_order: bool,
    blocked_values: bool,
}

impl NativeFp8MlaPrefillDirect {
    pub fn new(heads: usize, qk_head_dim: usize, v_head_dim: usize) -> Self {
        assert_eq!(qk_head_dim, 192);
        assert_eq!(v_head_dim, 128);
        let query_output = 2 * (64 * qk_head_dim).max(v_head_dim * 64 * size_of::<bf16>());
        let key = 2 * 160 * qk_head_dim;
        let value = 2 * 2 * v_head_dim * 160;
        Self {
            heads,
            softmax_scale: (qk_head_dim as f32).sqrt().recip(),
            smem: query_output + key + value + 2048,
            batch_order: false,
            blocked_values: false,
        }
    }

    /// Keep descending, single-slot prompt batch rows for both Q and O.
    /// K/V remain in forward history order; the kernel adjusts its causal mask
    /// instead of materializing reversed query/output tensors.
    pub fn with_batch_order(mut self) -> Self {
        self.batch_order = true;
        self
    }

    /// Consume [block32, head, channel128, packed-token32] V in PV orientation.
    /// The token panel uses FP8 WGMMA's native two-byte core-matrix packing.
    /// Removes the two source-stage buffers, without changing any HBM tensor.
    pub fn with_blocked_values(mut self) -> Self {
        if !self.blocked_values {
            self.smem -= 2 * 160 * 128;
            self.blocked_values = true;
        }
        self
    }

    pub fn with_softmax_scale(mut self, scale: f32) -> Self {
        self.softmax_scale = scale;
        self
    }

    /// Launch FP8 (E4M3) MLA prefill into BF16 attention output.
    ///
    /// # Safety
    ///
    /// Q/K/K-pe/V must be valid E4M3 device views covering `seqlen_q` and
    /// `seqlen_k` rows with the packed head dimensions used by this kernel.
    /// Blocked V retains whole32-token blocks and zeroed unused tail tokens;
    /// its logical shape still reports the original, unchanged allocation size.
    /// `attn` must cover the BF16 output rows without aliasing inputs, and
    /// `spill` must contain at least the padded per-head f32 workspace.
    /// All views must belong to `stream`'s device and remain live until the
    /// asynchronous launch completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        attn: &TensorView<bf16>,
        q: &TensorView<u8>,
        k: &TensorView<u8>,
        k_pe: &TensorView<u8>,
        v: &TensorView<u8>,
        spill: &TensorView<f32>,
        seqlen_q: usize,
        seqlen_k: usize,
    ) -> Result<()> {
        let value_rows = if self.blocked_values {
            seqlen_k.checked_next_multiple_of(32).unwrap_or(usize::MAX)
        } else {
            seqlen_k
        };
        if seqlen_q == 0
            || seqlen_q > seqlen_k
            || seqlen_q > q.shape()[0]
            || seqlen_q > attn.shape()[0]
            || seqlen_k > k.shape()[0]
            || seqlen_k > k_pe.shape()[0]
            || value_rows > v.shape()[0]
            || (self.blocked_values && !v.shape()[0].is_multiple_of(32))
        {
            return Err(InfireError::Fa3DirectError(
                "FP8 direct MLA prefill requires initialized Q/O rows and K/V history".into(),
            ));
        }
        validate_fp8_spill_size(spill.shape().len(), self.heads, seqlen_q)?;
        // Bound TMA zero-fill to initialized rows, including sliced batch outputs.
        let q = q.slice(..seqlen_q);
        let attn = attn.slice(..seqlen_q);
        let k = k.slice(..seqlen_k);
        let k_pe = k_pe.slice(..seqlen_k);
        let v = v.slice(..value_rows);
        let q_tiled = q.tile_reshape(
            TensorMapSwizzle::Swizzle64B,
            &[q.shape()[0], self.heads, 192],
            &[64, 1, 64],
        )?;
        let key_tiled = k.tile_reshape(
            TensorMapSwizzle::Swizzle64B,
            &[k.shape()[0], self.heads, 128],
            &[160, 1, 64],
        )?;
        let key_pe_tiled = k_pe.tile_reshape(
            TensorMapSwizzle::Swizzle64B,
            &[k_pe.shape()[0], 64],
            &[160, 64],
        )?;
        let value_tiled = if self.blocked_values {
            v.tile_reshape(
                TensorMapSwizzle::Swizzle32B,
                &[value_rows / 32, self.heads, 128, 32],
                &[5, 1, 128, 32],
            )?
        } else {
            v.tile_reshape(
                TensorMapSwizzle::Swizzle128B,
                &[v.shape()[0], self.heads, 128],
                &[160, 1, 128],
            )?
        };
        let attn_pretiled = direct_output_maps(&attn, self.heads)?;
        gpu!(
            kernels,
            self.name(),
            args:(
                &attn_pretiled[0],
                &q_tiled,
                &key_tiled,
                &key_pe_tiled,
                &value_tiled,
                spill,
                &self.softmax_scale,
                &seqlen_q,
                &seqlen_k
            )
        )
        .block_x(3 * 128)
        .grid_x(seqlen_q.div_ceil(128))
        .grid_y(self.heads)
        .smem(self.smem)
        .call_in(stream)?;
        Ok(())
    }
}

impl KernelLauncher for NativeFp8MlaPrefillDirect {
    fn name(&self) -> &str {
        match (self.batch_order, self.blocked_values) {
            (false, false) => "fa3_native_fp8_dense_192_128<false>",
            (true, false) => "fa3_native_fp8_dense_192_128<true>",
            (false, true) => "fa3_native_fp8_dense_192_128<false,true>",
            (true, true) => "fa3_native_fp8_dense_192_128<true,true>",
        }
    }

    fn smem(&self) -> Option<usize> {
        Some(self.smem)
    }

    fn prefill_batch(&self) -> Option<usize> {
        Some(64)
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::cuda::context::CudaContext;
    use crate::cuda::kernels::KernelCompiler;
    use cuda_jit::test_utils::compare_vecs_relative_tol;

    #[test]
    fn fp8_prefill_rejects_undersized_or_overflowed_spill() {
        let expected = 256 * 2 * 128;
        let err = validate_fp8_spill_size(expected - 1, 2, 129).unwrap_err();
        assert!(matches!(err, InfireError::Fa3DirectError(_)));
        assert!(err.to_string().contains(&format!("needs {expected}")));
        validate_fp8_spill_size(expected, 2, 129).unwrap();
        assert!(validate_fp8_spill_size(usize::MAX, 2, usize::MAX).is_err());
    }

    #[test]
    fn native_direct_skipped_stages_observe_completion() {
        use std::ffi::CString;

        use cuda_jit::{KernelCall, compile_program, include_cstr};

        const BLOCKS: usize = 64;
        // Exercise the actual BF16 and FP8 consumer skip bodies, not a copy of
        // the proposed fix. The completion schedule and safety observations
        // below are independent of those bodies.
        let marker = "  for (usize iteration = 0; iteration < skip; iteration++) {\n";
        let bodies: Vec<_> = include_str!("./fa3_exact.cuh")
            .split(marker)
            .skip(1)
            .map(|rest| rest.split_once("  }\n").unwrap().0)
            .collect();
        assert_eq!(bodies.len(), 2);
        let probe = r#"
#include <cuda/atomic>

__device__ __forceinline__ void skip_phase_complete(Barrier &ready, u32 bytes) {
  const u32 address = static_cast<u32>(__cvta_generic_to_shared(ready.raw()));
  asm volatile("mbarrier.complete_tx.relaxed.cta.shared::cta.b64 [%0], %1;"
               : : "r"(address), "r"(bytes) : "memory");
}

struct SkipPhaseShared {
  Fa3KvPipeline<2, 2> kv_pipeline;
  Barrier *first[2];
  u32 prepared[2];
  u32 completed[2];
  u32 observed[2];
};

extern "C" __global__ void native_direct_skip_phase_test(
    u32 *results, u32 precision, u32 delayed_pipeline) {
  __shared__ SkipPhaseShared shared;
  shared.kv_pipeline.init();
  if (threadIdx.x == 0) {
    shared.prepared[0] = shared.prepared[1] = 0;
    shared.completed[0] = shared.completed[1] = 0;
    shared.observed[0] = shared.observed[1] = 0;
  }
  __syncthreads();
  u32 *record = results + blockIdx.x * 3;

  // Independent completion warps force a valid asynchronous completion order
  // without divergent producer/consumer spin loops sharing a warp.
  if (threadIdx.x == 256 || threadIdx.x == 288) {
    const u32 which = (threadIdx.x - 256) / 32;
    auto &pipeline = which == 0 ? shared.kv_pipeline.key
                               : shared.kv_pipeline.value;
    const u32 tx_bytes = (which == 0 ? 49152 : 32768) >> precision;
    auto write = TmaPipelineState<2>::producer_start();
    Barrier &first = pipeline.producer_acquire(write, tx_bytes);
    shared.first[which] = &first;
    if (precision == 1 && which == 1) {
      // FP8 publishes value0 before starting key1. A completed full barrier
      // has the same phase/count state as its manual value commit; only the
      // key transaction is delayed in this fixture.
      cuda::atomic_ref<u32, cuda::thread_scope_block>(shared.completed[1])
          .store(1, cuda::memory_order_release);
      skip_phase_complete(first, tx_bytes);
    } else {
      cuda::atomic_ref<u32, cuda::thread_scope_block>(shared.prepared[which])
          .store(1, cuda::memory_order_release);
    }
    if (precision == 1 && which == 0) {
      while (cuda::atomic_ref<u32, cuda::thread_scope_block>(shared.completed[1])
                 .load(cuda::memory_order_acquire) == 0) {}
      shared.kv_pipeline.consumer_wait_value(
          TmaPipelineState<2>::consumer_start());
    }
    write.advance();
    Barrier &second = pipeline.producer_acquire(write, tx_bytes);
    skip_phase_complete(second, tx_bytes);
    write.advance();
    pipeline.producer_wait_manual(write);
    if (which == delayed_pipeline) {
      record[1] = cuda::atomic_ref<u32, cuda::thread_scope_block>(
                      shared.completed[which]).load(cuda::memory_order_acquire) == 0;
      record[2] = !ptx::mbarrier_try_wait_parity(
          ptx::sem_acquire, ptx::scope_cta, first.raw(), 0);
    }
    // Record the unsafe precondition, then let the normal consumer observe
    // the first completion before rearming. Otherwise the broken protocol
    // could miss that phase and hang instead of reporting its counters.
    first.wait_parity(0);
    while (cuda::atomic_ref<u32, cuda::thread_scope_block>(shared.observed[which])
               .load(cuda::memory_order_acquire) == 0) {}
    Barrier &third = pipeline.producer_acquire(write, tx_bytes);
    skip_phase_complete(third, tx_bytes);
    return;
  }
  if (threadIdx.x == 320 || threadIdx.x == 352) {
    const u32 which = (threadIdx.x - 320) / 32;
    if (precision == 1 && which == 1)
      return;
    while (cuda::atomic_ref<u32, cuda::thread_scope_block>(shared.prepared[which])
               .load(cuda::memory_order_acquire) == 0) {}
    if (which == delayed_pipeline) {
      const u64 start = clock64();
      while (clock64() - start < 1000000ull) {}
    }
    cuda::atomic_ref<u32, cuda::thread_scope_block>(shared.completed[which])
        .store(1, cuda::memory_order_release);
    skip_phase_complete(*shared.first[which],
                        (which == 0 ? 49152 : 32768) >> precision);
    return;
  }
  if (threadIdx.x != 0 && threadIdx.x != 128)
    return;

  const usize warpgroup = threadIdx.x / 128;
  const usize tid = 0;
  const usize n_blocks = 3;
  const usize skip = warpgroup == 0 ? 0 : 1;
  auto key_read = TmaPipelineState<2>::consumer_start();
  auto value_read = TmaPipelineState<2>::consumer_start();
  for (usize iteration = 0; iteration < skip; iteration++) {
    if (precision == 0) {
// BF16_SKIP_BODY
    } else {
// FP8_SKIP_BODY
    }
  }
  shared.kv_pipeline.consumer_wait_key(key_read);
  if (warpgroup == 0)
    cuda::atomic_ref<u32, cuda::thread_scope_block>(shared.observed[0])
        .store(1, cuda::memory_order_release);
  shared.kv_pipeline.consumer_release_key(key_read, tid);
  key_read.advance();
  for (usize iteration = skip + 1; iteration < n_blocks; iteration++) {
    shared.kv_pipeline.consumer_wait_key(key_read);
    if (warpgroup == 1 && delayed_pipeline == 0)
      record[0] = cuda::atomic_ref<u32, cuda::thread_scope_block>(
          shared.completed[0]).load(cuda::memory_order_acquire) == 0;
    shared.kv_pipeline.consumer_wait_value(value_read);
    if (warpgroup == 0 && iteration == 1)
      cuda::atomic_ref<u32, cuda::thread_scope_block>(shared.observed[1])
          .store(1, cuda::memory_order_release);
    shared.kv_pipeline.consumer_release_key(key_read, tid);
    shared.kv_pipeline.consumer_release_value(value_read, tid);
    key_read.advance();
    value_read.advance();
  }
  shared.kv_pipeline.consumer_wait_value(value_read);
  if (warpgroup == 1 && delayed_pipeline == 1)
    record[0] = cuda::atomic_ref<u32, cuda::thread_scope_block>(
        shared.completed[1]).load(cuda::memory_order_acquire) == 0;
  shared.kv_pipeline.consumer_release_value(value_read, tid);
}
"#
        .replace("// BF16_SKIP_BODY", bodies[0])
        .replace("// FP8_SKIP_BODY", bodies[1]);
        let source = CString::new(format!("{}\n{probe}", include_str!("./inference.cu"))).unwrap();
        let program = compile_program(
            source.as_c_str(),
            &[
                ("ptx.cuh", include_cstr!("./ptx.cuh")),
                ("reduce.cuh", include_cstr!("./reduce.cuh")),
                (
                    "tensor_tiles_common.cuh",
                    include_cstr!("./tensor_tiles_common.cuh"),
                ),
                ("barrier.cuh", include_cstr!("./barrier.cuh")),
                ("tma_pipeline.cuh", include_cstr!("./tma_pipeline.cuh")),
                ("fa3_primitives.cuh", include_cstr!("./fa3_primitives.cuh")),
                ("fa3_exact.cuh", include_cstr!("./fa3_exact.cuh")),
                ("mla_decode.cuh", include_cstr!("./mla_decode.cuh")),
                (
                    "experts_continuation.cuh",
                    include_cstr!("./experts_continuation.cuh"),
                ),
                ("peer_allreduce.cuh", include_cstr!("./peer_allreduce.cuh")),
                ("wgmma_acc.cuh", include_cstr!("./wgmma_acc.cuh")),
                (
                    "shared_memory_tile.cuh",
                    include_cstr!("./shared_memory_tile.cuh"),
                ),
            ],
            |builder| {
                builder
                    .lower_symbol(
                        "native_direct_skip_phase_test",
                        "native_direct_skip_phase_test",
                    )
                    .define(format!("PAGE_TOKENS={TOKENS_PER_PAGE}"))
            },
        )
        .unwrap();
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.main_stream();
        let module = ctx.load_program(&program).unwrap();
        let mut observations = Vec::new();
        for (precision, delayed) in [(0u32, 0u32), (0, 1), (1, 0)] {
            let output = TensorView::<u32>::calloc(stream, [BLOCKS * 3]).unwrap();
            KernelCall::new(
                &module,
                "native_direct_skip_phase_test",
                vec![&output, &precision, &delayed],
            )
            .block_x(384)
            .grid_x(BLOCKS)
            .call_in(stream)
            .unwrap();
            let result = output.to_page_locked_vec(stream).unwrap();
            stream.sync().unwrap();
            let mut counts = [0u32; 3];
            for record in result.chunks_exact(3) {
                for field in 0..3 {
                    counts[field] += record[field];
                }
            }
            let precision = if precision == 0 { "bf16" } else { "fp8" };
            let delayed = if delayed == 0 { "key" } else { "value" };
            println!(
                "native_skip_phase precision={precision} delayed={delayed} blocks={BLOCKS} early_reads={} premature_reuse={} pending_full_at_reuse={}",
                counts[0], counts[1], counts[2]
            );
            observations.push(counts);
        }
        assert!(
            observations.iter().all(|counts| *counts == [0, 0, 0]),
            "skipped stages must observe completion before parity wrap or producer reuse: {observations:?}"
        );
    }

    // Attention-friendly random data: `rand_vec`'s full uniform(-8.5, 8.5)
    // range (tuned elsewhere for a deliberately sharp, near-degenerate
    // softmax) makes a *cross-implementation* comparison numerically
    // ill-conditioned here: two independently-implemented kernels/CPU
    // references that reduce Q.K in a different order (WGMMA tree-reduction
    // vs. a sequential loop) or use a different softmax intrinsic
    // (`exp2_approx` vs. `exp2f`/`exp`) can legitimately disagree, by a tiny
    // score margin, on which single key dominates a near-tied top score --
    // and with wide-range V that flips the output between two very
    // different vectors despite both computations being individually
    // correct. Use a moderate range so the comparison actually exercises
    // logic bugs instead of this precision-ordering noise.
    fn rand_vec_moderate(size: usize) -> Vec<bf16> {
        use rand::distr::{Distribution, Uniform};
        let rng = &mut rand::rng();
        let distribution = Uniform::<f32>::new(-1.0, 1.0).unwrap();
        Vec::from_iter(
            std::iter::repeat_with(|| bf16::from_f32(distribution.sample(rng))).take(size),
        )
    }

    // ---- Direct-kernel (dense up-projection-output sources) tests ----
    //
    // Data builder: slots of the given lengths, each chunked into 64-row
    // PrefillInstructions in DESCENDING position order (the production
    // convention: a slot's first array instruction carries its full history
    // as cache_len, which the kernel's `kv_base` computation relies on),
    // with dense K/V rows packed per slot in array order. K is split
    // production-style: per-head nope (128) + shared rope (64).
    #[allow(clippy::type_complexity)]
    fn direct_case_ordered(
        slot_lens: &[usize],
        heads: usize,
        interleave: bool,
    ) -> (
        Vec<bf16>,
        Vec<bf16>,
        Vec<bf16>,
        Vec<bf16>,
        Vec<PrefillInstruction>,
        Vec<bf16>,
    ) {
        const NOPE: usize = 128;
        const ROPE: usize = 64;
        const V: usize = 128;
        const QK: usize = 192;
        let page = TOKENS_PER_PAGE;

        let total: usize = slot_lens.iter().sum();
        let n = total;
        let q = rand_vec_moderate(n * heads * QK);
        let k_nope = rand_vec_moderate(total * heads * NOPE);
        let k_pe = rand_vec_moderate(total * ROPE);
        let v = rand_vec_moderate(total * heads * V);

        let mut params = Vec::new();
        let mut batch_pos = 0u32;
        for (slot, &len) in slot_lens.iter().enumerate() {
            for c in (0..len.div_ceil(page)).rev() {
                let position = c * page;
                let clen = (len - position).min(page);
                params.push(PrefillInstruction {
                    slot: slot as u16,
                    len: PrefillInstruction::encode_len(clen),
                    position: position as u32,
                    batch_position: batch_pos,
                });
                batch_pos += clen as u32;
            }
        }

        // Optionally interleave slots by globally descending position (the
        // pre-2026-08-08 host order): pairing mostly misses (duplication
        // fallback), but correctness must hold for any array order.
        if interleave {
            params.sort_by_key(|p| -(p.position as i32));
        }

        // CPU reference (no bf16 score rounding, matching the kernel's math).
        // Dense row base per slot, following the kernel's `kv_base` rule
        // (slots pack in order of their FIRST instruction in the params
        // array; the representative carries the slot's full history).
        let mut slot_base: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::new();
        let mut base = 0;
        for p in &params {
            if let std::collections::hash_map::Entry::Vacant(entry) =
                slot_base.entry(p.slot as usize)
            {
                entry.insert(base);
                base += p.position as usize + (p.len as usize + 1);
            }
        }
        let sm_scale = 1.0f32 / (QK as f32).sqrt();
        let mut reference = vec![bf16::ZERO; n * heads * V];
        for p in &params {
            let slot = p.slot as usize;
            let len = p.len as usize + 1;
            let cache_len = p.position as usize + len;
            let bp = p.batch_position as usize;
            for r in 0..len {
                let row = bp + r;
                let causal_len = cache_len - r;
                for h in 0..heads {
                    let mut scores = vec![0f32; causal_len];
                    let mut m = f32::NEG_INFINITY;
                    for (j, sc) in scores.iter_mut().enumerate() {
                        let drow = slot_base[&slot] + j;
                        let mut dot = 0f32;
                        for d in 0..NOPE {
                            dot += q[(row * heads + h) * QK + d].to_f32()
                                * k_nope[(drow * heads + h) * NOPE + d].to_f32();
                        }
                        for d in 0..ROPE {
                            dot += q[(row * heads + h) * QK + NOPE + d].to_f32()
                                * k_pe[drow * ROPE + d].to_f32();
                        }
                        *sc = dot;
                        m = m.max(*sc);
                    }
                    let mut denom = 0f32;
                    for sc in scores.iter_mut() {
                        let p = ((*sc - m) * sm_scale).exp();
                        denom += p;
                        *sc = p;
                    }
                    for o in 0..V {
                        let mut acc = 0f32;
                        for (j, sc) in scores.iter().enumerate() {
                            let drow = slot_base[&slot] + j;
                            acc += sc * v[(drow * heads + h) * V + o].to_f32();
                        }
                        reference[(row * heads + h) * V + o] = bf16::from_f32(acc / denom);
                    }
                }
            }
        }
        (q, k_nope, k_pe, v, params, reference)
    }

    fn run_direct_case(slot_lens: &[usize], heads: usize) {
        run_direct_case_ordered(slot_lens, heads, false);
    }

    fn run_direct_case_ordered(slot_lens: &[usize], heads: usize, interleave: bool) {
        run_direct_case_layout(slot_lens, heads, interleave, false);
    }

    fn run_direct_case_layout(slot_lens: &[usize], heads: usize, interleave: bool, split_kv: bool) {
        const QK: usize = 192;
        const V: usize = 128;
        let (q, k_nope, k_pe, v, params, reference) =
            direct_case_ordered(slot_lens, heads, interleave);
        let n = q.len() / (heads * QK);
        let total = k_pe.len() / 64;
        let q_capacity = if split_kv { n + 64 } else { n };
        let kv_capacity = if split_kv { total + 128 } else { total };
        let padding = bf16::from_f32(0.5);
        let mut q_storage = q.clone();
        q_storage.resize(q_capacity * heads * QK, padding);
        let mut k_pe_storage = k_pe.clone();
        k_pe_storage.resize(kv_capacity * 64, padding);

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();

        let direct = NativeExactMlaPrefillDirect::new(heads, QK, V);
        let kernels = KernelCompiler::new(vec![&direct as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();

        let q_t = TensorView::load(s, &q_storage, [q_capacity, heads * QK]).unwrap();
        let (k_nope_t, v_t) = if split_kv {
            // Production's fused GEMM output layout: each row contains all
            // heads' K columns followed by all heads' V columns. Splitting the
            // columns keeps the combined leading stride on both views.
            let k_cols = heads * 128;
            let v_cols = heads * V;
            let mut kv_up = Vec::with_capacity(total * (k_cols + v_cols));
            for row in 0..total {
                kv_up.extend_from_slice(&k_nope[row * k_cols..(row + 1) * k_cols]);
                kv_up.extend_from_slice(&v[row * v_cols..(row + 1) * v_cols]);
            }
            kv_up.resize(kv_capacity * (k_cols + v_cols), padding);
            let kv_up_t = TensorView::load(s, &kv_up, [kv_capacity, k_cols + v_cols]).unwrap();
            let (k_view, v_view) = kv_up_t.split_at_col(k_cols);
            assert!(!k_view.is_contiguous());
            assert!(!v_view.is_contiguous());
            assert_eq!(k_view.stride()[0], k_cols + v_cols);
            assert_eq!(v_view.stride()[0], k_cols + v_cols);
            (k_view, v_view)
        } else {
            (
                TensorView::load(s, &k_nope, [total, heads * 128]).unwrap(),
                TensorView::load(s, &v, [total, heads * V]).unwrap(),
            )
        };
        let k_pe_t = TensorView::load(s, &k_pe_storage, [kv_capacity, 64]).unwrap();
        let out_t = TensorView::<bf16>::calloc(s, [n, heads * V]).unwrap();
        let params_t = TensorView::load(s, &params, [params.len()]).unwrap();

        s.sync().unwrap();
        unsafe {
            direct
                .launch(
                    &kernels,
                    s,
                    &out_t,
                    &q_t,
                    &k_nope_t,
                    &k_pe_t,
                    &v_t,
                    &params_t,
                    params.len(),
                    total,
                )
                .unwrap();
        }
        let out = out_t.to_page_locked_vec(s).unwrap();
        s.sync().unwrap();
        compare_vecs_relative_tol(&reference, &out, 0.06, 0.02);
    }

    // Single slot, 3 instructions (one cooperative pair + duplicated tail).
    #[test]
    fn native_exact_direct_single_slot() {
        run_direct_case(&[3 * TOKENS_PER_PAGE], 2);
    }

    // Fused up-projection layout: split `[all K columns | all V columns]` into
    // non-contiguous column views and verify tile_reshape/TensorMap addressing
    // against the same CPU attention reference as the contiguous tests.
    #[test]
    fn native_exact_direct_strided_kv_split() {
        run_direct_case_layout(&[2 * TOKENS_PER_PAGE + 32], 2, false, true);
    }

    // Two slots with odd-then-even instruction counts: the (2,3) pair
    // straddles the slot boundary, so both instructions must take the
    // duplication fallback, each reading ITS OWN slot's dense row range.
    #[test]
    fn native_exact_direct_multi_slot() {
        run_direct_case(&[3 * TOKENS_PER_PAGE, 2 * TOKENS_PER_PAGE], 2);
    }

    // Partial (<64-row) instruction tails: a slot's final chunk may be
    // short; only its `len` rows are stored.
    #[test]
    fn native_exact_direct_partial_tail() {
        run_direct_case(&[3 * TOKENS_PER_PAGE + 32, TOKENS_PER_PAGE + 32], 2);
    }

    // Legacy globally-position-sorted instruction order (interleaves slots):
    // same-slot pairs rarely survive, forcing the duplication fallback for
    // most instructions -- correctness must hold regardless.
    #[test]
    fn native_exact_direct_interleaved_order() {
        run_direct_case_ordered(&[2 * TOKENS_PER_PAGE, 3 * TOKENS_PER_PAGE], 2, true);
    }

    #[test]
    fn native_exact_direct_ignores_unused_kv_rows() {
        const HEADS: usize = 2;
        const QK: usize = 192;
        const V: usize = 128;
        const CAPACITY: usize = 512;
        const QUERY_CAPACITY: usize = 256;
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.main_stream();
        let direct = NativeExactMlaPrefillDirect::new(HEADS, QK, V);
        let kernels = KernelCompiler::new([&direct as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        let q = TensorView::<bf16>::calloc(stream, [QUERY_CAPACITY, HEADS * QK]).unwrap();
        let columns = HEADS * V;
        let kv_buffer = TensorView::<bf16>::calloc(stream, [CAPACITY, columns * 2]).unwrap();
        let (k_nope, v) = kv_buffer.split_at_col(columns);
        let k_pe_buffer = TensorView::<bf16>::calloc(stream, [CAPACITY, 64]).unwrap();
        let output = TensorView::<bf16>::calloc(stream, [QUERY_CAPACITY, columns]).unwrap();
        assert!(!k_nope.is_contiguous() && !v.is_contiguous());
        assert_eq!(k_nope.stride()[0], columns * 2);
        assert_eq!(v.stride()[0], columns * 2);

        let value = |round: usize, slot: usize, head: usize, channel: usize| {
            let base = if slot == 0 {
                1.0 + round as f32 / 16.0
            } else {
                -2.0 - round as f32 / 16.0
            };
            bf16::from_f32(base + head as f32 * 0.25 + channel as f32 / 512.0)
        };
        // Reuse exactly the same GPU K/V buffers while changing logical
        // histories and values. The two-slot case also crosses a cooperative
        // instruction-pair boundary and has packed rows > max slot history.
        let cases: &[&[(usize, usize)]] = &[&[(257, 128)], &[(193, 64), (129, 64)], &[(257, 128)]];
        for (round, slots) in cases.iter().enumerate() {
            let unused = bf16::from_bits(0x7fc1);
            let mut kv = vec![unused; CAPACITY * columns * 2];
            let mut k_pe = vec![unused; CAPACITY * 64];
            let mut params = Vec::new();
            let mut query_slots = Vec::new();
            let mut packed_key_rows = 0;
            for (slot, &(history, prefix)) in slots.iter().enumerate() {
                assert!(prefix.is_multiple_of(TOKENS_PER_PAGE) && prefix < history);
                for row in packed_key_rows..packed_key_rows + history {
                    kv[row * columns * 2..row * columns * 2 + columns].fill(bf16::ZERO);
                    for head in 0..HEADS {
                        for channel in 0..V {
                            kv[row * columns * 2 + columns + head * V + channel] =
                                value(round, slot, head, channel);
                        }
                    }
                    k_pe[row * 64..(row + 1) * 64].fill(bf16::ZERO);
                }
                for page in (prefix / TOKENS_PER_PAGE..history.div_ceil(TOKENS_PER_PAGE)).rev() {
                    let position = page * TOKENS_PER_PAGE;
                    let len = (history - position).min(TOKENS_PER_PAGE);
                    params.push(PrefillInstruction {
                        slot: slot as u16,
                        len: PrefillInstruction::encode_len(len),
                        position: position as u32,
                        batch_position: query_slots.len() as u32,
                    });
                    query_slots.extend(std::iter::repeat_n(slot, len));
                }
                packed_key_rows += history;
            }
            assert!(packed_key_rows < CAPACITY && query_slots.len() <= QUERY_CAPACITY);
            let kv_upload = TensorView::load(stream, &kv, [CAPACITY, columns * 2]).unwrap();
            let k_pe_upload = TensorView::load(stream, &k_pe, [CAPACITY, 64]).unwrap();
            kv_upload.copy_to(&kv_buffer, stream).unwrap();
            k_pe_upload.copy_to(&k_pe_buffer, stream).unwrap();
            let params_t = TensorView::load(stream, &params, [params.len()]).unwrap();
            stream.sync().unwrap();
            unsafe {
                // Deliberately pass allocation-sized strided views. The launch
                // contract must enforce the initialized packed history extent.
                direct
                    .launch(
                        &kernels,
                        stream,
                        &output,
                        &q,
                        &k_nope,
                        &k_pe_buffer,
                        &v,
                        &params_t,
                        params.len(),
                        packed_key_rows,
                    )
                    .unwrap();
            }
            let result = output.to_page_locked_vec(stream).unwrap();
            stream.sync().unwrap();
            // Zero Q/K imply uniform attention. Each slot's valid V is
            // constant per head/channel, so its independent expectation is
            // that value for every query, regardless of causal prefix length.
            let mut worst = (0.0_f32, 0_usize, 0_usize, 0_usize);
            for (row, &slot) in query_slots.iter().enumerate() {
                for head in 0..HEADS {
                    for channel in 0..V {
                        let actual = result[(row * HEADS + head) * V + channel].to_f32();
                        let expected = value(round, slot, head, channel).to_f32();
                        assert!(
                            actual.is_finite(),
                            "round={round} row={row} slot={slot} head={head} channel={channel} actual={actual} expected={expected}"
                        );
                        let error = (actual - expected).abs();
                        if error > worst.0 {
                            worst = (error, row, head, channel);
                        }
                        assert!(
                            error <= 0.005 + 0.01 * expected.abs(),
                            "round={round} row={row} slot={slot} head={head} channel={channel} actual={actual} expected={expected}"
                        );
                    }
                }
            }
            println!(
                "bf16_direct_logical_extent round={round} logical_keys={packed_key_rows} allocated_keys={CAPACITY} queries={} slots={} worst={worst:?}",
                query_slots.len(),
                slots.len(),
            );
        }
    }

    // The historical direct-BF16 serving path occasionally failed after many
    // consecutive 8K requests. Exercise production-sized strided K/V and
    // repeated launches in one context, rather than only tiny one-shot tiles.
    #[test]
    fn native_exact_direct_sustained_single_slot() {
        let n = std::env::var("INFIRE_BF16_DIRECT_STRESS_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8192);
        assert!(n >= TOKENS_PER_PAGE);
        const HEADS: usize = 8;
        const QK: usize = 192;
        const V: usize = 128;
        let launches = std::env::var("INFIRE_BF16_DIRECT_STRESS_RUNS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);

        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.main_stream();
        let direct = NativeExactMlaPrefillDirect::new(HEADS, QK, V);
        let kernels = KernelCompiler::new(vec![&direct as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();

        let q = rand_vec_moderate(n * HEADS * QK);
        let k_nope = rand_vec_moderate(n * HEADS * V);
        let k_pe = rand_vec_moderate(n * 64);
        let v = rand_vec_moderate(n * HEADS * V);
        let q_t = TensorView::load(stream, &q, [n, HEADS * QK]).unwrap();
        let k_pe_t = TensorView::load(stream, &k_pe, [n, 64]).unwrap();
        let kv_cols = HEADS * V;
        let mut kv = Vec::with_capacity(n * 2 * kv_cols);
        for row in 0..n {
            kv.extend_from_slice(&k_nope[row * kv_cols..(row + 1) * kv_cols]);
            kv.extend_from_slice(&v[row * kv_cols..(row + 1) * kv_cols]);
        }
        let kv_t = TensorView::load(stream, &kv, [n, 2 * kv_cols]).unwrap();
        let (k_nope_t, v_t) = kv_t.split_at_col(kv_cols);
        let mut batch_position = 0;
        let params: Vec<_> = (0..n.div_ceil(TOKENS_PER_PAGE))
            .rev()
            .map(|page| {
                let position = page * TOKENS_PER_PAGE;
                let len = (n - position).min(TOKENS_PER_PAGE);
                let instruction = PrefillInstruction {
                    slot: 0,
                    len: PrefillInstruction::encode_len(len),
                    position: position as u32,
                    batch_position: batch_position as u32,
                };
                batch_position += len;
                instruction
            })
            .collect();
        assert_eq!(batch_position, n);
        let params_t = TensorView::load(stream, &params, [params.len()]).unwrap();
        let out = TensorView::<bf16>::calloc(stream, [n, HEADS * V]).unwrap();
        stream.sync().unwrap();

        let mut reference = None;
        for iteration in 0..launches {
            unsafe {
                direct
                    .launch(
                        &kernels,
                        stream,
                        &out,
                        &q_t,
                        &k_nope_t,
                        &k_pe_t,
                        &v_t,
                        &params_t,
                        params.len(),
                        n,
                    )
                    .unwrap();
            }
            if iteration == 0 {
                let first = out.to_page_locked_vec(stream).unwrap();
                stream.sync().unwrap();
                reference = Some(first);
            } else if (iteration + 1) % 16 == 0 {
                stream.sync().unwrap();
            }
        }
        let last = out.to_page_locked_vec(stream).unwrap();
        stream.sync().unwrap();
        let reference = reference.unwrap();
        let mismatches: Vec<_> = reference
            .iter()
            .zip(&last)
            .enumerate()
            .filter(|(_, (a, b))| a.to_bits() != b.to_bits())
            .take(8)
            .map(|(i, (a, b))| (i, a.to_f32(), b.to_f32()))
            .collect();
        assert!(
            mismatches.is_empty(),
            "BF16 direct output changed across identical launches: {mismatches:?}"
        );
    }

    // Profile the final, longest Kimi 256K prefill chunk without loading a
    // model. Run explicitly with --ignored so normal CUDA test runs stay fast.
    #[test]
    #[ignore = "large GPU timing benchmark; run explicitly with --ignored"]
    fn native_exact_direct_256k_chunk_timing() {
        const TOTAL: usize = 248_451;
        const QUERY_START: usize = 4 * 50_176;
        const HEADS: usize = 8;
        const QUERIES: usize = TOTAL - QUERY_START;
        let repeats = std::env::var("INFIRE_BF16_DIRECT_BENCH_RUNS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(3);
        assert!(repeats > 0);
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.main_stream();
        let direct = NativeExactMlaPrefillDirect::new(HEADS, 192, 128);
        let kernels = KernelCompiler::new(vec![&direct as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        // Nonzero, nonrepeating BF16 K/V prevent DRAM compression from
        // concealing the long-context memory traffic measured in serving.
        fn fill_random(len: usize, mut state: u64) -> Vec<bf16> {
            (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let sign = ((state >> 16) as u16 & 1) << 15;
                    bf16::from_bits(sign | (0x7eu16 << 7) | (state as u16 & 0x7f))
                })
                .collect()
        }
        let function = kernels.module.get(direct.name()).unwrap();
        println!(
            "bf16_direct_num_regs={} smem={} occupancy={}",
            function.attributes().num_regs,
            direct.smem,
            function.occupancy(3 * 128, direct.smem).unwrap(),
        );
        let q = TensorView::load(
            stream,
            &fill_random(QUERIES * HEADS * 192, 123),
            [QUERIES, HEADS * 192],
        )
        .unwrap();
        let k_pe = TensorView::load(stream, &fill_random(TOTAL * 64, 456), [TOTAL, 64]).unwrap();
        let kv = TensorView::load(
            stream,
            &fill_random(TOTAL * 2 * HEADS * 128, 789),
            [TOTAL, 2 * HEADS * 128],
        )
        .unwrap();
        let (k_nope, v) = kv.split_at_col(HEADS * 128);
        let output = TensorView::<bf16>::calloc(stream, [QUERIES, HEADS * 128]).unwrap();
        let mut batch_pos = 0;
        let instructions = (QUERY_START / TOKENS_PER_PAGE..TOTAL.div_ceil(TOKENS_PER_PAGE))
            .rev()
            .map(|page| {
                let pos = page * TOKENS_PER_PAGE;
                let len = (TOTAL - pos).min(TOKENS_PER_PAGE);
                let instruction = PrefillInstruction {
                    slot: 0,
                    len: PrefillInstruction::encode_len(len),
                    position: pos as u32,
                    batch_position: batch_pos as u32,
                };
                batch_pos += len;
                instruction
            })
            .collect::<Vec<_>>();
        assert_eq!(batch_pos, QUERIES);
        let params = TensorView::load(stream, &instructions, [instructions.len()]).unwrap();
        stream.sync().unwrap();
        for _ in 0..2 {
            unsafe {
                direct
                    .launch(
                        &kernels,
                        stream,
                        &output,
                        &q,
                        &k_nope,
                        &k_pe,
                        &v,
                        &params,
                        instructions.len(),
                        TOTAL,
                    )
                    .unwrap();
            }
        }
        stream.sync().unwrap();
        let start = ctx.device().new_event_with_timing().unwrap();
        let end = ctx.device().new_event_with_timing().unwrap();
        for _ in 0..5 {
            stream.record_event(&start).unwrap();
            let mut enqueue = std::time::Duration::ZERO;
            for _ in 0..repeats {
                let enqueued_at = std::time::Instant::now();
                unsafe {
                    direct
                        .launch(
                            &kernels,
                            stream,
                            &output,
                            &q,
                            &k_nope,
                            &k_pe,
                            &v,
                            &params,
                            instructions.len(),
                            TOTAL,
                        )
                        .unwrap();
                }
                enqueue += enqueued_at.elapsed();
            }
            stream.record_event(&end).unwrap();
            end.sync().unwrap();
            println!(
                "bf16_direct_256k_chunk_ms={:.3} host_enqueue_ms={:.3}",
                end.time_since(&start).unwrap().as_secs_f64() * 1000.0 / repeats as f64,
                enqueue.as_secs_f64() * 1000.0 / repeats as f64,
            );
        }
    }

    #[test]
    fn native_exact_dense_matches_cpu() {
        const N: usize = 160;
        const HEADS: usize = 2;
        const QK: usize = 192;
        const NOPE: usize = 128;
        const ROPE: usize = 64;
        const V: usize = 128;
        let q = rand_vec_moderate(N * HEADS * QK);
        let k_nope = rand_vec_moderate(N * HEADS * NOPE);
        let k_pe = rand_vec_moderate(N * ROPE);
        let v = rand_vec_moderate(N * HEADS * V);
        let mut reference = vec![bf16::ZERO; N * HEADS * V];
        let scale = 1.0f32 / (QK as f32).sqrt();
        for row in 0..N {
            for head in 0..HEADS {
                let mut scores = vec![0.0f32; row + 1];
                let mut max = f32::NEG_INFINITY;
                for key in 0..=row {
                    let mut dot = 0.0f32;
                    for dim in 0..NOPE {
                        dot += q[(row * HEADS + head) * QK + dim].to_f32()
                            * k_nope[(key * HEADS + head) * NOPE + dim].to_f32();
                    }
                    for dim in 0..ROPE {
                        dot += q[(row * HEADS + head) * QK + NOPE + dim].to_f32()
                            * k_pe[key * ROPE + dim].to_f32();
                    }
                    scores[key] = dot;
                    max = max.max(dot);
                }
                let mut sum = 0.0f32;
                for score in &mut scores {
                    *score = ((*score - max) * scale).exp();
                    sum += *score;
                }
                for dim in 0..V {
                    let mut value = 0.0f32;
                    for key in 0..=row {
                        value += scores[key] * v[(key * HEADS + head) * V + dim].to_f32();
                    }
                    reference[(row * HEADS + head) * V + dim] = bf16::from_f32(value / sum);
                }
            }
        }

        let q_dense = q
            .chunks_exact(HEADS * QK)
            .rev()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let reference_dense = reference
            .chunks_exact(HEADS * V)
            .rev()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.main_stream();
        let direct = NativeExactMlaPrefillDirect::new(HEADS, QK, V);
        let kernels = KernelCompiler::new(vec![&direct as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        let q = TensorView::load(stream, &q_dense, [N, HEADS * QK]).unwrap();
        let k_nope = TensorView::load(stream, &k_nope, [N, HEADS * NOPE]).unwrap();
        let k_pe = TensorView::load(stream, &k_pe, [N, ROPE]).unwrap();
        let v = TensorView::load(stream, &v, [N, HEADS * V]).unwrap();
        let output = TensorView::<bf16>::calloc(stream, [N, HEADS * V]).unwrap();
        stream.sync().unwrap();
        unsafe {
            direct
                .launch_dense(&kernels, stream, &output, &q, &k_nope, &k_pe, &v, N, N)
                .unwrap();
        }
        let output = output.to_page_locked_vec(stream).unwrap();
        stream.sync().unwrap();
        compare_vecs_relative_tol(&reference_dense, &output, 0.06, 0.02);
    }
}
