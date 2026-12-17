use std::collections::HashSet;

use cuda_jit::{CudaPageLockedVec, Stream};
use infire_model_bundle::{ModelBundle, ModelConfig};

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::{CudaContext, CudaContextSet, WorkStreamSet};
use crate::cuda::kernels::attention::{AttentionKernelLauncher, AttentionKind};
use crate::cuda::kernels::qkv_bias::QkvBiasKernelLauncher;
use crate::cuda::kernels::rope::{KqNormStyle, RopeKernelLauncher, RopeStyle};
use crate::cuda::kernels::rope_scatter::FusedRopeScatterKernelLauncher;
use crate::cuda::kernels::scatter_key::ScatterKeyKernelLauncher;
use crate::cuda::kernels::scatter_value::ScatterValueKernelLauncher;
use crate::cuda::kernels::temperature_tune::TemperatureTuningKernelLauncher;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::{CacheLayerConfig, CudaLoader};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::{TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo};
use cuda_jit::CudaPageLockedAlloc;

struct SelfAttentionPhase<C: GpuDTypeSupport> {
    qkv_proj: Vec<TensorView<C>>,
    qkv_bias: Vec<TensorView<C>>,
    add_qkv_bias: Option<QkvBiasKernelLauncher<C>>,

    o_proj: Vec<TensorView<C>>,

    cache_layer: CacheLayerConfig,
    tp_shards: usize,

    q_len: usize,
    kv_len: usize,

    attn: AttentionKernelLauncher<C>,
    prefill: AttentionKernelLauncher<C>,
    scatter_value: ScatterValueKernelLauncher<C>,
    scatter_key: ScatterKeyKernelLauncher<C>,
    rope: Option<RopeKernelLauncher<C>>,
    fused_rope_scatter: Option<FusedRopeScatterKernelLauncher<C>>,
    temperature_tune: Option<TemperatureTuningKernelLauncher<C>>,

    qkv: Vec<TensorView<C>>,

    temp_hs: Vec<TensorView<C>>,
    skip_reduce_for_fused_rms: bool,
}

pub struct SelfAttentionPhaseBuilder<C: GpuDTypeSupport> {
    layer_idx: usize,
    tp_shards: usize,

    cache_config: CacheLayerConfig,

    attn: AttentionKernelLauncher<C>,
    prefill: AttentionKernelLauncher<C>,
    scatter_value: ScatterValueKernelLauncher<C>,
    scatter_key: ScatterKeyKernelLauncher<C>,
    rope: Option<RopeKernelLauncher<C>>,
    fused_rope_scatter: Option<FusedRopeScatterKernelLauncher<C>>,
    temperature_tune: Option<TemperatureTuningKernelLauncher<C>>,

    q_len: usize,
    kv_len: usize,

    qkv: TensorDescriptor,

    temp_hs: TensorDescriptor,

    rope_style: RopeStyle,
    skip_reduce_for_fused_rms: bool,
    add_qkv_bias: Option<QkvBiasKernelLauncher<C>>,
}

impl<C: GpuDTypeSupport> SelfAttentionPhaseBuilder<C> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &ModelConfig,
        max_batch_size: usize,
        layer_idx: usize,
        attention_kind: AttentionKind,
        cache_config: CacheLayerConfig,
        rope: RopeStyle,
        kq_norm: KqNormStyle,
        use_temperature_tuning: bool,
        tensor_parallelism: usize,
        skip_reduce_for_fused_rms: bool,
    ) -> Self {
        let tp_shards = tensor_parallelism.max(1);

        assert_eq!(
            cfg.num_attention_heads % tp_shards,
            0,
            "attention heads must be divisible by tensor parallel shards"
        );
        assert_eq!(
            cfg.num_key_value_heads % tp_shards,
            0,
            "kv heads must be divisible by tensor parallel shards"
        );

        let head_dim = cfg.head_dim();
        let kv_heads = cfg.num_key_value_heads / tp_shards;
        let attn_heads = cfg.num_attention_heads / tp_shards;

        let q_len = attn_heads * head_dim;
        let kv_len = kv_heads * head_dim;

        let attn = AttentionKernelLauncher::new(
            attention_kind,
            false,
            attn_heads,
            kv_heads,
            head_dim,
            cfg.max_position_embeddings,
        );

        let prefill = AttentionKernelLauncher::new(
            attention_kind,
            true,
            attn_heads,
            kv_heads,
            head_dim,
            cfg.max_position_embeddings,
        );

        let scatter_key = ScatterKeyKernelLauncher::new(
            head_dim,
            kv_len,
            cfg.max_position_embeddings,
            rope,
            kq_norm,
            attention_kind,
        );

        let scatter_value = ScatterValueKernelLauncher::new(
            head_dim,
            kv_len,
            cfg.max_position_embeddings,
            attention_kind,
        );

        let rope_style = rope;
        let rope = (rope != RopeStyle::None)
            .then(|| RopeKernelLauncher::new(q_len, head_dim, rope, kq_norm));

        // When RoPE is active, a single fused kernel performs Q/K RoPE plus the
        // K/V cache scatter, replacing the separate rope + scatter_key +
        // scatter_value launches and their inter-stream synchronization.
        let fused_rope_scatter = (rope_style != RopeStyle::None).then(|| {
            FusedRopeScatterKernelLauncher::new(
                head_dim,
                q_len,
                kv_len,
                cfg.max_position_embeddings,
                rope_style,
                kq_norm,
                attention_kind,
            )
        });

        let temperature_tune =
            use_temperature_tuning.then(|| TemperatureTuningKernelLauncher::new(q_len, 8192, 0.1));

        Self {
            layer_idx,
            cache_config,
            tp_shards,

            attn,
            prefill,
            scatter_value,
            scatter_key,
            rope,
            fused_rope_scatter,
            temperature_tune,

            q_len,
            kv_len,

            qkv: TensorDescriptor::new("qkv", C::DTYPE, [max_batch_size, q_len + 2 * kv_len]),

            temp_hs: TensorDescriptor::new("temp_hs", C::DTYPE, [max_batch_size, cfg.hidden_size]),

            rope_style,
            skip_reduce_for_fused_rms,
            add_qkv_bias: cfg
                .qkv_bias()
                .then(|| QkvBiasKernelLauncher::new(q_len + 2 * kv_len)),
        }
    }
}

fn append_qk_rows_as_regular_rope<C: Copy>(
    out: &mut impl Extend<C>,
    weights: &[C],
    row_start: usize,
    rows: usize,
    cols: usize,
    head_dim: usize,
) {
    assert_eq!(rows % head_dim, 0);
    assert_eq!(head_dim % 2, 0);

    let half_head_dim = head_dim / 2;

    for row in 0..rows {
        let head_start = row_start + row / head_dim * head_dim;
        let head_row = row % head_dim;
        let src_row = if head_row.is_multiple_of(2) {
            head_start + head_row / 2
        } else {
            head_start + half_head_dim + head_row / 2
        };
        let src_offset = src_row * cols;
        out.extend(weights[src_offset..src_offset + cols].iter().copied());
    }
}

fn pack_qkv_bias<C: Copy>(
    q: &[C],
    k: &[C],
    v: &[C],
    shard: usize,
    tp: usize,
    head_dim: usize,
    rope_style: RopeStyle,
) -> Vec<C> {
    assert!(tp > 0 && shard < tp);
    assert_eq!(q.len() % tp, 0);
    assert_eq!(k.len() % tp, 0);
    assert_eq!(k.len(), v.len());
    let q_len = q.len() / tp;
    let kv_len = k.len() / tp;
    let q_offset = shard * q_len;
    let kv_offset = shard * kv_len;
    let mut packed = Vec::with_capacity(q_len + 2 * kv_len);
    if rope_style == RopeStyle::Neox {
        // Apply exactly the same per-head permutation as the Q/K weights.
        append_qk_rows_as_regular_rope(&mut packed, q, q_offset, q_len, 1, head_dim);
        append_qk_rows_as_regular_rope(&mut packed, k, kv_offset, kv_len, 1, head_dim);
    } else {
        packed.extend_from_slice(&q[q_offset..q_offset + q_len]);
        packed.extend_from_slice(&k[kv_offset..kv_offset + kv_len]);
    }
    packed.extend_from_slice(&v[kv_offset..kv_offset + kv_len]);
    packed
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for SelfAttentionPhaseBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        let mut kernels = HashSet::from([
            &self.attn as &dyn KernelLauncher,
            &self.prefill as &dyn KernelLauncher,
        ]);
        if let Some(bias) = &self.add_qkv_bias {
            kernels.insert(bias as &dyn KernelLauncher);
        }

        if let Some(fused) = &self.fused_rope_scatter {
            // The fused kernel subsumes rope + scatter_key + scatter_value, so
            // only it needs to be compiled for RoPE layers.
            kernels.insert(fused as &dyn KernelLauncher);
        } else {
            kernels.insert(&self.scatter_value as &dyn KernelLauncher);
            kernels.insert(&self.scatter_key as &dyn KernelLauncher);

            if let Some(rope) = &self.rope {
                kernels.insert(rope as &dyn KernelLauncher);
            }

            if let Some(temperature_tune) = &self.temperature_tune {
                kernels.insert(temperature_tune as &dyn KernelLauncher);
            }
        }

        kernels
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        HashSet::from([&self.qkv, &self.temp_hs])
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for SelfAttentionPhaseBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        let s = *self;
        let cfg = bundle.config();
        let tp = gpu.len();
        assert_eq!(tp, s.tp_shards, "tensor parallel shard count mismatch");

        let head_dim = cfg.head_dim();
        let kv_heads = cfg.num_key_value_heads;
        let attn_heads = cfg.num_attention_heads;
        let kv_len = kv_heads * head_dim;
        let q_len = attn_heads * head_dim;

        let name = |suffix: &str| format!("layers.{}.self_attn.{suffix}.weight", s.layer_idx);

        let q_proj = A::get_prefixed_tensor(bundle, name("q_proj"), &[q_len, cfg.hidden_size])?;
        let k_proj = A::get_prefixed_tensor(bundle, name("k_proj"), &[kv_len, cfg.hidden_size])?;
        let v_proj = A::get_prefixed_tensor(bundle, name("v_proj"), &[kv_len, cfg.hidden_size])?;
        let o_proj =
            A::get_prefixed_tensor(bundle, name("o_proj"), &[cfg.hidden_size, cfg.hidden_size])?;

        let q_proj = q_proj.data()?;
        let k_proj = k_proj.data()?;
        let v_proj = v_proj.data()?;
        let o_proj = o_proj.data()?;
        let bias_tensors = if cfg.qkv_bias() {
            let name = |suffix: &str| format!("layers.{}.self_attn.{suffix}.bias", s.layer_idx);
            Some((
                A::get_prefixed_tensor(bundle, name("q_proj"), &[q_len])?,
                A::get_prefixed_tensor(bundle, name("k_proj"), &[kv_len])?,
                A::get_prefixed_tensor(bundle, name("v_proj"), &[kv_len])?,
            ))
        } else {
            None
        };
        let bias_data = bias_tensors
            .as_ref()
            .map(|(q, k, v)| -> Result<(&[C], &[C], &[C])> {
                Ok((q.data()?, k.data()?, v.data()?))
            })
            .transpose()?;

        // Bundle-free locals so the per-shard closure can run on its own thread
        // (ModelBundle is !Sync; the extracted &[C] weight slices are Sync).
        let shard_q_len = s.q_len;
        let shard_kv_len = s.kv_len;
        let rope_style = s.rope_style;
        let hidden_size = cfg.hidden_size;
        let qkv_desc = &s.qkv;
        let temp_hs_desc = &s.temp_hs;

        struct AttnShard<C: GpuDTypeSupport> {
            qkv_proj: TensorView<C>,
            qkv_bias: Option<TensorView<C>>,
            o_proj: TensorView<C>,
            qkv: TensorView<C>,
            temp_hs: TensorView<C>,
        }

        // Load every shard's weights concurrently, one thread per GPU.
        let shards = gpu.try_par_map(|shard, gpu| {
            let q_offset = shard * shard_q_len * hidden_size;
            let kv_offset = shard * shard_kv_len * hidden_size;

            let mut proj_data = CudaPageLockedVec::with_capacity_in(
                (shard_q_len + 2 * shard_kv_len) * hidden_size,
                CudaPageLockedAlloc,
            );

            if rope_style == RopeStyle::Neox {
                append_qk_rows_as_regular_rope(
                    &mut proj_data,
                    q_proj,
                    q_offset / hidden_size,
                    shard_q_len,
                    hidden_size,
                    head_dim,
                );
                append_qk_rows_as_regular_rope(
                    &mut proj_data,
                    k_proj,
                    kv_offset / hidden_size,
                    shard_kv_len,
                    hidden_size,
                    head_dim,
                );
            } else {
                proj_data
                    .extend_from_slice(&q_proj[q_offset..q_offset + shard_q_len * hidden_size]);
                proj_data
                    .extend_from_slice(&k_proj[kv_offset..kv_offset + shard_kv_len * hidden_size]);
            }

            proj_data.extend_from_slice(&v_proj[kv_offset..kv_offset + shard_kv_len * hidden_size]);

            let qkv_proj = TensorView::load(
                gpu.main_stream(),
                &proj_data,
                [shard_q_len + 2 * shard_kv_len, hidden_size],
            )?;
            let qkv_bias = if let Some((q, k, v)) = bias_data {
                let packed = pack_qkv_bias(q, k, v, shard, tp, head_dim, rope_style);
                Some(TensorView::load(
                    gpu.main_stream(),
                    &packed,
                    [packed.len()],
                )?)
            } else {
                None
            };

            let mut o_proj_data = Vec::with_capacity(hidden_size * shard_q_len);
            for row in 0..hidden_size {
                let row_offset = row * hidden_size + shard * shard_q_len;
                o_proj_data.extend_from_slice(&o_proj[row_offset..row_offset + shard_q_len]);
            }

            let o_proj_tens =
                TensorView::load(gpu.main_stream(), &o_proj_data, [hidden_size, shard_q_len])?;

            let qkv = gpu.tensors.get_tensor(qkv_desc);
            let temp_hs = gpu.tensors.get_tensor(temp_hs_desc);

            gpu.main_stream().sync()?;

            Ok(AttnShard {
                qkv_proj,
                qkv_bias,
                o_proj: o_proj_tens,
                qkv,
                temp_hs,
            })
        })?;

        let mut qkv_proj = Vec::with_capacity(tp);
        let mut qkv_bias = Vec::new();
        let mut o_proj_shards = Vec::with_capacity(tp);
        let mut qkv = Vec::with_capacity(tp);
        let mut temp_hs = Vec::with_capacity(tp);

        for shard in shards {
            qkv_proj.push(shard.qkv_proj);
            if let Some(bias) = shard.qkv_bias {
                qkv_bias.push(bias);
            }
            o_proj_shards.push(shard.o_proj);
            qkv.push(shard.qkv);
            temp_hs.push(shard.temp_hs);
        }

        Ok(Box::new(SelfAttentionPhase {
            qkv_proj,
            qkv_bias,
            add_qkv_bias: s.add_qkv_bias,
            o_proj: o_proj_shards,

            cache_layer: s.cache_config,
            tp_shards: s.tp_shards,
            attn: s.attn,
            prefill: s.prefill,
            scatter_value: s.scatter_value,
            scatter_key: s.scatter_key,
            rope: s.rope,
            fused_rope_scatter: s.fused_rope_scatter,
            temperature_tune: s.temperature_tune,

            qkv,

            temp_hs,

            q_len: s.q_len,
            kv_len: s.kv_len,
            skip_reduce_for_fused_rms: s.skip_reduce_for_fused_rms,
        }))
    }
}

impl<C: GpuDTypeSupport> SelfAttentionPhase<C> {
    fn split_qkv(
        &self,
        shard: usize,
        batch_sz: usize,
    ) -> (TensorView<C>, TensorView<C>, TensorView<C>) {
        let qkv = self.qkv[shard].slice(..batch_sz);
        let (q, kv) = qkv.split_at_col(self.q_len);
        let (k, v) = kv.split_at_col(self.kv_len);

        (q, k, v)
    }

    fn temp_hs_shard(&self, owner: usize, shard: usize, batch_sz: usize) -> TensorView<C> {
        let temp_hs = self.temp_hs[owner].slice(..batch_sz);
        let (_, rhs) = temp_hs.split_at_col(shard * self.q_len);
        let (shard, _) = rhs.split_at_col(self.q_len);
        shard
    }

    fn prepare_qkv(
        &self,
        shard: usize,
        tensors: &CudaComputeTensors<C>,
        streams: &WorkStreamSet,
        kernels: &CudaKernels,
        batch_sz: usize,
        batch_idx: usize,
    ) -> Result<()> {
        let (q, k, v) = self.split_qkv(shard, batch_sz);
        let params = &tensors.params[batch_idx];

        // Fused path: one kernel does Q/K RoPE and the K/V cache scatter on the
        // compute stream, ordered naturally after the QKV projection matmul. No
        // cross-stream synchronization is required.
        if let Some(fused) = &self.fused_rope_scatter {
            unsafe {
                fused.launch(
                    kernels,
                    &streams[0],
                    &tensors.cache.key_cache,
                    &tensors.cache.value_cache,
                    &q,
                    &k,
                    &v,
                    &tensors.rope_frequencies,
                    params,
                    &tensors.alloc_map,
                    self.cache_layer,
                    batch_sz,
                )?;
            }

            return Ok(());
        }

        streams.sync(1, 0)?;
        streams.sync(2, 0)?;

        if let Some(rope) = &self.rope {
            unsafe {
                rope.launch(
                    kernels,
                    &streams[0],
                    &q,
                    &tensors.rope_frequencies,
                    params,
                    batch_sz,
                )?
            }
        } else if let Some(temp) = &self.temperature_tune {
            unsafe { temp.launch(kernels, &streams[0], &q, params, batch_sz)? }
        }

        unsafe {
            self.scatter_key.launch(
                kernels,
                &streams[1],
                &tensors.cache.key_cache,
                &k,
                &tensors.rope_frequencies,
                params,
                &tensors.alloc_map,
                self.cache_layer,
                batch_sz,
            )?;

            self.scatter_value.launch(
                kernels,
                &streams[2],
                &tensors.cache.value_cache,
                &v,
                params,
                &tensors.alloc_map,
                self.cache_layer,
                batch_sz,
            )?;
        }

        streams.sync(0, 1)?;
        streams.sync(0, 2)?;

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        shard: usize,
        tensors: &CudaComputeTensors<C>,
        attn_out: &TensorView<C>,
        a_stream: &Stream,
        kernels: &CudaKernels,
        batch_sz: usize,
        batch_idx: usize,
    ) -> Result<()> {
        let (q, _k, _v) = self.split_qkv(shard, attn_out.shape()[0]);
        unsafe {
            self.attn.launch(
                kernels,
                a_stream,
                attn_out,
                &q,
                &tensors.cache.key_cache,
                &tensors.cache.value_cache,
                &tensors.params[batch_idx],
                &tensors.alloc_map,
                self.cache_layer,
                batch_sz,
            )?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill(
        &self,
        shard: usize,
        tensors: &CudaComputeTensors<C>,
        attn_out: &TensorView<C>,
        p_stream: &Stream,
        kernels: &CudaKernels,
        batch_sz: usize,
        batch_idx: usize,
    ) -> Result<()> {
        let (q, _k, _v) = self.split_qkv(shard, attn_out.shape()[0]);
        unsafe {
            self.prefill.launch(
                kernels,
                p_stream,
                attn_out,
                &q,
                &tensors.cache.key_cache,
                &tensors.cache.value_cache,
                &tensors.prefill_params[batch_idx],
                &tensors.alloc_map,
                self.cache_layer,
                batch_sz,
            )
        }
    }

    fn run_shard(
        &self,
        shard: usize,
        ctx: &CudaContext<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let streams = &ctx.work_streams;
        let qkv = self.qkv[shard].slice(..batch.size);

        ctx.kernels.matmul(
            &qkv,
            &self.temp_hs[shard],
            &self.qkv_proj[shard],
            batch.size,
            &streams[0],
        )?;
        if let Some(bias) = &self.add_qkv_bias {
            unsafe {
                bias.launch(
                    &ctx.kernels,
                    &streams[0],
                    &qkv,
                    &self.qkv_bias[shard],
                    batch.size,
                )?;
            }
        }

        self.prepare_qkv(
            shard,
            &ctx.tensors,
            streams,
            &ctx.kernels,
            batch.size,
            batch.batch_slot,
        )?;

        let use_prefill = batch.prefill_groups > 0;
        let max_attn = if use_prefill {
            batch.max_attn
        } else {
            batch.size
        };

        let attn_out = self.temp_hs_shard(shard, shard, batch.size);

        if use_prefill {
            streams.sync(1, 0)?;

            self.prefill(
                shard,
                &ctx.tensors,
                &attn_out,
                &streams[1],
                &ctx.kernels,
                batch.prefill_groups,
                batch.batch_slot,
            )?;
        }

        if max_attn > 0 {
            self.attention(
                shard,
                &ctx.tensors,
                &attn_out,
                &streams[0],
                &ctx.kernels,
                max_attn,
                batch.batch_slot,
            )?;
        }

        if use_prefill {
            streams.sync(0, 1)?;
        }

        Ok(())
    }
}

impl<C: GpuDTypeSupport> Transform<C> for SelfAttentionPhase<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        // temp_hs is already replicated on all ranks: pre_attn RMSNorm runs
        // identically on each rank (same hidden_state input + same weights).
        // No broadcast needed.
        super::attention_output_project_reduce(
            ctx,
            self.tp_shards,
            self.skip_reduce_for_fused_rms,
            false,
            batch.size,
            false,
            &self.o_proj,
            |rank, ctx| {
                self.run_shard(rank, ctx, batch)?;
                Ok(self.temp_hs_shard(rank, rank, batch.size))
            },
        )
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn qwen2_bias_shards_follow_neox_weight_permutation() {
        let q: Vec<_> = (0..16).collect();
        let k: Vec<_> = (100..108).collect();
        let v: Vec<_> = (200..208).collect();
        assert_eq!(
            pack_qkv_bias(&q, &k, &v, 1, 2, 4, RopeStyle::Neox),
            [
                8, 10, 9, 11, 12, 14, 13, 15, 104, 106, 105, 107, 204, 205, 206, 207
            ]
        );
    }
}
