use std::collections::HashSet;

use cuda_jit::DevicePtr;
use infire_model_bundle::{ModelBundle, ModelConfig};

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::CudaContextSet;
use crate::cuda::kernels::peer_reduce_rms::PeerReduceRmsNormKernelLauncher;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::{TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo};

pub struct FusedPostAttentionPeerReduceRmsBuilder<C: GpuDTypeSupport> {
    weight_tensor_name: String,
    hidden_size: usize,
    kernel: PeerReduceRmsNormKernelLauncher<C>,
    temp_hs: TensorDescriptor,
}

struct FusedPostAttentionPeerReduceRms<C: GpuDTypeSupport> {
    weights: Vec<TensorView<C>>,
    peer_ptrs: Vec<TensorView<u64>>,
    temp_hs: Vec<TensorView<C>>,
    kernel: PeerReduceRmsNormKernelLauncher<C>,
}

impl<C: GpuDTypeSupport> FusedPostAttentionPeerReduceRmsBuilder<C> {
    pub fn new(
        cfg: &ModelConfig,
        max_batch_size: usize,
        weight_tensor_name: String,
        peer_count: usize,
    ) -> Self {
        Self {
            weight_tensor_name,
            hidden_size: cfg.hidden_size,
            kernel: PeerReduceRmsNormKernelLauncher::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                peer_count,
            ),
            temp_hs: TensorDescriptor::new("temp_hs", C::DTYPE, [max_batch_size, cfg.hidden_size]),
        }
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for FusedPostAttentionPeerReduceRmsBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        HashSet::from([&self.kernel as &dyn KernelLauncher])
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        HashSet::from([&self.temp_hs])
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A>
    for FusedPostAttentionPeerReduceRmsBuilder<C>
{
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        let s = *self;
        let peer_ptrs = Vec::from_iter(gpu.iter().map(|ctx| ctx.tensors.hidden_state.device_ptr()));

        for owner in gpu.iter() {
            for reader in gpu.iter() {
                owner.tensors.hidden_state.enable_access(reader)?;
            }
        }

        // Read the (small) norm weight once (ModelBundle is !Sync), then upload
        // it plus the peer-pointer table to every shard concurrently.
        let weight_tensor =
            A::get_prefixed_tensor(bundle, &s.weight_tensor_name, &[s.hidden_size])?;
        let weight_data: &[C] = weight_tensor.data()?;
        let hidden_size = s.hidden_size;
        let temp_hs_desc = &s.temp_hs;
        let peer_ptrs = &peer_ptrs;

        struct PeerShard<C: GpuDTypeSupport> {
            weights: TensorView<C>,
            temp_hs: TensorView<C>,
            peer_ptrs: TensorView<u64>,
        }

        let shards = gpu.try_par_map(|_, ctx| {
            Ok(PeerShard {
                weights: TensorView::load(ctx.main_stream(), weight_data, [hidden_size])?,
                temp_hs: ctx.tensors.get_tensor(temp_hs_desc),
                peer_ptrs: TensorView::load(ctx.main_stream(), peer_ptrs, [peer_ptrs.len()])?,
            })
        })?;

        let mut weights = Vec::with_capacity(gpu.len());
        let mut temp_hs = Vec::with_capacity(gpu.len());
        let mut peer_ptr_tables = Vec::with_capacity(gpu.len());

        for shard in shards {
            weights.push(shard.weights);
            temp_hs.push(shard.temp_hs);
            peer_ptr_tables.push(shard.peer_ptrs);
        }

        Ok(Box::new(FusedPostAttentionPeerReduceRms {
            weights,
            peer_ptrs: peer_ptr_tables,
            temp_hs,
            kernel: s.kernel,
        }))
    }
}

impl<C: GpuDTypeSupport> Transform<C> for FusedPostAttentionPeerReduceRms<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        match ctx {
            CudaContextSet::Single(ctx) => {
                ctx.set_current()?;
                unsafe {
                    self.kernel.launch_direct(
                        &ctx.kernels,
                        ctx.main_stream(),
                        &self.temp_hs[0],
                        &ctx.tensors.hidden_state_out,
                        &self.peer_ptrs[0],
                        &self.weights[0],
                        batch.size,
                    )
                }
            }
            CudaContextSet::Parallel { contexts, .. } => {
                assert_eq!(contexts.len(), self.weights.len());
                assert_eq!(contexts.len(), self.peer_ptrs.len());
                assert_eq!(contexts.len(), self.temp_hs.len());

                for (rank, ctx) in contexts.iter().enumerate() {
                    ctx.set_current()?;

                    for peer in contexts.iter() {
                        ctx.main_stream().wait_event(&peer.ready_for_hs_in)?;
                    }

                    unsafe {
                        self.kernel.launch_direct(
                            &ctx.kernels,
                            ctx.main_stream(),
                            &self.temp_hs[rank],
                            &ctx.tensors.hidden_state_out,
                            &self.peer_ptrs[rank],
                            &self.weights[rank],
                            batch.size,
                        )?;
                    }
                    ctx.main_stream().record_event(&ctx.hs_in_ready)?;
                }

                for ctx in contexts.iter() {
                    ctx.set_current()?;

                    for peer in contexts.iter() {
                        ctx.main_stream().wait_event(&peer.hs_in_ready)?;
                    }

                    let hidden_state = ctx.tensors.hidden_state.slice(..batch.size);
                    let reduced_state = ctx.tensors.hidden_state_out.slice(..batch.size);
                    reduced_state.copy_to(&hidden_state, ctx.main_stream())?;
                }

                Ok(())
            }
        }
    }
}
