use cuda_jit::{Stream, gpu};
use infire_model_bundle::DType;

use crate::Result;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

pub struct PeerReduceRmsNormKernelLauncher<T> {
    hidden_size: usize,
    peer_count: usize,
    eps: f32,
    kernel_name: String,
    _t: std::marker::PhantomData<T>,
}

impl<T: GpuDTypeSupport> PeerReduceRmsNormKernelLauncher<T> {
    pub fn new(hidden_size: usize, eps: f32, peer_count: usize) -> Self {
        Self {
            hidden_size,
            peer_count,
            eps,
            kernel_name: format!("peer_reduce_rmsnorm<1, {hidden_size}, {peer_count}>"),
            _t: std::marker::PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_direct(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        norm_out: &TensorView<T>,
        reduced_state: &TensorView<T>,
        peer_ptrs: &TensorView<u64>,
        weights: &TensorView<T>,
        batch_sz: usize,
    ) -> Result<()> {
        assert_eq!(T::DTYPE, DType::Bfloat16);
        assert_eq!(norm_out.shape()[1], self.hidden_size);
        assert_eq!(reduced_state.shape()[1], self.hidden_size);
        assert_eq!(weights.shape()[0], self.hidden_size);
        assert_eq!(peer_ptrs.shape().dim(), 1);
        assert!(norm_out.shape()[0] >= batch_sz);
        assert!(reduced_state.shape()[0] >= batch_sz);

        assert_eq!(
            peer_ptrs.shape()[0],
            self.peer_count,
            "peer pointer table size must match the compiled PEER_COUNT"
        );

        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                norm_out,
                reduced_state,
                peer_ptrs,
                weights,
                &self.eps
            )
        )
        .grid_x(1)
        .grid_y(batch_sz)
        .block_x(1024)
        .call_in(stream)?;

        Ok(())
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for PeerReduceRmsNormKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}
