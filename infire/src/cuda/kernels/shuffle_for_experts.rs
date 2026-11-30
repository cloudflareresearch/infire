use std::marker::PhantomData;

use cuda_jit::{Stream, gpu};

use crate::Result;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

pub struct ShuffleKernelLauncher<T> {
    kernel_name: String,

    _d: PhantomData<T>,
}

impl<T: GpuDTypeSupport> ShuffleKernelLauncher<T> {
    pub fn new(hidden_size: usize) -> Self {
        let kernel_name = format!("shuffle_for_experts<{hidden_size}>");

        Self {
            kernel_name,
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        shuffled_hidden_state: &TensorView<T>,
        expert_selection: &TensorView<u32>,
        expert_offsets: &TensorView<u32>,
        hidden_state: &TensorView<T>,
        expert_scale: &TensorView<f32>,
        batch_sz: usize,
    ) -> Result<()> {
        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                shuffled_hidden_state,
                expert_selection,
                expert_offsets,
                hidden_state,
                expert_scale
            )
        )
        .grid_y(batch_sz)
        // 256 threads/block gives each thread several 128-bit (uint4) elements,
        // maximizing bytes-in-flight; benchmarked fastest vs 128/512/1024 for
        // the hidden=5120 row at batch=8192 (~2.6 TB/s shuffle, ~2.9 unshuffle).
        .block_x(256)
        .call_in(stream)?;

        Ok(())
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for ShuffleKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

pub struct TopKShuffleKernelLauncher<T> {
    kernel_name: String,
    top_k: usize,

    _d: PhantomData<T>,
}

impl<T: GpuDTypeSupport> TopKShuffleKernelLauncher<T> {
    /// Top-k variant (Kimi-K2): one block per routed (token, k) pair. The scale
    /// is NOT applied here (the top-k unshuffle applies the per-pair weight).
    pub fn new(hidden_size: usize, top_k: usize) -> Self {
        let kernel_name = format!("shuffle_for_experts_topk<{hidden_size},{top_k}>");

        Self {
            kernel_name,
            top_k,
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        shuffled_hidden_state: &TensorView<T>,
        expert_selection: &TensorView<u32>,
        expert_offsets: &TensorView<u32>,
        hidden_state: &TensorView<T>,
        row_experts: &TensorView<u32>,
        batch_sz: usize,
    ) -> Result<()> {
        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                shuffled_hidden_state,
                expert_selection,
                expert_offsets,
                hidden_state,
                row_experts
            )
        )
        // One block per routed (token, k) pair, indexed on `grid_x` (max
        // 2^31-1). `grid_y` (max 65535) overflows at large chunks: 8192 tokens
        // * top_k 8 = 65536 > 65535 -> CUDA_ERROR_INVALID_VALUE at launch.
        .grid_x(batch_sz * self.top_k)
        .block_x(256)
        .call_in(stream)?;

        Ok(())
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for TopKShuffleKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}
