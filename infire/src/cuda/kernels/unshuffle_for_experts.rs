use std::marker::PhantomData;

use cuda_jit::{Stream, gpu};

use crate::Result;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

pub struct UnshuffleKernelLauncher<T> {
    kernel_name: String,

    _d: PhantomData<T>,
}

impl<T: GpuDTypeSupport> UnshuffleKernelLauncher<T> {
    pub fn new(hidden_size: usize) -> Self {
        let kernel_name = format!("unshuffle_and_add_for_experts<{hidden_size}>");

        Self {
            kernel_name,
            _d: PhantomData,
        }
    }

    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        hidden_state: &TensorView<T>,
        shuffled_hidden_state: &TensorView<T>,
        expert_selection: &TensorView<u32>,
        batch_sz: usize,
    ) -> Result<()> {
        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                hidden_state,
                shuffled_hidden_state,
                expert_selection
            )
        )
        .grid_y(batch_sz)
        // See ShuffleKernelLauncher: 256 threads/block benchmarked fastest for
        // the 128-bit (uint4) gather-add over the hidden=5120 row.
        .block_x(256)
        .call_in(stream)?;

        Ok(())
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for UnshuffleKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

pub struct TopKUnshuffleKernelLauncher<T> {
    kernel_name: String,
    /// Row width; the top-k launcher grids over 1024-column tiles of it.
    hidden_size: usize,

    _d: PhantomData<T>,
}

impl<T: GpuDTypeSupport> TopKUnshuffleKernelLauncher<T> {
    /// Top-k variant (Kimi-K2): one block per token sums its `top_k` expert
    /// outputs (each weighted by `expert_scale[token*top_k + k]`) into
    /// `hidden_state`. `expert_selection` holds the shuffled-buffer source row
    /// for each (token, k) pair (written by the top-k shuffle).
    pub fn new(hidden_size: usize, top_k: usize) -> Self {
        let kernel_name = format!("unshuffle_and_add_for_experts_topk<{hidden_size},{top_k}>");

        Self {
            kernel_name,
            hidden_size,
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        hidden_state: &TensorView<T>,
        shuffled_hidden_state: &TensorView<T>,
        expert_selection: &TensorView<u32>,
        expert_scale: &TensorView<f32>,
        batch_sz: usize,
    ) -> Result<()> {
        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                hidden_state,
                shuffled_hidden_state,
                expert_selection,
                expert_scale
            )
        )
        // (col-tile, token) grid: 1024 bf16 columns per block.
        .grid_x(self.hidden_size.div_ceil(1024))
        .grid_y(batch_sz)
        .block_x(256)
        .call_in(stream)?;

        Ok(())
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for TopKUnshuffleKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

#[cfg(test)]
mod test {
    use half::bf16;

    use super::*;
    use crate::cuda::context::CudaContext;
    use crate::cuda::kernels::KernelCompiler;

    #[test]
    fn unshuffle_updates_every_batch_row() {
        const BATCH: usize = 3;
        const HIDDEN: usize = 16;

        let launcher = UnshuffleKernelLauncher::<bf16>::new(HIDDEN);
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.main_stream();
        let kernels = KernelCompiler::new([&launcher as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();

        let hidden =
            TensorView::load(stream, &[bf16::ONE; BATCH * HIDDEN], [BATCH, HIDDEN]).unwrap();
        let shuffled = TensorView::load(
            stream,
            &(0..BATCH)
                .flat_map(|row| vec![bf16::from_f32(10.0 * (row + 1) as f32); HIDDEN])
                .collect::<Vec<_>>(),
            [BATCH, HIDDEN],
        )
        .unwrap();
        let offsets = TensorView::load(stream, &[2u32, 0, 1], [BATCH]).unwrap();

        unsafe {
            launcher
                .launch(&kernels, stream, &hidden, &shuffled, &offsets, BATCH)
                .unwrap();
        }

        let result = hidden.to_page_locked_vec(stream).unwrap();
        stream.sync().unwrap();
        for (row, expected) in [31.0, 11.0, 21.0].into_iter().enumerate() {
            assert!(
                result[row * HIDDEN..(row + 1) * HIDDEN]
                    .iter()
                    .all(|value| value.to_f32() == expected)
            );
        }
    }
}
