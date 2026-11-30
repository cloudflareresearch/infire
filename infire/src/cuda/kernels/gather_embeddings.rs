use std::marker::PhantomData;

use cuda_jit::{Stream, gpu};

use crate::Result;
use crate::cuda::kernels::{CudaKernels, KernelLauncher, PromptParams};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

#[derive(Clone)]
pub struct GatherEmbeddingsKernelLauncher<C> {
    hidden_size: usize,

    kernel_name: String,

    _d: PhantomData<C>,
}

impl<C: GpuDTypeSupport> GatherEmbeddingsKernelLauncher<C> {
    pub fn new(hidden_size: usize, vocab_size: usize, count_frequencies: bool) -> Self {
        let t = C::INFIRE_TYPE;
        let kernel_name =
            format!("gather_embeddings<{t},{hidden_size},{vocab_size},{count_frequencies}>",);

        Self {
            hidden_size,
            kernel_name,
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        hidden_state: &TensorView<C>,
        token_embeddings: &TensorView<C>,
        params: &TensorView<PromptParams>,
        frequencies: &TensorView<u32>,
        batch_sz: usize,
    ) -> Result<()> {
        assert_eq!(hidden_state.shape()[1], self.hidden_size);
        assert_eq!(token_embeddings.shape()[1], self.hidden_size);
        assert!(hidden_state.shape()[0] >= batch_sz);

        gpu!(
            kernels,
            self.name(),
            args:(
                hidden_state,
                token_embeddings,
                params,
                frequencies
            )
        )
        .grid_x(batch_sz)
        .block_x(self.block_x())
        .call_in(stream)?;

        Ok(())
    }

    fn block_x(&self) -> usize {
        1024
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for GatherEmbeddingsKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}
