use std::marker::PhantomData;

use cuda_jit::{Stream, gpu};

use crate::Result;
use crate::cuda::kernels::{CudaKernels, KernelLauncher, PromptParams};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

pub struct TemperatureTuningKernelLauncher<T> {
    kernel_name: String,

    attn_scale: f32,

    _d: PhantomData<T>,
}

impl<T> TemperatureTuningKernelLauncher<T> {
    pub fn new(hidden_size: usize, floor_scale: usize, attn_scale: f32) -> Self {
        let kernel_name = format!("temperature_tune<{hidden_size},{floor_scale}>");

        Self {
            kernel_name,
            attn_scale,
            _d: PhantomData,
        }
    }

    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        r: &TensorView<T>,
        params: &TensorView<PromptParams>,
        batch_sz: usize,
    ) -> Result<()>
    where
        T: GpuDTypeSupport,
    {
        let state_stride = r.stride()[0];

        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                r,
                params,
                &self.attn_scale,
                &state_stride
            )
        )
        .grid_y(batch_sz)
        .block_x(1024)
        .call_in(stream)?;

        Ok(())
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for TemperatureTuningKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}
