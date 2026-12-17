use std::marker::PhantomData;

use cuda_jit::{Stream, gpu};

use crate::Result;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

pub struct QkvBiasKernelLauncher<C> {
    width: usize,
    kernel_name: String,
    _dtype: PhantomData<C>,
}

impl<C: GpuDTypeSupport> QkvBiasKernelLauncher<C> {
    pub fn new(width: usize) -> Self {
        Self {
            width,
            kernel_name: format!("add_qkv_bias<{width}>"),
            _dtype: PhantomData,
        }
    }

    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        qkv: &TensorView<C>,
        bias: &TensorView<C>,
        batch_size: usize,
    ) -> Result<()> {
        assert_eq!(qkv.shape()[1], self.width);
        assert_eq!(bias.shape()[0], self.width);
        assert!(batch_size <= qkv.shape()[0]);
        if batch_size == 0 {
            return Ok(());
        }
        let stride = qkv.stride()[0];
        gpu!(kernels, &self.kernel_name, args: (qkv, bias, &stride))
            .grid_x(batch_size)
            .grid_y(self.width.div_ceil(256))
            .block_x(256)
            .call_in(stream)?;
        Ok(())
    }
}

impl<C: GpuDTypeSupport> KernelLauncher for QkvBiasKernelLauncher<C> {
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
    fn add_qkv_bias_preserves_row_padding() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.main_stream();
        let launcher = QkvBiasKernelLauncher::<bf16>::new(6);
        let kernels = KernelCompiler::new([&launcher as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        let values: Vec<_> = (0..16).map(|v| bf16::from_f32(v as f32)).collect();
        let bias: Vec<_> = [0.5, -1.0, 2.0, -3.0, 4.0, -5.0]
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let tensor = TensorView::load(stream, &values, [2, 8]).unwrap();
        let (qkv, _) = tensor.split_at_col(6);
        let bias_tensor = TensorView::load(stream, &bias, [6]).unwrap();
        unsafe {
            launcher
                .launch(&kernels, stream, &qkv, &bias_tensor, 2)
                .unwrap();
        }
        let result = tensor.to_page_locked_vec(stream).unwrap();
        stream.sync().unwrap();
        for row in 0..2 {
            for col in 0..8 {
                let expected = if col < 6 {
                    bf16::from_f32(values[row * 8 + col].to_f32() + bias[col].to_f32())
                } else {
                    values[row * 8 + col]
                };
                assert_eq!(result[row * 8 + col], expected);
            }
        }
    }
}
