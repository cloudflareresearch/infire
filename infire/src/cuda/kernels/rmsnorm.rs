use std::marker::PhantomData;

use cuda_jit::{Stream, gpu};

use crate::Result;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

#[derive(Clone)]
pub struct RMSNormKernelLauncher<T> {
    hidden_size: usize,
    eps: f32,

    kernel_name: String,

    _d: PhantomData<T>,
}

impl<T: GpuDTypeSupport> RMSNormKernelLauncher<T> {
    pub fn new(hidden_size: usize, eps: f32) -> Self {
        let reg_cache = hidden_size <= 8192;
        let kernel_name = if reg_cache {
            format!("rmsnorm_reg<1, {hidden_size}>")
        } else {
            format!("rmsnorm<1, {hidden_size}>")
        };

        Self {
            hidden_size,
            eps,
            kernel_name,
            _d: PhantomData,
        }
    }

    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        temp_hs: &TensorView<T>,
        hidden_state: &TensorView<T>,
        weights: &TensorView<T>,
        batch_sz: usize,
    ) -> Result<()> {
        assert_eq!(temp_hs.shape()[1], self.hidden_size);
        assert_eq!(hidden_state.shape()[1], self.hidden_size);
        assert!(temp_hs.shape()[0] >= batch_sz);
        assert!(hidden_state.shape()[0] >= batch_sz);

        // Row stride (in elements): normally `hidden_size` for contiguous rows,
        // but larger when normalizing a sub-field of a wider packed row (e.g. the
        // fused MLA `[q_latent | kv_c | k_pe]` down-projection). Input and output
        // must share the stride (the kernel indexes both with it); the 128-bit
        // load path requires it to be a multiple of 8.
        let row_stride = hidden_state.stride()[0];
        assert_eq!(
            row_stride,
            temp_hs.stride()[0],
            "rmsnorm in/out row strides must match"
        );
        assert_eq!(
            row_stride % 8,
            0,
            "rmsnorm row stride must be a multiple of 8"
        );

        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                temp_hs,
                hidden_state,
                weights,
                &self.eps,
                &row_stride
            )
        )
        .grid_x(batch_sz)
        .block_x(self.block_x())
        .call_in(stream)?;

        Ok(())
    }

    // 256 threads/block benchmarked fastest for the 128-bit (uint4) path on the
    // hidden=5120 row (2638 GB/s vs 2506 at 128 and 2281 at 512, batch=8192).
    fn block_x(&self) -> usize {
        256
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for RMSNormKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

#[cfg(test)]
mod test {
    use cuda_jit::test_utils::compare_vecs_relative;
    use half::bf16;

    use super::*;
    use crate::cuda::context::CudaContext;
    use crate::cuda::kernels::KernelCompiler;
    use crate::cuda::kernels::test::rand_vec;

    fn rmsnorm_ref(
        temp_hs: &mut [bf16],
        hidden_state: &[bf16],
        weights: &[bf16],
        eps: f32,
        hidden_size: usize,
    ) {
        for (res, data) in temp_hs
            .chunks_mut(hidden_size)
            .zip(hidden_state.chunks(hidden_size))
        {
            let mean =
                data.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() / (hidden_size as f32);

            let rms = (mean + eps).sqrt();

            res.iter_mut()
                .zip(data.iter())
                .zip(weights.iter())
                .for_each(|((r, d), w)| *r = bf16::from_f32(d.to_f32() / rms * w.to_f32()));
        }
    }

    #[test]
    fn rmsnorm() {
        let mock_cfg = crate::test::llama_3_mock_cfg();
        let hidden_size = mock_cfg.hidden_size;
        let eps = mock_cfg.rms_norm_eps;
        let batch_sz = 64;

        let rmsn = RMSNormKernelLauncher::<bf16>::new(hidden_size, eps);

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();

        let kernels = KernelCompiler::new([&rmsn as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();

        let mut temp_hs = rand_vec(hidden_size * batch_sz);
        let hidden_state = rand_vec(hidden_size * batch_sz);
        let weights = rand_vec(hidden_size);

        let temp_hs_tens = TensorView::calloc(s, [batch_sz, hidden_size]).unwrap();
        let hidden_state_tens =
            TensorView::load(s, &hidden_state, [batch_sz, hidden_size]).unwrap();
        let weight_tens = TensorView::load(s, &weights, [hidden_size]).unwrap();

        s.sync().unwrap();

        unsafe {
            rmsn.launch(
                &kernels,
                s,
                &temp_hs_tens,
                &hidden_state_tens,
                &weight_tens,
                batch_sz,
            )
            .unwrap()
        }

        let r = temp_hs_tens.to_page_locked_vec(s).unwrap();

        rmsnorm_ref(&mut temp_hs, &hidden_state, &weights, eps, hidden_size);

        s.sync().unwrap();

        compare_vecs_relative(&r, &temp_hs);
    }
}
