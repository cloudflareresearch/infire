use std::marker::PhantomData;

use cuda_jit::{Stream, gpu};

use crate::Result;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

#[derive(Clone)]
pub struct SiluKernelLauncher<T> {
    intermediate_size: usize,

    kernel_name: String,

    _d: PhantomData<T>,
}

impl<T: GpuDTypeSupport> SiluKernelLauncher<T> {
    pub fn new(intermediate_size: usize) -> Self {
        let kernel_name = format!("silu<{intermediate_size}>");

        Self {
            intermediate_size,
            kernel_name,
            _d: PhantomData,
        }
    }

    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        gate: &TensorView<T>,
        up: &TensorView<T>,
        batch_sz: usize,
    ) -> Result<()> {
        assert_eq!(gate.shape()[1], self.intermediate_size);
        assert_eq!(up.shape()[1], self.intermediate_size);
        assert!(gate.shape()[0] >= batch_sz);
        assert!(up.shape()[0] >= batch_sz);

        let gate_stride = gate.stride()[0];
        let up_stride = up.stride()[0];

        // The kernel always takes the 128-bit (uint4 = 8 bf16) path, which
        // requires every row base to stay 16-byte aligned.
        assert_eq!(
            gate_stride % 8,
            0,
            "silu gate row stride must be a multiple of 8"
        );
        assert_eq!(
            up_stride % 8,
            0,
            "silu up row stride must be a multiple of 8"
        );

        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                gate,
                &gate_stride,
                up,
                &up_stride
            )
        )
        // Rows on `grid_x` (max 2^31-1): the routed-row count (batch * top_k)
        // can exceed the 65535 `grid_y` limit. Column tiles ride on `grid_y`.
        .grid_x(batch_sz)
        .grid_y(self.col_tiles())
        .block_x(self.block_x())
        .call_in(stream)?;

        Ok(())
    }

    // 256 threads/block: maps exactly to the uint4 count (intermediate/8) for
    // the intermediate=2048 expert activation, giving one 128-bit element per
    // thread and a single block per row (~2.8 TB/s, ~85% of peak at batch=8192).
    fn block_x(&self) -> usize {
        256
    }

    // Cover one element per thread for the work unit the kernel uses: uint4
    // (8 bf16) when the intermediate dim is a multiple of 8, else bf16x2.
    fn col_tiles(&self) -> usize {
        let work = if self.intermediate_size.is_multiple_of(8) {
            self.intermediate_size / 8
        } else {
            self.intermediate_size.div_ceil(2)
        };
        work.div_ceil(self.block_x())
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for SiluKernelLauncher<T> {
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
    use crate::cuda::kernels::test::rand_vec;

    fn silu_one(v: bf16) -> bf16 {
        let x = v.to_f32();
        bf16::from_f32(x / (1.0 + (-x).exp()))
    }

    fn silu_ref(gate: &mut [bf16], up: &[bf16]) {
        gate.iter_mut()
            .zip(up.iter())
            .for_each(|(g, u)| *g = silu_one(*g) * *u);
    }

    #[test]
    fn silu() {
        let mock_cfg = crate::test::llama_3_mock_cfg();
        let intermediate_size = mock_cfg.intermediate_size;
        let batch_sz = 64;

        let silu = SiluKernelLauncher::<bf16>::new(intermediate_size);

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();

        let kernels = KernelCompiler::new([&silu as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();

        let mut gate = rand_vec(intermediate_size * batch_sz);
        let up = rand_vec(intermediate_size * batch_sz);

        let gate_tens = TensorView::load(s, &gate, [batch_sz, intermediate_size]).unwrap();
        let up_tens = TensorView::load(s, &up, [batch_sz, intermediate_size]).unwrap();

        s.sync().unwrap();

        unsafe {
            silu.launch(&kernels, s, &gate_tens, &up_tens, batch_sz)
                .unwrap()
        }

        let r = gate_tens.to_page_locked_vec(s).unwrap();

        silu_ref(&mut gate, &up);

        s.sync().unwrap();

        assert_eq!(&r[..], &gate[..]);
    }
}
