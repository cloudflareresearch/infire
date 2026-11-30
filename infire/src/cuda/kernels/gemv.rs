//! Dense bf16 decode GEMV (`gemv_decode_bf16`): out[row, o] = in[row, :] .
//! weight[o, :], f32 accumulation. cuBLASLt's m=1 nvjet kernels sit 2-8x off
//! the memory roofline at the decode projections' tall/skinny shapes
//! (measured: the 384x7168 router GEMV at 12.6us vs a 1.6us bandwidth floor,
//! 1536x1536 q_b at 7.1 vs 1.3); this one-block-per-output kernel covers
//! those (same shape the int4 decode GEMVs already prove at the roofline).

use std::marker::PhantomData;

use cuda_jit::{Stream, gpu};

use crate::Result;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

#[derive(Clone)]
pub struct GemvDecodeKernelLauncher {
    _d: PhantomData<()>,
}

impl GemvDecodeKernelLauncher {
    pub fn new() -> Self {
        Self { _d: PhantomData }
    }

    /// out[rows, n] = in[rows, k] @ weight[n, k]^T. `k` must be a multiple
    /// of 8 (every row base stays 16-byte aligned for the uint4 path).
    pub unsafe fn launch<T: GpuDTypeSupport>(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        out: &TensorView<T>,
        input: &TensorView<T>,
        weight: &TensorView<T>,
        rows: usize,
    ) -> Result<()> {
        let n = weight.shape()[0];
        let k = weight.shape()[1];
        assert_eq!(
            weight.stride()[0],
            k,
            "gemv_decode_bf16 weight must be contiguous"
        );
        assert!(
            k.is_multiple_of(8),
            "gemv_decode_bf16 k must be a multiple of 8"
        );
        assert_eq!(input.shape()[1], k);
        assert_eq!(out.shape()[1], n);
        assert!(input.shape()[0] >= rows && out.shape()[0] >= rows);

        let out_stride = out.stride()[0];
        let in_stride = input.stride()[0];

        let gpu_call = gpu!(
            kernels,
            "gemv_decode_bf16",
            args:(out, &out_stride, input, &in_stride, weight, &n, &k)
        );
        // Outputs on grid_x (max 2^31-1), rows on grid_y (65535 cap is plenty:
        // the decode GEMV path is only used below the peer row cap).
        // Adaptive block width: the kernel splits k/8 vector loads across 8
        // warps, so at short k (o_proj k=512, q_b k=1536) a 256-thread block
        // leaves most warps with zero work. Size the block to the kvec count
        // instead (still warp-aligned; the kernel strides safely when
        // threads < kvec).
        let kvec = k / 8;
        let block_x = kvec.clamp(32, 256).next_multiple_of(32);
        gpu_call
            .grid_x(n)
            .grid_y(rows)
            .block_x(block_x)
            .call_in(stream)?;

        Ok(())
    }
}

impl KernelLauncher for GemvDecodeKernelLauncher {
    fn name(&self) -> &str {
        "gemv_decode_bf16"
    }
}

#[cfg(test)]
mod test {
    use cuda_jit::test_utils::compare_vecs_relative;
    use half::bf16;
    use rand::distr::{Distribution, Uniform};

    use super::*;
    use crate::cuda::context::CudaContext;
    use crate::cuda::kernels::KernelCompiler;

    /// GEMV vs cuBLASLt at the decode projection shapes, several row counts.
    #[test]
    fn gemv_decode_matches_cublas() {
        let ctx = CudaContext::new(0).unwrap();
        let gemv = GemvDecodeKernelLauncher::new();
        let kernels = KernelCompiler::new(vec![&gemv as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        let s = ctx.main_stream();

        let rng = &mut rand::rng();
        let dist = Uniform::<f32>::new(-0.5, 0.5).unwrap();
        for (n, k) in [
            (384usize, 7168usize),
            (1536, 1536),
            (2112, 7168),
            (7168, 1024),
        ] {
            for rows in [1usize, 4, 8] {
                let w: Vec<bf16> = (0..n * k)
                    .map(|_| bf16::from_f32(dist.sample(rng)))
                    .collect();
                let x: Vec<bf16> = (0..rows * k)
                    .map(|_| bf16::from_f32(dist.sample(rng)))
                    .collect();
                let w_t = TensorView::load(s, &w, [n, k]).unwrap();
                let x_t = TensorView::load(s, &x, [rows, k]).unwrap();
                let out_gemv = TensorView::<bf16>::calloc(s, [rows, n]).unwrap();
                let out_blas = TensorView::<bf16>::calloc(s, [rows, n]).unwrap();

                unsafe {
                    gemv.launch(&kernels, s, &out_gemv, &x_t, &w_t, rows)
                        .unwrap();
                }
                kernels.matmul(&out_blas, &x_t, &w_t, rows, s).unwrap();

                let a = out_gemv.to_page_locked_vec(s).unwrap();
                let b = out_blas.to_page_locked_vec(s).unwrap();
                s.sync().unwrap();
                compare_vecs_relative(&a, &b);
            }
        }
    }
}
