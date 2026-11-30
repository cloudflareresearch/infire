use std::marker::PhantomData;

use cuda_jit::{Stream, gpu};

use crate::Result;
use crate::cuda::kernels::{CudaKernels, KernelLauncher, PromptParams};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

#[derive(Clone)]
pub struct RopeKernelLauncher<T> {
    hidden_size: usize,
    head_dim: usize,
    rms_norm_eps: f32,

    kernel_name: String,

    _d: PhantomData<T>,
}

#[derive(Clone, Copy, PartialEq)]
pub enum RopeStyle {
    None,
    Regular,
    Neox,
}

#[derive(Clone, Copy, PartialEq)]
pub enum KqNormStyle {
    None,
    WithRmsNormEps(f32),
}

impl<T> RopeKernelLauncher<T> {
    pub fn new(
        hidden_size: usize,
        head_dim: usize,
        style: RopeStyle,
        kq_norm: KqNormStyle,
    ) -> Self {
        match style {
            RopeStyle::None => unimplemented!(),
            RopeStyle::Regular | RopeStyle::Neox => {}
        };

        let (kq_norm, rms_norm_eps) = match kq_norm {
            KqNormStyle::None => ("false", 0f32),
            KqNormStyle::WithRmsNormEps(eps) => ("true", eps),
        };

        let kernel_name = format!("rope<{head_dim},{hidden_size},{kq_norm}>");

        Self {
            hidden_size,
            head_dim,

            rms_norm_eps,

            kernel_name,
            _d: PhantomData,
        }
    }

    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        v: &TensorView<T>,
        freq: &TensorView<f32>,
        params: &TensorView<PromptParams>,
        batch_sz: usize,
    ) -> Result<()>
    where
        T: GpuDTypeSupport,
    {
        assert_eq!(v.shape()[1], self.hidden_size);
        assert_eq!(freq.shape()[0], self.head_dim / 2);

        let state_stride = v.stride()[0];

        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                v,
                freq,
                params,
                &self.rms_norm_eps,
                &state_stride
            )
        )
        .grid_x(self.grid_x())
        .grid_y(batch_sz)
        .block_x(self.block_x())
        .call_in(stream)?;

        Ok(())
    }

    fn block_x(&self) -> usize {
        self.hidden_size.div_ceil(2).min(1024)
    }

    fn grid_x(&self) -> usize {
        1
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for RopeKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

/// In-place partial RoPE over the first `rotary_dim` lanes of each head of a
/// `[batch, num_heads, head_dim]` tensor. Used by Kimi-K2 MLA to rotate the
/// query `q_pe` slice (one rope block per attention head) and the shared key
/// `k_pe` (viewed as a single broadcast head).
#[derive(Clone)]
pub struct RopeInPlaceKernelLauncher<T> {
    kernel_name: String,
    _d: PhantomData<T>,
}

impl<T: GpuDTypeSupport> RopeInPlaceKernelLauncher<T> {
    pub fn new(rotary_dim: usize) -> Self {
        let kernel_name = format!("rope_inplace<{rotary_dim}>");

        Self {
            kernel_name,
            _d: PhantomData,
        }
    }

    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        state: &TensorView<T>,
        inv_freq: &TensorView<f32>,
        params: &TensorView<PromptParams>,
        batch_sz: usize,
    ) -> Result<()> {
        assert_eq!(
            state.shape().dim(),
            3,
            "rope_inplace state must be viewed as [batch_sz, heads, head_dim]"
        );

        let (num_heads, head_stride) = (state.shape()[1], state.stride()[1]);
        let batch_stride = state.stride()[0];

        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                state,
                inv_freq,
                params,
                &num_heads,
                &head_stride,
                &batch_stride
            )
        )
        .grid_x(batch_sz)
        .block_x((num_heads * 32).min(1024))
        .call_in(stream)?;

        Ok(())
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for RopeInPlaceKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

#[cfg(test)]
mod test {
    use cuda_jit::test_utils::compare_vecs_relative;
    use half::bf16;
    use rand::Rng;

    use super::*;
    use crate::cuda::context::CudaContext;
    use crate::cuda::kernels::KernelCompiler;
    use crate::cuda::kernels::test::rand_vec;

    fn rope_ref(
        state: &mut [bf16],
        params: &[PromptParams],
        freqs: &[f32],
        hidden_size: usize,
        dim_size: usize,
    ) {
        for (data, param) in state.chunks_mut(hidden_size).zip(params) {
            for c in data.chunks_mut(dim_size) {
                for i in 0..dim_size / 2 {
                    let val = freqs[i] * param.position as f32;

                    let sin = val.sin();
                    let cos = val.cos();

                    let c0 = c[2 * i];
                    let c1 = c[2 * i + 1];
                    c[2 * i] = bf16::from_f32(c0.to_f32() * cos - c1.to_f32() * sin);
                    c[2 * i + 1] = bf16::from_f32(c0.to_f32() * sin + c1.to_f32() * cos);
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn rope() {
        let mock_cfg = crate::test::llama_3_mock_cfg();
        let hidden_size = mock_cfg.hidden_size;
        let head_dim = mock_cfg.head_dim();
        let max_pos = mock_cfg.max_position_embeddings;
        let batch_sz = 64;

        let rope = RopeKernelLauncher::<bf16>::new(
            hidden_size,
            head_dim,
            RopeStyle::Regular,
            KqNormStyle::None,
        );

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();

        let kernels = KernelCompiler::new([&rope as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();

        let mut state = rand_vec(hidden_size * batch_sz);
        let rope_freqs = crate::rope::compute_rope_factors(&mock_cfg);

        let rand_params = || PromptParams {
            position: rand::rng().random_range(0..max_pos.min(2048)) as u32,
            ..Default::default()
        };

        let params = Vec::from_iter(std::iter::repeat_with(rand_params).take(batch_sz));

        let state_tens = TensorView::load(s, &state, [batch_sz, hidden_size]).unwrap();
        let rope_freqs_tens = TensorView::load(s, &rope_freqs, [head_dim / 2]).unwrap();
        let params_tens = TensorView::load(s, &params, [batch_sz]).unwrap();

        s.sync().unwrap();

        rope_ref(&mut state, &params, &rope_freqs, hidden_size, head_dim);

        unsafe {
            rope.launch(
                &kernels,
                s,
                &state_tens,
                &rope_freqs_tens,
                &params_tens,
                batch_sz,
            )
            .unwrap()
        }

        let r = state_tens.to_page_locked_vec(s).unwrap();

        s.sync().unwrap();

        compare_vecs_relative(&r, &state);
    }
}
