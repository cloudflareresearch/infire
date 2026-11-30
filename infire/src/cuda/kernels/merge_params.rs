use cuda_jit::{Stream, gpu};

use crate::cuda::kernels::{CudaKernels, KernelLauncher, PromptParams};
use crate::cuda::tensor::TensorView;
use crate::{Result, TOKENS_PER_PAGE};

pub struct MergeParamsKernelLauncher {
    kernel_name: String,
}

pub struct MergeParamsPrefillKernelLauncher {
    kernel_name: String,
}

impl MergeParamsKernelLauncher {
    pub fn new(max_position_embeddings: usize) -> Self {
        let alloc_map_size = max_position_embeddings.div_ceil(TOKENS_PER_PAGE);

        let kernel_name = format!("merge_params<{alloc_map_size}>");

        Self { kernel_name }
    }

    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        params: &TensorView<PromptParams>,
        params_prev: &TensorView<PromptParams>,
        params_in: &TensorView<PromptParams>,
        alloc_map: &TensorView<u32>,
        batch_sz: usize,
        relay_tokens: bool,
    ) -> Result<()> {
        let relay = relay_tokens as u32;
        gpu!(
            kernels,
            self.name(),
            args:(
                params,
                params_prev,
                params_in,
                alloc_map,
                &batch_sz,
                &alloc_map.shape()[0],
                &relay
            )
        )
        .grid_x(self.grid_x(batch_sz))
        .block_x(self.block_x(batch_sz))
        .cluster_x(self.grid_x(batch_sz))
        .call_in(stream)?;

        Ok(())
    }

    fn block_x(&self, batch_sz: usize) -> usize {
        batch_sz.div_ceil(self.grid_x(batch_sz))
    }

    fn grid_x(&self, batch_sz: usize) -> usize {
        batch_sz.div_ceil(1024)
    }
}

impl MergeParamsPrefillKernelLauncher {
    pub fn new(max_position_embeddings: usize) -> Self {
        let alloc_map_size = max_position_embeddings.div_ceil(TOKENS_PER_PAGE);

        let kernel_name = format!("merge_params_prefill<{alloc_map_size}>");

        Self { kernel_name }
    }

    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        params: &TensorView<PromptParams>,
        params_in: &TensorView<PromptParams>,
        alloc_map: &TensorView<u32>,
        batch_sz: usize,
    ) -> Result<()> {
        gpu!(
            kernels,
            self.name(),
            args:(
                params,
                params_in,
                alloc_map,
                &batch_sz,
                &alloc_map.shape()[0]
            )
        )
        .grid_x(batch_sz.div_ceil(1024))
        .block_x(1024)
        .call_in(stream)?;

        Ok(())
    }
}

impl KernelLauncher for MergeParamsKernelLauncher {
    fn name(&self) -> &str {
        &self.kernel_name
    }

    // The launch makes the whole grid one cluster (`cluster_x = grid_x =
    // ceil(batch/1024)`) so the cluster-wide `group.sync()` covers every row.
    // At batch 16384 that cluster is 16 blocks, above the portable max of 8, so
    // the non-portable cluster-size attribute must be enabled. (16 blocks *
    // 1024 threads = 16384 is the hard ceiling for this scheme; larger chunks
    // would need a barrier-free redesign.)
    fn cluster_size(&self) -> Option<usize> {
        Some(16)
    }
}

impl KernelLauncher for MergeParamsPrefillKernelLauncher {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

#[cfg(test)]
mod test {
    use cuda_jit::Device;

    use super::MergeParamsKernelLauncher;
    use crate::TOKENS_PER_PAGE;
    use crate::cuda::kernels::{KernelCompiler, KernelLauncher, PromptParams};
    use crate::cuda::tensor::TensorView;

    fn assert_params_eq(actual: PromptParams, expected: PromptParams, label: &str) {
        assert_eq!(actual.token, expected.token, "{label}: token");
        assert_eq!(actual.position, expected.position, "{label}: position");
        assert_eq!(actual.page, expected.page, "{label}: page");
        assert_eq!(
            actual.top_p.to_bits(),
            expected.top_p.to_bits(),
            "{label}: top_p"
        );
        assert_eq!(
            actual.temperature.to_bits(),
            expected.temperature.to_bits(),
            "{label}: temperature"
        );
        assert_eq!(actual.top_k, expected.top_k, "{label}: top_k");
        assert_eq!(
            actual.presence_penalty.to_bits(),
            expected.presence_penalty.to_bits(),
            "{label}: presence_penalty"
        );
        assert_eq!(
            actual.repetition_penalty.to_bits(),
            expected.repetition_penalty.to_bits(),
            "{label}: repetition_penalty"
        );
        assert_eq!(
            actual.frequency_penalty.to_bits(),
            expected.frequency_penalty.to_bits(),
            "{label}: frequency_penalty"
        );
        assert_eq!(
            actual.rand.to_bits(),
            expected.rand.to_bits(),
            "{label}: rand"
        );
        assert_eq!(actual.slot, expected.slot, "{label}: slot");
        assert_eq!(
            actual.cache_slot, expected.cache_slot,
            "{label}: cache_slot"
        );
        assert_eq!(
            actual.new_prompt, expected.new_prompt,
            "{label}: new_prompt"
        );
        assert_eq!(
            actual.skip_sampling, expected.skip_sampling,
            "{label}: skip_sampling"
        );
        assert_eq!(
            actual.use_penalties, expected.use_penalties,
            "{label}: use_penalties"
        );
        assert_eq!(
            actual.explicit_host_continuation, expected.explicit_host_continuation,
            "{label}: explicit_host_continuation"
        );
    }

    #[test]
    fn explicit_host_rows_preserve_full_state_while_pp1_rows_chain() {
        const MAX_POSITION: usize = 4 * TOKENS_PER_PAGE;
        const TASKS: usize = 4;
        let device = Device::get(0).unwrap();
        let stream = device.new_stream().unwrap();
        let merge = MergeParamsKernelLauncher::new(MAX_POSITION);
        let kernels = KernelCompiler::new([&merge as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&device)
            .unwrap();

        let pp1_source = PromptParams {
            token: 111,
            position: 5,
            page: -4,
            top_p: 0.91,
            temperature: 0.42,
            top_k: 17,
            presence_penalty: 0.3,
            repetition_penalty: 1.2,
            frequency_penalty: 0.7,
            rand: 0.1,
            slot: 9,
            cache_slot: 1,
            new_prompt: false,
            skip_sampling: false,
            use_penalties: true,
            explicit_host_continuation: false,
        };
        let params_prev =
            TensorView::load(&stream, &[pp1_source, PromptParams::default()], [2]).unwrap();

        let explicit = PromptParams {
            token: 987,
            position: TOKENS_PER_PAGE as u32,
            page: 9,
            top_p: 0.73,
            temperature: 1.25,
            top_k: 23,
            presence_penalty: 0.4,
            repetition_penalty: 1.3,
            frequency_penalty: 0.8,
            rand: 0.66,
            slot: 1,
            cache_slot: 3,
            new_prompt: false,
            skip_sampling: false,
            use_penalties: true,
            explicit_host_continuation: true,
        };
        let pp1_incoming = PromptParams {
            token: 444,
            position: 200,
            page: 7,
            rand: 0.77,
            slot: 0,
            new_prompt: false,
            explicit_host_continuation: false,
            ..Default::default()
        };
        let params_in = TensorView::load(&stream, &[explicit, pp1_incoming], [2]).unwrap();
        let params = TensorView::<PromptParams>::calloc(&stream, [2]).unwrap();
        let alloc_map = TensorView::<u32>::calloc(&stream, [TASKS, 4]).unwrap();

        unsafe {
            merge
                .launch(
                    &kernels,
                    &stream,
                    &params,
                    &params_prev,
                    &params_in,
                    &alloc_map,
                    2,
                    false,
                )
                .unwrap();
        }
        stream.sync().unwrap();

        let merged = params.to_page_locked_vec(&stream).unwrap();
        assert_params_eq(merged[0], explicit, "explicit row");
        let mut expected_pp1 = pp1_source;
        expected_pp1.position += 1;
        expected_pp1.rand = pp1_incoming.rand;
        assert_params_eq(merged[1], expected_pp1, "PP1 chained row");

        let alloc_map = alloc_map.to_page_locked_vec(&stream).unwrap();
        assert_eq!(alloc_map[3 * 4 + 1], 9, "explicit page mapping");
        assert_eq!(alloc_map[4], 7, "PP1 page mapping");
    }
}
