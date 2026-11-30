use infire_model_bundle::ModelConfig;

use crate::arch::LLama4;
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::GpuDTypeSupport;
use crate::cuda::transforms::llama4_layer::Llama4LayerBuilder;

impl CudaLoader for LLama4 {
    type LOADER<C: GpuDTypeSupport> = Llama4LayerBuilder<C>;

    const TENSOR_PREFIX: &str = "language_model.model";

    fn lm_head_tensor(_cfg: &ModelConfig) -> &str {
        "language_model.lm_head.weight"
    }
}
