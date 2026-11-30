use infire_model_bundle::ModelConfig;

use crate::arch::LLama3;
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::GpuDTypeSupport;
use crate::cuda::transforms::llama3_layer::LLama3LayerBuilder;

impl CudaLoader for LLama3 {
    type LOADER<C: GpuDTypeSupport> = LLama3LayerBuilder<C>;

    const TENSOR_PREFIX: &str = "model";

    fn lm_head_tensor(cfg: &ModelConfig) -> &str {
        if cfg.tie_word_embeddings() {
            "embed_tokens.weight"
        } else {
            "lm_head.weight"
        }
    }
}
