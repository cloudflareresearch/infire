use infire_model_bundle::ModelConfig;

use crate::arch::Qwen2;
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::GpuDTypeSupport;
use crate::cuda::transforms::llama3_layer::LLama3LayerBuilder;

impl CudaLoader for Qwen2 {
    type LOADER<C: GpuDTypeSupport> = LLama3LayerBuilder<C>;

    const TENSOR_PREFIX: &str = "model";

    fn lm_head_tensor(cfg: &ModelConfig) -> &str {
        if cfg.tie_word_embeddings() {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn qwen2_output_weights_follow_embedding_tying() {
        let mut cfg = crate::test::llama_3_mock_cfg();
        cfg.model_type = infire_model_bundle::ModelType::Qwen2;
        cfg.llama3_specific.as_mut().unwrap().tie_word_embeddings = true;
        assert_eq!(Qwen2::lm_head_tensor(&cfg), "model.embed_tokens.weight");
        cfg.llama3_specific.as_mut().unwrap().tie_word_embeddings = false;
        assert_eq!(Qwen2::lm_head_tensor(&cfg), "lm_head.weight");
    }
}
