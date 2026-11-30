use infire_model_bundle::ModelConfig;

use crate::arch::KimiK2;
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::GpuDTypeSupport;
use crate::cuda::transforms::kimi_k2_layer::KimiK2LayerBuilder;

impl CudaLoader for KimiK2 {
    type LOADER<C: GpuDTypeSupport> = KimiK2LayerBuilder<C>;

    const TENSOR_PREFIX: &str = "language_model.model";

    fn lm_head_tensor(_cfg: &ModelConfig) -> &str {
        "language_model.lm_head.weight"
    }
}
