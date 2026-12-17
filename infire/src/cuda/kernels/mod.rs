pub mod attention;
pub mod experts;
pub(crate) mod experts_continuation;
pub mod fa3_exact;
#[cfg(test)]
pub mod fa3_fp8;
pub mod gather_embeddings;
pub mod gemv;
pub mod materialize_mla_kv;
pub mod merge_params;
pub mod mla;
pub mod peer_allreduce;
pub mod peer_reduce_rms;
pub(crate) mod qkv_bias;
pub mod rmsnorm;
pub mod rope;
pub mod rope_scatter;
pub mod router;
pub mod sample;
pub mod scatter_key;
pub mod scatter_value;
pub mod shuffle_for_experts;
pub mod silu;
pub mod temperature_tune;
pub mod unshuffle_for_experts;

use std::any::Any;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{LazyLock, Mutex};

use cuda_jit::{
    CubalsLtAlgo, CublasLt, Device, DevicePtr, DeviceRepr, Module, Program, Stream,
    ValidAsZeroBits, compile_program, include_cstr,
};
use infire_model_bundle::DType;

use super::Result;
use crate::TOKENS_PER_PAGE;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

/// (m, n, k) for plain GEMMs; (m, n, k, batch) is appended for the
/// strided-batched variant (plain calls use batch=0).
type CublasHCacheKey = (usize, usize, usize, usize);

static CUBLAS_HCACHE: LazyLock<Mutex<HashMap<CublasHCacheKey, Option<CubalsLtAlgo>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub trait KernelLauncher: Any + Sync + Send {
    fn name(&self) -> &str;

    fn smem(&self) -> Option<usize> {
        None
    }

    fn cluster_size(&self) -> Option<usize> {
        None
    }

    fn prefill_batch(&self) -> Option<usize> {
        None
    }
}

impl Hash for dyn KernelLauncher {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.name().hash(state);
    }
}

impl PartialEq for dyn KernelLauncher {
    fn eq(&self, other: &Self) -> bool {
        self.name() == other.name()
    }
}

impl Eq for dyn KernelLauncher {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PromptParams {
    /// New token to process, if `new_prompt == 1`
    pub token: u32,
    /// New position to process, if `new_prompt == 1`
    pub position: u32,
    // New cache page to assign to this task, -1 if none
    pub page: i32,
    // Sampling params
    pub top_p: f32,
    pub temperature: f32,
    pub top_k: u32,

    pub presence_penalty: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,

    pub rand: f32,
    /// If this is not a new prompt (but a continue prompt), continue the prompt in batch slot with this value
    pub slot: u16,
    /// The cache slot to use
    pub cache_slot: u16,
    pub new_prompt: bool,
    pub skip_sampling: bool,
    pub use_penalties: bool,
    /// Continue row already contains complete host-owned state and must not
    /// consult or increment a predecessor params-table entry.
    pub explicit_host_continuation: bool,
}

unsafe impl DeviceRepr for PromptParams {}
unsafe impl ValidAsZeroBits for PromptParams {}

impl infire_model_bundle::DTypeSupport for PromptParams {
    const DTYPE: DType = DType::Custom;

    const INFIRE_TYPE: &str = "PromptParams";
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PrefillInstruction {
    pub slot: u16,
    pub len: u16,
    pub position: u32,
    pub batch_position: u32,
}

impl PrefillInstruction {
    pub const MAX_LEN: usize = u16::MAX as usize + 1;

    pub fn encode_len(len: usize) -> u16 {
        assert!((1..=Self::MAX_LEN).contains(&len));
        (len - 1) as u16
    }

    pub fn decode_len(self) -> usize {
        self.len as usize + 1
    }
}

unsafe impl DeviceRepr for PrefillInstruction {}
unsafe impl ValidAsZeroBits for PrefillInstruction {}

impl infire_model_bundle::DTypeSupport for PrefillInstruction {
    const DTYPE: DType = DType::Custom;

    const INFIRE_TYPE: &str = "PrefillInstruction";
}

struct KernelInfo {
    name: String,
    smem: Option<usize>,
    cluster_size: Option<usize>,
}

pub struct KernelCompiler {
    kernels: Vec<KernelInfo>,
    program: Option<Program>,
    prefill_batch: usize,
}

impl KernelCompiler {
    pub fn new<'a>(required_kernels: impl IntoIterator<Item = &'a dyn KernelLauncher>) -> Self {
        let mut prefill_batch = None;

        let mut kernels = required_kernels
            .into_iter()
            .map(|k| {
                prefill_batch = prefill_batch.or(k.prefill_batch());

                KernelInfo {
                    name: k.name().to_string(),
                    smem: k.smem(),
                    cluster_size: k.cluster_size(),
                }
            })
            .collect::<Vec<_>>();
        kernels.sort_unstable_by(|a, b| a.name.cmp(&b.name));

        Self {
            kernels,
            program: None,
            prefill_batch: prefill_batch.unwrap_or(1),
        }
    }

    pub fn compile(mut self) -> Result<Self> {
        let program = compile_program(
            include_cstr!("./inference.cu"),
            &[
                ("ptx.cuh", include_cstr!("./ptx.cuh")),
                ("reduce.cuh", include_cstr!("./reduce.cuh")),
                (
                    "experts_continuation.cuh",
                    include_cstr!("./experts_continuation.cuh"),
                ),
                (
                    "tensor_tiles_common.cuh",
                    include_cstr!("./tensor_tiles_common.cuh"),
                ),
                ("barrier.cuh", include_cstr!("./barrier.cuh")),
                ("tma_pipeline.cuh", include_cstr!("./tma_pipeline.cuh")),
                ("fa3_primitives.cuh", include_cstr!("./fa3_primitives.cuh")),
                ("fa3_exact.cuh", include_cstr!("./fa3_exact.cuh")),
                ("mla_decode.cuh", include_cstr!("./mla_decode.cuh")),
                ("peer_allreduce.cuh", include_cstr!("./peer_allreduce.cuh")),
                ("wgmma_acc.cuh", include_cstr!("./wgmma_acc.cuh")),
                (
                    "shared_memory_tile.cuh",
                    include_cstr!("./shared_memory_tile.cuh"),
                ),
            ],
            |b| {
                let b = b.lower_symbols(self.kernels.iter().map(|s| (s.name.as_str(), None)));
                let b = if peer_allreduce::peer_allreduce_enabled() {
                    b.lower_symbols(
                        [
                            "peer_allreduce_k",
                            "peer_allreduce_rms_push_k",
                            "peer_allreduce_rms_push_rows1_4cta_k",
                            "peer_allreduce_rms_push_cluster8_k",
                            "peer_allreduce_rms_2sp_k",
                            "peer_allreduce_rms_k",
                            "copy_bf16_k",
                            "peer_broadcast_k",
                            "peer_gather_k",
                        ]
                        .map(|name| (name, None)),
                    )
                } else {
                    b
                };
                b.define(format!("PAGE_TOKENS={TOKENS_PER_PAGE}"))
            },
        )?;

        self.program = Some(program);

        Ok(self)
    }

    pub fn load_onto_device(&self, device: &Device) -> Result<CudaKernels> {
        let module = device.load_program(self.program.as_ref().expect("call compile first"))?;

        for kernel_info in &self.kernels {
            let kernel = module.get(&kernel_info.name)?;

            if let Some(smem) = kernel_info.smem {
                kernel.set_max_smem(smem)?;
            }

            if let Some(cluster_size) = kernel_info.cluster_size
                && cluster_size > 8
            {
                kernel.set_non_portable_cluster_size(true)?;
            }
        }

        Ok(CudaKernels {
            module,
            cublaslt: CublasLt::new()?,
            prefill_batch: self.prefill_batch,
        })
    }
}

pub struct CudaKernels {
    module: Module,
    cublaslt: CublasLt,

    prefill_batch: usize,
}

impl CudaKernels {
    fn do_matmul<C: GpuDTypeSupport>(
        &self,
        r: &TensorView<C>,
        a: &TensorView<C>,
        b: &TensorView<C>,
        batch_sz: usize,
        stream: &Stream,
        add: bool,
    ) -> Result<()> {
        let k = a.shape()[1];
        let n = b.shape()[0];
        assert_eq!(b.shape()[1], k);

        let a_ld = a.stride()[0];
        let b_ld = b.stride()[0];
        let c_ld = r.stride()[0];

        // Decode-sized batches: the dense GEMV beats cuBLASLt's nvjet kernels
        // by 2-11x at the small-N/tall-skinny shapes (measured: router
        // 384x7168 3.7us vs 42us, q_b 1536x1536 4.3 vs 8.6, qkv_down
        // 2112x7168 8.6 vs 14.0). Large-N shapes (o_proj, lm_head) stay on
        // cuBLASLt, which is at the roofline there.
        if !add
            && batch_sz > 0
            && batch_sz <= 2
            && n <= 3072
            && k.is_multiple_of(8)
            && a_ld.is_multiple_of(8)
            && c_ld.is_multiple_of(8)
            && b_ld == k
        {
            return unsafe {
                crate::cuda::kernels::gemv::GemvDecodeKernelLauncher::new()
                    .launch(self, stream, r, a, b, batch_sz)
            };
        }

        let matmul = unsafe {
            self.cublaslt.matmul::<C, C>(
                r.device_ptr(),
                1.0,
                a.device_ptr(),
                b.device_ptr(),
                batch_sz,
                n,
                k,
                Some(a_ld),
                Some(b_ld),
                Some(c_ld),
                add,
            )
        };

        let key = (batch_sz, n, k, 0);

        let algo = {
            let mut cache = CUBLAS_HCACHE.lock().unwrap();
            if let Some(algo) = cache.get(&key).copied() {
                algo
            } else {
                let algo = matmul.hueristic()?;
                *cache.entry(key).or_insert(algo)
            }
        };

        Ok(matmul.call_in(algo.as_ref(), stream)?)
    }

    pub fn matmul_add<C: GpuDTypeSupport>(
        &self,
        r: &TensorView<C>,
        a: &TensorView<C>,
        b: &TensorView<C>,
        batch_sz: usize,
        stream: &Stream,
    ) -> Result<()> {
        self.do_matmul(r, a, b, batch_sz, stream, true)
    }

    pub fn matmul<C: GpuDTypeSupport>(
        &self,
        r: &TensorView<C>,
        a: &TensorView<C>,
        b: &TensorView<C>,
        batch_sz: usize,
        stream: &Stream,
    ) -> Result<()> {
        self.do_matmul(r, a, b, batch_sz, stream, false)
    }

    /// Strided-batched dense GEMM via cuBLASLt: `batch` independent
    /// `C_b = A_b @ B_b^T` products ([m,k]x[n,k]->[m,n] per batch), with base
    /// pointers advancing by `stride_*` elements per batch. Used for the MLA
    /// absorb projections (per-head W_UK/W_UV batched over the rank's heads).
    /// No accumulate, no GEMV dispatch. Determinism: same ReductionSchemeNone
    /// heuristic discipline as `do_matmul` (cache keyed on the full shape).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_batched<C: GpuDTypeSupport>(
        &self,
        r: &TensorView<C>,
        a: &TensorView<C>,
        b: &TensorView<C>,
        batch_sz: usize,
        batch: usize,
        stride_a: usize,
        stride_b: usize,
        stride_c: usize,
        stream: &Stream,
    ) -> Result<()> {
        // b is [batch, n, k] (row-major per batch), a is [m, .., k] with its
        // own leading stride, r is [m, .., n] likewise.
        let n = b.shape()[1];
        let k = b.shape()[2];
        let a_ld = a.stride()[0];
        let b_ld = b.stride()[1];
        let c_ld = r.stride()[0];

        let matmul = self.cublaslt.matmul_batched::<C, C>(
            r.device_ptr(),
            1.0,
            a.device_ptr(),
            b.device_ptr(),
            batch_sz,
            n,
            k,
            Some(a_ld),
            Some(b_ld),
            Some(c_ld),
            batch,
            stride_a,
            stride_b,
            stride_c,
        );

        let key = (batch_sz, n, k, batch);
        let algo = {
            let mut cache = CUBLAS_HCACHE.lock().unwrap();
            if let Some(algo) = cache.get(&key).copied() {
                algo
            } else {
                let algo = matmul.hueristic()?;
                *cache.entry(key).or_insert(algo)
            }
        };

        Ok(matmul.call_in(algo.as_ref(), stream)?)
    }

    pub fn prefill_batch(&self) -> usize {
        self.prefill_batch
    }
}

impl AsRef<Module> for CudaKernels {
    fn as_ref(&self) -> &Module {
        &self.module
    }
}

#[cfg(test)]
pub mod test {
    use cuda_jit::{Device, Module, include_cstr};
    use half::bf16;
    use rand::distr::{Distribution, Uniform};

    use super::*;

    pub fn rand_vec(size: usize) -> Vec<bf16> {
        let rng = &mut rand::rng();
        let distribution = Uniform::<f32>::new(-8.5, 8.5).unwrap();

        Vec::from_iter(
            std::iter::repeat_with(|| bf16::from_f32(distribution.sample(rng))).take(size),
        )
    }

    pub fn load_inference_module(func: String, alias: &str, device: &Device) -> Module {
        let program = compile_program(
            include_cstr!("./inference.cu"),
            &[
                ("ptx.cuh", include_cstr!("./ptx.cuh")),
                ("reduce.cuh", include_cstr!("./reduce.cuh")),
                (
                    "experts_continuation.cuh",
                    include_cstr!("./experts_continuation.cuh"),
                ),
                (
                    "tensor_tiles_common.cuh",
                    include_cstr!("./tensor_tiles_common.cuh"),
                ),
                ("barrier.cuh", include_cstr!("./barrier.cuh")),
                ("tma_pipeline.cuh", include_cstr!("./tma_pipeline.cuh")),
                ("fa3_primitives.cuh", include_cstr!("./fa3_primitives.cuh")),
                ("fa3_exact.cuh", include_cstr!("./fa3_exact.cuh")),
                ("mla_decode.cuh", include_cstr!("./mla_decode.cuh")),
                ("peer_allreduce.cuh", include_cstr!("./peer_allreduce.cuh")),
                ("wgmma_acc.cuh", include_cstr!("./wgmma_acc.cuh")),
                (
                    "shared_memory_tile.cuh",
                    include_cstr!("./shared_memory_tile.cuh"),
                ),
            ],
            |b| b.lower_symbol(func, alias),
        )
        .unwrap();

        device.load_program(&program).unwrap()
    }
}
