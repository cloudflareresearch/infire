mod cublaslt;
mod device;
mod event;
mod function;
mod graph;
mod kernel_module;
mod mem;
mod module;
mod nccl;
mod program;
mod stream;
mod tensor_map;

pub use cublaslt::{CubalsLtAlgo, CublasLt, CublasLtDType, CublasLtMatmul, CublasLtTranspose};
use cudarc::cublaslt::result::CublasError;
use cudarc::driver::DriverError;
pub use cudarc::driver::sys::CUtensorMapDataType;
pub use cudarc::driver::{DeviceRepr, ValidAsZeroBits, profiler_start, profiler_stop};
use cudarc::nccl::result::NcclError;
use cudarc::nvrtc::result::NvrtcError;
pub use device::Device;
pub use event::Event;
pub use function::Function;
pub use graph::{CapturedGraph, ExecutableGraph, GraphCapture};
pub use kernel_module::{KernelCall, compile_program, gpu, include_cstr};
pub use mem::{
    Access, AsKernelParam, CudaManagedAlloc, CudaPageLockedAlloc, CudaPageLockedBox,
    CudaPageLockedVec, DevBox, DevSlice, DevicePtr, MappedBox, MulticastArena, PageLockGuard,
    zeroed_slice,
};
pub use module::Module;
pub use nccl::{NcclComm, NcclDType};
pub use program::{NvrtcArch, ProgBuilder, Program};
pub use stream::{BoxLike, Stream};
pub use tensor_map::{TensorMap, TensorMapSwizzle, TensorMapType};
use thiserror::Error;

pub type NvtxRange = nvtx::RangeGuard;

pub fn nvtx_range(args: std::fmt::Arguments<'_>) -> NvtxRange {
    nvtx::range!("{}", args)
}

pub type Result<T> = std::result::Result<T, CudaJitError>;

pub trait CudaSupported: DeviceRepr + ValidAsZeroBits {}

impl<T: DeviceRepr + ValidAsZeroBits> CudaSupported for T {}

#[derive(Error, Debug)]
pub enum CudaJitError {
    #[error("Cuda driver error {0:?}")]
    DriverError(DriverError),
    #[error("NVRTC error {0:?}; {1}")]
    CompilationError(NvrtcError, String),
    #[error("no such kernel is source code: {0}")]
    KernelMissing(String),
    #[error("Cublaslt error {0:?}")]
    CublasLtError(CublasError),
    #[error("NCCL error {0:?}")]
    NcclError(String),
}

impl From<NvrtcError> for CudaJitError {
    #[track_caller]
    fn from(value: NvrtcError) -> Self {
        CudaJitError::CompilationError(value, String::new())
    }
}

impl From<DriverError> for CudaJitError {
    #[track_caller]
    fn from(value: DriverError) -> Self {
        CudaJitError::DriverError(value)
    }
}

impl From<CublasError> for CudaJitError {
    #[track_caller]
    fn from(value: CublasError) -> Self {
        CudaJitError::CublasLtError(value)
    }
}

impl From<NcclError> for CudaJitError {
    #[track_caller]
    fn from(value: NcclError) -> Self {
        let err_string = unsafe { cudarc::nccl::sys::ncclGetErrorString(value.0) };
        let err_string = unsafe { std::ffi::CStr::from_ptr(err_string) };
        let err_string = err_string.to_string_lossy();

        CudaJitError::NcclError(err_string.into_owned())
    }
}

#[cfg(feature = "test_utils")]
pub mod test_utils {
    use half::bf16;

    #[track_caller]
    pub fn compare_vecs_relative(expected: &[bf16], actual: &[bf16]) {
        compare_vecs_relative_tol(expected, actual, 0.06, 0.002);
    }

    /// Like [`compare_vecs_relative`] but with explicit relative/absolute
    /// tolerances. An element passes if its relative error is within `rel_tol`
    /// OR its absolute error is below `abs_tol`. Kernels that accumulate in a
    /// different order than the reference (e.g. WGMMA tiling vs. a sequential
    /// CPU loop) produce small-magnitude outputs with irreducible bf16
    /// rounding noise; those need a looser `abs_tol` than the default while
    /// still catching real (>10%) logic errors.
    #[track_caller]
    pub fn compare_vecs_relative_tol(
        expected: &[bf16],
        actual: &[bf16],
        rel_tol: f32,
        abs_tol: f32,
    ) {
        assert_eq!(expected.len(), actual.len());

        actual
            .iter()
            .zip(expected.iter())
            .enumerate()
            .for_each(|(e, (c, r))| {
                let delta = (c.to_f32() - r.to_f32()).abs();

                assert!(
                    ((delta / c.to_f32()).abs() <= rel_tol || delta < abs_tol),
                    "Difference at element: {e}: {c} - {r} = {delta}"
                );
            });
    }
}
