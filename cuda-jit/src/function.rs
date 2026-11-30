use std::ffi::{CStr, c_void};
use std::mem::MaybeUninit;
use std::rc::Rc;

use cudarc::driver::result::function::set_function_attribute;
use cudarc::driver::sys::{self, CUfunction};

use super::Stream;
use crate::Result;
use crate::module::ModuleInner;

#[derive(Debug)]
pub struct FunctionAttributes {
    /// The maximum number of threads per block, beyond which a launch of the function would fail.
    /// This number depends on both the function and the device on which the function is currently loaded.
    pub max_threads_per_block: usize,
    /// The size in bytes of statically-allocated shared memory per block required by this function.
    /// This does not include dynamically-allocated shared memory requested by the user at runtime.
    pub shared_size: usize,
    /// The number of registers used by each thread of this function.
    pub num_regs: usize,
}

pub struct Function {
    cu_function: CUfunction,
    attributes: FunctionAttributes,
    _module: Rc<ModuleInner>,
}

impl Function {
    pub(crate) unsafe fn make_function(
        module: &Rc<ModuleInner>,
        hfunc: CUfunction,
    ) -> Result<(String, Self)> {
        use cudarc::driver::sys::CUfunction_attribute::*;

        let attr = |a| unsafe {
            let mut value = MaybeUninit::uninit();
            sys::cuFuncGetAttribute(value.as_mut_ptr(), a, hfunc)
                .result()
                .map(|_| value.assume_init() as usize)
        };

        unsafe { sys::cuFuncLoad(hfunc).result()? };

        let mut func_name = MaybeUninit::uninit();

        unsafe { sys::cuFuncGetName(func_name.as_mut_ptr(), hfunc).result()? };

        let name = unsafe { CStr::from_ptr(func_name.assume_init()) }
            .to_string_lossy()
            .into_owned();

        let max_threads_per_block = attr(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?;
        let shared_size = attr(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
        let num_regs = attr(CU_FUNC_ATTRIBUTE_NUM_REGS)?;

        Ok((
            name,
            Function {
                cu_function: hfunc,
                attributes: FunctionAttributes {
                    max_threads_per_block,
                    shared_size,
                    num_regs,
                },
                _module: Rc::clone(module),
            },
        ))
    }

    pub fn attributes(&self) -> &FunctionAttributes {
        &self.attributes
    }

    pub fn set_max_smem(&self, smem: usize) -> Result<()> {
        unsafe {
            set_function_attribute(
                self.cu_function,
                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem.try_into().unwrap(),
            )?;
        }

        Ok(())
    }

    pub fn occupancy(&self, block_size: usize, smem: usize) -> Result<usize> {
        let mut occupancy = MaybeUninit::uninit();

        let occupancy = unsafe {
            sys::cuOccupancyMaxActiveBlocksPerMultiprocessor(
                occupancy.as_mut_ptr(),
                self.cu_function,
                block_size as _,
                smem,
            )
            .result()?;
            occupancy.assume_init()
        };

        Ok(occupancy as usize)
    }

    pub fn set_non_portable_cluster_size(&self, allowed: bool) -> Result<()> {
        unsafe {
            set_function_attribute(
                self.cu_function,
                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                allowed.into(),
            )?;
        }

        Ok(())
    }

    pub fn load(&self) -> Result<()> {
        unsafe { sys::cuFuncLoad(self.cu_function).result()? };
        Ok(())
    }

    /// Launch this kernel on a given stream.
    ///
    /// # Safety
    ///
    /// Nothing about this is even remotely safe, every launch is performed on the graphics card asynchronously,
    /// and the kernel will modify whatever parameters were passed to it long after this call returned.
    /// Most importantly one can't assume an exclusive reference passed to this method is exclusive, as if two
    /// kernels are launched on different streams with the same exclusive refernce they can access it simulatneously
    /// and also simultaneosly with the rust code. It is absolutely critical not to release any allocated memory passed
    /// to the kernel without excplicit synchronization, and best to keep everything alive for the duration of
    /// the program.
    #[inline(never)]
    pub unsafe fn launch(
        &self,
        stream: &Stream,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        cluster: Option<(u32, u32, u32)>,
        smem: u32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let mut attrs = Vec::new();

        if let Some(cluster) = cluster {
            attrs.push(sys::CUlaunchAttribute {
                id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                value: sys::CUlaunchAttributeValue {
                    clusterDim: sys::CUlaunchAttributeValue_union__bindgen_ty_1 {
                        x: cluster.0,
                        y: cluster.1,
                        z: cluster.2,
                    },
                },
                pad: Default::default(),
            });
        }

        let config = sys::CUlaunchConfig {
            gridDimX: grid.0,
            gridDimY: grid.1,
            gridDimZ: grid.2,
            blockDimX: block.0,
            blockDimY: block.1,
            blockDimZ: block.2,
            sharedMemBytes: smem,
            hStream: stream.stream,
            attrs: attrs.as_mut_ptr(),
            numAttrs: attrs.len() as _,
        };

        unsafe {
            sys::cuLaunchKernelEx(
                &config as *const _,
                self.cu_function,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
            .result()?;
        }

        Ok(())
    }
}
