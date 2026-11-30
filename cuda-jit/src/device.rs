use std::mem::MaybeUninit;
use std::rc::Rc;
use std::sync::Arc;

#[cfg(feature = "disagg-pd")]
use cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING;
use cudarc::driver::sys::{self, CUfunction};
use cudarc::driver::{DriverError, result};

use super::function::Function;
use crate::module::ModuleInner;
use crate::{Event, GraphCapture, Module, Program, Result, Stream};

pub(crate) struct Context(pub(crate) sys::CUcontext, pub(crate) i32);

impl Context {
    pub(crate) fn set_current(&self) -> Result<()> {
        unsafe { sys::cuCtxSetCurrent(self.0).result() }?;

        Ok(())
    }

    pub(crate) fn get_device(&self) -> Result<usize> {
        Ok(self.1 as usize)
    }
}

/// Device wraps a device and a context for the device.
pub struct Device {
    _cu_device: i32,
    attributes: DeviceAttributes,
    context: Arc<Context>,
}

#[derive(Debug)]
pub struct DeviceAttributes {
    pub name: String,
    pub total_mem: usize,
    pub max_threads_per_block: usize,
    pub max_smem_per_block: usize,
    pub max_regs_per_block: usize,
    pub warp_size: usize,
    pub sm_count: usize,
    pub max_smem_per_sm: usize,
    pub max_regs_per_sm: usize,
    pub l2_cache_size: usize,
    pub compute_capability: f32,
}

impl Device {
    /// Initialize the CUDA driver API Initializes the driver API and must be called before any other function from the driver API in the current process.
    /// Currently, the Flags parameter must be 0.
    /// If cuInit() has not been called, any function from the driver API will return CUDA_ERROR_NOT_INITIALIZED.
    fn init_driver() -> Result<()> {
        result::init()?;
        Ok(())
    }

    /// Returns the latest CUDA version supported by driver as a (major, minor) tuple.
    pub fn cuda_version() -> Result<(u32, u32)> {
        let mut version = 0;

        unsafe { sys::cuDriverGetVersion(&mut version as *mut _).result()? };

        let minor = version % 100 / 10;
        let major = version / 1000;

        Ok((major as u32, minor as u32))
    }

    /// Returns the device's GPUDirect RDMA write-ordering scope.
    #[cfg(feature = "disagg-pd")]
    pub fn gpudirect_rdma_writes_ordering(&self) -> Result<usize> {
        // SAFETY: Device::get initialized CUDA and obtained _cu_device from
        // cuDeviceGet; this Device retains its primary CUDA context.
        Ok(unsafe {
            result::device::get_attribute(
                self._cu_device,
                CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING,
            )?
        } as usize)
    }

    /// Returns the number of compute-capable devices.
    pub fn count() -> Result<usize> {
        Self::init_driver()?;

        let mut count = 0;

        unsafe { sys::cuDeviceGetCount(&mut count as *mut _).result()? };

        Ok(count as usize)
    }

    /// Returns a handle to a compute device and a context.
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn get(ordinal: usize) -> Result<Device> {
        use cudarc::driver::sys::CUdevice_attribute::*;

        Self::init_driver()?;

        let cu_device = result::device::get(ordinal as i32)?;

        let total_mem = unsafe { result::device::total_mem(cu_device)? };

        let name = result::device::get_name(cu_device)?;

        let attr = |a| unsafe { result::device::get_attribute(cu_device, a).map(|r| r as usize) };

        let max_threads_per_block = attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?;
        let max_smem_per_block = attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?;
        let max_regs_per_block = attr(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK)?;
        let warp_size = attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE)?;
        let sm_count = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        let max_smem_per_sm = attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)?;
        let max_regs_per_sm = attr(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)?;
        let l2_cache_size = attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)?;

        let compute_cap_major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let compute_cap_minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;

        let attributes = DeviceAttributes {
            name,
            total_mem,
            max_threads_per_block,
            max_smem_per_block,
            max_regs_per_block,
            warp_size,
            sm_count,
            max_smem_per_sm,
            max_regs_per_sm,
            l2_cache_size,
            compute_capability: compute_cap_major as f32 + (compute_cap_minor as f32 / 10.0),
        };

        let mut context = MaybeUninit::uninit();

        unsafe { sys::cuDevicePrimaryCtxRetain(context.as_mut_ptr(), cu_device).result() }?;

        unsafe {
            sys::cuDevicePrimaryCtxSetFlags_v2(
                cu_device,
                sys::CUctx_flags::CU_CTX_SCHED_BLOCKING_SYNC as _,
            )
            .result()
        }?;

        Ok(Device {
            _cu_device: cu_device,
            attributes,
            context: Arc::new(Context(unsafe { context.assume_init() }, cu_device)),
        })
    }

    /// Get the attributes of this device.
    pub fn attributes(&self) -> &DeviceAttributes {
        &self.attributes
    }

    pub fn load_program(&self, prog: &Program) -> Result<Module> {
        self.set_current()?;

        let cu_module = unsafe { result::module::load_data(prog.ptx().as_ptr() as *const _)? };

        let module = Rc::new(ModuleInner {
            cu_module,
            _context: Arc::clone(&self.context),
        });

        let mut func_count = MaybeUninit::uninit();

        unsafe {
            sys::cuModuleGetFunctionCount(func_count.as_mut_ptr(), module.cu_module).result()?
        };

        let func_count = unsafe { func_count.assume_init() };

        if func_count == 0 {
            return Err(DriverError(sys::CUresult::CUDA_ERROR_INVALID_PTX).into());
        }

        let mut functions: Vec<CUfunction> = Vec::with_capacity(func_count as usize);

        unsafe {
            sys::cuModuleEnumerateFunctions(
                functions.spare_capacity_mut()[0].as_mut_ptr(),
                func_count,
                module.cu_module,
            )
            .result()?;

            functions.set_len(func_count as usize);
        };

        let functions = functions
            .into_iter()
            .map(|f| {
                unsafe { Function::make_function(&module, f) }.map(|(mut sym, func)| {
                    if let Some(alias) = prog.lowered_alias(&sym) {
                        sym = alias.to_string();
                    }
                    (sym, func)
                })
            })
            .collect::<Result<_>>()?;

        Ok(Module {
            _inner: module,
            functions,
        })
    }

    pub fn new_stream(&self) -> Result<Stream> {
        self.set_current()?;

        Stream::new(&self.context)
    }

    pub fn new_event(&self) -> Result<Event> {
        self.set_current()?;

        Event::new(&self.context)
    }

    pub fn new_event_with_timing(&self) -> Result<Event> {
        self.set_current()?;

        Event::new_with_timing(&self.context)
    }

    pub fn new_stream_capture(&self) -> Result<GraphCapture> {
        self.set_current()?;

        Stream::new(&self.context).map(|s| GraphCapture {
            capturing_stream: s,
        })
    }

    pub fn get_mem(&self) -> Result<(usize, usize)> {
        self.set_current()?;

        let mut free = MaybeUninit::uninit();
        let mut total = MaybeUninit::uninit();
        unsafe { sys::cuMemGetInfo_v2(free.as_mut_ptr(), total.as_mut_ptr()).result()? };

        unsafe { Ok((free.assume_init(), total.assume_init())) }
    }

    pub fn set_current(&self) -> Result<()> {
        self.context.set_current()
    }

    pub(crate) fn get_device(&self) -> Result<usize> {
        self.context.get_device()
    }

    pub fn sync(&self) -> Result<()> {
        self.set_current()?;

        unsafe { sys::cuCtxSynchronize().result() }?;

        Ok(())
    }

    pub fn can_access_peer(&self, peer: &Device) -> Result<bool> {
        self.set_current()?;

        let mut can_access = MaybeUninit::uninit();

        let can_access = unsafe {
            sys::cuDeviceCanAccessPeer(can_access.as_mut_ptr(), self._cu_device, peer._cu_device)
                .result()?;
            can_access.assume_init()
        };

        Ok(can_access == 1)
    }

    pub fn enable_peer_access(&self, peer: &Device) -> Result<()> {
        self.set_current()?;

        unsafe {
            sys::cuCtxEnablePeerAccess(peer.context.0, 0).result()?;
        }

        Ok(())
    }

    /// Enable peer access via the CUDA RUNTIME API. Some virtualized hosts
    /// reject the driver's `cuCtxEnablePeerAccess` but accept the runtime's
    /// `cudaDeviceEnablePeerAccess` (observed: H200 VMs with NV18 topology).
    /// Returns false when the runtime reports the pair cannot peer.
    pub fn enable_peer_access_runtime(&self, peer: &Device) -> Result<bool> {
        self.set_current()?;

        let my_ordinal = self.get_device()?;
        let peer_ordinal = peer.get_device()?;

        unsafe {
            // The runtime's enable targets the RUNTIME's current device, which
            // cuda-jit never sets (driver-only) -- set it explicitly.
            cudarc::runtime::sys::cudaSetDevice(my_ordinal as i32);
            let mut can = 0i32;
            cudarc::runtime::sys::cudaDeviceCanAccessPeer(
                &mut can,
                my_ordinal as i32,
                peer_ordinal as i32,
            );
            if can != 1 {
                return Ok(false);
            }
            use cudarc::runtime::sys::cudaError;
            let rc = cudarc::runtime::sys::cudaDeviceEnablePeerAccess(peer_ordinal as i32, 0);
            if matches!(
                rc,
                cudaError::cudaSuccess | cudaError::cudaErrorPeerAccessAlreadyEnabled
            ) {
                Ok(true)
            } else {
                let _ = cudarc::runtime::sys::cudaGetLastError();
                Ok(false)
            }
        }
    }

    pub fn peer_access_atributes(&self, peer: &Device) -> Result<PeerAccessAttributes> {
        use sys::CUdevice_P2PAttribute::*;

        self.set_current()?;

        let attr = |a| unsafe {
            let mut v = MaybeUninit::uninit();

            sys::cuDeviceGetP2PAttribute(v.as_mut_ptr(), a, self._cu_device, peer._cu_device)
                .result()
                .map(|_| v.assume_init())
        };

        let performance_rank = attr(CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK)?;
        let is_supported = attr(CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED)? == 1;
        let native_atomics_supported = attr(CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED)? == 1;
        let array_access_supported = attr(CU_DEVICE_P2P_ATTRIBUTE_ACCESS_ACCESS_SUPPORTED)? == 1;

        Ok(PeerAccessAttributes {
            performance_rank,
            is_supported,
            native_atomics_supported,
            array_access_supported,
        })
    }

    pub fn ordinal(&self) -> usize {
        self._cu_device as usize
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        self.sync().unwrap();
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe { sys::cuDevicePrimaryCtxRelease_v2(self.1).result() }.unwrap();
    }
}

#[derive(Debug)]
pub struct PeerAccessAttributes {
    pub performance_rank: i32,
    pub is_supported: bool,
    pub native_atomics_supported: bool,
    pub array_access_supported: bool,
}
