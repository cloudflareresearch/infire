mod allocators;
mod mappable;
mod multicast;

use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::DeviceRepr;
use cudarc::driver::sys::{self, CUdeviceptr};

pub use self::allocators::{
    CudaManagedAlloc, CudaPageLockedAlloc, CudaPageLockedBox, CudaPageLockedVec, zeroed_slice,
};
pub use self::mappable::{Access, MappedBox};
pub use self::multicast::MulticastArena;
use crate::Result;
use crate::device::Context;
use crate::stream::Stream;

/**
 * # Safety
 *
 * The returned pointer must be used on a device that can dereference it.
 *
 */
pub unsafe trait DevicePtr {
    fn device_ptr(&self) -> u64;
}

/**
 * # Safety
 *
 * The returned pointer must be used on a device that can dereference it.
 *
 */
pub unsafe trait AsKernelParam {
    #[inline(always)]
    fn as_kernel_param(&self) -> *mut std::ffi::c_void {
        self as *const _ as *mut _
    }
}

unsafe impl AsKernelParam for i32 {}
unsafe impl AsKernelParam for u32 {}
unsafe impl AsKernelParam for u64 {}
unsafe impl AsKernelParam for usize {}
unsafe impl AsKernelParam for f32 {}

/// A wrapper for CUDA device allocated memory
pub struct DevBox<T> {
    pub(crate) dptr: CUdeviceptr,
    len: usize,
    /// Plain `cuMemAlloc` backing (vs the stream-ordered pool): peer-mappable
    /// on hosts where pool memory is not, at the cost of sync alloc/free.
    sync_backed: bool,
    pub(crate) context: Arc<Context>,
    _d: PhantomData<T>,
}

impl<T> DevBox<T> {
    pub(crate) fn new(stream: &Stream, size: usize) -> Result<Self> {
        Self::with_backing(stream, size, false)
    }

    pub(crate) fn with_backing(stream: &Stream, size: usize, sync_backed: bool) -> Result<Self> {
        let mut dptr = MaybeUninit::uninit();

        let dptr = unsafe {
            if sync_backed {
                sys::cuMemAlloc_v2(dptr.as_mut_ptr(), size).result()?;
            } else {
                sys::cuMemAllocAsync(dptr.as_mut_ptr(), size, stream.stream).result()?;
            }
            dptr.assume_init()
        };

        Ok(DevBox {
            dptr,
            len: size / size_of::<T>(),
            sync_backed,
            context: stream.context.clone(),
            _d: PhantomData,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn slice(&self, range: Range<usize>) -> DevSlice<'_, T> {
        assert!(range.start <= range.end);
        assert!(range.end <= self.len);

        DevSlice {
            dptr: self.dptr + (range.start * size_of::<T>()) as u64,
            _d: PhantomData,
        }
    }

    pub fn to_host_bytes(&self, stream: &Stream) -> Result<Vec<u8>> {
        let byte_len = self.len() * size_of::<T>();
        let mut data_buf = Vec::with_capacity(byte_len);

        unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                data_buf.spare_capacity_mut().as_mut_ptr() as _,
                self.dptr,
                byte_len,
                stream.stream,
            )
            .result()?;
        }

        unsafe { data_buf.set_len(byte_len) };

        stream.sync()?;

        Ok(data_buf)
    }
}

impl<T: Copy> DevBox<T> {
    pub fn to_page_locked_vec(&self, stream: &Stream) -> Result<CudaPageLockedVec<T>> {
        let mut data_buf = CudaPageLockedVec::with_capacity_in(self.len(), CudaPageLockedAlloc);
        unsafe { data_buf.set_len(self.len()) };

        unsafe { stream.read(self, &mut data_buf)? };

        stream.sync()?;

        Ok(data_buf)
    }
}

unsafe impl<T> DevicePtr for DevBox<T> {
    fn device_ptr(&self) -> u64 {
        self.dptr
    }
}

unsafe impl<T> AsKernelParam for DevBox<T> {
    fn as_kernel_param(&self) -> *mut std::ffi::c_void {
        &self.dptr as *const _ as _
    }
}

impl<T> Drop for DevBox<T> {
    fn drop(&mut self) {
        self.context.set_current().unwrap();

        let stream = Stream::new(&self.context).unwrap();

        // TODO: free the memory, but why does it panic?
        unsafe {
            if self.sync_backed {
                sys::cuMemFree_v2(self.dptr).result().unwrap();
            } else {
                sys::cuMemFreeAsync(self.dptr, stream.stream)
                    .result()
                    .unwrap();
            }
        };
    }
}

/// A slice of CUDA allocated memory.
pub struct DevSlice<'s, T> {
    dptr: CUdeviceptr,
    _d: PhantomData<&'s T>,
}

unsafe impl<T> AsKernelParam for DevSlice<'_, T> {
    fn as_kernel_param(&self) -> *mut std::ffi::c_void {
        &self.dptr as *const _ as _
    }
}

unsafe impl<T> DevicePtr for DevSlice<'_, T> {
    fn device_ptr(&self) -> u64 {
        self.dptr
    }
}

unsafe impl<T> DeviceRepr for DevSlice<'_, T> {}

pub struct PageLockGuard<'a, T>(&'a [T]);

impl<'a, T> PageLockGuard<'a, T> {
    pub fn page_lock(data: &'a [T]) -> Result<Self> {
        let ptr = data.as_ptr() as _;

        unsafe {
            sys::cuMemHostRegister_v2(
                ptr,
                size_of_val(data),
                sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_READ_ONLY,
            )
            .result()?
        };

        Ok(Self(data))
    }
}

impl<'a, T> Drop for PageLockGuard<'a, T> {
    fn drop(&mut self) {
        unsafe {
            sys::cuMemHostUnregister(self.0.as_ptr() as _)
                .result()
                .unwrap();
        }
    }
}
