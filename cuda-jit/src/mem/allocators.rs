use std::alloc::Layout;
use std::mem::MaybeUninit;
use std::ptr::NonNull;

use allocator_api2::alloc::{AllocError, Allocator};
use cudarc::driver::{self, ValidAsZeroBits};

pub type CudaPageLockedBox<T> = allocator_api2::boxed::Box<T, CudaPageLockedAlloc>;
pub type CudaPageLockedVec<T> = allocator_api2::vec::Vec<T, CudaPageLockedAlloc>;

pub fn zeroed_slice<T: ValidAsZeroBits>(len: usize) -> CudaPageLockedBox<[T]> {
    unsafe { CudaPageLockedBox::new_zeroed_slice_in(len, CudaPageLockedAlloc).assume_init() }
}

pub struct CudaManagedAlloc;

unsafe impl Allocator for CudaManagedAlloc {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        // Cuda always allocates with 256 byte alignment
        assert!(layout.align() <= 256);

        let mut ptr = MaybeUninit::uninit();

        let ptr = unsafe {
            driver::sys::cuMemAllocManaged(
                ptr.as_mut_ptr(),
                layout.size(),
                driver::sys::CUmemAttach_flags::CU_MEM_ATTACH_GLOBAL as _,
            )
            .result()
            .map_err(|_| AllocError)?;

            ptr.assume_init()
        };

        assert_eq!(ptr % 256, 0);

        Ok(NonNull::slice_from_raw_parts(
            NonNull::new(ptr as _).unwrap(),
            layout.size(),
        ))
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, _layout: Layout) {
        unsafe {
            driver::sys::cuMemFree_v2(ptr.as_ptr() as _)
                .result()
                .unwrap();
        }
    }
}

pub struct CudaPageLockedAlloc;

unsafe impl Allocator for CudaPageLockedAlloc {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        // Cuda always allocates with 256 byte alignment
        assert!(layout.align() <= 256);

        let mut ptr = MaybeUninit::uninit();

        let ptr = unsafe {
            driver::sys::cuMemHostAlloc(
                ptr.as_mut_ptr(),
                layout.size(),
                driver::sys::CU_MEMHOSTALLOC_PORTABLE,
            )
            .result()
            .map_err(|_| AllocError)?;

            ptr.assume_init()
        };

        assert_eq!((ptr as usize) % 256, 0);

        Ok(NonNull::slice_from_raw_parts(
            NonNull::new(ptr as _).unwrap(),
            layout.size(),
        ))
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, _layout: Layout) {
        unsafe {
            driver::sys::cuMemFreeHost(ptr.as_ptr() as _)
                .result()
                .unwrap();
        }
    }
}
