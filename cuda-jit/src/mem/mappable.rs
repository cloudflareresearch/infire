use std::marker::PhantomData;
use std::mem::MaybeUninit;

use cudarc::driver::sys;
use cudarc::driver::sys::CUmemAllocationProp_st;

use crate::{AsKernelParam, Device, DevicePtr, Result};

pub enum Access {
    None,
    Read,
    ReadWrite,
}
pub struct MappedBox<T> {
    reserved_mem: ReservedMemory,
    _handle: AllocHandle,
    len: usize,
    _phantom: PhantomData<T>,
}

impl<T> MappedBox<T> {
    pub(crate) fn alloc(device: usize, len: usize) -> Result<Self> {
        let prop = prop_for_alloc(device);
        let granularity = alloc_granularity(&prop)?;

        let size = (len * size_of::<T>()).next_multiple_of(granularity);

        let reserved_mem = ReservedMemory::reserve(size)?;

        let handle = AllocHandle::create(size, &prop)?;

        unsafe { sys::cuMemMap(reserved_mem.dptr, size, 0, handle.handle, 0).result()? }

        let mapped = MappedBox {
            reserved_mem,
            _handle: handle,
            len,
            _phantom: PhantomData,
        };

        mapped.set_access(device, Access::ReadWrite)?;

        Ok(mapped)
    }

    fn set_access(&self, device_id: usize, access: Access) -> Result<()> {
        use cudarc::driver::sys::CUmemAccess_flags::*;

        let mut access_desc: sys::CUmemAccessDesc = unsafe { MaybeUninit::zeroed().assume_init() };
        access_desc.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        access_desc.location.id = device_id as _;
        access_desc.flags = match access {
            Access::None => CU_MEM_ACCESS_FLAGS_PROT_NONE,
            Access::Read => CU_MEM_ACCESS_FLAGS_PROT_READ,
            Access::ReadWrite => CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };

        unsafe {
            sys::cuMemSetAccess(
                self.reserved_mem.dptr,
                self.reserved_mem.size,
                &access_desc,
                1,
            )
            .result()?
        };

        Ok(())
    }

    pub fn set_access_for_device(&self, device: &Device, access: Access) -> Result<()> {
        let device_id = device.get_device()?;
        self.set_access(device_id, access)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T> Drop for MappedBox<T> {
    fn drop(&mut self) {
        unsafe {
            sys::cuMemUnmap(self.reserved_mem.dptr, self.reserved_mem.size)
                .result()
                .unwrap()
        }
    }
}

unsafe impl<T> DevicePtr for MappedBox<T> {
    fn device_ptr(&self) -> u64 {
        self.reserved_mem.dptr
    }
}

unsafe impl<T> AsKernelParam for MappedBox<T> {
    fn as_kernel_param(&self) -> *mut std::ffi::c_void {
        &self.reserved_mem.dptr as *const _ as _
    }
}

fn prop_for_alloc(device: usize) -> sys::CUmemAllocationProp {
    let mut prop: sys::CUmemAllocationProp = unsafe { MaybeUninit::zeroed().assume_init() };
    prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device as _;
    prop.allocFlags.compressionType =
        sys::CUmemAllocationCompType::CU_MEM_ALLOCATION_COMP_NONE as _;

    prop
}

fn alloc_granularity(prop: &CUmemAllocationProp_st) -> Result<usize> {
    let mut granularity = 0;

    unsafe {
        sys::cuMemGetAllocationGranularity(
            &mut granularity,
            prop,
            sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
        )
        .result()?
    }

    Ok(granularity)
}

struct AllocHandle {
    handle: sys::CUmemGenericAllocationHandle,
}

impl AllocHandle {
    fn create(size: usize, prop: &sys::CUmemAllocationProp) -> Result<Self> {
        let mut handle = MaybeUninit::uninit();

        let handle = unsafe {
            sys::cuMemCreate(handle.as_mut_ptr(), size, prop, 0).result()?;
            handle.assume_init()
        };

        Ok(Self { handle })
    }
}

impl Drop for AllocHandle {
    fn drop(&mut self) {
        unsafe { sys::cuMemRelease(self.handle).result().unwrap() }
    }
}

struct ReservedMemory {
    dptr: u64,
    size: usize,
}

impl ReservedMemory {
    fn reserve(size: usize) -> Result<Self> {
        let mut dptr = 0;

        unsafe { sys::cuMemAddressReserve(&mut dptr, size, 0, 0, 0).result()? };

        Ok(Self { dptr, size })
    }
}

impl Drop for ReservedMemory {
    fn drop(&mut self) {
        unsafe {
            sys::cuMemAddressFree(self.dptr, self.size)
                .result()
                .unwrap()
        }
    }
}
