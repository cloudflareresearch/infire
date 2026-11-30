use std::marker::PhantomData;
use std::mem::MaybeUninit;

use cudarc::driver::sys::{
    self, CUtensorMap, CUtensorMapDataType, CUtensorMapFloatOOBfill, CUtensorMapInterleave,
    CUtensorMapL2promotion, CUtensorMapSwizzle,
};
use cudarc::driver::{DeviceRepr, ValidAsZeroBits};
use half::{bf16, f16};

use crate::Result;
use crate::mem::{AsKernelParam, DevicePtr};

pub trait TensorMapType {
    const MAP_TYPE: CUtensorMapDataType;
}

impl TensorMapType for u8 {
    const MAP_TYPE: CUtensorMapDataType = CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8;
}

impl TensorMapType for u32 {
    const MAP_TYPE: CUtensorMapDataType = CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT32;
}

impl TensorMapType for bf16 {
    const MAP_TYPE: CUtensorMapDataType = CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
}

impl TensorMapType for f16 {
    const MAP_TYPE: CUtensorMapDataType = CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
}

impl TensorMapType for f32 {
    const MAP_TYPE: CUtensorMapDataType = CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
}

/// A wrapper around `CUtensorMap`, required for some Tensor Core operations (wgmma and such)
#[derive(Copy, Clone)]
#[repr(C)]
pub struct TensorMap<T> {
    pub(crate) map: CUtensorMap,
    _d: PhantomData<T>,
}

impl<T> Default for TensorMap<T> {
    fn default() -> Self {
        Self {
            map: CUtensorMap {
                opaque: Default::default(),
            },
            _d: PhantomData,
        }
    }
}

impl<T> TensorMap<T> {
    /// # Safety
    /// The consumer must use the dtype, rank, and layout encoded in the opaque
    /// descriptor rather than infer them from `U`.
    pub unsafe fn erase_type<U>(&self) -> TensorMap<U> {
        TensorMap {
            map: self.map,
            _d: PhantomData,
        }
    }
}

unsafe impl<T> DeviceRepr for TensorMap<T> {}
unsafe impl<T> ValidAsZeroBits for TensorMap<T> {}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum TensorMapSwizzle {
    /// Don't swizzle, this will map the tile 1:1 to shared memory when copying
    None,
    /// This is the swizzle kind used by the wgmma instructions
    Swizzle128B,
    Swizzle64B,
    Swizzle32B,
}

impl<T: TensorMapType> TensorMap<T> {
    pub fn tiled(
        mem: &impl DevicePtr,
        tensor_shape: &[usize],
        tile_shape: &[usize],
        swizzle: TensorMapSwizzle,
    ) -> Result<Self> {
        let mut tensor_stride = [0usize; 5];
        let mut stride = 1usize;

        tensor_shape.iter().enumerate().rev().for_each(|(i, &d)| {
            tensor_stride[i] = stride;
            stride *= d;
        });

        Self::tiled_strided(
            mem,
            tensor_shape,
            &tensor_stride[..tensor_shape.len()],
            tile_shape,
            swizzle,
        )
    }

    pub fn tiled_strided(
        mem: &impl DevicePtr,
        tensor_shape: &[usize],
        tensor_stride: &[usize],
        tile_shape: &[usize],
        swizzle: TensorMapSwizzle,
    ) -> Result<Self> {
        assert_eq!(tensor_shape.len(), tile_shape.len());
        assert_eq!(tensor_shape.len(), tensor_stride.len());

        let mut desc = MaybeUninit::uninit();

        let dtype = T::MAP_TYPE;

        // Array containing tensor size (number of elements) along each of the tensorRank dimensions
        let mut global_dim = [0u64; 5];

        tensor_shape
            .iter()
            .rev()
            .enumerate()
            .for_each(|(i, &d)| global_dim[i] = d as u64);

        // Array containing stride size (in bytes) along each of the tensorRank - 1 dimensions
        let mut global_strides = [0u64; 5];

        tensor_stride
            .iter()
            .take(tensor_stride.len() - 1)
            .rev()
            .enumerate()
            .for_each(|(i, &d)| {
                global_strides[i] = (d * size_of::<T>()) as u64;
            });

        // Array containing traversal stride in each of the tensorRank dimensions
        let element_strides = [1, 1, 1, 1, 1];

        // Array containing traversal box size (number of elments) along each of the tensorRank dimensions.
        // Specifies how many elements to be traversed along each tensor dimension.
        let mut box_dim = [0u32; 5];

        tile_shape
            .iter()
            .rev()
            .enumerate()
            .for_each(|(i, &d)| box_dim[i] = d.try_into().unwrap());

        tensor_shape
            .iter()
            .rev()
            .enumerate()
            .for_each(|(i, &d)| global_dim[i] = d as u64);

        let swizzle = match swizzle {
            TensorMapSwizzle::None => CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
            TensorMapSwizzle::Swizzle128B => CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
            TensorMapSwizzle::Swizzle64B => CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
            TensorMapSwizzle::Swizzle32B => CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B,
        };

        unsafe {
            sys::cuTensorMapEncodeTiled(
                desc.as_mut_ptr(),
                dtype,
                tensor_shape.len() as u32,
                mem.device_ptr() as _,
                global_dim.as_ptr(),
                global_strides.as_ptr(),
                box_dim.as_ptr(),
                element_strides.as_ptr(),
                CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
                swizzle,
                CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            )
            .result()?
        }

        Ok(Self {
            map: unsafe { desc.assume_init() },
            _d: PhantomData,
        })
    }
}

unsafe impl<T: TensorMapType> AsKernelParam for TensorMap<T> {
    fn as_kernel_param(&self) -> *mut std::ffi::c_void {
        &self.map as *const _ as _
    }
}
