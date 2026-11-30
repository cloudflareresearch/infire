use std::marker::PhantomData;
use std::ops::{Index, RangeBounds};
use std::sync::Arc;

use arrayvec::ArrayVec;
use cuda_jit::{
    AsKernelParam, BoxLike, CublasLtDType, CudaPageLockedAlloc, CudaPageLockedVec, CudaSupported,
    DevBox, DevicePtr, MappedBox, NcclDType, Stream, TensorMap, TensorMapSwizzle, TensorMapType,
};
use half::bf16;

use crate::Result;
use crate::cuda::context::CudaContext;

pub trait GpuDTypeSupport:
    'static
    + infire_model_bundle::DTypeSupport
    + CudaSupported
    + CublasLtDType
    + TensorMapType
    + NcclDType
    + Send
    + Sync
{
}

impl<
    T: 'static
        + infire_model_bundle::DTypeSupport
        + CudaSupported
        + CublasLtDType
        + TensorMapType
        + NcclDType
        + Send
        + Sync,
> GpuDTypeSupport for T
{
}

#[derive(PartialEq, Eq, Hash, Clone, Debug)]
pub struct Shape(ArrayVec<usize, 5>);

impl Shape {
    pub fn new<I: IntoIterator<Item = usize>>(shape: I) -> Self {
        Shape(ArrayVec::from_iter(shape))
    }

    pub fn len(&self) -> usize {
        self.0.iter().product()
    }

    pub fn dim(&self) -> usize {
        self.0.len()
    }
}

impl Index<usize> for Shape {
    type Output = usize;

    fn index(&self, index: usize) -> &Self::Output {
        &self.0[index]
    }
}

impl From<&Shape> for Shape {
    fn from(shape: &Shape) -> Self {
        Shape::new(shape.0.clone())
    }
}

impl From<&[usize]> for Shape {
    fn from(shape: &[usize]) -> Self {
        Shape::new(shape.iter().copied())
    }
}

impl From<Vec<usize>> for Shape {
    fn from(shape: Vec<usize>) -> Self {
        Shape::new(shape)
    }
}

impl<const N: usize, T: TryInto<usize>> From<[T; N]> for Shape
where
    <T as TryInto<usize>>::Error: std::fmt::Debug,
{
    fn from(shape: [T; N]) -> Self {
        Shape::new(shape.into_iter().map(|x| x.try_into().unwrap()))
    }
}

pub(crate) enum DevData {
    DevBox(DevBox<u8>),
    MappedBox(MappedBox<u8>),
}

impl BoxLike<u8> for DevData {
    fn dptr(&self) -> u64 {
        match self {
            DevData::DevBox(b) => b.device_ptr(),
            DevData::MappedBox(b) => b.device_ptr(),
        }
    }

    fn len(&self) -> usize {
        match self {
            DevData::DevBox(b) => b.len(),
            DevData::MappedBox(b) => b.len(),
        }
    }
}

#[repr(C)]
pub struct TensorView<T = bf16> {
    allocation: Arc<DevData>,
    kptr: usize,
    offset: usize,
    shape: Shape,
    stride: Shape,
    _t: PhantomData<T>,
}

fn try_view_stride(old_shape: &Shape, old_stride: &Shape, new_shape: &Shape) -> Option<Shape> {
    let mut old_dims: ArrayVec<(usize, usize), 5> = ArrayVec::new();
    for i in 0..old_shape.dim() {
        if old_shape[i] != 1 {
            old_dims.push((old_shape[i], old_stride[i]));
        }
    }

    let mut new_non1: ArrayVec<usize, 5> = ArrayVec::new();
    for i in 0..new_shape.dim() {
        if new_shape[i] != 1 {
            new_non1.push(i);
        }
    }

    let mut new_stride: ArrayVec<usize, 5> = ArrayVec::new();
    for _ in 0..new_shape.dim() {
        new_stride.push(0);
    }

    let mut oi = old_dims.len();
    let mut ni = new_non1.len();

    while oi > 0 && ni > 0 {
        oi -= 1;
        ni -= 1;

        let mut old_prod = old_dims[oi].0;
        let mut new_prod = new_shape[new_non1[ni]];

        new_stride[new_non1[ni]] = old_dims[oi].1;

        while old_prod != new_prod {
            if old_prod < new_prod {
                if oi == 0 {
                    return None;
                }

                oi -= 1;

                if old_dims[oi].1 != old_dims[oi + 1].1 * old_dims[oi + 1].0 {
                    return None;
                }

                old_prod *= old_dims[oi].0;
            } else {
                if ni == 0 {
                    return None;
                }

                ni -= 1;
                new_stride[new_non1[ni]] =
                    new_stride[new_non1[ni + 1]] * new_shape[new_non1[ni + 1]];
                new_prod *= new_shape[new_non1[ni]];
            }
        }
    }

    if oi != 0 || ni != 0 {
        return None;
    }

    for i in (0..new_shape.dim()).rev() {
        if new_shape[i] == 1 {
            new_stride[i] = if i + 1 < new_shape.dim() {
                new_stride[i + 1] * new_shape[i + 1]
            } else {
                1
            };
        }
    }

    Some(Shape(new_stride))
}

impl<T: Copy> BoxLike<T> for TensorView<T> {
    fn dptr(&self) -> u64 {
        self.kptr as u64
    }

    fn len(&self) -> usize {
        self.shape.len()
    }
}

#[allow(clippy::arc_with_non_send_sync)]
impl<T: Copy> TensorView<T> {
    pub fn enable_access<C, K>(&self, device: &CudaContext<C, K>) -> Result<()> {
        if let DevData::MappedBox(b) = self.allocation.as_ref() {
            b.set_access_for_device(device, cuda_jit::Access::ReadWrite)?;
        }

        Ok(())
    }

    pub fn get(&self, idx: usize) -> TensorView<T> {
        let mut new_shape = self.shape.clone();
        let _shape_last = new_shape.0.remove(0);

        let mut new_stride = self.stride.clone();
        let stride_last = new_stride.0.remove(0);

        TensorView {
            allocation: self.allocation.clone(),
            kptr: self.kptr + idx * stride_last * size_of::<T>(),
            offset: self.offset + idx * stride_last * size_of::<T>(),
            shape: new_shape,
            stride: new_stride,
            _t: PhantomData,
        }
    }

    pub fn clear(&self, stream: &Stream) -> Result<()> {
        assert_eq!(self.shape.dim(), 1);

        unsafe { stream.memzero(self.kptr as u64, self.shape.len() * size_of::<T>())? };

        Ok(())
    }

    #[track_caller]
    pub fn read(&self, stream: &Stream, dst: &mut [T]) -> Result<usize> {
        assert_eq!(self.shape.dim(), 1);

        assert!(dst.len() <= self.shape.len());

        Ok(unsafe { stream.memread(self.kptr as u64, dst)? })
    }

    pub fn write(&self, stream: &Stream, src: &[T]) -> Result<usize> {
        assert_eq!(self.shape.dim(), 1);

        assert!(src.len() <= self.shape.len());

        Ok(unsafe { stream.memwrite(self.kptr as u64, src)? })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn stride(&self) -> &Shape {
        &self.stride
    }

    pub fn is_contiguous(&self) -> bool {
        let mut expected_stride = 1;
        for i in (0..self.shape.dim()).rev() {
            if self.stride[i] != expected_stride {
                return false;
            }

            expected_stride *= self.shape[i];
        }

        true
    }

    pub fn calloc<S: Into<Shape>>(stream: &Stream, shape: S) -> Result<Self> {
        let shape = shape.into();

        let mut stride: ArrayVec<usize, 5> = shape
            .0
            .iter()
            .rev()
            .scan(1, |acc, &x| {
                let result = *acc;
                *acc *= x;
                Some(result)
            })
            .collect();

        stride.reverse();

        let allocation = unsafe { stream.calloc(shape.len() * size_of::<T>())? };

        Ok(Self {
            kptr: allocation.device_ptr() as usize,
            allocation: Arc::new(DevData::DevBox(allocation)),
            offset: 0,
            shape,
            stride: Shape(stride),
            _t: PhantomData,
        })
    }

    /// `calloc` on plain device memory (peer-mappable; not the pool).
    pub fn calloc_device<S: Into<Shape>>(stream: &Stream, shape: S) -> Result<Self> {
        let shape = shape.into();

        let mut stride: ArrayVec<usize, 5> = shape
            .0
            .iter()
            .rev()
            .scan(1, |acc, &x| {
                let result = *acc;
                *acc *= x;
                Some(result)
            })
            .collect();

        stride.reverse();

        let allocation = unsafe { stream.calloc_device(shape.len() * size_of::<T>())? };

        Ok(Self {
            kptr: allocation.device_ptr() as usize,
            allocation: Arc::new(DevData::DevBox(allocation)),
            offset: 0,
            shape,
            stride: Shape(stride),
            _t: PhantomData,
        })
    }

    pub fn calloc_mapped<S: Into<Shape>>(stream: &Stream, shape: S) -> Result<Self> {
        let shape = shape.into();

        let mut stride: ArrayVec<usize, 5> = shape
            .0
            .iter()
            .rev()
            .scan(1, |acc, &x| {
                let result = *acc;
                *acc *= x;
                Some(result)
            })
            .collect();

        stride.reverse();

        let allocation = unsafe { stream.calloc_mapped(shape.len() * size_of::<T>())? };

        Ok(Self {
            kptr: allocation.device_ptr() as usize,
            allocation: Arc::new(DevData::MappedBox(allocation)),
            offset: 0,
            shape,
            stride: Shape(stride),
            _t: PhantomData,
        })
    }

    #[track_caller]
    pub fn load<S: Into<Shape>>(stream: &Stream, data: &[T], shape: S) -> Result<Self> {
        let shape = shape.into();
        assert_eq!(data.len(), shape.len());

        let data = unsafe { data.align_to::<u8>().1 };
        let allocation = unsafe { stream.alloc_from_slice(data)? };

        let mut stride: ArrayVec<usize, 5> = shape
            .0
            .iter()
            .rev()
            .scan(1, |acc, &x| {
                let result = *acc;
                *acc *= x;
                Some(result)
            })
            .collect();

        stride.reverse();

        Ok(Self {
            kptr: allocation.device_ptr() as usize,
            allocation: Arc::new(DevData::DevBox(allocation)),
            offset: 0,
            shape,
            stride: Shape(stride),
            _t: PhantomData,
        })
    }

    /// `load` into plain device memory (peer-mappable; not the pool).
    pub fn load_device<S: Into<Shape>>(stream: &Stream, data: &[T], shape: S) -> Result<Self> {
        let shape = shape.into();
        assert_eq!(data.len(), shape.len());
        let t = Self::calloc_device(stream, shape)?;
        unsafe {
            stream.load_host_slice(t.kptr as u64, data.align_to::<u8>().1)?;
        }
        Ok(t)
    }

    pub fn split_at_col(&self, col: usize) -> (Self, Self) {
        let mut new_shape = self.shape.clone();
        *new_shape.0.last_mut().unwrap() = col;
        let left = Self {
            allocation: self.allocation.clone(),
            kptr: self.kptr,
            offset: self.offset,
            shape: new_shape,
            stride: self.stride.clone(),
            _t: PhantomData,
        };

        let mut new_shape = self.shape.clone();
        *new_shape.0.last_mut().unwrap() -= col;
        let right = Self {
            allocation: self.allocation.clone(),
            kptr: self.kptr + col * size_of::<T>(),
            offset: self.offset + col * size_of::<T>(),
            shape: new_shape,
            stride: self.stride.clone(),
            _t: PhantomData,
        };

        (left, right)
    }

    pub fn slice(&self, range: impl RangeBounds<usize>) -> Self {
        // can only slice a one dimentional array right now
        let first_dim = self.shape()[0];
        let leading_stride = self.stride[0];

        let start_offset = match range.start_bound() {
            std::ops::Bound::Included(b) => *b,
            std::ops::Bound::Excluded(b) => *b + 1,
            std::ops::Bound::Unbounded => 0,
        };

        let end_offset = match range.end_bound() {
            std::ops::Bound::Included(b) => *b + 1,
            std::ops::Bound::Excluded(b) => *b,
            std::ops::Bound::Unbounded => first_dim,
        };

        let mut new_shape = self.shape.clone();
        new_shape.0[0] = end_offset - start_offset;

        Self {
            allocation: self.allocation.clone(),
            kptr: self.kptr + start_offset * leading_stride * size_of::<T>(),
            offset: self.offset + start_offset * leading_stride * size_of::<T>(),
            shape: new_shape,
            stride: self.stride.clone(),
            _t: PhantomData,
        }
    }

    pub fn view<D: GpuDTypeSupport, S: Into<Shape>>(&self, shape: S) -> TensorView<D> {
        let shape = shape.into();

        assert_eq!(
            self.shape.len() * size_of::<T>(),
            shape.len() * size_of::<D>(),
            "view byte size mismatch: source {} bytes vs target {} bytes",
            self.shape.len() * size_of::<T>(),
            shape.len() * size_of::<D>()
        );

        let stride = if size_of::<T>() == size_of::<D>() {
            try_view_stride(&self.shape, &self.stride, &shape).unwrap_or_else(|| {
                panic!(
                    "view cannot reshape non-contiguous tensor without a copy, shape={:?} stride={:?} target_shape={:?}",
                    self.shape,
                    self.stride,
                    shape
                )
            })
        } else {
            assert!(
                self.is_contiguous(),
                "view with different element sizes requires a contiguous tensor, shape={:?} stride={:?}",
                self.shape,
                self.stride
            );

            let mut s: ArrayVec<usize, 5> = shape
                .0
                .iter()
                .rev()
                .scan(1, |acc, &x| {
                    let result = *acc;
                    *acc *= x;
                    Some(result)
                })
                .collect();

            s.reverse();
            Shape(s)
        };

        TensorView {
            allocation: self.allocation.clone(),
            kptr: self.kptr,
            offset: self.offset,
            stride,
            shape,
            _t: PhantomData,
        }
    }

    #[allow(dead_code)]
    pub fn to_page_locked_vec(&self, stream: &Stream) -> Result<CudaPageLockedVec<T>> {
        let mut ret = CudaPageLockedVec::with_capacity_in(self.shape.len(), CudaPageLockedAlloc);

        unsafe { ret.set_len(self.shape.len()) };

        if self.is_contiguous() {
            unsafe { stream.read(self, &mut ret[..])? };
        } else {
            assert!(self.shape.dim() >= 2, "non-contiguous 1D tensor unexpected");

            let rows = self.shape[0];
            let cols: usize = self.shape.0[1..].iter().product();

            for i in 0..rows {
                let row = self.get(i);

                if row.is_contiguous() {
                    unsafe { stream.read(&row, &mut ret[i * cols..(i + 1) * cols])? };
                } else {
                    let sub_data = row.to_page_locked_vec(stream)?;
                    ret[i * cols..(i + 1) * cols].copy_from_slice(&sub_data);
                }
            }
        }

        stream.sync()?;

        Ok(ret)
    }

    pub fn copy_to(&self, other: &TensorView<T>, stream: &Stream) -> Result<()> {
        unsafe { stream.memcpy(self, other, Some(self.shape.len()))? };

        Ok(())
    }
}

impl<T: GpuDTypeSupport> TensorView<T> {
    pub fn tile<S: Into<Shape>>(
        &self,
        tile_shape: S,
        swizzle: TensorMapSwizzle,
    ) -> Result<TensorMap<T>> {
        let tile_shape = tile_shape.into();

        Ok(TensorMap::tiled_strided(
            self,
            &self.shape().0,
            &self.stride().0,
            &tile_shape.0,
            swizzle,
        )?)
    }

    pub fn tile_reshape(
        &self,
        swizzle: TensorMapSwizzle,
        shape: &[usize],
        tile_shape: &[usize],
    ) -> Result<TensorMap<T>> {
        assert_eq!(
            self.shape.len(),
            shape.iter().product::<usize>(),
            "tile_reshape element count mismatch: view has {} elements (shape={:?}) but target reshape {:?} needs {}",
            self.shape.len(),
            self.shape,
            shape,
            shape.iter().product::<usize>(),
        );

        let shape = Shape::from(shape.to_vec());
        let stride = try_view_stride(&self.shape, &self.stride, &shape).unwrap_or_else(|| {
            panic!(
                "tile_reshape cannot reshape non-contiguous tensor view, shape={:?} stride={:?} target_shape={:?}",
                self.shape,
                self.stride,
                shape
            )
        });

        Ok(TensorMap::tiled_strided(
            self, &shape.0, &stride.0, tile_shape, swizzle,
        )?)
    }
}

unsafe impl<T> AsKernelParam for TensorView<T> {
    fn as_kernel_param(&self) -> *mut std::ffi::c_void {
        &self.kptr as *const usize as *mut std::ffi::c_void
    }
}

unsafe impl<T> DevicePtr for TensorView<T> {
    fn device_ptr(&self) -> u64 {
        self.kptr as u64
    }
}

unsafe impl<T> Send for TensorView<T> {}
