use std::mem::MaybeUninit;
use std::ops::Add;
use std::sync::Arc;

use cudarc::driver::result::stream;
use cudarc::driver::sys::{self, CUstream, CUstreamCaptureStatus};

use crate::device::Context;
use crate::event::Event;
use crate::mem::DevBox;
use crate::{DevicePtr, MappedBox, Result};

/// A wrapper for a CUDA stream.
pub struct Stream {
    pub stream: CUstream,
    pub(crate) context: Arc<Context>,
}

pub trait BoxLike<T> {
    fn dptr(&self) -> u64;

    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<T> BoxLike<T> for DevBox<T> {
    fn dptr(&self) -> u64 {
        self.device_ptr()
    }

    fn len(&self) -> usize {
        self.len()
    }
}

impl<T> BoxLike<T> for MappedBox<T> {
    fn dptr(&self) -> u64 {
        self.device_ptr()
    }

    fn len(&self) -> usize {
        self.len()
    }
}

impl Stream {
    /// Create a new stream.
    pub(crate) fn new(context: &Arc<Context>) -> Result<Self> {
        Ok(Self {
            stream: stream::create(stream::StreamKind::NonBlocking)?,
            context: context.clone(),
        })
    }

    /// Synchronously wait for the stream to finish all outstanding work. This is a blocking call.
    pub fn sync(&self) -> Result<()> {
        unsafe { stream::synchronize(self.stream)? };
        Ok(())
    }

    /// Record the provided event on this stream. This is an asynchronous call, the stream will
    /// record the event when its queue reaches the event, after all previous work on that stream
    /// is finished.
    pub fn record_event(&self, event: &Event) -> Result<()> {
        self.context.set_current()?;
        event.record(self)
    }

    /// Same as [`record_event`] but for external event on a capturing graph.
    pub fn record_event_external(&self, event: &Event) -> Result<()> {
        self.context.set_current()?;
        event.record_external(self)
    }

    /// Wait for the event to be recorded. This is an asynchronous call, the stream will wait for
    /// the event to be recorded on another stream and will not perform any other work until then.
    pub fn wait_event(&self, event: &Event) -> Result<()> {
        self.context.set_current()?;
        event.wait(self)
    }

    /// Same as [`wait_event`] but for external event on a capturing graph.
    pub fn wait_event_external(&self, event: &Event) -> Result<()> {
        self.context.set_current()?;
        event.wait_external(self)
    }

    /// Returns true if the stream is capturing to a graph.
    pub fn is_capturing(&self) -> Result<bool> {
        let mut status = MaybeUninit::uninit();
        unsafe { sys::cuStreamIsCapturing(self.stream, status.as_mut_ptr()).result()? };

        let status = unsafe { status.assume_init() };

        Ok(status == CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE)
    }

    /// Begin capturing all work issued to this stream (and any streams that fork
    /// from it via events) into a CUDA graph. Uses thread-local capture mode so
    /// that independent captures on other streams of the same thread — e.g. one
    /// per tensor-parallel rank — do not interfere with each other.
    pub fn begin_capture(&self) -> Result<()> {
        self.context.set_current()?;
        unsafe {
            sys::cuStreamBeginCapture_v2(
                self.stream,
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .result()?;
        }
        Ok(())
    }

    /// End a capture started with [`Stream::begin_capture`], returning the
    /// captured graph. All work forked onto other streams must have rejoined
    /// this stream (via events) before calling this, or the driver returns an
    /// invalidated-capture error.
    pub fn end_capture(&self) -> Result<crate::CapturedGraph> {
        self.context.set_current()?;
        let mut graph = MaybeUninit::uninit();
        unsafe { sys::cuStreamEndCapture(self.stream, graph.as_mut_ptr()).result()? };
        Ok(crate::CapturedGraph::from_raw(
            unsafe { graph.assume_init() },
            self.context.clone(),
        ))
    }

    /// Allocate a new [`DevBox`] and initialize its content asynchronously on this stream.
    ///
    /// # Safety
    ///
    /// The src slice must remain valid until the operation completes asynchronously. For
    /// example one can use a static slice or call [`sync`] on this stream.
    #[track_caller]
    pub unsafe fn alloc_from_slice<T: Copy>(&self, v: &[T]) -> Result<DevBox<T>> {
        let b = DevBox::new(self, size_of_val(v))?;

        unsafe {
            sys::cuMemcpyHtoDAsync_v2(b.dptr, v.as_ptr() as _, size_of_val(v), self.stream)
                .result()?;
        }

        Ok(b)
    }

    /// Allocate a new [`MappedBox`] and initialize its content asynchronously on this stream.
    ///
    /// # Safety
    ///
    /// The src slice must remain valid until the operation completes asynchronously. For
    /// example one can use a static slice or call [`sync`] on this stream.
    pub unsafe fn alloc_mapped_from_slice<T: Copy>(&self, v: &[T]) -> Result<MappedBox<T>> {
        let b = MappedBox::alloc(self.context.get_device()?, v.len())?;

        unsafe {
            sys::cuMemcpyHtoDAsync_v2(b.device_ptr(), v.as_ptr() as _, size_of_val(v), self.stream)
                .result()?;
        }

        Ok(b)
    }

    /// Allocate a new [`DevBox`] and initialize its with zeroes asynchronously on this stream.
    ///
    /// # Safety
    ///
    /// The type T must be valid as a zero value.
    pub unsafe fn calloc<T: Copy + Default>(&self, len: usize) -> Result<DevBox<T>> {
        let b = DevBox::new(self, size_of::<T>() * len)?;

        unsafe {
            sys::cuMemsetD8Async(b.dptr, 0, size_of::<T>() * len, self.stream).result()?;
        }

        Ok(b)
    }

    /// Async HtoD copy into a raw device VA (for `calloc_device` buffers).
    ///
    /// # Safety
    ///
    /// `dst` must reference writable device memory for `data.len()` bytes, and
    /// `data` must remain valid until this stream completes the copy.
    pub unsafe fn load_host_slice(&self, dst: u64, data: &[u8]) -> Result<()> {
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                dst as sys::CUdeviceptr,
                data.as_ptr() as *const _,
                data.len(),
                self.stream,
            )
            .result()?;
        }
        Ok(())
    }

    /// Zeroed plain-`cuMemAlloc` allocation (peer-mappable where pool memory
    /// is not; see `DevBox::with_backing`).
    ///
    /// # Safety
    ///
    /// The type `T` must be valid as an all-zero bit pattern.
    pub unsafe fn calloc_device<T: Copy + Default>(&self, len: usize) -> Result<DevBox<T>> {
        let b = DevBox::with_backing(self, size_of::<T>() * len, true)?;

        unsafe {
            sys::cuMemsetD8Async(b.dptr, 0, size_of::<T>() * len, self.stream).result()?;
        }

        Ok(b)
    }

    /// Allocate a new [`MappedBox`] and initialize its with zeroes asynchronously on this stream.
    ///
    /// # Safety
    ///
    /// The type T must be valid as a zero value.
    pub unsafe fn calloc_mapped<T: Copy + Default>(&self, len: usize) -> Result<MappedBox<T>> {
        let b = MappedBox::alloc(self.context.get_device()?, len)?;

        unsafe {
            sys::cuMemsetD8Async(b.device_ptr(), 0, size_of::<T>() * len, self.stream).result()?;
        }

        Ok(b)
    }

    /// Copy the contents of `src` to the [`DevBox`].
    ///
    /// # Safety
    ///
    /// The src slice must remain valid until the operation completes asynchronously. For
    /// example one can use a static slice or call [`sync`] on this stream.
    pub unsafe fn write<T: Copy>(
        &self,
        dst: &impl BoxLike<T>,
        src: &[T],
        offset: Option<usize>,
    ) -> Result<usize> {
        let offset = offset.unwrap_or(0);

        let len = dst.len().saturating_sub(offset).min(src.len());

        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                dst.dptr().add((offset * size_of::<T>()) as u64),
                src.as_ptr() as _,
                len * size_of::<T>(),
                self.stream,
            )
            .result()?;
        }

        Ok(len)
    }

    /// Set the contents of `dst` to a sequence of `val`.
    ///
    /// # Safety
    ///
    /// The dst slice must remain valid until the operation completes asynchronously. For
    /// example one can use a static slice or call [`sync`] on this stream.
    /// `T`` must also be valid as a sequence of one or more `val`.
    pub unsafe fn memset<T: Copy>(
        &self,
        dst: &mut DevBox<T>,
        start: usize,
        len: usize,
        val: u8,
    ) -> Result<usize> {
        unsafe {
            sys::cuMemsetD8Async(
                dst.dptr + (start * size_of::<T>()) as u64,
                val,
                len * size_of::<T>(),
                self.stream,
            )
            .result()?;
        }

        Ok(len)
    }

    /// Fill `len` bytes at `dptr` with zero asynchronously on this stream.
    ///
    /// # Safety
    ///
    /// The `dptr..dptr+len` range must be valid CUDA device memory in the current context,
    /// and must remain valid until the asynchronous operation completes.
    pub unsafe fn memzero(&self, dptr: u64, len: usize) -> Result<usize> {
        unsafe {
            sys::cuMemsetD8Async(dptr, 0, len, self.stream).result()?;
        }

        Ok(len)
    }

    /// Fill `len` 16-bit elements at `dptr` asynchronously on this stream.
    ///
    /// # Safety
    ///
    /// The destination range must be valid device memory until completion.
    pub unsafe fn memset_d16(&self, dptr: u64, value: u16, len: usize) -> Result<usize> {
        unsafe { sys::cuMemsetD16Async(dptr, value, len, self.stream).result()? };
        Ok(len)
    }

    /// Copy memory from device pointer `dptr` into host slice `dst` asynchronously on this stream.
    ///
    /// # Safety
    ///
    /// The source memory at `dptr` must be valid for reading `size_of_val(dst)` bytes and
    /// remain valid until the asynchronous operation completes. `dst` must remain valid until
    /// completion as well.
    #[track_caller]
    pub unsafe fn memread<T: Copy>(&self, dptr: u64, dst: &mut [T]) -> Result<usize> {
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as _, dptr, size_of_val(dst), self.stream)
                .result()?;
        }

        Ok(dst.len())
    }

    /// Copy memory from host slice `src` into device pointer `dptr` asynchronously on this stream.
    ///
    /// # Safety
    ///
    /// The destination memory at `dptr` must be valid for writing `size_of_val(src)` bytes and
    /// remain valid until completion. `src` must remain valid until the asynchronous copy completes.
    pub unsafe fn memwrite<T: Copy>(&self, dptr: u64, src: &[T]) -> Result<usize> {
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(dptr, src.as_ptr() as _, size_of_val(src), self.stream)
                .result()?;
        }

        Ok(src.len())
    }

    /// Copy the contents of the [`DevBox`] to `dst`.
    ///
    /// # Safety
    ///
    /// The src box and the dst slice must remain valid until the operation completes asynchronously.
    /// For example one can use a static slice or call [`sync`] on this stream.
    pub unsafe fn read<T: Copy>(&self, src: &impl BoxLike<T>, dst: &mut [T]) -> Result<usize> {
        let len = dst.len().min(src.len());

        unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                dst.as_mut_ptr() as _,
                src.dptr(),
                len * size_of::<T>(),
                self.stream,
            )
            .result()?;
        }

        Ok(len)
    }

    /// Copy the contents of `src` to `dst`, copying a maximum of `limit` elements.
    ///
    /// # Safety
    ///
    /// The src and dst boxes must remain valid until the operation completes asynchronously. For
    /// example one can call [`sync`] on this stream before dropping the operands.
    pub unsafe fn memcpy<T: Copy, S: BoxLike<T>, D: BoxLike<T>>(
        &self,
        src: &S,
        dst: &D,
        limit: Option<usize>,
    ) -> Result<()> {
        assert_eq!(src.len(), dst.len());
        let len = limit.unwrap_or(src.len()).min(src.len());

        self.context.set_current()?;

        unsafe {
            sys::cuMemcpyAsync(dst.dptr(), src.dptr(), len * size_of::<T>(), self.stream)
                .result()?;
        }

        Ok(())
    }
}

impl AsRef<Stream> for Stream {
    fn as_ref(&self) -> &Stream {
        self
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe {
            // In case the device is still doing work in the stream hStream when cuStreamDestroy() is called,
            // the function will return immediately and the resources associated with hStream will be released
            // automatically once the device has completed all work in hStream.
            stream::destroy(self.stream).unwrap();
        }
    }
}
