use std::any::Any;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::{fs, io};

use memmap2::{Mmap, MmapOptions};
use safetensors::SafeTensors;
use safetensors::tensor::TensorView;

use crate::{DTypeSupport, Error, Result};

pub type PageLockGuard = Box<dyn Any + Send + Sync + 'static>;

#[derive(Clone)]
pub struct Tensor {
    name: String,
    view: Arc<TensorView<'static>>,
    mmap: Arc<TensorDataMmap>,
}

impl Tensor {
    pub fn data<T>(&self) -> Result<&[T]>
    where
        T: DTypeSupport,
    {
        let view_dtype = self.view.dtype().try_into()?;

        if view_dtype != T::DTYPE {
            return Err(Error::WrongTensorType(T::DTYPE, view_dtype));
        }

        let data = self.view.data();

        Ok(unsafe {
            std::slice::from_raw_parts(data.as_ptr() as _, data.len() / std::mem::size_of::<T>())
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn shape(&self) -> &[usize] {
        self.view.shape()
    }

    pub fn byte_size(&self) -> usize {
        self.view.data().len()
    }

    pub fn dtype(&self) -> safetensors::Dtype {
        self.view.dtype()
    }

    // NOTE: we can't page lock individual tensors as they might be not page-aligned. So, we
    // page lock the whole underlying mmap, which is guaranteed to be page aligned.
    pub fn ensure_page_locked<F, E>(&self, lock_ref: F) -> Result<()>
    where
        F: FnOnce(&[u8]) -> std::result::Result<PageLockGuard, E>,
        E: std::error::Error + Send + Sync + 'static,
    {
        let mut page_lock = self.mmap.page_lock_guard.lock().unwrap();

        if page_lock.is_none() {
            let lock = lock_ref(self.mmap.data_ref())
                .map_err(|e| Error::TensorPageLockFailure(Box::new(e)))?;

            *page_lock = Some(Box::new(lock));
        }

        Ok(())
    }
}

pub(crate) fn open_safetensors_file<P: AsRef<Path>>(path: P) -> Result<HashMap<String, Tensor>> {
    let mmap = Arc::new(TensorDataMmap::new(path)?);
    let data_ref: &'static [u8] = unsafe { std::mem::transmute(mmap.data_ref()) };

    Ok(SafeTensors::deserialize(data_ref)?
        .tensors()
        .into_iter()
        .map(|(name, view)| {
            (
                name.clone(),
                Tensor {
                    name,
                    view: Arc::new(view),
                    mmap: Arc::clone(&mmap),
                },
            )
        })
        .collect())
}

/// Because munmap takes a long time for such large files, we drop them is a thread instead
pub(crate) struct TensorDataMmap {
    inner: Option<Mmap>,
    page_lock_guard: Mutex<Option<PageLockGuard>>,
}

impl TensorDataMmap {
    fn new(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut options = MmapOptions::new();
        options.huge(Some(30));

        let map = unsafe { options.map(&fs::File::open(path)?)? };
        Ok(Self {
            inner: Some(map),
            page_lock_guard: Mutex::new(None),
        })
    }

    fn data_ref(&self) -> &[u8] {
        &self.inner.as_ref().unwrap()[..]
    }
}

impl Drop for TensorDataMmap {
    fn drop(&mut self) {
        drop(self.page_lock_guard.lock().unwrap().take());
        let map = self.inner.take();
        std::thread::spawn(move || map);
    }
}
