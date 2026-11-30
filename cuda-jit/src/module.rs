use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use cudarc::driver::{result, sys};

use crate::device::Context;
use crate::{CudaJitError, Function, Result};

pub(crate) struct ModuleInner {
    pub(crate) cu_module: sys::CUmodule,
    pub(crate) _context: Arc<Context>,
}

pub struct Module {
    pub(crate) functions: HashMap<String, Function>,
    pub(crate) _inner: Rc<ModuleInner>,
}

impl Module {
    pub fn get<S: AsRef<str>>(&self, func_name: S) -> Result<&Function> {
        self.functions
            .get(func_name.as_ref())
            .ok_or_else(|| CudaJitError::KernelMissing(func_name.as_ref().to_string()))
    }
}

impl AsRef<Module> for Module {
    fn as_ref(&self) -> &Module {
        self
    }
}

impl Drop for ModuleInner {
    fn drop(&mut self) {
        unsafe { result::module::unload(self.cu_module) }.unwrap();
    }
}
