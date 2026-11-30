use std::ffi::CStr;
use std::hint::black_box;

use crate::{AsKernelParam, Module, NvrtcArch, ProgBuilder, Program, Result, Stream};

pub struct KernelCall<'m, 's, 'p> {
    module: &'m Module,
    kernel_name: &'s str,
    args: Vec<&'p dyn AsKernelParam>,
    smem: usize,
    grid_x: usize,
    grid_y: usize,
    grid_z: usize,
    block_x: usize,
    cluster_x: Option<usize>,
}

impl<'m, 's, 'p> KernelCall<'m, 's, 'p> {
    pub fn new(module: &'m Module, kernel_name: &'s str, args: Vec<&'p dyn AsKernelParam>) -> Self {
        Self {
            module,
            kernel_name,
            args,
            smem: 0,
            grid_x: 1,
            grid_y: 1,
            grid_z: 1,
            block_x: 1,
            cluster_x: None,
        }
    }

    pub fn smem(mut self, size: usize) -> Self {
        self.smem = size;

        self
    }

    pub fn grid_x(mut self, size: usize) -> Self {
        self.grid_x = size;

        self
    }

    pub fn grid_y(mut self, size: usize) -> Self {
        self.grid_y = size;

        self
    }

    pub fn grid_z(mut self, size: usize) -> Self {
        self.grid_z = size;

        self
    }

    pub fn block_x(mut self, size: usize) -> Self {
        self.block_x = size;

        self
    }

    pub fn block_x_max_1024(mut self) -> Self {
        self.block_x = 1024;

        self
    }

    pub fn cluster_x(mut self, size: usize) -> Self {
        self.cluster_x = (size != 1).then_some(size);

        self
    }
}

impl KernelCall<'_, '_, '_> {
    pub fn call_in(self, stream: &impl AsRef<Stream>) -> Result<()> {
        let func = self.module.get(self.kernel_name)?;

        // NOTE: rust compiler is getting to agressive optimising those away if they are computed
        // in the release builds, so we black box everything as a precaution measure.
        let grid_x = black_box(self.grid_x.try_into().unwrap());
        let grid_y = black_box(self.grid_y.try_into().unwrap());
        let grid_z = black_box(self.grid_z.try_into().unwrap());
        let block_x = black_box(self.block_x.try_into().unwrap());
        let smem = black_box(self.smem.try_into().unwrap());
        let cluster_x = black_box(self.cluster_x.map(|x| x.try_into().unwrap()));

        let mut params = self
            .args
            .into_iter()
            .map(|p| p.as_kernel_param())
            .collect::<Vec<_>>();

        let res = unsafe {
            func.launch(
                stream.as_ref(),
                (grid_x, grid_y, grid_z),
                (block_x, 1, 1),
                cluster_x.map(|cluster_x| (cluster_x, 1, 1)),
                smem,
                params.as_mut_slice(),
            )
        };
        if res.is_err() {
            eprintln!(
                "[launch-fail] kernel={:?} grid=({},{},{}) block={} cluster={:?} smem={} err={:?}",
                self.kernel_name, grid_x, grid_y, grid_z, block_x, cluster_x, smem, res
            );
        }
        res
    }
}

pub fn compile_program<S>(
    src: S,
    includes: &[(&str, S)],
    lower_symbols: impl FnOnce(ProgBuilder) -> ProgBuilder,
) -> Result<Program>
where
    S: AsRef<CStr>,
{
    let builder = ProgBuilder::from_cuda(src, includes)?
        .arch(NvrtcArch::Sm90a)
        .include(["/usr/local/cuda/include", "/usr/local/cuda/include/cccl"]);

    let builder = lower_symbols(builder);

    builder.compile()
}

#[macro_export]
#[doc(hidden)]
macro_rules! __gpu {
    ( $module:ident.$func:ident( $($args:expr),*) ) => {
        {
            gpu!($module, stringify!($func), args: ($($args),*))
        }
    };

    ( $module:ident, $func:expr,  args: ( $($args:expr),*) ) => {
        {
            use $crate::AsKernelParam;

            $crate::KernelCall::new(
                $module.as_ref(),
                $func,
                [
                    $(
                        // NOTE: prevent arg being optimised out in release
                        std::hint::black_box($args as &dyn AsKernelParam)
                    ),*
                ].into_iter().collect()
            )
        }
    }
}

#[macro_export]
#[doc(hidden)]
macro_rules! __include_cstr {
    ($file:expr $(,)?) => {
        const {
            let cstr = concat!(include_str!($file), '\0');
            let Ok(cstr) = ::std::ffi::CStr::from_bytes_with_nul(cstr.as_bytes()) else {
                panic!("Not a valid CStr source");
            };
            cstr
        }
    };
}

#[doc(inline)]
pub use {__gpu as gpu, __include_cstr as include_cstr};
