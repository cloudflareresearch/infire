use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char};
use std::mem::{MaybeUninit, transmute};

use cudarc::nvrtc;
use cudarc::nvrtc::sys::{self, nvrtcProgram};

use crate::{CudaJitError, Result};

#[derive(Default, Clone, Copy)]
pub enum NvrtcArch {
    Sm80,
    #[default]
    Sm90a,
    Sm100a,
}

impl AsRef<str> for NvrtcArch {
    fn as_ref(&self) -> &str {
        match self {
            NvrtcArch::Sm80 => "sm_80",
            NvrtcArch::Sm90a => "sm_90a",
            NvrtcArch::Sm100a => "sm_100a",
        }
    }
}

/// JIT compiled PTX program. Use [`ProgBuilder`] to compile.
pub struct Program {
    cubin: Vec<c_char>,
    lowered: HashMap<String, String>,
    build_log: String,
}

impl Program {
    /// Return the compiled PTX.
    pub fn ptx(&self) -> &[c_char] {
        &self.cubin
    }

    /// Get the alias of a previously lowered symbol.
    pub fn lowered_alias(&self, name: &str) -> Option<&str> {
        self.lowered.get(name).map(|s| s.as_str())
    }

    /// Get the build (warning) log for the program.
    pub fn log(&self) -> &str {
        &self.build_log
    }
}

pub struct ProgBuilder {
    prog: nvrtcProgram,
    arch: Option<NvrtcArch>,
    lowered: HashMap<String, CString>,
    includes: Vec<String>,
    defines: Vec<String>,
}

impl Drop for ProgBuilder {
    fn drop(&mut self) {
        unsafe { nvrtc::result::destroy_program(self.prog).unwrap() }
    }
}

impl ProgBuilder {
    /// Create a new [`ProgBuilder`] from the provided cuda source and headers.
    pub fn from_cuda<S: AsRef<CStr>>(source: S, headers: &[(&str, S)]) -> Result<ProgBuilder> {
        let (header_names, header_ptrs): (Vec<_>, Vec<_>) = headers
            .iter()
            .map(|(name, header)| (CString::new(*name).unwrap(), (header.as_ref().as_ptr())))
            .unzip();

        let header_names_ptrs: Vec<_> =
            header_names.iter().map(|n| n.as_c_str().as_ptr()).collect();

        let mut prog = MaybeUninit::uninit();

        let num_headers = headers.len();

        let prog = unsafe {
            sys::nvrtcCreateProgram(
                prog.as_mut_ptr(),
                source.as_ref().as_ptr(),
                std::ptr::null(),
                num_headers as _,
                header_ptrs.as_ptr(),
                header_names_ptrs.as_ptr(),
            )
            .result()?;
            prog.assume_init()
        };

        Ok(ProgBuilder {
            prog,
            arch: None,
            lowered: HashMap::new(),
            includes: Vec::new(),
            defines: Vec::new(),
        })
    }

    /// Compile for the specified architeture.
    pub fn arch(mut self, arch: NvrtcArch) -> Self {
        self.arch = Some(arch);
        self
    }

    /// Include paths to search.
    pub fn include<S: Into<String>, I: IntoIterator<Item = S>>(mut self, incs: I) -> Self {
        self.includes.extend(incs.into_iter().map(|i| i.into()));

        self
    }

    pub fn define<S: Into<String>>(mut self, def: S) -> Self {
        self.defines.push(def.into());

        self
    }

    pub fn lower_symbol<S: Into<String>, A: Into<String>>(mut self, sym: S, alias: A) -> Self {
        let val = sym.into();
        let key = alias.into();
        self.lowered.insert(key, CString::new(val).unwrap());

        self
    }

    /// Lower C++ symbols (i.e. symbols that aren't `extern "C"`).
    pub fn lower_symbols<'a, S: AsRef<str>, I: IntoIterator<Item = (S, Option<&'a str>)>>(
        mut self,
        syms: I,
    ) -> Self {
        for (sym, alias) in syms {
            let val = sym.as_ref().to_string();
            let key = alias.map(|a| a.to_string()).unwrap_or_else(|| val.clone());
            self.lowered.insert(key, CString::new(val).unwrap());
        }

        self
    }

    /// Compile the provided program.
    pub fn compile(mut self) -> Result<Program> {
        let mut opts: Vec<String> = Vec::new();

        // Advise the compiler what symbols needs to be lowered before compilation
        for to_lower in self.lowered.values() {
            unsafe {
                sys::nvrtcAddNameExpression(self.prog, to_lower.as_ptr()).result()?;
            }
        }

        opts.push(format!("-arch={}", self.arch.unwrap_or_default().as_ref()));

        for include in self.includes.iter() {
            opts.push(format!("-I={include}"));
        }

        for define in self.defines.iter() {
            opts.push(format!("--define-macro={}", define));
        }

        opts.push("-lineinfo".into());

        opts.push("-minimal".into());

        opts.push("--use_fast_math".into());

        opts.push("--split-compile=64".into());

        opts.push("--std=c++20".into());

        let get_log = || -> Result<String> {
            let mut log = unsafe {
                transmute::<Vec<c_char>, Vec<u8>>(nvrtc::result::get_program_log(self.prog)?)
            };

            log.pop(); // Trailing new line

            Ok(String::from_utf8(log).unwrap())
        };

        let build_res = unsafe { nvrtc::result::compile_program(self.prog, &opts) };
        let build_log = get_log()?;

        if !build_log.is_empty() {
            println!("NVRTC warnings:\n{build_log}");
        }

        if let Err(err) = build_res {
            return Err(CudaJitError::CompilationError(err, build_log));
        };

        let cubin = unsafe {
            let mut cubin_size = MaybeUninit::uninit();

            sys::nvrtcGetCUBINSize(self.prog, cubin_size.as_mut_ptr()).result()?;

            let cubin_size = cubin_size.assume_init();

            let mut cubin = vec![0; cubin_size];

            sys::nvrtcGetCUBIN(self.prog, cubin.as_mut_ptr()).result()?;

            cubin
        };

        // After compilation, but before the program is destroyed, get the lowered symbols
        let lowered = self.lowered.drain().map(|(k, v)| -> Result<_> {
            let mut name = MaybeUninit::uninit();

            unsafe {
                sys::nvrtcGetLoweredName(self.prog, v.as_ptr(), name.as_mut_ptr()).result()?;
            }

            Ok((
                unsafe { CStr::from_ptr(name.assume_init()) }
                    .to_string_lossy()
                    .into_owned(),
                k,
            ))
        });

        Ok(Program {
            cubin,
            lowered: lowered.collect::<Result<_>>()?,
            build_log,
        })
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::{CudaManagedAlloc, Device};

    #[test]
    fn compile_basic_program() {
        let include = cr#"
            typedef float f32;
        "#;

        let cuda = cr#"
            #include "basic_include.h"
        
            extern "C" __global__ void vec_add(f32 *c, f32 const *a, f32 const *b)
            {
                size_t i = blockIdx.x * blockDim.x + threadIdx.x;
                c[i] = a[i] + b[i];
            }
        "#;

        let compiler = ProgBuilder::from_cuda(cuda, &[("basic_include.h", include)]).unwrap();

        let _ = compiler.compile().unwrap();
    }

    #[test]
    fn compile_lowered_program() {
        use allocator_api2::boxed::Box;

        let include = cr#"
            typedef float f32;
        "#;

        let cuda = cr#"
            template<typename T>
            __global__ void vec_add(T *c, T const *a, T const *b)
            {
                unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
                c[i] = a[i] + b[i];
            }
        "#;

        let compiler = ProgBuilder::from_cuda(cuda, &[("basic_include.h", include)])
            .unwrap()
            .lower_symbol("vec_add<float>", "vec_add_f32")
            .lower_symbol("vec_add<double>", "vec_add_f64");

        let prog = compiler.compile().unwrap();

        let device = Device::get(0).unwrap();

        let module = device.load_program(&prog).unwrap();

        {
            let kernel = module.get("vec_add_f32").unwrap();

            let stream = device.new_stream().unwrap();

            let a = Box::new_in([1f32, 2., 3., 4., 5., 6.], CudaManagedAlloc);
            let b = Box::new_in([3f32, 4., 5., 6., 7., 8.], CudaManagedAlloc);
            let mut r = Box::new_in([0f32; 6], CudaManagedAlloc);

            unsafe {
                kernel
                    .launch(
                        &stream,
                        (1, 1, 1),
                        (6, 1, 1),
                        None,
                        0,
                        &mut [
                            &(r.as_mut_ptr() as usize) as *const _ as *mut _,
                            &(a.as_ptr() as usize) as *const _ as *mut _,
                            &(b.as_ptr() as usize) as *const _ as *mut _,
                        ],
                    )
                    .unwrap()
            };

            stream.sync().unwrap();

            assert_eq!(&r[..], &[4., 6., 8., 10., 12., 14.]);
        }

        {
            let kernel = module.get("vec_add_f64").unwrap();

            let stream = device.new_stream().unwrap();

            let a = Box::new_in([1f64, 2., 3., 4., 5., 6.], CudaManagedAlloc);
            let b = Box::new_in([3f64, 4., 5., 6., 7., 8.], CudaManagedAlloc);
            let mut r = Box::new_in([0f64; 6], CudaManagedAlloc);

            unsafe {
                kernel
                    .launch(
                        &stream,
                        (1, 1, 1),
                        (6, 1, 1),
                        None,
                        0,
                        &mut [
                            &(r.as_mut_ptr() as usize) as *const _ as *mut _,
                            &(a.as_ptr() as usize) as *const _ as *mut _,
                            &(b.as_ptr() as usize) as *const _ as *mut _,
                        ],
                    )
                    .unwrap()
            };

            stream.sync().unwrap();

            assert_eq!(&r[..], &[4., 6., 8., 10., 12., 14.]);
        }
    }
}
