use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ptr::{null, null_mut};

use cudarc::cublaslt::sys::{
    self, cublasComputeType_t, cublasLtHandle_t, cublasLtMatmulAlgo_t, cublasLtMatmulDesc_t,
    cublasLtMatmulPreference_t, cublasLtMatrixLayout_t, cublasLtMatrixLayoutAttribute_t,
    cublasLtMatrixTransformDesc_t, cublasLtOrder_t, cudaDataType_t,
};
use half::bf16;

use super::Result;
use crate::Stream;

pub struct CublasLt(cublasLtHandle_t);

impl CublasLt {
    pub fn new() -> Result<Self> {
        let mut handle = MaybeUninit::uninit();

        unsafe { sys::cublasLtCreate(handle.as_mut_ptr()).result()? };

        let handle = unsafe { handle.assume_init() };

        Ok(CublasLt(handle))
    }

    /// Perform a matrix multiplication using CublasLT.
    ///
    /// Output: `res (+)= alpha * (a X b)` where and `a` is an `m x k` row major matrix, `b` is an `k x n` column major matrix and `res` is a `m x n` row major matrix.
    ///
    /// # Safety
    ///
    /// Assumes all `DevBoxes` point to valid memory locations with proper bounds and will remain valid until operation completes on the stream asynchronously.
    /// self, should also outlive all cublaslt operations.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul<T, W>(
        &self,
        res: u64,
        alpha: f32,
        a: u64,
        b: u64,
        m: usize,
        n: usize,
        k: usize,
        a_ld: Option<usize>,
        b_ld: Option<usize>,
        c_ld: Option<usize>,
        accumulate: bool,
    ) -> CublasLtMatmul<'_, T, W>
    where
        T: CublasLtDType,
        W: CublasLtDType,
    {
        CublasLtMatmul {
            cublaslt: self,
            res,
            a,
            b,
            alpha,
            m,
            n,
            k,
            a_ld,
            b_ld,
            c_ld,
            accumulate,
            batch: None,
            _types: PhantomData,
        }
    }

    /// Strided-batched GEMM: `batch` independent m×k @ k×n products whose
    /// A/B/C base pointers advance by `stride_a/b/c` elements per batch.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_batched<T, W>(
        &self,
        res: u64,
        alpha: f32,
        a: u64,
        b: u64,
        m: usize,
        n: usize,
        k: usize,
        a_ld: Option<usize>,
        b_ld: Option<usize>,
        c_ld: Option<usize>,
        batch: usize,
        stride_a: usize,
        stride_b: usize,
        stride_c: usize,
    ) -> CublasLtMatmul<'_, T, W>
    where
        T: CublasLtDType,
        W: CublasLtDType,
    {
        CublasLtMatmul {
            cublaslt: self,
            res,
            a,
            b,
            alpha,
            m,
            n,
            k,
            a_ld,
            b_ld,
            c_ld,
            accumulate: false,
            batch: Some((batch, stride_a, stride_b, stride_c)),
            _types: PhantomData,
        }
    }

    /// Perform a matrix transposition using CublasLT.
    ///
    /// # Safety
    ///
    /// Assumes all `DevBoxes` point to valid memory locations with proper bounds and will remain valid until operation completes on the stream asynchronously.
    /// self, should also outlive all cublaslt operations.
    pub unsafe fn transpose<T>(
        &self,
        res: u64,
        mat: u64,
        m: usize,
        k: usize,
        ld: usize,
    ) -> CublasLtTranspose<'_, T> {
        CublasLtTranspose {
            cublaslt: self,
            res,
            mat,
            m,
            k,
            ld,
            _types: PhantomData,
        }
    }
}

impl Drop for CublasLt {
    fn drop(&mut self) {
        unsafe { sys::cublasLtDestroy(self.0).result().unwrap() }
    }
}

pub struct CublasLtMatmul<'c, T, W> {
    cublaslt: &'c CublasLt,
    res: u64,
    alpha: f32,
    a: u64,
    b: u64,
    m: usize,
    n: usize,
    k: usize,
    a_ld: Option<usize>,
    b_ld: Option<usize>,
    c_ld: Option<usize>,
    accumulate: bool,
    /// Strided-batch config: (count, stride per matrix in elements) for
    /// A/B/C respectively; None = plain single GEMM.
    batch: Option<(usize, usize, usize, usize)>,
    _types: PhantomData<(T, W)>,
}

impl<T, W> CublasLtMatmul<'_, T, W>
where
    T: CublasLtDType,
    W: CublasLtDType,
{
    pub fn call_in(self, algo: Option<&CubalsLtAlgo>, stream: &impl AsRef<Stream>) -> Result<()> {
        let beta = if self.accumulate { 1.0f32 } else { 0.0f32 };

        let matmul_desc = MatmulDesc::new(
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            cudaDataType_t::CUDA_R_32F,
        )?;

        let layout_a = MatrixLayout::new(W::TYPE, self.k, self.m, self.a_ld, false)?;
        let layout_b = MatrixLayout::new(W::TYPE, self.n, self.k, self.b_ld, true)?;
        let layout_c = MatrixLayout::new(T::TYPE, self.n, self.m, self.c_ld, false)?;

        if let Some((count, sa, sb, sc)) = self.batch {
            layout_a.set_batched(count, sa)?;
            layout_b.set_batched(count, sb)?;
            layout_c.set_batched(count, sc)?;
        }

        unsafe {
            sys::cublasLtMatmul(
                self.cublaslt.0,
                matmul_desc.0,
                &self.alpha as *const _ as *const _,
                self.b as _,
                layout_b.0,
                self.a as _,
                layout_a.0,
                &beta as *const _ as *const _,
                self.res as _,
                layout_c.0,
                self.res as _,
                layout_c.0,
                algo.map(|v| &v.0 as *const _).unwrap_or_default(),
                std::ptr::null_mut(),
                0,
                stream.as_ref().stream as _,
            )
            .result()?
        };

        Ok(())
    }

    // Get the best heuristic that doesn't use reduction and is therefore determenistic
    pub fn hueristic(&self) -> Result<Option<CubalsLtAlgo>> {
        let matmul_desc = MatmulDesc::new(
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            cudaDataType_t::CUDA_R_32F,
        )?;

        let layout_a = MatrixLayout::new(W::TYPE, self.k, self.m, self.a_ld, false)?;
        let layout_b = MatrixLayout::new(W::TYPE, self.n, self.k, self.b_ld, true)?;
        let layout_c = MatrixLayout::new(T::TYPE, self.n, self.m, self.c_ld, false)?;
        if let Some((count, sa, sb, sc)) = self.batch {
            layout_a.set_batched(count, sa)?;
            layout_b.set_batched(count, sb)?;
            layout_c.set_batched(count, sc)?;
        }

        let mut pref = CublasLtPreference::new()?;
        pref.set_preference(CublasLtPreferences::ReductionSchemeNone)?;

        let mut heuristic = MaybeUninit::uninit();

        let mut cnt = 0;

        unsafe {
            sys::cublasLtMatmulAlgoGetHeuristic(
                self.cublaslt.0,
                matmul_desc.0,
                layout_b.0,
                layout_a.0,
                layout_c.0,
                layout_c.0,
                pref.0,
                1,
                heuristic.as_mut_ptr(),
                &mut cnt,
            )
            .result()?;
        }

        if cnt == 0 {
            return Ok(None);
        }

        let heuristic = unsafe { heuristic.assume_init() };
        Ok(Some(CubalsLtAlgo(heuristic.algo)))
    }
}

pub struct CublasLtTranspose<'c, T> {
    cublaslt: &'c CublasLt,
    res: u64,
    mat: u64,
    m: usize,
    k: usize,
    ld: usize,
    _types: PhantomData<T>,
}

impl<T> CublasLtTranspose<'_, T>
where
    T: CublasLtDType,
{
    pub fn call_in(self, stream: &impl AsRef<Stream>) -> Result<()> {
        let desc = TransformDesc::new(cudaDataType_t::CUDA_R_32F)?;

        let layout_mat = MatrixLayout::new(T::TYPE, self.m, self.k, Some(self.ld), true)?;
        let layout_res = MatrixLayout::new(T::TYPE, self.m, self.k, None, false)?;

        let alpha = 1.0f32;
        let beta = 0.0f32;

        unsafe {
            sys::cublasLtMatrixTransform(
                self.cublaslt.0,
                desc.0,
                &alpha as *const _ as *const _,
                self.mat as _,
                layout_mat.0,
                &beta as *const _ as *const _,
                null(),
                null_mut(),
                self.res as _,
                layout_res.0 as _,
                stream.as_ref().stream as _,
            )
            .result()?
        };

        Ok(())
    }
}

struct MatmulDesc(cublasLtMatmulDesc_t);

impl MatmulDesc {
    fn new(compute_type: cublasComputeType_t, scale_type: cudaDataType_t) -> Result<Self> {
        let mut handle = MaybeUninit::uninit();

        unsafe {
            sys::cublasLtMatmulDescCreate(handle.as_mut_ptr(), compute_type, scale_type).result()?
        };

        let handle = unsafe { handle.assume_init() };

        Ok(MatmulDesc(handle))
    }
}

impl Drop for MatmulDesc {
    fn drop(&mut self) {
        unsafe { sys::cublasLtMatmulDescDestroy(self.0).result().unwrap() }
    }
}

struct TransformDesc(cublasLtMatrixTransformDesc_t);

impl TransformDesc {
    fn new(scale_type: cudaDataType_t) -> Result<Self> {
        let mut handle = MaybeUninit::uninit();

        unsafe {
            sys::cublasLtMatrixTransformDescCreate(handle.as_mut_ptr(), scale_type).result()?
        };

        let handle = unsafe { handle.assume_init() };

        Ok(TransformDesc(handle))
    }
}

impl Drop for TransformDesc {
    fn drop(&mut self) {
        unsafe {
            sys::cublasLtMatrixTransformDescDestroy(self.0)
                .result()
                .unwrap()
        }
    }
}

struct MatrixLayout(cublasLtMatrixLayout_t);

impl MatrixLayout {
    fn new(
        data_type: cudaDataType_t,
        rows: usize,
        cols: usize,
        ld: Option<usize>,
        row_major: bool,
    ) -> Result<Self> {
        let mut handle = MaybeUninit::uninit();

        let ld = ld.unwrap_or(if row_major { cols } else { rows });

        unsafe {
            sys::cublasLtMatrixLayoutCreate(
                handle.as_mut_ptr(),
                data_type,
                rows as u64,
                cols as u64,
                ld as i64,
            )
            .result()?
        };

        let handle = unsafe { handle.assume_init() };

        let layout = MatrixLayout(handle);

        // CublasLT is col major by default
        if row_major {
            let order = cublasLtOrder_t::CUBLASLT_ORDER_ROW;

            unsafe {
                sys::cublasLtMatrixLayoutSetAttribute(
                    handle,
                    cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_ORDER,
                    &order as *const _ as *const _,
                    size_of_val(&order),
                )
                .result()?
            };
        }

        Ok(layout)
    }

    /// Strided-batched layout: `batch_count` matrices of `rows`x`cols` each,
    /// `batch_stride` elements apart.
    fn set_batched(&self, batch_count: usize, batch_stride: usize) -> Result<()> {
        let count = batch_count as i32;
        let stride = batch_stride as i64;
        unsafe {
            sys::cublasLtMatrixLayoutSetAttribute(
                self.0,
                cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                &count as *const _ as *const _,
                size_of_val(&count),
            )
            .result()?;
            sys::cublasLtMatrixLayoutSetAttribute(
                self.0,
                cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &stride as *const _ as *const _,
                size_of_val(&stride),
            )
            .result()?;
        }
        Ok(())
    }
}

impl Drop for MatrixLayout {
    fn drop(&mut self) {
        unsafe { sys::cublasLtMatrixLayoutDestroy(self.0).result().unwrap() }
    }
}

pub trait CublasLtDType {
    const TYPE: cudaDataType_t;
}

impl CublasLtDType for u8 {
    const TYPE: cudaDataType_t = cudaDataType_t::CUDA_R_8U;
}

impl CublasLtDType for u32 {
    const TYPE: cudaDataType_t = cudaDataType_t::CUDA_R_32U;
}

impl CublasLtDType for bf16 {
    const TYPE: cudaDataType_t = cudaDataType_t::CUDA_R_16BF;
}

impl CublasLtDType for f32 {
    const TYPE: cudaDataType_t = cudaDataType_t::CUDA_R_32F;
}

#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct CubalsLtAlgo(cublasLtMatmulAlgo_t);

struct CublasLtPreference(cublasLtMatmulPreference_t);

#[allow(dead_code)]
enum CublasLtPreferences {
    MaxWorkspaceBytes(usize),
    ReductionSchemeNone,
}

impl CublasLtPreference {
    fn new() -> Result<Self> {
        let mut pref = MaybeUninit::uninit();

        unsafe { sys::cublasLtMatmulPreferenceCreate(pref.as_mut_ptr()).result()? };

        let pref = unsafe { pref.assume_init() };

        Ok(Self(pref))
    }

    fn set_preference(&mut self, preference: CublasLtPreferences) -> Result<()> {
        use cudarc::cublaslt::sys::cublasLtMatmulPreferenceAttributes_t::*;
        use cudarc::cublaslt::sys::cublasLtReductionScheme_t::*;

        match &preference {
            CublasLtPreferences::MaxWorkspaceBytes(size) => unsafe {
                sys::cublasLtMatmulPreferenceSetAttribute(
                    self.0,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    size as *const _ as *const _,
                    size_of_val(size),
                )
            },
            CublasLtPreferences::ReductionSchemeNone => unsafe {
                sys::cublasLtMatmulPreferenceSetAttribute(
                    self.0,
                    CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                    &CUBLASLT_REDUCTION_SCHEME_NONE as *const _ as *const _,
                    size_of_val(&CUBLASLT_REDUCTION_SCHEME_NONE),
                )
            },
        }
        .result()?;

        Ok(())
    }
}

impl Drop for CublasLtPreference {
    fn drop(&mut self) {
        unsafe {
            sys::cublasLtMatmulPreferenceDestroy(self.0)
                .result()
                .unwrap()
        }
    }
}
