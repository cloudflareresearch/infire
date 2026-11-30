use std::marker::PhantomData;

use cuda_jit::{Stream, gpu};
use infire_model_bundle::DType;

use crate::Result;
#[cfg(test)]
use crate::TOKENS_PER_PAGE;
use crate::cuda::kernels::{CudaKernels, KernelLauncher, PrefillInstruction};
use crate::cuda::loader::CacheLayerConfig;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

// Independent logical-token -> physical-byte oracle, inverse of the retained
// CUDA transpose's tagged PV image. Token pairs follow FP8 WGMMA core matrices.
#[cfg(test)]
pub(crate) const FP8_V_TOKEN_INDEX: [usize; 32] = [
    0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 16, 17, 20, 21, 24, 25, 28, 29, 18, 19,
    22, 23, 26, 27, 30, 31,
];

/// Gathers the paged MLA latent (`kv_c | k_pe`) for every prefill slot's entire
/// attended history into DENSE contiguous buffers so the `kv_b_proj`
/// up-projections can run as single tensor-core GEMMs. Representative-per-slot
/// histories are packed consecutively (`mla_dense_base`).
///
/// - `kv_c_g`: dense `[total, kv_lora]`.
/// - `k_pe_g`: dense `[total, qk_rope]`.
pub struct GatherMlaLatentKernelLauncher<T> {
    kernel_name: String,
    _d: PhantomData<T>,
}

impl<T: GpuDTypeSupport> GatherMlaLatentKernelLauncher<T> {
    pub fn new(kv_lora: usize, qk_rope: usize, max_pos: usize) -> Self {
        let kernel_name = format!("gather_mla_latent<{kv_lora},{qk_rope},{max_pos},false>");
        Self {
            kernel_name,
            _d: PhantomData,
        }
    }

    pub fn with_fp8_cache(mut self) -> Self {
        assert_eq!(T::DTYPE, DType::Bfloat16);
        self.kernel_name = self.kernel_name.replace(",false>", ",true>");
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        kv_c_g: &TensorView<T>,
        k_pe_g: &TensorView<T>,
        key_cache: &TensorView<u8>,
        params: &TensorView<PrefillInstruction>,
        alloc_map: &TensorView<u32>,
        latent_cache: CacheLayerConfig,
        num_instructions: usize,
        num_pages: usize,
    ) -> Result<()> {
        let total_cache_layers = latent_cache.total_cache_layers;
        let latent_cache_layer = latent_cache.cache_layer;

        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                kv_c_g,
                k_pe_g,
                key_cache,
                params,
                alloc_map,
                &total_cache_layers,
                &latent_cache_layer
            )
        )
        .grid_x(num_pages)
        .grid_z(num_instructions)
        .block_x(1024)
        .call_in(stream)?;

        Ok(())
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for GatherMlaLatentKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

pub struct OverlayMlaCurrentLatentKernelLauncher<T> {
    kernel_name: String,
    q_lora: usize,
    kv_lora: usize,
    qk_rope: usize,
    _d: PhantomData<T>,
}

impl<T: GpuDTypeSupport> OverlayMlaCurrentLatentKernelLauncher<T> {
    pub fn new(q_lora: usize, kv_lora: usize, qk_rope: usize) -> Self {
        Self {
            kernel_name: format!("overlay_mla_current_latent<{q_lora},{kv_lora},{qk_rope}>"),
            q_lora,
            kv_lora,
            qk_rope,
            _d: PhantomData,
        }
    }

    /// Overlay current BF16 latents at their full-history dense positions.
    ///
    /// # Safety
    ///
    /// `params[..num_instructions]` must index valid rows of `qkv_latent` and
    /// write only within `kv_c_g`/`k_pe_g`. The output views must not overlap the
    /// input, and all views must belong to `stream`'s device and remain live
    /// until the asynchronous launch completes.
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        kv_c_g: &TensorView<T>,
        k_pe_g: &TensorView<T>,
        qkv_latent: &TensorView<T>,
        params: &TensorView<PrefillInstruction>,
        num_instructions: usize,
    ) -> Result<()> {
        let qkv_stride = qkv_latent.shape()[1];
        assert_eq!(qkv_stride, self.q_lora + self.kv_lora + self.qk_rope);
        assert_eq!(kv_c_g.shape()[1], self.kv_lora);
        assert_eq!(k_pe_g.shape()[1], self.qk_rope);
        assert!(num_instructions <= params.shape()[0]);

        gpu!(
            kernels,
            &self.kernel_name,
            args:(kv_c_g, k_pe_g, qkv_latent, &qkv_stride, params)
        )
        .grid_x(num_instructions)
        .block_x(256)
        .call_in(stream)?;

        Ok(())
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for OverlayMlaCurrentLatentKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

/// Pack batch-ordered BF16 prompt rows into forward sequence order while
/// casting to saturated E4M3 for native dense attention.
#[cfg(test)]
pub struct Fp8Fa3PackQKernelLauncher<T> {
    kernel_name: String,
    _d: PhantomData<T>,
}

#[cfg(test)]
impl<T: GpuDTypeSupport> Fp8Fa3PackQKernelLauncher<T> {
    pub fn new(width: usize) -> Self {
        assert_eq!(T::DTYPE, DType::Bfloat16);
        Self {
            kernel_name: format!("fa3_fp8_pack_q<{width}>"),
            _d: PhantomData,
        }
    }

    /// # Safety
    ///
    /// `params[..num_instructions]` must describe one descending-contiguous
    /// slot, with at most `TOKENS_PER_PAGE` rows per instruction. Its batch
    /// rows and forward-order destinations must fit the live, nonoverlapping
    /// device views. Keep all allocations alive until `stream` completes.
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        dst: &TensorView<u8>,
        src: &TensorView<T>,
        params: &TensorView<PrefillInstruction>,
        num_instructions: usize,
    ) -> Result<()> {
        const ROWS_PER_BLOCK: usize = 8;
        let dst_stride = dst.stride()[0];
        let src_stride = src.stride()[0];
        gpu!(
            kernels,
            &self.kernel_name,
            args:(dst, src, params, &dst_stride, &src_stride, &num_instructions)
        )
        .grid_x(num_instructions)
        .grid_y(TOKENS_PER_PAGE.div_ceil(ROWS_PER_BLOCK))
        .block_x(256)
        .call_in(stream)?;
        Ok(())
    }
}

#[cfg(test)]
impl<T: 'static + Sync + Send> KernelLauncher for Fp8Fa3PackQKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

/// Pack per-head K_nope, shared K_pe, and strided V into separate contiguous
/// saturated-E4M3 FA3 tensors.
pub struct Fp8Fa3PackKvKernelLauncher<T> {
    kernel_name: String,
    heads: usize,
    qk_nope: usize,
    qk_rope: usize,
    v_head: usize,
    blocked_values: bool,
    _d: PhantomData<T>,
}

impl<T: GpuDTypeSupport> Fp8Fa3PackKvKernelLauncher<T> {
    /// # Panics
    ///
    /// Panics if `T` is not BF16, the activation type supported by this packer.
    #[track_caller]
    pub fn new(heads: usize, qk_nope: usize, qk_rope: usize, v_head: usize) -> Self {
        assert_eq!(T::DTYPE, DType::Bfloat16);
        Self {
            kernel_name: format!("fa3_fp8_pack_kv<{heads},{qk_nope},{qk_rope},{v_head}>"),
            heads,
            qk_nope,
            qk_rope,
            v_head,
            blocked_values: false,
            _d: PhantomData,
        }
    }

    /// Retain row-major K/K-pe, but store V as [block32, head, channel, packed-token32].
    /// The inner token pairs follow the native FP8 PV operand's byte order.
    /// This reinterprets the same allocation; no history padding is allocated.
    ///
    /// # Panics
    ///
    /// Panics unless the value head width covers whole 32-channel blocks.
    #[track_caller]
    pub fn with_blocked_values(mut self) -> Self {
        assert!(self.v_head.is_multiple_of(32));
        self.kernel_name = format!(
            "fa3_fp8_pack_kv_blocked_v<{},{},{},{}>",
            self.heads, self.qk_nope, self.qk_rope, self.v_head
        );
        self.blocked_values = true;
        self
    }

    /// Write a logical suffix into V. K/K-pe outputs are already sliced to the
    /// suffix; `dst_offset` is relative to the V view. Blocked V must retain
    /// its full allocation origin, and its last32-token block's unused tail
    /// is zero-filled. Row-major V may use a sliced view with offset zero.
    ///
    /// # Safety
    ///
    /// Inputs cover `rows` initialized BF16 rows with unit column strides.
    /// Outputs are correctly shaped and disjoint from inputs and each other.
    /// Blocked V contains the initialized prefix preceding `dst_offset` and
    /// covers whole32-token blocks. All views belong to `stream`'s device,
    /// have no unordered accesses, and remain live until `stream` finishes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_at(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        k_dst: &TensorView<u8>,
        k_pe_dst: &TensorView<u8>,
        v_dst: &TensorView<u8>,
        k_nope: &TensorView<T>,
        k_pe: &TensorView<T>,
        v_src: &TensorView<T>,
        rows: usize,
        dst_offset: usize,
    ) -> Result<()> {
        let end = dst_offset.checked_add(rows).ok_or_else(|| {
            crate::InfireError::InvalidExecutionConfig("FP8 KV suffix end overflows usize".into())
        })?;
        let Some((k_width, v_width)) = self
            .heads
            .checked_mul(self.qk_nope)
            .zip(self.heads.checked_mul(self.v_head))
        else {
            return Err(crate::InfireError::InvalidExecutionConfig(
                "FP8 KV head widths overflow usize".into(),
            ));
        };
        if v_dst.shape().dim() != 2
            || v_dst.shape()[1] != v_width
            || v_dst.stride()[0] != v_width
            || v_dst.stride()[1] != 1
            || end > v_dst.shape()[0]
            || (self.blocked_values && !v_dst.shape()[0].is_multiple_of(32))
        {
            return Err(crate::InfireError::InvalidExecutionConfig(format!(
                "invalid FP8 V output geometry: shape={:?}, stride={:?}, offset={dst_offset}, rows={rows}, blocked={}",
                v_dst.shape(),
                v_dst.stride(),
                self.blocked_values
            )));
        }
        for (view, width) in [(k_dst, k_width), (k_pe_dst, self.qk_rope)] {
            if view.shape().dim() != 2
                || rows > view.shape()[0]
                || view.shape()[1] != width
                || view.stride()[0] != width
                || view.stride()[1] != 1
            {
                return Err(crate::InfireError::InvalidExecutionConfig(format!(
                    "invalid FP8 K output geometry: shape={:?}, stride={:?}, width={width}, rows={rows}",
                    view.shape(),
                    view.stride()
                )));
            }
        }
        for (view, width) in [(k_nope, k_width), (k_pe, self.qk_rope), (v_src, v_width)] {
            if view.shape().dim() != 2
                || rows > view.shape()[0]
                || width > view.shape()[1]
                || view.stride()[1] != 1
            {
                return Err(crate::InfireError::InvalidExecutionConfig(format!(
                    "invalid BF16 KV input geometry: shape={:?}, stride={:?}, width={width}, rows={rows}",
                    view.shape(),
                    view.stride()
                )));
            }
        }
        if rows == 0 {
            return Ok(());
        }
        let k_nope_stride = k_nope.stride()[0];
        let k_pe_stride = k_pe.stride()[0];
        let v_src_stride = v_src.stride()[0];
        if !self.blocked_values {
            const ROWS_PER_BLOCK: usize = 8;
            let v_suffix = v_dst.slice(dst_offset..end);
            gpu!(
                kernels,
                &self.kernel_name,
                args:(k_dst, k_pe_dst, &v_suffix, k_nope, k_pe, v_src,
                    &k_nope_stride, &k_pe_stride, &v_src_stride, &rows)
            )
            .grid_x(rows.div_ceil(ROWS_PER_BLOCK))
            .grid_y(self.heads)
            .block_x(ROWS_PER_BLOCK * 32)
            .call_in(stream)?;
            return Ok(());
        }
        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                k_dst, k_pe_dst, v_dst, k_nope, k_pe, v_src,
                &k_nope_stride, &k_pe_stride, &v_src_stride, &rows, &dst_offset
            )
        )
        .grid_x((dst_offset % 32 + rows).div_ceil(32))
        .grid_y(self.heads)
        .block_x(256)
        .call_in(stream)?;
        Ok(())
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for Fp8Fa3PackKvKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

/// Reverse the packed forward-order BF16 FA3 output back to the current batch
/// row order using the same instruction mapping as Q packing.
#[cfg(test)]
pub struct Fa3MlaUnpackOKernelLauncher<T> {
    kernel_name: String,
    _d: PhantomData<T>,
}

#[cfg(test)]
impl<T: GpuDTypeSupport> Fa3MlaUnpackOKernelLauncher<T> {
    pub fn new(width: usize) -> Self {
        assert_eq!(T::DTYPE, DType::Bfloat16);
        Self {
            kernel_name: format!("fa3_mla_unpack_o<{width}>"),
            _d: PhantomData,
        }
    }

    /// # Safety
    ///
    /// `params[..num_instructions]` must describe one descending-contiguous
    /// slot, with at most `TOKENS_PER_PAGE` rows per instruction. Its packed
    /// input rows and batch destinations must fit the live, nonoverlapping
    /// device views. Keep all allocations alive until `stream` completes.
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        dst: &TensorView<T>,
        src: &TensorView<T>,
        params: &TensorView<PrefillInstruction>,
        num_instructions: usize,
    ) -> Result<()> {
        const ROWS_PER_BLOCK: usize = 8;
        let dst_stride = dst.stride()[0];
        let src_stride = src.stride()[0];
        gpu!(
            kernels,
            &self.kernel_name,
            args:(dst, src, params, &dst_stride, &src_stride, &num_instructions)
        )
        .grid_x(num_instructions)
        .grid_y(TOKENS_PER_PAGE.div_ceil(ROWS_PER_BLOCK))
        .block_x(256)
        .call_in(stream)?;
        Ok(())
    }
}

#[cfg(test)]
impl<T: 'static + Sync + Send> KernelLauncher for Fa3MlaUnpackOKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::cuda::context::CudaContext;
    use crate::cuda::kernels::KernelCompiler;
    use half::bf16;

    fn finite_e4m3_value(bits: u8) -> bf16 {
        let magnitude = bits & 0x7f;
        assert!(magnitude <= 0x7e);
        let exponent = magnitude >> 3;
        let mantissa = magnitude & 7;
        let value = if exponent == 0 {
            f32::from(mantissa) / 512.0
        } else {
            (1.0 + f32::from(mantissa) / 8.0) * 2.0_f32.powi(i32::from(exponent) - 7)
        };
        bf16::from_f32(if bits & 0x80 == 0 { value } else { -value })
    }

    fn finite_e4m3_rounding_table() -> Vec<u8> {
        // Independent nearest-even selection among finite decoded E4M3 values.
        let magnitudes = (0..=0x7e)
            .map(|bits| finite_e4m3_value(bits).to_f32())
            .collect::<Vec<_>>();
        let mut quantized = vec![0_u8; 65536];
        for bits in 0_u16..0x7f80 {
            let value = bf16::from_bits(bits).to_f32().min(448.0);
            let closest = (0..magnitudes.len())
                .min_by(|&a, &b| {
                    (magnitudes[a] - value)
                        .abs()
                        .total_cmp(&(magnitudes[b] - value).abs())
                        .then((a & 1).cmp(&(b & 1)))
                        .then(a.cmp(&b))
                })
                .unwrap() as u8;
            quantized[usize::from(bits)] = closest;
            quantized[usize::from(bits | 0x8000)] = closest | 0x80;
        }
        quantized
    }

    #[test]
    fn fp8_kv_pack_rejects_invalid_suffix_geometry_without_writes() {
        const ROWS: usize = 32;
        const WIDTH: usize = 128;
        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        let packers = [
            Fp8Fa3PackKvKernelLauncher::<bf16>::new(1, WIDTH, 64, WIDTH),
            Fp8Fa3PackKvKernelLauncher::<bf16>::new(1, WIDTH, 64, WIDTH).with_blocked_values(),
        ];
        let kernels = KernelCompiler::new(packers.iter().map(|p| p as &dyn KernelLauncher))
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        let source = TensorView::<bf16>::calloc(stream, [ROWS, WIDTH]).unwrap();
        let source_pe = source.split_at_col(64).0;
        let key = TensorView::load(stream, &vec![0x7f_u8; ROWS * WIDTH], [ROWS, WIDTH]).unwrap();
        let key_pe = TensorView::load(stream, &vec![0x7f_u8; ROWS * 64], [ROWS, 64]).unwrap();
        let value = TensorView::load(stream, &vec![0x7f_u8; ROWS * WIDTH], [ROWS, WIDTH]).unwrap();
        let expect_invalid = |result: Result<()>| {
            assert!(matches!(
                result,
                Err(crate::InfireError::InvalidExecutionConfig(_))
            ));
        };
        for pack in &packers {
            unsafe {
                for (rows, offset) in [(1, usize::MAX), (1, ROWS), (ROWS + 1, 0)] {
                    expect_invalid(pack.launch_at(
                        &kernels, stream, &key, &key_pe, &value, &source, &source_pe, &source,
                        rows, offset,
                    ));
                }
                expect_invalid(pack.launch_at(
                    &kernels,
                    stream,
                    &key,
                    &key_pe,
                    &value.get(0),
                    &source,
                    &source_pe,
                    &source,
                    1,
                    0,
                ));
                expect_invalid(pack.launch_at(
                    &kernels,
                    stream,
                    &key.get(0),
                    &key_pe,
                    &value,
                    &source,
                    &source_pe,
                    &source,
                    1,
                    0,
                ));
                expect_invalid(pack.launch_at(
                    &kernels,
                    stream,
                    &key,
                    &key_pe,
                    &value,
                    &source.get(0),
                    &source_pe,
                    &source,
                    1,
                    0,
                ));
                expect_invalid(pack.launch_at(
                    &kernels,
                    stream,
                    &key,
                    &key_pe,
                    &value.split_at_col(WIDTH - 1).0,
                    &source,
                    &source_pe,
                    &source,
                    1,
                    0,
                ));
                if pack.blocked_values {
                    expect_invalid(pack.launch_at(
                        &kernels,
                        stream,
                        &key,
                        &key_pe,
                        &value.slice(..ROWS - 1),
                        &source,
                        &source_pe,
                        &source,
                        1,
                        0,
                    ));
                }
                pack.launch_at(
                    &kernels, stream, &key, &key_pe, &value, &source, &source_pe, &source, 0, ROWS,
                )
                .unwrap();
            }
        }
        for output in [&key, &key_pe, &value] {
            let observed = output.to_page_locked_vec(stream).unwrap();
            stream.sync().unwrap();
            assert!(observed.iter().all(|&byte| byte == 0x7f));
        }
    }

    #[test]
    fn representative_mla_gather_preserves_history_and_guards() {
        const KV_LORA: usize = 512;
        const QK_ROPE: usize = 64;
        const WIDTH: usize = KV_LORA + QK_ROPE;
        const MAX_POS: usize = 1024;
        const PAGE: usize = crate::TOKENS_PER_PAGE;
        const PAGES: usize = 11;
        const LAYERS: usize = 3;
        const LAYER: usize = 1;
        const CAPACITY: usize = 384;
        const OFFSET: usize = 3;
        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        let bf16_gather = GatherMlaLatentKernelLauncher::<bf16>::new(KV_LORA, QK_ROPE, MAX_POS);
        let fp8_gather =
            GatherMlaLatentKernelLauncher::<bf16>::new(KV_LORA, QK_ROPE, MAX_POS).with_fp8_cache();
        let kernels = KernelCompiler::new([
            &bf16_gather as &dyn KernelLauncher,
            &fp8_gather as &dyn KernelLauncher,
        ])
        .compile()
        .unwrap()
        .load_onto_device(&ctx)
        .unwrap();
        let elements = PAGES * LAYERS * PAGE * WIDTH;
        let bf16_cache = (0..elements)
            .map(|i| bf16::from_f32(((i * 37 + 19) % 8191) as f32 / 512.0 - 8.0))
            .collect::<Vec<_>>();
        let fp8_cache = (0..elements)
            .map(|i| ((i * 53 + 17) % 127) as u8 | (((i / 127) & 1) as u8 * 0x80))
            .collect::<Vec<_>>();
        let bf16_t = TensorView::load(stream, &bf16_cache, [elements]).unwrap();
        let bf16_raw = bf16_t.view::<u8, _>([elements * 2]);
        let fp8_t = TensorView::load(stream, &fp8_cache, [elements]).unwrap();
        // Nonidentity physical pages, three interleaved layers, and untouched
        // map entries distinguish logical ordering from physical cache layout.
        let slot3_pages = [7_u32, 1, 5, 0];
        let slot7_pages = [9_u32, 2, 4];
        let mut alloc_map = vec![u32::MAX; 8 * MAX_POS.div_ceil(PAGE)];
        for (slot, pages) in [(3, &slot3_pages[..]), (7, &slot7_pages[..])] {
            let start = slot * MAX_POS.div_ceil(PAGE);
            alloc_map[start..start + pages.len()].copy_from_slice(pages);
        }
        let alloc_t = TensorView::load(stream, &alloc_map, [alloc_map.len()]).unwrap();
        let cache_layer = CacheLayerConfig {
            cache_layer: LAYER,
            total_cache_layers: LAYERS,
            page_cnt: PAGES,
            enable_native_prefill: false,
        };
        // Independently specified histories/bases include a continuation prefix,
        // multiple instructions, a partial final page, and a multi-slot fallback.
        let cases = [
            (
                vec![(3_u16, 192, 1), (3, 128, 64), (3, 64, 64)],
                vec![(3_u16, 193_usize, 0_usize)],
            ),
            (
                vec![
                    (3_u16, 64, 1),
                    (3, 0, 64),
                    (7, 128, 2),
                    (7, 64, 64),
                    (7, 0, 64),
                ],
                vec![(3_u16, 65_usize, 0_usize), (7, 130, 65)],
            ),
        ];
        let sentinel = bf16::from_f32(-17.0);
        for (chunks, histories) in cases {
            let mut batch_position = 0;
            let params = chunks
                .iter()
                .map(|&(slot, position, len)| {
                    let instruction = PrefillInstruction {
                        slot,
                        len: PrefillInstruction::encode_len(len),
                        position: position as u32,
                        batch_position: batch_position as u32,
                    };
                    batch_position += len;
                    instruction
                })
                .collect::<Vec<_>>();
            let params_t = TensorView::load(stream, &params, [params.len()]).unwrap();
            let num_pages = histories
                .iter()
                .map(|&(_, len, _)| len)
                .max()
                .unwrap()
                .div_ceil(PAGE);
            let launch_counts = if histories.len() == 1 {
                vec![1, params.len()]
            } else {
                vec![params.len()]
            };
            for (gather, cache, fp8) in [
                (&bf16_gather, &bf16_raw, false),
                (&fp8_gather, &fp8_t, true),
            ] {
                let mut expected_kv = vec![sentinel; CAPACITY * KV_LORA];
                let mut expected_pe = vec![sentinel; CAPACITY * QK_ROPE];
                for &(slot, history, base) in &histories {
                    let pages = if slot == 3 {
                        &slot3_pages[..]
                    } else {
                        &slot7_pages[..]
                    };
                    for row in 0..history {
                        let physical = pages[row / PAGE] as usize;
                        let src = ((physical * LAYERS + LAYER) * PAGE + row % PAGE) * WIDTH;
                        let dst = OFFSET + base + row;
                        for col in 0..WIDTH {
                            let value = if fp8 {
                                finite_e4m3_value(fp8_cache[src + col])
                            } else {
                                bf16_cache[src + col]
                            };
                            if col < KV_LORA {
                                expected_kv[dst * KV_LORA + col] = value;
                            } else {
                                expected_pe[dst * QK_ROPE + col - KV_LORA] = value;
                            }
                        }
                    }
                }
                for &instructions in &launch_counts {
                    let kv = TensorView::load(
                        stream,
                        &vec![sentinel; CAPACITY * KV_LORA],
                        [CAPACITY, KV_LORA],
                    )
                    .unwrap();
                    let pe = TensorView::load(
                        stream,
                        &vec![sentinel; CAPACITY * QK_ROPE],
                        [CAPACITY, QK_ROPE],
                    )
                    .unwrap();
                    unsafe {
                        gather
                            .launch(
                                &kernels,
                                stream,
                                &kv.slice(OFFSET..CAPACITY),
                                &pe.slice(OFFSET..CAPACITY),
                                cache,
                                &params_t,
                                &alloc_t,
                                cache_layer,
                                instructions,
                                num_pages,
                            )
                            .unwrap();
                    }
                    let got_kv = kv.to_page_locked_vec(stream).unwrap();
                    let got_pe = pe.to_page_locked_vec(stream).unwrap();
                    stream.sync().unwrap();
                    assert_eq!(
                        got_kv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        expected_kv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "KV history/guards, fp8={fp8}, instructions={instructions}"
                    );
                    assert_eq!(
                        got_pe.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        expected_pe.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "K-pe history/guards, fp8={fp8}, instructions={instructions}"
                    );
                }
            }
        }
    }

    #[test]
    fn batched_fp8_kv_pack_matches_independent_rounding_and_layout() {
        // This CPU reference does not use CUDA's conversion helper or the
        // packer's row/warp mapping.
        let quantized = finite_e4m3_rounding_table();
        let sample = |i: usize| {
            let bits = (i.wrapping_mul(40503).wrapping_add(53) & 0xffff) as u16;
            bf16::from_bits(if bits & 0x7f80 == 0x7f80 {
                bits ^ 0x0100
            } else {
                bits
            })
        };
        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        // Actual TP8/TP4 head widths plus non-warp-aligned generic dimensions.
        let configs = [(8, 128, 64, 128), (16, 128, 64, 128), (3, 37, 19, 67)];
        let packers = configs
            .iter()
            .map(|&(h, k, pe, v)| Fp8Fa3PackKvKernelLauncher::<bf16>::new(h, k, pe, v))
            .collect::<Vec<_>>();
        let kernels = KernelCompiler::new(packers.iter().map(|p| p as &dyn KernelLauncher))
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        for (&(heads, qk_nope, qk_rope, v_head), pack) in configs.iter().zip(&packers) {
            for rows in [1, 7, 8, 9, 63, 64, 65, 129, 257] {
                let capacity = rows + 5;
                let kv_stride = heads * (qk_nope + v_head) + 13;
                let pe_stride = qk_rope + 5;
                let kv_src = (0..capacity * kv_stride).map(sample).collect::<Vec<_>>();
                let pe_src = (0..capacity * pe_stride)
                    .map(|i| sample(i + 997))
                    .collect::<Vec<_>>();
                let kv_t = TensorView::load(stream, &kv_src, [capacity, kv_stride]).unwrap();
                let pe_t = TensorView::load(stream, &pe_src, [capacity, pe_stride]).unwrap();
                let (k_src, v_src) = kv_t.slice(1..rows + 1).split_at_col(heads * qk_nope);
                let (k_pe_src, _) = pe_t.slice(1..rows + 1).split_at_col(qk_rope);
                let mut expected_k = vec![0x7f_u8; capacity * heads * qk_nope];
                let mut expected_pe = vec![0x7f_u8; capacity * qk_rope];
                let mut expected_v = vec![0x7f_u8; capacity * heads * v_head];
                let k_t =
                    TensorView::load(stream, &expected_k, [capacity, heads * qk_nope]).unwrap();
                let k_pe_t = TensorView::load(stream, &expected_pe, [capacity, qk_rope]).unwrap();
                let v_t =
                    TensorView::load(stream, &expected_v, [capacity, heads * v_head]).unwrap();
                for row in 0..rows {
                    for head in 0..heads {
                        for col in 0..qk_nope {
                            expected_k[((row + 2) * heads + head) * qk_nope + col] = quantized
                                [usize::from(
                                    kv_src[(row + 1) * kv_stride + head * qk_nope + col].to_bits(),
                                )];
                        }
                        for col in 0..v_head {
                            expected_v[((row + 2) * heads + head) * v_head + col] = quantized
                                [usize::from(
                                    kv_src[(row + 1) * kv_stride
                                        + heads * qk_nope
                                        + head * v_head
                                        + col]
                                        .to_bits(),
                                )];
                        }
                    }
                    for col in 0..qk_rope {
                        expected_pe[(row + 2) * qk_rope + col] =
                            quantized[usize::from(pe_src[(row + 1) * pe_stride + col].to_bits())];
                    }
                }
                unsafe {
                    pack.launch_at(
                        &kernels,
                        stream,
                        &k_t.slice(2..rows + 3),
                        &k_pe_t.slice(2..rows + 3),
                        &v_t.slice(2..rows + 3),
                        &k_src,
                        &k_pe_src,
                        &v_src,
                        rows,
                        0,
                    )
                    .unwrap();
                }
                let got_k = k_t.to_page_locked_vec(stream).unwrap();
                let got_pe = k_pe_t.to_page_locked_vec(stream).unwrap();
                let got_v = v_t.to_page_locked_vec(stream).unwrap();
                stream.sync().unwrap();
                assert_eq!(
                    &got_k[..],
                    &expected_k,
                    "K bytes/guards, heads={heads}, rows={rows}"
                );
                assert_eq!(
                    &got_pe[..],
                    &expected_pe,
                    "K-pe bytes/guards, heads={heads}, rows={rows}"
                );
                assert_eq!(
                    &got_v[..],
                    &expected_v,
                    "V bytes/guards, heads={heads}, rows={rows}"
                );
            }
        }
    }

    #[test]
    fn blocked_fp8_kv_pack_preserves_rounding_suffixes_and_guards() {
        const CAPACITY: usize = 1024;
        const V: usize = 128;
        let quantized = finite_e4m3_rounding_table();
        let finite = (0..=u16::MAX)
            .filter(|bits| bits & 0x7f80 != 0x7f80)
            .map(bf16::from_bits)
            .collect::<Vec<_>>();
        assert_eq!(finite.len(), 65280);
        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        let heads_list = [1, 8, 16];
        let packers = heads_list
            .iter()
            .map(|&heads| {
                Fp8Fa3PackKvKernelLauncher::<bf16>::new(heads, 128, 64, V).with_blocked_values()
            })
            .collect::<Vec<_>>();
        let kernels = KernelCompiler::new(packers.iter().map(|p| p as &dyn KernelLauncher))
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        for (&heads, pack) in heads_list.iter().zip(&packers) {
            let width = heads * V;
            // Two full guard blocks surround the original, unpadded allocation.
            // Reuse this allocation through append, refresh and reset updates.
            let mut expected_v = vec![0x7f_u8; (CAPACITY + 64) * width];
            let v_storage = TensorView::load(stream, &expected_v, [CAPACITY + 64, width]).unwrap();
            let v_dst = v_storage.slice(32..CAPACITY + 32);
            for offset in [0, 7, 31, 32, 73, 257] {
                for rows in [1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 129, 257, 513] {
                    let k_stride = width + 11;
                    let pe_stride = 64 + 9;
                    let v_stride = width + 13;
                    let mut k_src = vec![bf16::NAN; (rows + 3) * k_stride];
                    let mut pe_src = vec![bf16::NAN; (rows + 3) * pe_stride];
                    let mut v_src = vec![bf16::NAN; (rows + 3) * v_stride];
                    let mut expected_k = vec![0x7f_u8; (rows + 4) * width];
                    let mut expected_pe = vec![0x7f_u8; (rows + 4) * 64];
                    for row in 0..rows {
                        for col in 0..width {
                            let k = finite[(row * width + col + 997) % finite.len()];
                            // The513-row, one-head case visits every finite BF16
                            // pattern in V, independently of CUDA's conversion.
                            let v = finite[(row * width + col) % finite.len()];
                            k_src[(row + 1) * k_stride + 3 + col] = k;
                            v_src[(row + 1) * v_stride + 5 + col] = v;
                            expected_k[(row + 2) * width + col] =
                                quantized[usize::from(k.to_bits())];
                            let position = offset + row;
                            let head = col / V;
                            let channel = col % V;
                            let index = ((position / 32 * heads + head) * V + channel) * 32
                                + FP8_V_TOKEN_INDEX[position % 32];
                            expected_v[32 * width + index] = quantized[usize::from(v.to_bits())];
                        }
                        for col in 0..64 {
                            let pe = finite[(row * 64 + col + 40503) % finite.len()];
                            pe_src[(row + 1) * pe_stride + 3 + col] = pe;
                            expected_pe[(row + 2) * 64 + col] =
                                quantized[usize::from(pe.to_bits())];
                        }
                    }
                    for position in offset + rows..(offset + rows).next_multiple_of(32) {
                        for col in 0..width {
                            let index = ((position / 32 * heads + col / V) * V + col % V) * 32
                                + FP8_V_TOKEN_INDEX[position % 32];
                            expected_v[32 * width + index] = 0;
                        }
                    }
                    let k_input = TensorView::load(stream, &k_src, [rows + 3, k_stride]).unwrap();
                    let pe_input =
                        TensorView::load(stream, &pe_src, [rows + 3, pe_stride]).unwrap();
                    let v_input = TensorView::load(stream, &v_src, [rows + 3, v_stride]).unwrap();
                    let (_, k_view) = k_input.slice(1..rows + 1).split_at_col(3);
                    let (k_view, _) = k_view.split_at_col(width);
                    let (_, pe_view) = pe_input.slice(1..rows + 1).split_at_col(3);
                    let (pe_view, _) = pe_view.split_at_col(64);
                    let (_, v_view) = v_input.slice(1..rows + 1).split_at_col(5);
                    let (v_view, _) = v_view.split_at_col(width);
                    let k_output = TensorView::load(
                        stream,
                        &vec![0x7f_u8; (rows + 4) * width],
                        [rows + 4, width],
                    )
                    .unwrap();
                    let pe_output =
                        TensorView::load(stream, &vec![0x7f_u8; (rows + 4) * 64], [rows + 4, 64])
                            .unwrap();
                    unsafe {
                        pack.launch_at(
                            &kernels,
                            stream,
                            &k_output.slice(2..rows + 2),
                            &pe_output.slice(2..rows + 2),
                            &v_dst,
                            &k_view,
                            &pe_view,
                            &v_view,
                            rows,
                            offset,
                        )
                        .unwrap();
                    }
                    let k = k_output.to_page_locked_vec(stream).unwrap();
                    let pe = pe_output.to_page_locked_vec(stream).unwrap();
                    let v = v_storage.to_page_locked_vec(stream).unwrap();
                    stream.sync().unwrap();
                    assert_eq!(
                        &k[..],
                        &expected_k,
                        "K heads={heads} offset={offset} rows={rows}"
                    );
                    assert_eq!(
                        &pe[..],
                        &expected_pe,
                        "K-pe heads={heads} offset={offset} rows={rows}"
                    );
                    assert_eq!(
                        &v[..],
                        &expected_v,
                        "blocked V heads={heads} offset={offset} rows={rows}"
                    );
                }
            }
        }
    }

    #[test]
    fn tiled_fp8_query_pack_and_output_unpack_preserve_bits_and_guards() {
        let quantized = finite_e4m3_rounding_table();
        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        let widths = [(1536, 1024), (3072, 2048), (37, 67)];
        let q_packers = widths
            .iter()
            .map(|&(q, _)| Fp8Fa3PackQKernelLauncher::<bf16>::new(q))
            .collect::<Vec<_>>();
        let o_unpackers = widths
            .iter()
            .map(|&(_, o)| Fa3MlaUnpackOKernelLauncher::<bf16>::new(o))
            .collect::<Vec<_>>();
        let kernels = KernelCompiler::new(
            q_packers
                .iter()
                .map(|p| p as &dyn KernelLauncher)
                .chain(o_unpackers.iter().map(|p| p as &dyn KernelLauncher)),
        )
        .compile()
        .unwrap()
        .load_onto_device(&ctx)
        .unwrap();
        for ((&(q_width, o_width), pack), unpack) in widths.iter().zip(&q_packers).zip(&o_unpackers)
        {
            for rows in [1, 7, 8, 9, 63, 64, 65, 129, 257, 7988] {
                // Explicit origins include non-page-aligned continuations. Gaps
                // in batch destinations, row/column slices and wider strides
                // distinguish logical placement from a plain tensor reversal.
                let prefix = [0, 73, 200704][rows % 3];
                let mut remaining = rows;
                let mut batch_position = 5;
                let mut chunks = Vec::new();
                let mut params = Vec::new();
                while remaining > 0 {
                    let len = (remaining - 1) % TOKENS_PER_PAGE + 1;
                    let position = prefix + remaining - len;
                    chunks.push((position, len, batch_position));
                    params.push(PrefillInstruction {
                        slot: 7,
                        len: PrefillInstruction::encode_len(len),
                        position: position as u32,
                        batch_position: batch_position as u32,
                    });
                    batch_position += len + 2;
                    remaining -= len;
                }
                let num_instructions = params.len();
                // An unused low-position descriptor must not affect the origin.
                params.push(PrefillInstruction::default());
                let params_t = TensorView::load(stream, &params, [params.len()]).unwrap();
                let batch_capacity = batch_position + 3;
                let dense_capacity = rows + 5;
                let q_src_stride = q_width + 13;
                let q_dst_stride = q_width + 11;
                let o_src_stride = o_width + 13;
                let o_dst_stride = o_width + 11;
                let q_src = (0..batch_capacity * q_src_stride)
                    .map(|i| {
                        let bits = (i.wrapping_mul(40503).wrapping_add(53) & 0xffff) as u16;
                        bf16::from_bits(if bits & 0x7f80 == 0x7f80 {
                            bits ^ 0x0100
                        } else {
                            bits
                        })
                    })
                    .collect::<Vec<_>>();
                // Unpacking is a raw BF16 copy, including signed zero and NaNs.
                let o_src = (0..dense_capacity * o_src_stride)
                    .map(|i| bf16::from_bits(i.wrapping_mul(40503).wrapping_add(997) as u16))
                    .collect::<Vec<_>>();
                let sentinel = bf16::from_f32(-17.0);
                let mut expected_q = vec![0x7f_u8; dense_capacity * q_dst_stride];
                let mut expected_o = vec![sentinel.to_bits(); batch_capacity * o_dst_stride];
                for &(position, len, batch) in &chunks {
                    for row in 0..len {
                        let forward = position - prefix + row;
                        let batch_row = batch + len - 1 - row;
                        for col in 0..q_width {
                            expected_q[(2 + forward) * q_dst_stride + 4 + col] = quantized
                                [usize::from(q_src[batch_row * q_src_stride + 3 + col].to_bits())];
                        }
                        for col in 0..o_width {
                            expected_o[batch_row * o_dst_stride + 4 + col] =
                                o_src[(1 + forward) * o_src_stride + 3 + col].to_bits();
                        }
                    }
                }
                let q_src_t =
                    TensorView::load(stream, &q_src, [batch_capacity, q_src_stride]).unwrap();
                let o_src_t =
                    TensorView::load(stream, &o_src, [dense_capacity, o_src_stride]).unwrap();
                let q_dst_t = TensorView::load(
                    stream,
                    &vec![0x7f_u8; dense_capacity * q_dst_stride],
                    [dense_capacity, q_dst_stride],
                )
                .unwrap();
                let o_dst_t = TensorView::load(
                    stream,
                    &vec![sentinel; batch_capacity * o_dst_stride],
                    [batch_capacity, o_dst_stride],
                )
                .unwrap();
                let (_, q_src_view) = q_src_t.split_at_col(3);
                let (q_src_view, _) = q_src_view.split_at_col(q_width);
                let (_, q_dst_view) = q_dst_t.slice(2..rows + 3).split_at_col(4);
                let (q_dst_view, _) = q_dst_view.split_at_col(q_width);
                let (_, o_src_view) = o_src_t.slice(1..rows + 2).split_at_col(3);
                let (o_src_view, _) = o_src_view.split_at_col(o_width);
                let (_, o_dst_view) = o_dst_t.split_at_col(4);
                let (o_dst_view, _) = o_dst_view.split_at_col(o_width);
                unsafe {
                    pack.launch(
                        &kernels,
                        stream,
                        &q_dst_view,
                        &q_src_view,
                        &params_t,
                        num_instructions,
                    )
                    .unwrap();
                    unpack
                        .launch(
                            &kernels,
                            stream,
                            &o_dst_view,
                            &o_src_view,
                            &params_t,
                            num_instructions,
                        )
                        .unwrap();
                }
                let got_q = q_dst_t.to_page_locked_vec(stream).unwrap();
                let got_o = o_dst_t.to_page_locked_vec(stream).unwrap();
                stream.sync().unwrap();
                assert_eq!(
                    &got_q[..],
                    &expected_q,
                    "Q bytes/guards, width={q_width}, rows={rows}, prefix={prefix}"
                );
                assert_eq!(
                    got_o.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected_o,
                    "O bits/guards, width={o_width}, rows={rows}, prefix={prefix}"
                );
            }
        }
    }

    #[test]
    fn current_latent_overlay_keeps_chunk_bases() {
        const Q_LORA: usize = 2;
        const KV_LORA: usize = 3;
        const QK_ROPE: usize = 1;
        const WIDTH: usize = Q_LORA + KV_LORA + QK_ROPE;
        // Guards cover the old misplaced writes without an illegal address.
        const CAPACITY: usize = 384;
        let sentinel = bf16::from_f32(-17.0);
        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        let overlay = OverlayMlaCurrentLatentKernelLauncher::<bf16>::new(Q_LORA, KV_LORA, QK_ROPE);
        let kernels = KernelCompiler::new([&overlay as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        // Explicit per-slot dense bases are independent of the GPU helper.
        // Cover two complete slots and a suffix overlay that preserves the
        // earlier history; both include multiple pages and a tiny tail.
        let cases = [
            (
                vec![(3, 64, 1), (3, 0, 64), (7, 128, 2), (7, 64, 64), (7, 0, 64)],
                vec![(3, 0), (7, 65)],
            ),
            (vec![(3, 192, 1), (3, 128, 64), (3, 64, 64)], vec![(3, 0)]),
        ];
        for (chunks, dense_bases) in cases {
            let rows = chunks.iter().map(|&(_, _, len)| len).sum::<usize>();
            let mut src = vec![sentinel; rows * WIDTH];
            let mut expected_kv = vec![sentinel; CAPACITY * KV_LORA];
            let mut expected_pe = vec![sentinel; CAPACITY * QK_ROPE];
            let mut params = Vec::new();
            let mut batch_position = 0;
            for (slot, position, len) in chunks {
                params.push(PrefillInstruction {
                    slot,
                    len: PrefillInstruction::encode_len(len),
                    position: position as u32,
                    batch_position: batch_position as u32,
                });
                let base = dense_bases.iter().find(|&&(s, _)| s == slot).unwrap().1;
                for row in 0..len {
                    let token_position = position + len - 1 - row;
                    let dst_row = base + token_position;
                    let src_base = (batch_position + row) * WIDTH + Q_LORA;
                    for col in 0..KV_LORA + QK_ROPE {
                        let value =
                            bf16::from_f32((slot as usize * 256 + token_position * 4 + col) as f32);
                        src[src_base + col] = value;
                        if col < KV_LORA {
                            expected_kv[dst_row * KV_LORA + col] = value;
                        } else {
                            expected_pe[dst_row * QK_ROPE + col - KV_LORA] = value;
                        }
                    }
                }
                batch_position += len;
            }
            let src_t = TensorView::load(stream, &src, [rows, WIDTH]).unwrap();
            let kv_t = TensorView::load(
                stream,
                &vec![sentinel; CAPACITY * KV_LORA],
                [CAPACITY, KV_LORA],
            )
            .unwrap();
            let pe_t = TensorView::load(
                stream,
                &vec![sentinel; CAPACITY * QK_ROPE],
                [CAPACITY, QK_ROPE],
            )
            .unwrap();
            let params_t = TensorView::load(stream, &params, [params.len()]).unwrap();
            unsafe {
                overlay
                    .launch(
                        &kernels,
                        stream,
                        &kv_t,
                        &pe_t,
                        &src_t,
                        &params_t,
                        params.len(),
                    )
                    .unwrap();
            }
            let kv = kv_t.to_page_locked_vec(stream).unwrap();
            let pe = pe_t.to_page_locked_vec(stream).unwrap();
            stream.sync().unwrap();
            assert_eq!(&kv[..], &expected_kv, "KV placement/guards");
            assert_eq!(&pe[..], &expected_pe, "K-pe placement/guards");
        }
    }
}
