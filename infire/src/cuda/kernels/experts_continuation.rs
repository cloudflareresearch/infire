//! Native-equivalent grouped continuation experts for Kimi FP8.
//! All workspace comes from the existing MoE arena; no serving allocation or
//! persistent cache changes. Raw router selections/scales retain routed order.

use std::marker::PhantomData;
use std::mem::size_of;

use cuda_jit::{Stream, gpu};
use infire_model_bundle::DType;

use super::{CudaKernels, KernelLauncher};
use crate::cuda::tensor::{GpuDTypeSupport, Shape, TensorView};
use crate::{InfireError, Result};

#[derive(Clone)]
struct ContinuationKernel {
    name: String,
    smem: usize,
}

impl KernelLauncher for ContinuationKernel {
    fn name(&self) -> &str {
        &self.name
    }

    fn smem(&self) -> Option<usize> {
        (self.smem != 0).then_some(self.smem)
    }
}

pub(crate) struct ExpertContinuationWorkspace<C> {
    pub counts: TensorView<u32>,
    pub offsets: TensorView<u32>,
    pub tasks: TensorView<u32>,
    pub sources: TensorView<u32>,
    pub gate: TensorView<C>,
    pub down: TensorView<C>,
}

pub(crate) struct ExpertContinuationKernels<C> {
    n_experts: usize,
    top_k: usize,
    hidden: usize,
    rows_per_task: usize,
    map: ContinuationKernel,
    gate: ContinuationKernel,
    down: ContinuationKernel,
    add: ContinuationKernel,
    _d: PhantomData<C>,
}

fn vector_fits<T: Copy>(view: &TensorView<T>, len: usize) -> bool {
    view.shape().dim() == 1 && view.shape()[0] >= len && view.stride()[0] == 1
}

impl<C: GpuDTypeSupport> ExpertContinuationKernels<C> {
    /// Construct the fixed native continuation kernel geometry.
    ///
    /// # Panics
    ///
    /// Panics unless there are 1..=512 experts, top-k is eight, each task has
    /// two or four rows, `hidden` is a positive multiple of 128, and `C` is BF16.
    #[track_caller]
    pub fn new(n_experts: usize, top_k: usize, hidden: usize, rows_per_task: usize) -> Self {
        assert!(
            (1..=512).contains(&n_experts),
            "continuation experts must be in 1..=512"
        );
        assert_eq!(top_k, 8, "continuation top-k must be eight");
        assert!(
            matches!(rows_per_task, 2 | 4),
            "continuation tasks must have two or four rows"
        );
        assert!(
            hidden > 0 && hidden % 128 == 0,
            "continuation hidden width must be a positive multiple of 128"
        );
        assert_eq!(
            C::DTYPE,
            DType::Bfloat16,
            "continuation kernels require BF16"
        );
        Self {
            n_experts,
            top_k,
            hidden,
            rows_per_task,
            map: ContinuationKernel {
                name: format!("expert_continuation_map<{n_experts},{top_k},{rows_per_task}>"),
                smem: 0,
            },
            gate: ContinuationKernel {
                name: format!(
                    "matmul_experts_int4_continuation_gate<{n_experts},{top_k},{rows_per_task}>"
                ),
                smem: rows_per_task * (hidden / 32) * 17 * size_of::<u32>(),
            },
            down: ContinuationKernel {
                name: format!("matmul_experts_int4_continuation_down<{n_experts},{rows_per_task}>"),
                smem: 0,
            },
            add: ContinuationKernel {
                name: format!("expert_continuation_add_topk<{top_k}>"),
                smem: 0,
            },
            _d: PhantomData,
        }
    }

    pub fn required_kernels(&self) -> [&dyn KernelLauncher; 4] {
        [&self.map, &self.gate, &self.down, &self.add]
    }

    fn task_capacity(&self, routed: usize) -> Result<usize> {
        if !(1..=65_535).contains(&routed) {
            return Err(InfireError::InvalidExecutionConfig(format!(
                "continuation routed rows must be in 1..=65535, got {routed}"
            )));
        }
        Ok(routed.min(self.n_experts + routed.saturating_sub(self.n_experts) / self.rows_per_task))
    }

    fn routed_rows(&self, rows: usize) -> Result<usize> {
        let routed = rows.checked_mul(self.top_k).ok_or_else(|| {
            InfireError::InvalidExecutionConfig("routed continuation rows overflow".into())
        })?;
        self.task_capacity(routed)?;
        Ok(routed)
    }

    /// Build the expert task map without reordering router selections/scales.
    ///
    /// # Safety
    ///
    /// Selection entries read by the launch must be in `0..self.n_experts`.
    /// The writable counts, offsets, tasks and sources must be mutually disjoint
    /// and must not overlap selection or other in-flight accesses. All views and
    /// kernels must belong to `stream`'s device and remain live until completion;
    /// the caller must order selection production before this launch.
    pub unsafe fn launch_map(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        selection: &TensorView<u32>,
        workspace: &ExpertContinuationWorkspace<C>,
        routed: usize,
    ) -> Result<()> {
        let capacity = self.task_capacity(routed)?;
        if !vector_fits(&workspace.counts, self.n_experts)
            || !vector_fits(&workspace.offsets, self.n_experts)
            || !vector_fits(&workspace.tasks, capacity)
            || !vector_fits(&workspace.sources, routed)
            || !vector_fits(selection, routed)
        {
            return Err(InfireError::InvalidExecutionConfig(format!(
                "continuation map requires contiguous vectors with capacity for {} experts, {capacity} tasks and {routed} routed rows",
                self.n_experts
            )));
        }
        gpu!(
            kernels, self.map.name(),
            args:(
                &workspace.counts, &workspace.offsets, selection,
                &workspace.tasks, &workspace.sources, &routed
            )
        )
        .block_x(512)
        .call_in(stream)?;
        Ok(())
    }

    /// Compute gate/SiLU rows in original routed-pair order.
    ///
    /// # Safety
    ///
    /// Tasks/sources must come from an ordered `launch_map` for the same routed
    /// rows and kernel geometry. Packed weights and group-32 scales must use the
    /// native INT4 layout, with packed weights 16-byte aligned. State must be
    /// 16-byte aligned, with contiguous columns;
    /// its row stride is checked below. Writable gate rows must not overlap state,
    /// weights, scales, map metadata or other in-flight accesses. All views and
    /// kernels must be on `stream`'s device, ordered after their producers, and
    /// remain live until the asynchronous launch completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gate(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        state: &TensorView<C>,
        packed: &TensorView<u32>,
        scale: &TensorView<C>,
        workspace: &ExpertContinuationWorkspace<C>,
        routed: usize,
    ) -> Result<()> {
        let capacity = self.task_capacity(routed)?;
        if state.shape().dim() != 2 || workspace.gate.shape().dim() != 2 {
            return Err(InfireError::InvalidExecutionConfig(
                "continuation gate requires two-dimensional state and gate workspace".into(),
            ));
        }
        let k = state.shape()[1];
        let n = workspace.gate.shape()[1];
        let out_stride = workspace.gate.stride()[0];
        let state_stride = state.stride()[0];
        if k != self.hidden
            || n == 0
            || n > usize::MAX / 2
            || packed.shape() != &Shape::new([self.n_experts, 2 * n, k / 8])
            || scale.shape() != &Shape::new([self.n_experts, 2 * n, k / 32])
            || !packed.is_contiguous()
            || !scale.is_contiguous()
            || state_stride % 8 != 0
            || state_stride < k
            || state.stride()[1] != 1
            || out_stride < n
            || workspace.gate.stride()[1] != 1
            || state.shape()[0] < routed.div_ceil(self.top_k)
            || workspace.gate.shape()[0] < routed
            || !vector_fits(&workspace.tasks, capacity)
            || !vector_fits(&workspace.sources, routed)
        {
            return Err(InfireError::InvalidExecutionConfig(format!(
                "invalid continuation gate geometry: hidden={}, state={:?}, gate={:?}, packed={:?}, scales={:?}, routed={routed}",
                self.hidden,
                state.shape(),
                workspace.gate.shape(),
                packed.shape(),
                scale.shape()
            )));
        }
        gpu!(
            kernels, self.gate.name(),
            args:(
                &workspace.gate, state, packed, scale, &workspace.tasks,
                &workspace.sources, &out_stride, &state_stride, &n, &k
            )
        )
        .grid_x(n.div_ceil(4))
        .grid_y(capacity)
        .block_x(256)
        .smem(self.gate.smem)
        .call_in(stream)?;
        Ok(())
    }

    /// Compute down-projection rows in original routed-pair order.
    ///
    /// # Safety
    ///
    /// The map must match an ordered `launch_map`, and gate rows must have been
    /// produced by the matching `launch_gate`. Packed weights and group-32 scales
    /// must have the native INT4 layout and alignment; gate rows must be four-byte
    /// aligned. Writable down rows must not overlap gate rows, weights, scales,
    /// map metadata or other in-flight accesses. All views and kernels must be on
    /// `stream`'s device and remain live until the ordered asynchronous work ends.
    pub unsafe fn launch_down(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        packed: &TensorView<u32>,
        scale: &TensorView<C>,
        workspace: &ExpertContinuationWorkspace<C>,
        routed: usize,
    ) -> Result<()> {
        let capacity = self.task_capacity(routed)?;
        if workspace.gate.shape().dim() != 2 || workspace.down.shape().dim() != 2 {
            return Err(InfireError::InvalidExecutionConfig(
                "continuation down requires two-dimensional gate and down workspaces".into(),
            ));
        }
        let k = workspace.gate.shape()[1];
        let n = workspace.down.shape()[1];
        let out_stride = workspace.down.stride()[0];
        let state_stride = workspace.gate.stride()[0];
        if n != self.hidden
            || k == 0
            || k % 32 != 0
            || packed.shape() != &Shape::new([self.n_experts, n, k / 8])
            || scale.shape() != &Shape::new([self.n_experts, n, k / 32])
            || !packed.is_contiguous()
            || !scale.is_contiguous()
            || state_stride % 2 != 0
            || state_stride < k
            || workspace.gate.stride()[1] != 1
            || out_stride < n
            || workspace.down.stride()[1] != 1
            || workspace.gate.shape()[0] < routed
            || workspace.down.shape()[0] < routed
            || !vector_fits(&workspace.tasks, capacity)
            || !vector_fits(&workspace.sources, routed)
        {
            return Err(InfireError::InvalidExecutionConfig(format!(
                "invalid continuation down geometry: hidden={}, gate={:?}, down={:?}, packed={:?}, scales={:?}, routed={routed}",
                self.hidden,
                workspace.gate.shape(),
                workspace.down.shape(),
                packed.shape(),
                scale.shape()
            )));
        }
        gpu!(
            kernels, self.down.name(),
            args:(
                &workspace.down, &workspace.gate, packed, scale, &workspace.tasks,
                &workspace.sources, &out_stride, &state_stride, &n, &k, &routed
            )
        )
        .grid_x(n.div_ceil(32))
        .grid_y(capacity.min(16))
        .block_x(256)
        .smem(self.rows_per_task * k * size_of::<C>())
        .call_in(stream)?;
        Ok(())
    }

    /// Accumulate the original routed-order f32 top-k sum into the residual.
    ///
    /// # Safety
    ///
    /// Down rows must come from the matching ordered `launch_down`; scales must
    /// retain the router's original pair order. Writable residual rows must not
    /// overlap down rows, scales or other in-flight accesses. All views and kernels
    /// must belong to `stream`'s device, be ordered after their producers and remain
    /// live until the asynchronous accumulation completes.
    pub unsafe fn launch_add(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        residual: &TensorView<C>,
        scales: &TensorView<f32>,
        workspace: &ExpertContinuationWorkspace<C>,
        rows: usize,
    ) -> Result<()> {
        let routed = self.routed_rows(rows)?;
        if residual.shape().dim() != 2 || workspace.down.shape().dim() != 2 {
            return Err(InfireError::InvalidExecutionConfig(
                "continuation add requires two-dimensional residual and down workspace".into(),
            ));
        }
        let n = self.hidden;
        let residual_stride = residual.stride()[0];
        let dots_stride = workspace.down.stride()[0];
        if residual.shape()[1] != n
            || workspace.down.shape()[1] != n
            || residual_stride < n
            || dots_stride < n
            || residual.stride()[1] != 1
            || workspace.down.stride()[1] != 1
            || residual.shape()[0] < rows
            || workspace.down.shape()[0] < routed
            || !vector_fits(scales, routed)
        {
            return Err(InfireError::InvalidExecutionConfig(format!(
                "invalid continuation add geometry: hidden={n}, residual={:?}, down={:?}, scales={:?}, rows={rows}",
                residual.shape(),
                workspace.down.shape(),
                scales.shape()
            )));
        }
        gpu!(
            kernels, self.add.name(),
            args:(residual, &workspace.down, scales, &residual_stride, &dots_stride, &rows, &n)
        )
        .grid_x(n.div_ceil(1024))
        .grid_y(rows)
        .block_x(256)
        .call_in(stream)?;
        Ok(())
    }

    /// Enqueue map, gate, down and residual accumulation on one stream.
    ///
    /// # Safety
    ///
    /// Selection entries consumed by a launch must be valid expert IDs, and
    /// scales must retain the same routed-pair order. Weights must have the native
    /// INT4/group-32 layout; state must be 16-byte aligned and gate rows four-byte
    /// aligned. Workspace outputs must be mutually disjoint and must not overlap
    /// any inputs or the residual. Residual writes must not overlap weights or
    /// routing data. All views/kernels must belong to `stream`'s device, their
    /// producers must be ordered before this call, and their storage must outlive
    /// all enqueued work, including when a later stage returns an error. No
    /// concurrent access may race with workspace or residual writes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        state: &TensorView<C>,
        selection: &TensorView<u32>,
        scales: &TensorView<f32>,
        gate_packed: &TensorView<u32>,
        gate_scale: &TensorView<C>,
        down_packed: &TensorView<u32>,
        down_scale: &TensorView<C>,
        residual: &TensorView<C>,
        workspace: &ExpertContinuationWorkspace<C>,
        rows: usize,
    ) -> Result<()> {
        let routed = self.routed_rows(rows)?;
        unsafe {
            self.launch_map(kernels, stream, selection, workspace, routed)?;
            self.launch_gate(
                kernels,
                stream,
                state,
                gate_packed,
                gate_scale,
                workspace,
                routed,
            )?;
            self.launch_down(kernels, stream, down_packed, down_scale, workspace, routed)?;
            self.launch_add(kernels, stream, residual, scales, workspace, rows)
        }
    }
}
