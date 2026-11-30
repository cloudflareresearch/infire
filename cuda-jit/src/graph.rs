use std::mem::MaybeUninit;
use std::sync::Arc;

use cudarc::driver::sys::{self, CUgraph, CUgraphExec, CUgraphNode};

use crate::device::Context;
use crate::{Result, Stream};

pub struct GraphCapture {
    pub(crate) capturing_stream: Stream,
}

impl GraphCapture {
    pub fn begin_capture(&self) -> Result<&Stream> {
        self.capturing_stream.begin_capture()?;
        Ok(&self.capturing_stream)
    }

    pub fn end_capture(self) -> Result<CapturedGraph> {
        self.capturing_stream.end_capture()
    }
}

pub struct CapturedGraph {
    graph: CUgraph,
    context: Arc<Context>,
}

impl CapturedGraph {
    /// Wrap a raw `CUgraph` produced by ending a capture on an existing stream.
    pub(crate) fn from_raw(graph: CUgraph, context: Arc<Context>) -> Self {
        Self { graph, context }
    }

    /// Build one parent graph whose child graphs have no dependencies and may
    /// execute in parallel. CUDA copies each child into the parent node.
    pub fn parallel_children(children: &[Self]) -> Result<Self> {
        let first = children.first().expect("parent graph requires a child");
        first.context.set_current()?;
        let mut graph = MaybeUninit::uninit();
        unsafe { sys::cuGraphCreate(graph.as_mut_ptr(), 0).result()? };
        let parent = Self {
            graph: unsafe { graph.assume_init() },
            context: first.context.clone(),
        };
        for child in children {
            let mut node = MaybeUninit::<CUgraphNode>::uninit();
            unsafe {
                sys::cuGraphAddChildGraphNode(
                    node.as_mut_ptr(),
                    parent.graph,
                    std::ptr::null(),
                    0,
                    child.graph,
                )
                .result()?;
            }
        }
        Ok(parent)
    }

    pub fn instantiate(&self) -> Result<ExecutableGraph> {
        self.context.set_current()?;
        let mut instance = MaybeUninit::uninit();
        unsafe { sys::cuGraphInstantiateWithFlags(instance.as_mut_ptr(), self.graph, 0).result()? };
        Ok(ExecutableGraph {
            instance: unsafe { instance.assume_init() },
            context: self.context.clone(),
        })
    }

    pub fn update(&self, other: &mut ExecutableGraph) -> Result<()> {
        self.context.set_current()?;
        let mut err_info = MaybeUninit::uninit();
        unsafe {
            sys::cuGraphExecUpdate_v2(other.instance, self.graph, err_info.as_mut_ptr())
                .result()?;
        }
        other.context = self.context.clone();
        Ok(())
    }
}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        if self.context.set_current().is_ok() {
            let _ = unsafe { sys::cuGraphDestroy(self.graph).result() };
        }
    }
}

pub struct ExecutableGraph {
    instance: CUgraphExec,
    context: Arc<Context>,
}

impl ExecutableGraph {
    pub fn launch(&self, stream: &Stream) -> Result<()> {
        stream.context.set_current()?;
        unsafe { sys::cuGraphLaunch(self.instance, stream.stream).result()? };
        Ok(())
    }
}

impl Drop for ExecutableGraph {
    fn drop(&mut self) {
        if self.context.set_current().is_ok() {
            let _ = unsafe { sys::cuGraphExecDestroy(self.instance).result() };
        }
    }
}
