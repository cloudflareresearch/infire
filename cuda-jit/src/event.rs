use std::sync::Arc;
use std::time::Duration;

use cudarc::driver::result::event;
use cudarc::driver::sys::{self, CUevent_flags, CUevent_st};

use super::stream::Stream;
use crate::Result;
use crate::device::Context;

/// A wrapper for a Cuda event.
pub struct Event {
    ev: *mut CUevent_st,
    pub(crate) context: Arc<Context>,
}

impl Event {
    /// Create a event.
    pub(crate) fn new(context: &Arc<Context>) -> Result<Self> {
        Ok(Self {
            ev: event::create(CUevent_flags::CU_EVENT_DISABLE_TIMING)?,
            context: context.clone(),
        })
    }

    pub(crate) fn new_with_timing(context: &Arc<Context>) -> Result<Self> {
        Ok(Self {
            ev: event::create(CUevent_flags::CU_EVENT_DEFAULT)?,
            context: context.clone(),
        })
    }

    /// Synchronously wait for an even to be recorded. This is a blocking call.
    pub fn sync(&self) -> Result<()> {
        self.context.set_current()?;

        unsafe { event::synchronize(self.ev)? };
        Ok(())
    }

    pub fn time_since(&self, other: &Event) -> Result<Duration> {
        let duration = unsafe { event::elapsed(other.ev, self.ev)? };

        Ok(Duration::from_secs_f32(duration * 1e-3))
    }

    /// Record the event on the specified stream. This is an asynchronous call, the stream will
    /// record the event when its queue reaches the event, after all previous work on that stream
    /// is finished.
    pub(crate) fn record(&self, stream: &Stream) -> Result<()> {
        unsafe { event::record(self.ev, stream.stream)? };
        Ok(())
    }

    /// Same as [`record`] but records an external event in a capturing graph.
    pub(crate) fn record_external(&self, stream: &Stream) -> Result<()> {
        unsafe {
            sys::cuEventRecordWithFlags(self.ev, stream.stream, 1 /*cudaEventRecordExternal*/)
                .result()?
        };
        Ok(())
    }

    /// Wait for the event to be recorded on the specified stream. This is an asynchronous call,
    /// the stream will wait for the event to be recorded on another stream and will not perform
    /// any other work until then.
    pub(crate) fn wait(&self, stream: &Stream) -> Result<()> {
        unsafe { sys::cuStreamWaitEvent(stream.stream, self.ev, 0).result()? };
        Ok(())
    }

    pub(crate) fn wait_external(&self, stream: &Stream) -> Result<()> {
        unsafe {
            sys::cuStreamWaitEvent(stream.stream, self.ev, 1 /* CU_EVENT_WAIT_EXTERNAL */)
                .result()?
        };
        Ok(())
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        self.context.set_current().unwrap();

        unsafe {
            // An event may be destroyed before it is complete (i.e., while cuEventQuery() would return CUDA_ERROR_NOT_READY).
            // In this case, the call does not block on completion of the event, and any associated resources will automatically
            // be released asynchronously at completion.
            event::destroy(self.ev).unwrap();
        }
    }
}
