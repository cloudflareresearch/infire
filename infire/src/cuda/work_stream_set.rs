use std::ops::Index;
use std::rc::Rc;

use cuda_jit::{Device, Event, Stream};

use crate::Result;

enum MaybeBorrowedStream<'a> {
    Owned(Stream),
    Borrowed(&'a Stream),
}

pub struct WorkStreamSet<'a> {
    streams: Box<[MaybeBorrowedStream<'a>]>,
    sync: Rc<Event>,
}

impl<'a> Index<usize> for WorkStreamSet<'a> {
    type Output = Stream;

    fn index(&self, index: usize) -> &Self::Output {
        self.stream(index)
    }
}

impl<'a> WorkStreamSet<'a> {
    fn create(device: &Device, work_stream_0: MaybeBorrowedStream<'a>) -> Result<Self> {
        let streams = vec![
            work_stream_0,
            MaybeBorrowedStream::Owned(device.new_stream()?),
            MaybeBorrowedStream::Owned(device.new_stream()?),
            MaybeBorrowedStream::Owned(device.new_stream()?),
        ];

        Ok(WorkStreamSet {
            streams: streams.into(),
            sync: Rc::new(device.new_event()?),
        })
    }

    pub fn new(device: &Device) -> Result<Self> {
        Self::create(device, MaybeBorrowedStream::Owned(device.new_stream()?))
    }

    pub fn new_with_borrowed(device: &Device, main_stream: &'a Stream) -> Result<Self> {
        Self::create(device, MaybeBorrowedStream::Borrowed(main_stream))
    }

    pub fn split<'b: 'a>(&'b self) -> (WorkStreamSet<'b>, WorkStreamSet<'b>) {
        (
            WorkStreamSet {
                streams: vec![
                    MaybeBorrowedStream::Borrowed(&self[0]),
                    MaybeBorrowedStream::Borrowed(&self[1]),
                ]
                .into(),
                sync: self.sync.clone(),
            },
            WorkStreamSet {
                streams: vec![
                    MaybeBorrowedStream::Borrowed(&self[2]),
                    MaybeBorrowedStream::Borrowed(&self[3]),
                ]
                .into(),
                sync: self.sync.clone(),
            },
        )
    }

    fn stream(&self, idx: usize) -> &Stream {
        match &self.streams[idx] {
            MaybeBorrowedStream::Owned(stream) => stream,
            MaybeBorrowedStream::Borrowed(stream) => stream,
        }
    }

    pub fn sync(&self, stream: usize, on_stream: usize) -> Result<()> {
        self[on_stream].record_event(&self.sync)?;
        self[stream].wait_event(&self.sync)?;
        Ok(())
    }

    pub fn sync_on_other_set(&self, other: &Self) -> Result<()> {
        other[0].record_event(&other.sync)?;
        self[0].wait_event(&other.sync)?;
        Ok(())
    }
}
