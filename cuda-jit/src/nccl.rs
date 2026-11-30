use std::mem::MaybeUninit;

use cudarc::nccl::sys::{self, ncclDataType_t};
use half::{bf16, f16};

use crate::device::Device;
use crate::{BoxLike, Result, Stream};

pub trait NcclDType {
    const TYPE: ncclDataType_t;
}

impl NcclDType for u8 {
    const TYPE: ncclDataType_t = ncclDataType_t::ncclUint8;
}

impl NcclDType for u32 {
    const TYPE: sys::ncclDataType_t = ncclDataType_t::ncclUint32;
}

impl NcclDType for bf16 {
    const TYPE: sys::ncclDataType_t = ncclDataType_t::ncclBfloat16;
}

impl NcclDType for f16 {
    const TYPE: sys::ncclDataType_t = ncclDataType_t::ncclFloat16;
}

impl NcclDType for f32 {
    const TYPE: sys::ncclDataType_t = ncclDataType_t::ncclFloat32;
}

#[repr(transparent)]
pub struct NcclComm {
    comm: sys::ncclComm_t,
}

// SAFETY: `ncclComm_t` is an opaque handle that may be moved between threads as
// long as it is never used concurrently. We only ever issue collectives on a
// given comm from a single thread at a time (the host dispatch loop is
// single-threaded; model load hands each comm to exactly one owning thread), so
// transferring ownership across threads is sound.
unsafe impl Send for NcclComm {}

impl Drop for NcclComm {
    fn drop(&mut self) {
        unsafe {
            sys::ncclCommDestroy(self.comm);
        }
    }
}

impl NcclComm {
    pub fn group_start() -> Result<()> {
        unsafe {
            sys::ncclGroupStart().result()?;
        }
        Ok(())
    }

    pub fn group_end() -> Result<()> {
        unsafe {
            sys::ncclGroupEnd().result()?;
        }
        Ok(())
    }

    pub fn for_ordinals(ordinals: impl IntoIterator<Item = usize>) -> Result<Box<[NcclComm]>> {
        let dev = Vec::from_iter(ordinals.into_iter().map(|ordinal| ordinal as i32));
        let mut comms = Vec::from_iter(std::iter::repeat_n(
            const { MaybeUninit::<sys::ncclComm_t>::uninit() },
            dev.len(),
        ));

        unsafe {
            sys::ncclCommInitAll(comms.as_mut_ptr() as *mut _, dev.len() as i32, dev.as_ptr())
                .result()?;
        }

        Ok(Box::from_iter(comms.into_iter().map(|comm| NcclComm {
            comm: unsafe { comm.assume_init() },
        })))
    }

    pub fn for_devices(devices: &[Device]) -> Result<Box<[NcclComm]>> {
        Self::for_ordinals(devices.iter().map(|d| d.ordinal()))
    }

    pub fn broadcast<T: NcclDType>(
        &self,
        buffer: &impl BoxLike<T>,
        root_rank: usize,
        stream: &Stream,
    ) -> Result<()> {
        stream.context.set_current()?;

        unsafe {
            sys::ncclBcast(
                buffer.dptr() as _,
                buffer.len(),
                T::TYPE,
                root_rank as i32,
                self.comm,
                stream.stream as _,
            )
            .result()?;
        }

        Ok(())
    }

    pub fn gather<T: NcclDType>(
        &self,
        send: &impl BoxLike<T>,
        recv: &impl BoxLike<T>,
        root_rank: usize,
        stream: &Stream,
    ) -> Result<()> {
        stream.context.set_current()?;

        let mut comm_size = 0_i32;
        let mut rank = 0_i32;

        unsafe {
            sys::ncclCommCount(self.comm, &mut comm_size).result()?;
            sys::ncclCommUserRank(self.comm, &mut rank).result()?;
        }

        let comm_size = comm_size as usize;
        let rank = rank as usize;

        assert!(root_rank < comm_size, "root rank out of range");

        if rank == root_rank {
            assert_eq!(
                recv.len(),
                send.len() * comm_size,
                "gather receive buffer must fit all ranks"
            );
        }

        unsafe {
            sys::ncclGather(
                send.dptr() as _,
                recv.dptr() as _,
                send.len(),
                T::TYPE,
                root_rank as i32,
                self.comm,
                stream.stream as _,
            )
            .result()?;
        }

        Ok(())
    }

    pub fn all_gather<T: NcclDType>(
        &self,
        send: &impl BoxLike<T>,
        recv: &impl BoxLike<T>,
        stream: &Stream,
    ) -> Result<()> {
        stream.context.set_current()?;

        if send.len() > 0 {
            assert_eq!(
                recv.len() % send.len(),
                0,
                "all_gather receive buffer must be a multiple of send size"
            );
        }

        unsafe {
            sys::ncclAllGather(
                send.dptr() as _,
                recv.dptr() as _,
                send.len(),
                T::TYPE,
                self.comm,
                stream.stream as _,
            )
            .result()?;
        }

        Ok(())
    }

    pub fn all_reduce_sum<T: NcclDType>(
        &self,
        send: &impl BoxLike<T>,
        recv: &impl BoxLike<T>,
        stream: &Stream,
    ) -> Result<()> {
        stream.context.set_current()?;

        assert_eq!(
            send.len(),
            recv.len(),
            "all_reduce receive buffer must match send size"
        );

        unsafe {
            sys::ncclAllReduce(
                send.dptr() as _,
                recv.dptr() as _,
                send.len(),
                T::TYPE,
                sys::ncclRedOp_t::ncclSum,
                self.comm,
                stream.stream as _,
            )
            .result()?;
        }

        Ok(())
    }

    /// Issue one in-place sum all-reduce group across the supplied ranks.
    /// Buffers keep their original dtype; unlike a fixed-root reduction, the
    /// summation geometry may depend on the collective's element count.
    pub fn all_reduce_sum_in_place<'a, T: NcclDType, B: BoxLike<T>>(
        mut ranks: impl Iterator<Item = (&'a Self, B, &'a Stream)>,
    ) -> Result<()> {
        Self::group_start()?;
        let reduced = ranks
            .try_for_each(|(comm, buffer, stream)| comm.all_reduce_sum(&buffer, &buffer, stream));
        let ended = Self::group_end();
        reduced?;
        ended
    }

    /// Sum in place at one communicator root, then replicate the result.
    ///
    /// Unlike all-reduce's reduce-scatter, this gives every element the same
    /// reduction root when unrelated rows change the collective's size. This
    /// matters for BF16 partials because addition is not associative.
    ///
    /// The iterator must recreate the same ordered ranks, buffers and streams
    /// when cloned. Buffers remain in their original dtype and no workspace is
    /// allocated here. All ranks' dependent in-place operations are issued in
    /// separate groups: combining reduce and broadcast in one group permits
    /// NCCL to aggregate them without the required buffer dependency.
    pub fn reduce_sum_broadcast<'a, T: NcclDType, B: BoxLike<T>>(
        mut ranks: impl Iterator<Item = (&'a Self, B, &'a Stream)> + Clone,
        root_rank: usize,
    ) -> Result<()> {
        let count = ranks.clone().count();
        if root_rank >= count {
            return Err(crate::CudaJitError::NcclError(format!(
                "reduction root rank {root_rank} is out of range for {count} ranks"
            )));
        }

        Self::group_start()?;
        let reduced = ranks.clone().try_for_each(|(comm, buffer, stream)| {
            comm.reduce_sum(&buffer, &buffer, root_rank, stream)
        });
        let ended = Self::group_end();
        reduced?;
        ended?;

        Self::group_start()?;
        let broadcast =
            ranks.try_for_each(|(comm, buffer, stream)| comm.broadcast(&buffer, root_rank, stream));
        let ended = Self::group_end();
        broadcast?;
        ended
    }

    pub fn reduce_sum<T: NcclDType>(
        &self,
        send: &impl BoxLike<T>,
        recv: &impl BoxLike<T>,
        root_rank: usize,
        stream: &Stream,
    ) -> Result<()> {
        stream.context.set_current()?;

        assert_eq!(
            send.len(),
            recv.len(),
            "reduce receive buffer must match send size"
        );

        unsafe {
            sys::ncclReduce(
                send.dptr() as _,
                recv.dptr() as _,
                send.len(),
                T::TYPE,
                sys::ncclRedOp_t::ncclSum,
                root_rank as i32,
                self.comm,
                stream.stream as _,
            )
            .result()?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod test {
    use half::bf16;

    use super::{NcclComm, Result};
    use crate::device::Device;
    use crate::{BoxLike, DevicePtr};

    struct Window<'a, T> {
        buffer: &'a dyn BoxLike<T>,
        offset: usize,
        elements: usize,
    }

    impl<T> BoxLike<T> for Window<'_, T> {
        fn dptr(&self) -> u64 {
            self.buffer.dptr() + (self.offset * size_of::<T>()) as u64
        }

        fn len(&self) -> usize {
            self.elements
        }
    }

    fn window<T>(buffer: &impl BoxLike<T>, offset: usize, elements: usize) -> Window<'_, T> {
        assert!(offset <= buffer.len() && elements <= buffer.len() - offset);
        Window {
            buffer,
            offset,
            elements,
        }
    }

    fn geometry_value(rank: usize, position: usize, column: usize) -> bf16 {
        if column % 16 == 0 {
            // Independently check exact sums as well as shape invariance. These
            // small dyadic contributions and their sums are exactly BF16.
            return bf16::from_f32((rank as i32 + 1 + position as i32 % 5 - 2) as f32 / 64.0);
        }
        let mut x = (position as u32).wrapping_mul(0x9e3779b9)
            ^ (column as u32).wrapping_mul(0x85ebca6b)
            ^ (rank as u32 + 1).wrapping_mul(0xc2b2ae35);
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846ca68b);
        x ^= x >> 16;
        bf16::from_f32(((x >> 16) as i32 - 32768) as f32 / 8192.0)
    }

    #[test]
    fn nccl_fixed_root_rejects_empty_ranks_before_cuda() {
        for root in [0, usize::MAX] {
            let result = NcclComm::reduce_sum_broadcast(
                std::iter::empty::<(&NcclComm, Window<'_, bf16>, &crate::Stream)>(),
                root,
            );
            assert!(
                matches!(result, Err(crate::CudaJitError::NcclError(message))
                if message.contains("out of range for 0 ranks"))
            );
        }
    }

    #[test]
    fn nccl_fixed_root_bf16_sum_preserves_geometry_replicas_and_guards() -> Result<()> {
        const WIDTH: usize = 7168;
        const MAX_ROWS: usize = 50176;
        const GUARD: usize = 32;
        let available = Device::count()?;
        assert!(available >= 2, "NCCL tests require at least two devices");
        let mut groups = vec![(0..available.min(4)).collect::<Vec<_>>()];
        if available >= 8 {
            groups.push((4..8).collect());
            groups.push((0..8).collect());
        }
        let counts = [
            1, 2, 3, 4, 31, 32, 33, 127, 128, 129, 255, 256, 257, 511, 512, 513, 514, 515, 8191,
            8192, 8193, 16381, 16382, 16383, 16384, 50173, 50174, 50175, 50176,
        ];
        let poison = bf16::from_bits(0x7fc1);
        for ordinals in groups {
            let devices = ordinals
                .iter()
                .map(|&ordinal| Device::get(ordinal))
                .collect::<Result<Vec<_>>>()?;
            let streams = devices
                .iter()
                .map(Device::new_stream)
                .collect::<Result<Vec<_>>>()?;
            let comms = NcclComm::for_devices(&devices)?;
            let buffers = devices
                .iter()
                .zip(&streams)
                .map(|(device, stream)| {
                    device.set_current()?;
                    unsafe { stream.calloc_mapped::<bf16>(GUARD + MAX_ROWS * WIDTH + GUARD) }
                })
                .collect::<Result<Vec<_>>>()?;
            for root in [devices.len(), usize::MAX] {
                let result = NcclComm::reduce_sum_broadcast(
                    (0..devices.len()).map(|rank| {
                        (
                            &comms[rank],
                            window(&buffers[rank], GUARD, WIDTH),
                            &streams[rank],
                        )
                    }),
                    root,
                );
                assert!(
                    matches!(result, Err(crate::CudaJitError::NcclError(message))
                    if message.contains("out of range"))
                );
            }
            for prompt_rows in [1, 512] {
                let inputs = (0..devices.len())
                    .map(|rank| {
                        (0..prompt_rows)
                            .flat_map(|row| {
                                (0..WIDTH).map(move |column| {
                                    geometry_value(rank, prompt_rows - 1 - row, column)
                                })
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let mut reference: Option<Vec<u16>> = None;
                let mut cases = 0;
                for repetition in 0..2 {
                    for rows in counts.into_iter().filter(|&rows| rows >= prompt_rows) {
                        let prefix = rows - prompt_rows;
                        for rank in 0..devices.len() {
                            devices[rank].set_current()?;
                            let live = window(&buffers[rank], GUARD, rows * WIDTH);
                            unsafe {
                                streams[rank].memset_d16(
                                    buffers[rank].device_ptr(),
                                    poison.to_bits(),
                                    buffers[rank].len(),
                                )?;
                                streams[rank].memset_d16(
                                    live.dptr(),
                                    bf16::from_f32((rank + 1) as f32 / 16.0).to_bits(),
                                    live.len(),
                                )?;
                                assert_eq!(
                                    streams[rank].write(
                                        &live,
                                        &inputs[rank],
                                        Some(prefix * WIDTH)
                                    )?,
                                    inputs[rank].len()
                                );
                            }
                        }
                        NcclComm::reduce_sum_broadcast(
                            (0..devices.len()).map(|rank| {
                                (
                                    &comms[rank],
                                    window(&buffers[rank], GUARD, rows * WIDTH),
                                    &streams[rank],
                                )
                            }),
                            0,
                        )?;
                        for rank in 0..devices.len() {
                            devices[rank].set_current()?;
                            let mut output = vec![poison; prompt_rows * WIDTH];
                            let mut guards = [poison; 3 * GUARD];
                            let mut unrelated = vec![poison; if prefix > 0 { WIDTH } else { 0 }];
                            unsafe {
                                streams[rank].memread(
                                    buffers[rank].device_ptr()
                                        + ((GUARD + prefix * WIDTH) * size_of::<bf16>()) as u64,
                                    &mut output,
                                )?;
                                streams[rank]
                                    .memread(buffers[rank].device_ptr(), &mut guards[..GUARD])?;
                                streams[rank].memread(
                                    buffers[rank].device_ptr()
                                        + ((GUARD + rows * WIDTH) * size_of::<bf16>()) as u64,
                                    &mut guards[GUARD..2 * GUARD],
                                )?;
                                streams[rank].memread(
                                    buffers[rank].device_ptr()
                                        + ((GUARD + MAX_ROWS * WIDTH) * size_of::<bf16>()) as u64,
                                    &mut guards[2 * GUARD..],
                                )?;
                                if prefix > 0 {
                                    streams[rank].memread(
                                        buffers[rank].device_ptr()
                                            + (GUARD * size_of::<bf16>()) as u64,
                                        &mut unrelated,
                                    )?;
                                }
                            }
                            streams[rank].sync()?;
                            assert!(output.iter().all(|value| value.is_finite()));
                            assert!(
                                guards
                                    .iter()
                                    .all(|value| value.to_bits() == poison.to_bits())
                            );
                            let exact_unrelated =
                                bf16::from_f32((1..=devices.len()).sum::<usize>() as f32 / 16.0);
                            assert!(
                                unrelated
                                    .iter()
                                    .all(|value| value.to_bits() == exact_unrelated.to_bits())
                            );
                            for (row, values) in output.chunks_exact(WIDTH).enumerate() {
                                let position = prompt_rows - 1 - row;
                                let exact_sum = bf16::from_f32(
                                    (0..devices.len())
                                        .map(|r| r as i32 + 1 + position as i32 % 5 - 2)
                                        .sum::<i32>() as f32
                                        / 64.0,
                                );
                                assert!(
                                    values
                                        .iter()
                                        .step_by(16)
                                        .all(|value| value.to_bits() == exact_sum.to_bits())
                                );
                            }
                            let bits = output
                                .iter()
                                .map(|value| value.to_bits())
                                .collect::<Vec<_>>();
                            if let Some(expected) = &reference {
                                let difference = bits
                                    .iter()
                                    .zip(expected)
                                    .position(|(left, right)| left != right);
                                assert!(
                                    difference.is_none(),
                                    "fixed-root BF16 sum changed: devices={ordinals:?} prompt={prompt_rows} rows={rows} rank={rank} repetition={repetition} first_difference={difference:?}"
                                );
                            } else {
                                reference = Some(bits);
                            }
                        }
                        cases += 1;
                    }
                }
                println!(
                    "fixed_root_bf16_geometry devices={ordinals:?} prompt_rows={prompt_rows} cases={cases} exact_prompt_bits=true replicas_equal=true exact_dyadic_sums=true sliced_extent_guards=true"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn nccl_broadcast() -> Result<()> {
        let devices = [Device::get(0)?, Device::get(1)?];
        let streams = [devices[0].new_stream()?, devices[1].new_stream()?];

        let comms = NcclComm::for_devices(&devices).unwrap();

        let root_data = [1_u32, 2, 3, 4];

        devices[0].set_current()?;
        let root_buffer = unsafe { streams[0].alloc_from_slice(&root_data)? };
        devices[1].set_current()?;
        let peer_buffer = unsafe { streams[1].calloc::<u32>(root_data.len())? };

        NcclComm::group_start().unwrap();

        devices[0].set_current()?;
        comms[0].broadcast(&root_buffer, 0, &streams[0]).unwrap();
        devices[1].set_current()?;
        comms[1].broadcast(&peer_buffer, 0, &streams[1]).unwrap();

        NcclComm::group_end().unwrap();

        devices[0].set_current()?;
        let root_result = root_buffer.to_page_locked_vec(&streams[0])?;
        devices[1].set_current()?;
        let peer_result = peer_buffer.to_page_locked_vec(&streams[1])?;

        assert_eq!(root_result, root_data);
        assert_eq!(peer_result, root_data);

        Ok(())
    }

    #[test]
    fn nccl_all_gather() -> Result<()> {
        let devices = [Device::get(0)?, Device::get(1)?];
        let streams = [devices[0].new_stream()?, devices[1].new_stream()?];

        let comms = NcclComm::for_devices(&devices)?;

        let local_0 = [1_u32, 2];
        let local_1 = [3_u32, 4];

        devices[0].set_current()?;
        let send_0 = unsafe { streams[0].alloc_from_slice(&local_0)? };
        let recv_0 = unsafe { streams[0].calloc::<u32>(local_0.len() * 2)? };

        devices[1].set_current()?;
        let send_1 = unsafe { streams[1].alloc_from_slice(&local_1)? };
        let recv_1 = unsafe { streams[1].calloc::<u32>(local_1.len() * 2)? };

        NcclComm::group_start()?;

        devices[0].set_current()?;
        comms[0].all_gather(&send_0, &recv_0, &streams[0])?;

        devices[1].set_current()?;
        comms[1].all_gather(&send_1, &recv_1, &streams[1])?;

        NcclComm::group_end()?;

        devices[0].set_current()?;
        let result_0 = recv_0.to_page_locked_vec(&streams[0])?;

        devices[1].set_current()?;
        let result_1 = recv_1.to_page_locked_vec(&streams[1])?;

        assert_eq!(&*result_0, &[1, 2, 3, 4]);
        assert_eq!(&*result_1, &[1, 2, 3, 4]);

        Ok(())
    }

    // NOTE: capturing each rank's collective into a SEPARATE graph does not work
    // in a single process. A single-rank ncclGroupStart/ncclGroupEnd blocks in
    // group_end (NCCL needs every rank of the comm enqueued in the same group),
    // and beginning capture on each rank stream independently and then issuing
    // the all-ranks group fails with CUDA_ERROR_STREAM_CAPTURE_MERGE. The
    // supported model is a single multi-device graph, validated below.

    #[test]
    fn nccl_single_graph_capture_all_reduce() -> Result<()> {
        nccl_single_graph_capture_sum(false)
    }

    #[test]
    fn nccl_single_graph_capture_reduce_sum_broadcast() -> Result<()> {
        nccl_single_graph_capture_sum(true)
    }

    fn nccl_single_graph_capture_sum(fixed_root: bool) -> Result<()> {
        // Correct single-process multi-GPU capture model: ONE capture sequence
        // spanning all devices. Begin capture on a root stream; fork every other
        // rank's stream into the same capture via an event; issue the normal
        // ALL-ranks NCCL group (so group_end does not block); join every rank
        // back to the root; end capture once -> a single multi-device graph.
        let devices = [Device::get(0)?, Device::get(1)?];
        let streams = [devices[0].new_stream()?, devices[1].new_stream()?];
        let comms = NcclComm::for_devices(&devices)?;

        let local_0 = [1_u32, 2, 3, 4];
        let local_1 = [10_u32, 20, 30, 40];

        devices[0].set_current()?;
        let send_0 = unsafe { streams[0].alloc_from_slice(&local_0)? };
        let recv_0 = if fixed_root {
            unsafe { streams[0].alloc_from_slice(&local_0)? }
        } else {
            unsafe { streams[0].calloc::<u32>(local_0.len())? }
        };
        let fork_ev = devices[0].new_event()?;
        streams[0].sync()?;

        devices[1].set_current()?;
        let send_1 = unsafe { streams[1].alloc_from_slice(&local_1)? };
        let recv_1 = if fixed_root {
            unsafe { streams[1].alloc_from_slice(&local_1)? }
        } else {
            unsafe { streams[1].calloc::<u32>(local_1.len())? }
        };
        let join_ev = devices[1].new_event()?;
        streams[1].sync()?;

        // Begin ONE capture on the root (rank 0) stream.
        devices[0].set_current()?;
        streams[0].begin_capture()?;

        // Fork rank 1 into the same capture: rank 1 waits on a root event.
        streams[0].record_event(&fork_ev)?;
        devices[1].set_current()?;
        streams[1].wait_event(&fork_ev)?;

        // Both ranks participate in every group within this one capture.
        if fixed_root {
            NcclComm::reduce_sum_broadcast(
                (0..2).map(|rank| {
                    let buffer = if rank == 0 { &recv_0 } else { &recv_1 };
                    (
                        &comms[rank],
                        window(buffer, 0, buffer.len()),
                        &streams[rank],
                    )
                }),
                0,
            )?;
        } else {
            NcclComm::group_start()?;
            devices[0].set_current()?;
            comms[0].all_reduce_sum(&send_0, &recv_0, &streams[0])?;
            devices[1].set_current()?;
            comms[1].all_reduce_sum(&send_1, &recv_1, &streams[1])?;
            NcclComm::group_end()?;
        }

        // Join rank 1 back to the root before ending the capture.
        devices[1].set_current()?;
        streams[1].record_event(&join_ev)?;
        devices[0].set_current()?;
        streams[0].wait_event(&join_ev)?;

        let graph = streams[0].end_capture()?;
        let exec = graph.instantiate()?;

        // Single launch on the root stream drives both devices' nodes.
        devices[0].set_current()?;
        exec.launch(&streams[0])?;
        streams[0].sync()?;
        devices[1].set_current()?;
        streams[1].sync()?;

        devices[0].set_current()?;
        let result_0 = recv_0.to_page_locked_vec(&streams[0])?;
        devices[1].set_current()?;
        let result_1 = recv_1.to_page_locked_vec(&streams[1])?;

        assert_eq!(&*result_0, &[11, 22, 33, 44]);
        assert_eq!(&*result_1, &[11, 22, 33, 44]);

        Ok(())
    }

    #[test]
    fn nccl_gather() -> Result<()> {
        let devices = [Device::get(0)?, Device::get(1)?];
        let streams = [devices[0].new_stream()?, devices[1].new_stream()?];

        let comms = NcclComm::for_devices(&devices)?;

        let local_0 = [1_u32, 2];
        let local_1 = [3_u32, 4];

        devices[0].set_current()?;
        let send_0 = unsafe { streams[0].alloc_from_slice(&local_0)? };
        let recv_0 = unsafe { streams[0].calloc::<u32>(local_0.len() * 2)? };

        devices[1].set_current()?;
        let send_1 = unsafe { streams[1].alloc_from_slice(&local_1)? };
        let recv_1 = unsafe { streams[1].calloc::<u32>(local_1.len() * 2)? };

        NcclComm::group_start()?;

        devices[0].set_current()?;
        comms[0].gather(&send_0, &recv_0, 0, &streams[0])?;

        devices[1].set_current()?;
        comms[1].gather(&send_1, &recv_1, 0, &streams[1])?;

        NcclComm::group_end()?;

        devices[0].set_current()?;
        let result_0 = recv_0.to_page_locked_vec(&streams[0])?;

        assert_eq!(&*result_0, &[1, 2, 3, 4]);

        Ok(())
    }
}
