use cuda_jit::{BoxLike, Device, DevicePtr, NcclComm, Result};
use half::bf16;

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
    assert!(offset + elements <= buffer.len());
    Window {
        buffer,
        offset,
        elements,
    }
}

fn input(rank: usize, row: usize, column: usize) -> bf16 {
    if column % 16 == 0 {
        return bf16::from_f32((rank as i32 + 1 + row as i32 % 5 - 2) as f32 / 64.0);
    }
    let mut x = (row as u32).wrapping_mul(0x9e3779b9)
        ^ (column as u32).wrapping_mul(0x85ebca6b)
        ^ (rank as u32 + 1).wrapping_mul(0xc2b2ae35);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    bf16::from_f32(((x % 257) as i32 - 128) as f32 / 128.0)
}

#[test]
#[ignore = "requires eight GPUs; run explicitly with --ignored --test-threads 1"]
fn tp8_bf16_decode_collectives_preserve_replicas_graphs_and_guards() -> Result<()> {
    const TP: usize = 8;
    const WIDTH: usize = 7168;
    const MAX_ROWS: usize = 1024;
    const GUARD: usize = 32;
    assert!(
        Device::count()? >= TP,
        "TP8 collective validation needs eight GPUs"
    );
    let devices = (0..TP).map(Device::get).collect::<Result<Vec<_>>>()?;
    let streams = devices
        .iter()
        .map(Device::new_stream)
        .collect::<Result<Vec<_>>>()?;
    let comms = NcclComm::for_devices(&devices)?;
    let poison = bf16::from_bits(0x7fc1);
    let outputs = devices
        .iter()
        .zip(&streams)
        .map(|(device, stream)| {
            device.set_current()?;
            unsafe { stream.calloc_mapped::<bf16>(GUARD + MAX_ROWS * WIDTH + GUARD) }
        })
        .collect::<Result<Vec<_>>>()?;
    for rows in [257, 511, 512, 513, 1024] {
        let elements = rows * WIDTH;
        let hosts = (0..TP)
            .map(|rank| {
                let mut values = vec![poison; GUARD + elements + GUARD];
                for row in 0..rows {
                    for column in 0..WIDTH {
                        values[GUARD + row * WIDTH + column] = input(rank, row, column);
                    }
                }
                values
            })
            .collect::<Vec<_>>();
        let sources = devices
            .iter()
            .zip(&streams)
            .zip(&hosts)
            .map(|((device, stream), host)| {
                device.set_current()?;
                unsafe { stream.alloc_from_slice(host) }
            })
            .collect::<Result<Vec<_>>>()?;
        let starts = devices
            .iter()
            .map(Device::new_event)
            .collect::<Result<Vec<_>>>()?;
        let ends = devices
            .iter()
            .map(Device::new_event)
            .collect::<Result<Vec<_>>>()?;
        for fixed_root in [false, true] {
            for rank in 0..TP {
                devices[rank].set_current()?;
                unsafe {
                    streams[rank].memset_d16(
                        outputs[rank].device_ptr(),
                        poison.to_bits(),
                        outputs[rank].len(),
                    )?;
                }
                streams[rank].sync()?;
            }
            devices[0].set_current()?;
            streams[0].begin_capture()?;
            streams[0].record_event(&starts[0])?;
            for rank in 1..TP {
                devices[rank].set_current()?;
                streams[rank].wait_event(&starts[0])?;
            }
            if fixed_root {
                NcclComm::reduce_sum_broadcast(
                    (0..TP).map(|rank| {
                        (
                            &comms[rank],
                            window(&outputs[rank], GUARD, elements),
                            &streams[rank],
                        )
                    }),
                    0,
                )?;
            } else {
                NcclComm::all_reduce_sum_in_place((0..TP).map(|rank| {
                    (
                        &comms[rank],
                        window(&outputs[rank], GUARD, elements),
                        &streams[rank],
                    )
                }))?;
            }
            for rank in 1..TP {
                devices[rank].set_current()?;
                streams[rank].record_event(&ends[rank])?;
                devices[0].set_current()?;
                streams[0].wait_event(&ends[rank])?;
            }
            let graph = streams[0].end_capture()?.instantiate()?;
            let restore = || -> Result<()> {
                for rank in 0..TP {
                    devices[rank].set_current()?;
                    unsafe {
                        streams[rank].memcpy(
                            &window(&sources[rank], GUARD, elements),
                            &window(&outputs[rank], GUARD, elements),
                            None,
                        )?;
                    }
                }
                for stream in &streams {
                    stream.sync()?;
                }
                Ok(())
            };
            restore()?;
            devices[0].set_current()?;
            graph.launch(&streams[0])?;
            streams[0].sync()?;
            let mut reference = None;
            for rank in 0..TP {
                devices[rank].set_current()?;
                let mut result = vec![poison; elements];
                let mut guards = [poison; 3 * GUARD];
                unsafe {
                    streams[rank]
                        .memread(window(&outputs[rank], GUARD, elements).dptr(), &mut result)?;
                    streams[rank].memread(outputs[rank].device_ptr(), &mut guards[..GUARD])?;
                    streams[rank].memread(
                        outputs[rank].device_ptr() + ((GUARD + elements) * 2) as u64,
                        &mut guards[GUARD..2 * GUARD],
                    )?;
                    streams[rank].memread(
                        outputs[rank].device_ptr() + ((GUARD + MAX_ROWS * WIDTH) * 2) as u64,
                        &mut guards[2 * GUARD..],
                    )?;
                }
                streams[rank].sync()?;
                assert!(guards.iter().all(|v| v.to_bits() == poison.to_bits()));
                assert!(result.iter().all(|v| v.is_finite()));
                let bits = result.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                if let Some(expected) = &reference {
                    assert_eq!(&bits, expected, "replica mismatch rows={rows} rank={rank}");
                } else {
                    for row in 0..rows {
                        for column in 0..WIDTH {
                            let values: [f32; TP] =
                                std::array::from_fn(|r| input(r, row, column).to_f32());
                            let sum: f32 = values.iter().sum();
                            let actual = result[row * WIDTH + column];
                            if column % 16 == 0 {
                                assert_eq!(actual.to_bits(), bf16::from_f32(sum).to_bits());
                            } else {
                                // Independent BF16 summation forward-error bound (at most seven rounded additions).
                                let bound =
                                    values.iter().map(|v| v.abs()).sum::<f32>() * (7.0 / 249.0);
                                assert!(
                                    (actual.to_f32() - sum).abs() <= bound + 1e-6,
                                    "sum error rows={rows} row={row} column={column} actual={actual:?} sum={sum}"
                                );
                            }
                        }
                    }
                    reference = Some(bits);
                }
            }
            for run in 0..3 {
                restore()?;
                devices[0].set_current()?;
                for _ in 0..3 {
                    graph.launch(&streams[0])?;
                }
                streams[0].sync()?;
                let start = devices[0].new_event_with_timing()?;
                let end = devices[0].new_event_with_timing()?;
                let wall = std::time::Instant::now();
                streams[0].record_event(&start)?;
                for _ in 0..16 {
                    graph.launch(&streams[0])?;
                }
                streams[0].record_event(&end)?;
                end.sync()?;
                println!(
                    "tp8_decode_collective rows={rows} mode={} run={run} iterations=16 graph_gpu_ms={:.6} wall_ms={:.6}",
                    if fixed_root {
                        "fixed_root"
                    } else {
                        "all_reduce"
                    },
                    end.time_since(&start)?.as_secs_f64() * 1000.0 / 16.0,
                    wall.elapsed().as_secs_f64() * 1000.0 / 16.0
                );
            }
            for rank in 0..TP {
                devices[rank].set_current()?;
                let result = sources[rank].to_page_locked_vec(&streams[rank])?;
                assert!(
                    result
                        .iter()
                        .zip(&hosts[rank])
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }
    println!(
        "tp8_decode_collective_validation cases=10 exact_dyadic_sums=true bf16_error_bound=true replicas_equal=true finite=true input_bits_preserved=true output_guards=true graph_capture=true"
    );
    Ok(())
}
