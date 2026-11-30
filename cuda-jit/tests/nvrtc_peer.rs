use std::ffi::CString;

use cuda_jit::{Device, DevicePtr as _, Result, compile_program};

#[test]
fn nvrtc_driver_launch_can_read_and_atomically_update_peer_memory() -> Result<()> {
    if Device::count()? < 2 {
        return Ok(());
    }
    let devices = [Device::get(0)?, Device::get(1)?];
    if !devices[0].enable_peer_access_runtime(&devices[1])?
        || !devices[1].enable_peer_access_runtime(&devices[0])?
    {
        return Ok(());
    }

    let streams = [devices[0].new_stream()?, devices[1].new_stream()?];
    devices[1].set_current()?;
    let peer = unsafe { streams[1].calloc_device::<u32>(1)? };
    unsafe { streams[1].write(&peer, &[41], None)? };
    streams[1].sync()?;

    devices[0].set_current()?;
    let out = unsafe { streams[0].calloc_device::<u32>(1)? };
    let source = CString::new(
        r#"
extern "C" __global__ void peer_probe(unsigned *out, unsigned *peer) {
    if (threadIdx.x == 0) {
        out[0] = peer[0];
        atomicAdd(peer, 1u);
    }
}
"#,
    )
    .unwrap();
    let program = compile_program(source.as_c_str(), &[], |builder| {
        builder.lower_symbol("peer_probe", "peer_probe")
    })?;
    let module = devices[0].load_program(&program)?;
    let kernel = module.get("peer_probe")?;
    let out_ptr = out.device_ptr();
    let peer_ptr = peer.device_ptr();
    unsafe {
        kernel.launch(
            &streams[0],
            (1, 1, 1),
            (32, 1, 1),
            None,
            0,
            &mut [
                &out_ptr as *const _ as *mut _,
                &peer_ptr as *const _ as *mut _,
            ],
        )?;
    }
    streams[0].sync()?;

    assert_eq!(out.to_page_locked_vec(&streams[0])?[0], 41);
    devices[1].set_current()?;
    assert_eq!(peer.to_page_locked_vec(&streams[1])?[0], 42);
    unsafe { streams[1].write(&peer, &[73], None)? };
    streams[1].sync()?;

    devices[0].set_current()?;
    streams[0].begin_capture()?;
    unsafe {
        kernel.launch(
            &streams[0],
            (1, 1, 1),
            (32, 1, 1),
            None,
            0,
            &mut [
                &out_ptr as *const _ as *mut _,
                &peer_ptr as *const _ as *mut _,
            ],
        )?;
    }
    let graph = streams[0].end_capture()?;
    let executable = graph.instantiate()?;
    executable.launch(&streams[0])?;
    streams[0].sync()?;

    assert_eq!(out.to_page_locked_vec(&streams[0])?[0], 73);
    devices[1].set_current()?;
    assert_eq!(peer.to_page_locked_vec(&streams[1])?[0], 74);
    Ok(())
}
