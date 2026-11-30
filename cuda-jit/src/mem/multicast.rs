//! Multicast (NVLS) memory: one logical buffer replicated across every device
//! of a multicast team. A `multimem.st` store via the multicast VA lands in
//! every team member's physical memory (the fabric does the fan-out); each
//! device reads its local copy through its own VA mapping. This is the
//! mechanism NCCL's NVLS path and sglang/FlashInfer's MNNVL kernels use for
//! low-latency allreduce fan-out.
//!
//! Requires CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED on every team member.

use std::mem::MaybeUninit;

use cudarc::driver::sys;

use crate::{Device, Result};

/// A multicast team arena: `mc_ptr` is the multicast VA (kernel writes via
/// `multimem.st`), `local_ptrs()[i]` is device i's local VA (normal reads).
pub struct MulticastArena {
    mc_va: u64,
    local_vas: Vec<u64>,
    size: usize,
    mc_handle: sys::CUmemGenericAllocationHandle,
    phys_handles: Vec<sys::CUmemGenericAllocationHandle>,
}

// The handles/VAs are plain driver objects; nothing here is thread-affine.
unsafe impl Send for MulticastArena {}
unsafe impl Sync for MulticastArena {}

impl MulticastArena {
    /// Allocate `size` bytes replicated across `devices`. Returns Ok(None)
    /// when multicast is unavailable on this host (caller falls back to
    /// unicast peer writes).
    pub fn new(devices: &[Device], size: usize) -> Result<Option<Self>> {
        if devices.is_empty() {
            return Ok(None);
        }
        for dev in devices {
            let mut supported = 0;
            dev.set_current()?;
            unsafe {
                sys::cuDeviceGetAttribute(
                    &mut supported,
                    sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,
                    dev.ordinal() as _,
                )
                .result()?;
            }
            if supported == 0 {
                return Ok(None);
            }
        }

        // Physical allocation properties (per device).
        let mut prop: sys::CUmemAllocationProp = unsafe { MaybeUninit::zeroed().assume_init() };
        prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;

        let mut dev_gran = 0usize;
        prop.location.id = devices[0].ordinal() as _;
        unsafe {
            sys::cuMemGetAllocationGranularity(
                &mut dev_gran,
                &prop,
                sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            )
            .result()?
        };

        // The multicast object: one logical `size` replicated over the team.
        let mut mc_prop: sys::CUmulticastObjectProp =
            unsafe { MaybeUninit::zeroed().assume_init() };
        mc_prop.numDevices = devices.len() as _;
        mc_prop.handleTypes = 0; // CU_MEM_HANDLE_TYPE_NONE
        mc_prop.flags = 0; // CU_MULTICAST_HANDLE_TYPE_NONE
        mc_prop.size = size;

        let mut mc_gran = 0usize;
        unsafe {
            sys::cuMulticastGetGranularity(
                &mut mc_gran,
                &mc_prop,
                sys::CUmulticastGranularity_flags::CU_MULTICAST_GRANULARITY_RECOMMENDED,
            )
            .result()?
        };
        let gran = dev_gran.max(mc_gran);
        let size = size.next_multiple_of(gran);
        mc_prop.size = size;

        let mut mc_handle = MaybeUninit::uninit();
        let mc_handle = unsafe {
            sys::cuMulticastCreate(mc_handle.as_mut_ptr(), &mc_prop).result()?;
            mc_handle.assume_init()
        };

        for dev in devices {
            dev.set_current()?;
            unsafe { sys::cuMulticastAddDevice(mc_handle, dev.ordinal() as _).result()? };
        }

        // Per-device physical allocation + local (read-side) mapping, bound
        // into the team object at offset 0.
        let mut phys_handles = Vec::with_capacity(devices.len());
        let mut local_vas = Vec::with_capacity(devices.len());
        let result = (|| -> Result<()> {
            for dev in devices {
                dev.set_current()?;
                prop.location.id = dev.ordinal() as _;
                let mut phys = MaybeUninit::uninit();
                let phys = unsafe {
                    sys::cuMemCreate(phys.as_mut_ptr(), size, &prop, 0).result()?;
                    phys.assume_init()
                };
                unsafe {
                    sys::cuMulticastBindMem(mc_handle, 0, phys, 0, size, 0).result()?;
                }
                let mut va = 0u64;
                unsafe {
                    sys::cuMemAddressReserve(&mut va as *mut u64 as *mut _, size, gran, 0, 0)
                        .result()?;
                    sys::cuMemMap(va as _, size, 0, phys, 0).result()?;
                    let mut desc: sys::CUmemAccessDesc = MaybeUninit::zeroed().assume_init();
                    desc.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
                    desc.location.id = dev.ordinal() as _;
                    desc.flags = sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    sys::cuMemSetAccess(va as _, size, &desc, 1).result()?;
                }
                phys_handles.push(phys);
                local_vas.push(va);
            }
            Ok(())
        })();
        if let Err(e) = result {
            unsafe {
                for phys in phys_handles.drain(..) {
                    let _ = sys::cuMemRelease(phys);
                }
                let _ = sys::cuMemRelease(mc_handle);
            }
            return Err(e);
        }

        // The multicast VA: multimem.st stores to this address land in every
        // bound device's physical memory.
        let mut mc_va = 0u64;
        let mc_result = (|| -> Result<()> {
            unsafe {
                sys::cuMemAddressReserve(&mut mc_va as *mut u64 as *mut _, size, gran, 0, 0)
                    .result()?;
                sys::cuMemMap(mc_va as _, size, 0, mc_handle, 0).result()?;
            }
            for dev in devices {
                dev.set_current()?;
                let mut desc: sys::CUmemAccessDesc = unsafe { MaybeUninit::zeroed().assume_init() };
                desc.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
                desc.location.id = dev.ordinal() as _;
                desc.flags = sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                unsafe { sys::cuMemSetAccess(mc_va as _, size, &desc, 1).result()? };
            }
            Ok(())
        })();
        if let Err(e) = mc_result {
            unsafe {
                for phys in phys_handles.drain(..) {
                    let _ = sys::cuMemRelease(phys);
                }
                let _ = sys::cuMemRelease(mc_handle);
            }
            return Err(e);
        }

        Ok(Some(Self {
            mc_va,
            local_vas,
            size,
            mc_handle,
            phys_handles,
        }))
    }

    pub fn mc_ptr(&self) -> u64 {
        self.mc_va
    }

    pub fn local_ptrs(&self) -> &[u64] {
        &self.local_vas
    }
}

impl Drop for MulticastArena {
    fn drop(&mut self) {
        unsafe {
            for phys in self.phys_handles.drain(..) {
                let _ = sys::cuMemRelease(phys);
            }
            let _ = sys::cuMemRelease(self.mc_handle);
            let _ = sys::cuMemAddressFree(self.mc_va, self.size);
            for va in self.local_vas.drain(..) {
                let _ = sys::cuMemUnmap(va, self.size);
                let _ = sys::cuMemAddressFree(va, self.size);
            }
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::device::Device;
    use crate::{DevicePtr as _, compile_program};

    /// NVLS hardware-reduce probe: each rank writes (rank+1) into its local
    /// copy, then `multimem.ld_reduce` from the multicast VA must return the
    /// sum (fabric-side reduction). Also probes `multimem.st` (one store
    /// landing in every copy).
    #[test]
    fn multicast_ld_reduce_probe() {
        let devices: Vec<Device> = (0..2).map(Device::get).collect::<Result<Vec<_>>>().unwrap();
        let n = 1 << 20;
        let bytes = n * 4;

        let Some(arena) = MulticastArena::new(&devices, bytes).unwrap() else {
            println!("multicast unsupported; skipping");
            return;
        };

        let cuda = cr#"
typedef unsigned int u32;
__global__ void write_local(float *out, float v, unsigned long n) {
    unsigned long i = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = v;
}
__global__ void mc_read_reduce(float *out, const float *mc_in, unsigned long nvec) {
    unsigned long i = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nvec) {
        float4 v;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "l"(mc_in + i * 4));
        out[i * 4] = v.x; out[i * 4 + 1] = v.y; out[i * 4 + 2] = v.z; out[i * 4 + 3] = v.w;
    }
}
__global__ void mc_store(float *mc_out, const float *in, unsigned long nvec) {
    unsigned long i = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nvec) {
        const float4 *v = reinterpret_cast<const float4 *>(in + i * 4);
        asm volatile("multimem.st.weak.v4.f32 [%4], {%0, %1, %2, %3};"
                     :: "f"(v->x), "f"(v->y), "f"(v->z), "f"(v->w), "l"(mc_out + i * 4));
    }
}
"#;

        let prog = compile_program(cuda, &[], |b| {
            b.lower_symbol("write_local", "write_local")
                .lower_symbol("mc_read_reduce", "mc_read_reduce")
                .lower_symbol("mc_store", "mc_store")
        })
        .unwrap();
        let modules: Vec<_> = devices
            .iter()
            .map(|d| d.load_program(&prog).unwrap())
            .collect();
        let streams: Vec<_> = devices.iter().map(|d| d.new_stream().unwrap()).collect();

        // Rank r writes (r+1) into its local copy.
        for (r, s) in streams.iter().enumerate() {
            devices[r].set_current().unwrap();
            let kernel = modules[r].get("write_local").unwrap();
            let local = arena.local_ptrs()[r];
            let val = (r + 1) as f32;
            unsafe {
                kernel
                    .launch(
                        s,
                        (n.div_ceil(256) as u32, 1, 1),
                        (256, 1, 1),
                        None,
                        0,
                        &mut [
                            &local as *const _ as *mut _,
                            &val as *const _ as *mut _,
                            &n as *const _ as *mut _,
                        ],
                    )
                    .unwrap();
            }
        }
        for s in &streams {
            s.sync().unwrap();
        }

        // Reduce via the multicast VA on device 0: expect 1 + 2 = 3.
        devices[0].set_current().unwrap();
        let out = unsafe { streams[0].calloc::<f32>(n).unwrap() };
        let kernel = modules[0].get("mc_read_reduce").unwrap();
        let mc_ptr = arena.mc_ptr();
        let nvec = n / 4;
        unsafe {
            kernel
                .launch(
                    &streams[0],
                    (nvec.div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    None,
                    0,
                    &mut [
                        &(out.device_ptr()) as *const _ as *mut _,
                        &mc_ptr as *const _ as *mut _,
                        &nvec as *const _ as *mut _,
                    ],
                )
                .unwrap();
        }
        let got = out.to_page_locked_vec(&streams[0]).unwrap();
        assert!(
            got.iter().all(|v| *v == 3.0),
            "ld_reduce mismatch: {:?} != 3.0",
            &got[..8]
        );

        // multimem.st: store 0.5 via the MC VA on device 0; both copies
        // must become 0.5, so a later ld_reduce on device 1 reads 1.0.
        let half = vec![0.5f32; n];
        let in_dev = unsafe { streams[0].alloc_from_slice(&half).unwrap() };
        let store_kernel = modules[0].get("mc_store").unwrap();
        unsafe {
            store_kernel
                .launch(
                    &streams[0],
                    (nvec.div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    None,
                    0,
                    &mut [
                        &mc_ptr as *const _ as *mut _,
                        &(in_dev.device_ptr()) as *const _ as *mut _,
                        &nvec as *const _ as *mut _,
                    ],
                )
                .unwrap();
        }
        for s in &streams {
            s.sync().unwrap();
        }
        devices[1].set_current().unwrap();
        let out1 = unsafe { streams[1].calloc::<f32>(n).unwrap() };
        let kernel_r = modules[1].get("mc_read_reduce").unwrap();
        unsafe {
            kernel_r
                .launch(
                    &streams[1],
                    (nvec.div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    None,
                    0,
                    &mut [
                        &(out1.device_ptr()) as *const _ as *mut _,
                        &mc_ptr as *const _ as *mut _,
                        &nvec as *const _ as *mut _,
                    ],
                )
                .unwrap();
        }
        let got2 = out1.to_page_locked_vec(&streams[1]).unwrap();
        assert!(
            got2.iter().all(|v| *v == 1.0),
            "multimem.st mismatch: {:?} != 1.0 (expected 0.5+0.5)",
            &got2[..8]
        );
    }
}
