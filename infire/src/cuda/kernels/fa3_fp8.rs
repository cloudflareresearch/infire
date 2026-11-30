//! Native FP8 MLA prefill integration tests.

#[cfg(test)]
mod test {
    use cuda_jit::test_utils::compare_vecs_relative_tol;
    use half::bf16;

    use crate::cuda::context::CudaContext;
    use crate::cuda::kernels::fa3_exact::NativeFp8MlaPrefillDirect;
    use crate::cuda::kernels::materialize_mla_kv::{
        FP8_V_TOKEN_INDEX, Fa3MlaUnpackOKernelLauncher, Fp8Fa3PackKvKernelLauncher,
        Fp8Fa3PackQKernelLauncher,
    };
    use crate::cuda::kernels::{KernelCompiler, KernelLauncher, PrefillInstruction};
    use crate::cuda::tensor::TensorView;

    fn e4m3_to_f32(bits: u8) -> f32 {
        let sign = if bits & 0x80 == 0 { 1.0 } else { -1.0 };
        let exponent = (bits >> 3) & 0x0f;
        let mantissa = bits & 0x07;
        let magnitude = if exponent == 0 {
            mantissa as f32 / 512.0
        } else {
            (1.0 + mantissa as f32 / 8.0) * 2.0f32.powi(exponent as i32 - 7)
        };
        sign * magnitude
    }

    #[test]
    fn native_fp8_fa3_preserves_value_channels() {
        const HEADS: usize = 2;
        const NQ: usize = 129;
        const NK: usize = 257;
        const QK: usize = 192;
        const V: usize = 128;
        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        let attn = NativeFp8MlaPrefillDirect::new(HEADS, QK, V);
        let kernels = KernelCompiler::new([&attn as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        let q = TensorView::load(stream, &vec![0_u8; NQ * HEADS * QK], [NQ, HEADS * QK]).unwrap();
        let k = TensorView::load(stream, &vec![0_u8; NK * HEADS * 128], [NK, HEADS * 128]).unwrap();
        let k_pe = TensorView::load(stream, &vec![0_u8; NK * 64], [NK, 64]).unwrap();
        let values = (0..NK * HEADS * V)
            .map(|i| {
                let head = (i / V) % HEADS;
                0x20 + ((i % V + head * 17) % 64) as u8
            })
            .collect::<Vec<_>>();
        let v = TensorView::load(stream, &values, [NK, HEADS * V]).unwrap();
        let out_t = TensorView::<bf16>::calloc(stream, [NQ, HEADS * V]).unwrap();
        let spill = TensorView::<f32>::calloc(stream, [256, HEADS * V]).unwrap();
        unsafe {
            attn.launch(&kernels, stream, &out_t, &q, &k, &k_pe, &v, &spill, NQ, NK)
                .unwrap();
        }
        let out = out_t.to_page_locked_vec(stream).unwrap();
        stream.sync().unwrap();
        eprintln!(
            "FP8 value channels: {:?}",
            out[..16].iter().map(|v| v.to_f32()).collect::<Vec<_>>()
        );
        for row in [0, 63, 64, 127, 128] {
            for head in 0..HEADS {
                for col in 0..V {
                    let expected = e4m3_to_f32(0x20 + ((col + head * 17) % 64) as u8);
                    let actual = out[(row * HEADS + head) * V + col].to_f32();
                    assert!(
                        (actual - expected).abs() <= 0.01 * expected.abs(),
                        "FP8 value channel: row={row} head={head} col={col} actual={actual} expected={expected}"
                    );
                }
            }
        }
    }

    // Exercise changing online maxima and the spill boundary with nonuniform
    // attention. Uniform queries and channel-constant values hide layout errors.
    #[test]
    fn native_fp8_fa3_sharp_attention_matches_cpu_reference() {
        sharp_attention_reference(false);
    }

    #[test]
    fn native_fp8_batch_order_sharp_attention_matches_cpu_reference() {
        sharp_attention_reference(true);
    }

    fn sharp_attention_reference(batch_order: bool) {
        const HEADS: usize = 4;
        const QK_NOPE: usize = 128;
        const QK_ROPE: usize = 64;
        const QK: usize = QK_NOPE + QK_ROPE;
        const V: usize = 128;
        const NQ: usize = 129;
        const NK: usize = 8193;
        const PREFIX: usize = NK - NQ;
        let scale = 2.004739701682487_f32 / (QK as f32).sqrt();
        let hash = |mut x: u32| {
            x ^= x >> 16;
            x = x.wrapping_mul(0x7feb352d);
            x ^= x >> 15;
            x = x.wrapping_mul(0x846ca68b);
            x ^ (x >> 16)
        };
        let q = (0..NQ * HEADS * QK)
            .map(|i| {
                let head = (i / QK) % HEADS;
                [0x10, 0x28, 0x38, 0x40][head] | (((hash(i as u32 + 13) >> 8) & 1) as u8 * 0x80)
            })
            .collect::<Vec<u8>>();
        let k = (0..NK * HEADS * QK_NOPE)
            .map(|i| {
                let bits = hash(i as u32 + 71);
                [0x30, 0x38, 0x40][bits as usize % 3] | (((bits >> 8) & 1) as u8 * 0x80)
            })
            .collect::<Vec<u8>>();
        let k_pe = (0..NK * QK_ROPE)
            .map(|i| {
                let bits = hash(i as u32 + 127);
                [0x30, 0x38, 0x40][bits as usize % 3] | (((bits >> 8) & 1) as u8 * 0x80)
            })
            .collect::<Vec<u8>>();
        let v = (0..NK * HEADS * V)
            .map(|i| {
                let bits = hash(i as u32 + 257);
                [0x28, 0x30, 0x34, 0x38, 0x3c, 0x40][bits as usize % 6]
                    | (((bits >> 8) & 1) as u8 * 0x80)
            })
            .collect::<Vec<u8>>();
        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        let attn = NativeFp8MlaPrefillDirect::new(HEADS, QK, V).with_softmax_scale(scale);
        let attn = if batch_order {
            attn.with_batch_order()
        } else {
            attn
        };
        let kernels = KernelCompiler::new([&attn as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        let query_order = if batch_order {
            q.chunks_exact(HEADS * QK)
                .rev()
                .flatten()
                .copied()
                .collect::<Vec<_>>()
        } else {
            q.clone()
        };
        let q_t = TensorView::load(stream, &query_order, [NQ, HEADS * QK]).unwrap();
        let k_t = TensorView::load(stream, &k, [NK, HEADS * QK_NOPE]).unwrap();
        let k_pe_t = TensorView::load(stream, &k_pe, [NK, QK_ROPE]).unwrap();
        let v_t = TensorView::load(stream, &v, [NK, HEADS * V]).unwrap();
        let out_t = TensorView::<bf16>::calloc(stream, [NQ, HEADS * V]).unwrap();
        let spill_t = TensorView::<f32>::calloc(stream, [256, HEADS * V]).unwrap();
        unsafe {
            attn.launch(
                &kernels, stream, &out_t, &q_t, &k_t, &k_pe_t, &v_t, &spill_t, NQ, NK,
            )
            .unwrap();
        }
        let out = out_t.to_page_locked_vec(stream).unwrap();
        stream.sync().unwrap();
        let mut worst = (0.0_f64, 0, 0, 0, 0.0, 0.0);
        for row in [0, 7, 31, 32, 63, 64, 65, 127, 128] {
            for head in 0..HEADS {
                let mut weights = vec![0.0_f64; PREFIX + row + 1];
                for (key_row, score) in weights.iter_mut().enumerate() {
                    let mut dot = 0.0_f64;
                    for col in 0..QK {
                        let key = if col < QK_NOPE {
                            k[(key_row * HEADS + head) * QK_NOPE + col]
                        } else {
                            k_pe[key_row * QK_ROPE + col - QK_NOPE]
                        };
                        dot += f64::from(e4m3_to_f32(q[(row * HEADS + head) * QK + col]))
                            * f64::from(e4m3_to_f32(key));
                    }
                    *score = dot * f64::from(scale);
                }
                let maximum = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                for weight in &mut weights {
                    *weight = (*weight - maximum).exp();
                }
                let denominator: f64 = weights.iter().sum();
                for col in 0..V {
                    let expected = weights
                        .iter()
                        .enumerate()
                        .map(|(key_row, weight)| {
                            weight * f64::from(e4m3_to_f32(v[(key_row * HEADS + head) * V + col]))
                        })
                        .sum::<f64>()
                        / denominator;
                    let output_row = if batch_order { NQ - 1 - row } else { row };
                    let actual = f64::from(out[(output_row * HEADS + head) * V + col].to_f32());
                    let error = (actual - expected).abs();
                    if error > worst.0 {
                        worst = (error, row, head, col, actual, expected);
                    }
                    assert!(
                        actual.is_finite() && error <= 0.02 + 0.03 * expected.abs(),
                        "FP8 sharp attention mismatch: row={row} head={head} col={col} actual={actual} expected={expected} worst={worst:?}"
                    );
                }
            }
        }
        eprintln!("FP8 sharp attention worst error: {worst:?}");
    }

    #[test]
    fn native_fp8_batch_order_causality_and_sliced_output_guards() {
        const QK: usize = 192;
        const V: usize = 128;
        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        let heads_list = [1, 8, 16];
        let launchers = heads_list
            .iter()
            .map(|&heads| NativeFp8MlaPrefillDirect::new(heads, QK, V).with_batch_order())
            .collect::<Vec<_>>();
        let forward = heads_list
            .iter()
            .map(|&heads| NativeFp8MlaPrefillDirect::new(heads, QK, V))
            .collect::<Vec<_>>();
        let kernels = KernelCompiler::new(
            launchers
                .iter()
                .map(|p| p as &dyn KernelLauncher)
                .chain(forward.iter().map(|p| p as &dyn KernelLauncher)),
        )
        .compile()
        .unwrap()
        .load_onto_device(&ctx)
        .unwrap();
        for ((&heads, attn), forward) in heads_list.iter().zip(&launchers).zip(&forward) {
            for (nq, prefix) in [
                (1, 0),
                (7, 0),
                (63, 0),
                (64, 0),
                (65, 0),
                (127, 0),
                (128, 0),
                (129, 0),
                (159, 0),
                (160, 0),
                (161, 0),
                (257, 73),
                (129, 256001 - 129),
            ] {
                let nk = nq + prefix;
                let q = TensorView::load(stream, &vec![0_u8; nq * heads * QK], [nq, heads * QK])
                    .unwrap();
                let k = TensorView::load(stream, &vec![0_u8; nk * heads * 128], [nk, heads * 128])
                    .unwrap();
                let k_pe = TensorView::load(stream, &vec![0_u8; nk * 64], [nk, 64]).unwrap();
                let levels = [0x28, 0x30, 0x38, 0x40];
                let values = (0..nk * heads * V)
                    .map(|i| {
                        let row = i / (heads * V);
                        let head = (i / V) % heads;
                        levels[(row * 13 + head * 3 + i % V * 7) % levels.len()]
                    })
                    .collect::<Vec<_>>();
                let v = TensorView::load(stream, &values, [nk, heads * V]).unwrap();
                let stride = heads * V + 16;
                let sentinel = bf16::from_f32(-17.0);
                let storage =
                    TensorView::load(stream, &vec![sentinel; (nq + 4) * stride], [nq + 4, stride])
                        .unwrap();
                let (_, out) = storage.slice(2..nq + 3).split_at_col(8);
                let (out, _) = out.split_at_col(heads * V);
                let spill =
                    TensorView::<f32>::calloc(stream, [nq.next_multiple_of(128), heads * V])
                        .unwrap();
                unsafe {
                    attn.launch(&kernels, stream, &out, &q, &k, &k_pe, &v, &spill, nq, nk)
                        .unwrap();
                }
                let reference_out = TensorView::<bf16>::calloc(stream, [nq, heads * V]).unwrap();
                unsafe {
                    forward
                        .launch(
                            &kernels,
                            stream,
                            &reference_out,
                            &q,
                            &k,
                            &k_pe,
                            &v,
                            &spill,
                            nq,
                            nk,
                        )
                        .unwrap();
                }
                let got = storage.to_page_locked_vec(stream).unwrap();
                let reference = reference_out.to_page_locked_vec(stream).unwrap();
                stream.sync().unwrap();
                // A spare row inside the output view must also stay untouched;
                // the launcher bounds its TMA descriptor to the live query rows.
                for (i, value) in got.iter().enumerate() {
                    let row = i / stride;
                    let col = i % stride;
                    if !(2..nq + 2).contains(&row) || !(8..8 + heads * V).contains(&col) {
                        assert_eq!(
                            value.to_bits(),
                            sentinel.to_bits(),
                            "output guard: heads={heads} nq={nq} prefix={prefix} index={i}"
                        );
                    }
                }
                for batch_row in 0..nq {
                    let causal_len = nk - batch_row;
                    for head in 0..heads {
                        for col in 0..V {
                            // Uniform attention over four periodic key values.
                            // Compute the causal average independently of tiles.
                            let period = (0..4)
                                .map(|row| e4m3_to_f32(levels[(row * 13 + head * 3 + col * 7) % 4]))
                                .collect::<Vec<_>>();
                            let sum = (causal_len / 4) as f32 * period.iter().sum::<f32>()
                                + period[..causal_len % 4].iter().sum::<f32>();
                            let expected = sum / causal_len as f32;
                            let actual =
                                got[(batch_row + 2) * stride + 8 + head * V + col].to_f32();
                            let forward_value =
                                reference[((nq - 1 - batch_row) * heads + head) * V + col].to_f32();
                            assert_eq!(
                                actual.to_bits(),
                                forward_value.to_bits(),
                                "forward/reverse layout parity: heads={heads} nq={nq} prefix={prefix} row={batch_row} head={head} col={col}"
                            );
                            // Use the established FP8 CPU-reference budget.
                            // Exact forward/reverse output parity additionally
                            // forbids any layout-dependent numerical change.
                            assert!(
                                actual.is_finite()
                                    && (actual - expected).abs() <= 0.02 + 0.03 * expected.abs(),
                                "batch-order causal attention: heads={heads} nq={nq} prefix={prefix} row={batch_row} head={head} col={col} actual={actual} expected={expected} forward={forward_value}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn native_fp8_batch_order_ragged_spill_parity() {
        ragged_spill_parity(false);
    }

    #[test]
    fn native_fp8_blocked_v_ragged_spill_parity() {
        ragged_spill_parity(true);
    }

    fn ragged_spill_parity(blocked_values: bool) {
        const NK: usize = 256001;
        const QK: usize = 192;
        const V: usize = 128;
        let mix = |i: usize, salt: u64| {
            let mut x = (i as u64).wrapping_add(salt);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        };
        let byte = |i: usize, salt: u64, magnitude: u8| {
            let x = mix(i, salt);
            magnitude | (x as u8 & 7) | (((x >> 9) as u8 & 1) << 7)
        };
        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        let heads_list = [1, 8, 16];
        let forward = heads_list
            .iter()
            .map(|&h| NativeFp8MlaPrefillDirect::new(h, QK, V))
            .collect::<Vec<_>>();
        let reversed = heads_list
            .iter()
            .map(|&h| {
                let attn = NativeFp8MlaPrefillDirect::new(h, QK, V).with_batch_order();
                if blocked_values {
                    attn.with_blocked_values()
                } else {
                    attn
                }
            })
            .collect::<Vec<_>>();
        let kernels = KernelCompiler::new(
            forward
                .iter()
                .map(|p| p as &dyn KernelLauncher)
                .chain(reversed.iter().map(|p| p as &dyn KernelLauncher)),
        )
        .compile()
        .unwrap()
        .load_onto_device(&ctx)
        .unwrap();
        let mut total_mismatches = 0;
        for ((&heads, forward), reversed) in heads_list.iter().zip(&forward).zip(&reversed) {
            let keys = (0..NK * heads * 128)
                .map(|i| byte(i, 0x2de38c591762940f, 0x30))
                .collect::<Vec<_>>();
            let rotary = (0..NK * 64)
                .map(|i| byte(i, 0x9430176c2a582be1, 0x30))
                .collect::<Vec<_>>();
            let values = (0..NK * heads * V)
                .map(|i| byte(i, 0x7c583db029f416ea, 0x38))
                .collect::<Vec<_>>();
            let k = TensorView::load(stream, &keys, [NK, heads * 128]).unwrap();
            let k_pe = TensorView::load(stream, &rotary, [NK, 64]).unwrap();
            let v_reference = TensorView::load(stream, &values, [NK, heads * V]).unwrap();
            let v = if blocked_values {
                let rows = NK.next_multiple_of(32);
                // Zero only the allocated last block's unused token cells.
                // Poison a spare block; the launcher's live map must exclude it.
                let mut blocked = vec![0_u8; (rows + 32) * heads * V];
                blocked[rows * heads * V..].fill(0x7f);
                for row in 0..NK {
                    for col in 0..heads * V {
                        let index = ((row / 32 * heads + col / V) * V + col % V) * 32
                            + FP8_V_TOKEN_INDEX[row % 32];
                        blocked[index] = values[row * heads * V + col];
                    }
                }
                TensorView::load(stream, &blocked, [rows + 32, heads * V]).unwrap()
            } else {
                v_reference.slice(..)
            };
            for nq in [1, 7, 63, 64, 65, 127, 128, 129, 159, 160, 161, 257] {
                // Sharp and uniform rows deliberately share spill warps. Moving
                // a ragged boundary changes those warp decisions even though
                // every row's mathematical causal range is otherwise correct.
                let source = (0..nq * heads * QK)
                    .map(|i| {
                        let row = i / (heads * QK);
                        let head = (i / QK) % heads;
                        if (row + head * 3) % 17 == 0 {
                            0
                        } else {
                            byte(i, 0xcab04971e68d235f, 0x48)
                        }
                    })
                    .collect::<Vec<_>>();
                let batch_order = source
                    .chunks_exact(heads * QK)
                    .rev()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>();
                let q_forward = TensorView::load(stream, &source, [nq, heads * QK]).unwrap();
                let q_reversed = TensorView::load(stream, &batch_order, [nq, heads * QK]).unwrap();
                let reference = TensorView::<bf16>::calloc(stream, [nq, heads * V]).unwrap();
                let output = TensorView::<bf16>::calloc(stream, [nq, heads * V]).unwrap();
                let spill =
                    TensorView::<f32>::calloc(stream, [nq.next_multiple_of(128), heads * V])
                        .unwrap();
                unsafe {
                    forward
                        .launch(
                            &kernels,
                            stream,
                            &reference,
                            &q_forward,
                            &k,
                            &k_pe,
                            &v_reference,
                            &spill,
                            nq,
                            NK,
                        )
                        .unwrap();
                    reversed
                        .launch(
                            &kernels,
                            stream,
                            &output,
                            &q_reversed,
                            &k,
                            &k_pe,
                            &v,
                            &spill,
                            nq,
                            NK,
                        )
                        .unwrap();
                }
                let expected = reference.to_page_locked_vec(stream).unwrap();
                let actual = output.to_page_locked_vec(stream).unwrap();
                stream.sync().unwrap();
                let mut mismatches = 0;
                let mut max_diff = 0.0_f32;
                for row in 0..nq {
                    for channel in 0..heads * V {
                        let a = actual[(nq - 1 - row) * heads * V + channel];
                        let e = expected[row * heads * V + channel];
                        assert!(a.is_finite() && e.is_finite());
                        mismatches += usize::from(a.to_bits() != e.to_bits());
                        max_diff = max_diff.max((a.to_f32() - e.to_f32()).abs());
                    }
                }
                if blocked_values {
                    eprintln!(
                        "FP8 blocked-V ragged/spill parity: heads={heads} nq={nq} nk={NK} mismatches={mismatches} max_abs_diff={max_diff}"
                    );
                } else {
                    eprintln!(
                        "FP8 ragged/spill parity: heads={heads} nq={nq} nk={NK} mismatches={mismatches} max_abs_diff={max_diff}"
                    );
                }
                total_mismatches += mismatches;
            }
        }
        assert_eq!(
            total_mismatches, 0,
            "batch-order layout changed reference spill/tile numerics"
        );
    }

    #[test]
    fn native_fp8_blocked_v_shared_image_matches_reference_transpose() {
        use cuda_jit::{TensorMapSwizzle, gpu};
        struct ImageProbe;
        impl KernelLauncher for ImageProbe {
            fn name(&self) -> &str {
                "fa3_fp8_v_shared_image_probe<true>"
            }
            fn smem(&self) -> Option<usize> {
                Some(62464)
            }
        }
        const ROWS: usize = 320;
        const V: usize = 128;
        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        for heads in [1, 8, 16] {
            let pack = Fp8Fa3PackKvKernelLauncher::<bf16>::new(heads, 128, 64, V);
            let blocked_pack = packer_for_blocked_image(heads);
            let probe = ImageProbe;
            let kernels =
                KernelCompiler::new([&pack as &dyn KernelLauncher, &blocked_pack, &probe])
                    .compile()
                    .unwrap()
                    .load_onto_device(&ctx)
                    .unwrap();
            for pattern in 0..3 {
                let values = (0..ROWS * heads * V)
                    .map(|i| {
                        let row = i / (heads * V);
                        let head = (i / V) % heads;
                        let col = i % V;
                        let byte = match pattern {
                            0 => (row % 32) as u8,
                            1 => {
                                if col == 127 {
                                    0x80
                                } else {
                                    col as u8
                                }
                            }
                            _ => ((row / 32 * 19 + head * 37) % 127) as u8,
                        };
                        bf16::from_f32(e4m3_to_f32(byte))
                    })
                    .collect::<Vec<_>>();
                let source = TensorView::load(stream, &values, [ROWS, heads * V]).unwrap();
                let zero = TensorView::<bf16>::calloc(stream, [ROWS, heads * 128]).unwrap();
                let zero_pe = TensorView::<bf16>::calloc(stream, [ROWS, 64]).unwrap();
                let key = TensorView::<u8>::calloc(stream, [ROWS, heads * 128]).unwrap();
                let key_pe = TensorView::<u8>::calloc(stream, [ROWS, 64]).unwrap();
                let reference = TensorView::<u8>::calloc(stream, [ROWS, heads * V]).unwrap();
                let blocked = TensorView::<u8>::calloc(stream, [ROWS, heads * V]).unwrap();
                unsafe {
                    pack.launch_at(
                        &kernels, stream, &key, &key_pe, &reference, &zero, &zero_pe, &source,
                        ROWS, 0,
                    )
                    .unwrap();
                    blocked_pack
                        .launch_at(
                            &kernels, stream, &key, &key_pe, &blocked, &zero, &zero_pe, &source,
                            ROWS, 0,
                        )
                        .unwrap();
                }
                let reference_map = reference
                    .tile_reshape(
                        TensorMapSwizzle::Swizzle128B,
                        &[ROWS, heads, V],
                        &[160, 1, V],
                    )
                    .unwrap();
                let blocked_map = blocked
                    .tile_reshape(
                        TensorMapSwizzle::Swizzle32B,
                        &[ROWS / 32, heads, V, 32],
                        &[5, 1, V, 32],
                    )
                    .unwrap();
                let output =
                    TensorView::<u8>::calloc(stream, [ROWS / 160 * heads * 2 * 160 * V]).unwrap();
                gpu!(kernels, probe.name(), args:(&reference_map, &blocked_map, &output))
                    .grid_x(ROWS / 160)
                    .grid_y(heads)
                    .block_x(128)
                    .smem(62464)
                    .call_in(stream)
                    .unwrap();
                let images = output.to_page_locked_vec(stream).unwrap();
                stream.sync().unwrap();
                let mut mismatches = 0;
                for pair in images.chunks_exact(2 * 160 * V) {
                    mismatches += pair[..160 * V]
                        .iter()
                        .zip(&pair[160 * V..])
                        .filter(|(a, b)| a != b)
                        .count();
                }
                if pattern == 0 {
                    eprintln!(
                        "PV image token order: heads={heads} reference={:?} blocked={:?}",
                        (0..32).map(|t| images[t]).collect::<Vec<_>>(),
                        (0..32).map(|t| images[160 * V + t]).collect::<Vec<_>>()
                    );
                }
                eprintln!(
                    "FP8 blocked-V shared image: heads={heads} pattern={pattern} byte_mismatches={mismatches}"
                );
                assert_eq!(
                    mismatches, 0,
                    "blocked TMA must reproduce the reference PV image exactly"
                );
            }
        }
    }

    fn packer_for_blocked_image(heads: usize) -> Fp8Fa3PackKvKernelLauncher<bf16> {
        Fp8Fa3PackKvKernelLauncher::new(heads, 128, 64, 128).with_blocked_values()
    }

    #[test]
    fn native_fp8_blocked_v_suffix_pack_attention_parity() {
        const CAPACITY: usize = 16384;
        const V: usize = 128;
        const QK: usize = 192;
        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        for heads in [1, 8, 16] {
            let pack = Fp8Fa3PackKvKernelLauncher::<bf16>::new(heads, 128, 64, V);
            let blocked_pack =
                Fp8Fa3PackKvKernelLauncher::<bf16>::new(heads, 128, 64, V).with_blocked_values();
            let reference = NativeFp8MlaPrefillDirect::new(heads, QK, V);
            let forward = NativeFp8MlaPrefillDirect::new(heads, QK, V).with_blocked_values();
            let reversed = NativeFp8MlaPrefillDirect::new(heads, QK, V)
                .with_batch_order()
                .with_blocked_values();
            let kernels = KernelCompiler::new([
                &pack as &dyn KernelLauncher,
                &blocked_pack,
                &reference,
                &forward,
                &reversed,
            ])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
            let width = heads * V;
            let k = TensorView::load(stream, &vec![0x7f_u8; CAPACITY * width], [CAPACITY, width])
                .unwrap();
            let pe =
                TensorView::load(stream, &vec![0x7f_u8; CAPACITY * 64], [CAPACITY, 64]).unwrap();
            let v = TensorView::load(stream, &vec![0x7f_u8; CAPACITY * width], [CAPACITY, width])
                .unwrap();
            let blocked_storage = TensorView::load(
                stream,
                &vec![0x7f_u8; (CAPACITY + 64) * width],
                [CAPACITY + 64, width],
            )
            .unwrap();
            let blocked_v = blocked_storage.slice(32..CAPACITY + 32);
            // Grow through storage/TMA boundaries, refresh a nonaligned suffix,
            // then reset and reuse the same allocation with stale future blocks.
            for (revision, (start, rows)) in [
                (0, 7),
                (7, 24),
                (31, 1),
                (32, 1),
                (33, 31),
                (64, 1),
                (65, 94),
                (159, 1),
                (160, 1),
                (161, 96),
                (257, 7731),
                (7988, 205),
                (73, 8120),
                (0, 33),
                (33, 7),
            ]
            .into_iter()
            .enumerate()
            {
                let nk = start + rows;
                let latent = (0..rows * width * 2)
                    .map(|i| bf16::from_f32(((i + revision * 13) % 31) as f32 * 0.0625 - 0.9375))
                    .collect::<Vec<_>>();
                let rotary = (0..rows * 64)
                    .map(|i| bf16::from_f32(((i + revision * 7) % 17) as f32 * 0.125 - 1.0))
                    .collect::<Vec<_>>();
                let latent = TensorView::load(stream, &latent, [rows, width * 2]).unwrap();
                let rotary = TensorView::load(stream, &rotary, [rows, 64]).unwrap();
                let (ks, vs) = latent.split_at_col(width);
                unsafe {
                    pack.launch_at(
                        &kernels,
                        stream,
                        &k.slice(start..nk),
                        &pe.slice(start..nk),
                        &v,
                        &ks,
                        &rotary,
                        &vs,
                        rows,
                        start,
                    )
                    .unwrap();
                    blocked_pack
                        .launch_at(
                            &kernels,
                            stream,
                            &k.slice(start..nk),
                            &pe.slice(start..nk),
                            &blocked_v,
                            &ks,
                            &rotary,
                            &vs,
                            rows,
                            start,
                        )
                        .unwrap();
                }
                let mut query_lengths = vec![1, nk.min(63), nk.min(64), nk.min(65), nk.min(129)];
                query_lengths.sort_unstable();
                query_lengths.dedup();
                for nq in query_lengths {
                    let query = (0..nq * heads * QK)
                        .map(|i| {
                            if i / (heads * QK) % 17 == 0 {
                                0
                            } else {
                                0x48 | ((i * 13 + revision) as u8 & 7) | (((i >> 5) as u8 & 1) << 7)
                            }
                        })
                        .collect::<Vec<_>>();
                    let descending = query
                        .chunks_exact(heads * QK)
                        .rev()
                        .flatten()
                        .copied()
                        .collect::<Vec<_>>();
                    let q = TensorView::load(stream, &query, [nq, heads * QK]).unwrap();
                    let qr = TensorView::load(stream, &descending, [nq, heads * QK]).unwrap();
                    let sentinel = bf16::from_f32(-17.0);
                    let output_stride = width + 16;
                    let initial = vec![sentinel; (nq + 3) * output_stride];
                    let expected_t =
                        TensorView::load(stream, &initial, [nq + 3, output_stride]).unwrap();
                    let forward_t =
                        TensorView::load(stream, &initial, [nq + 3, output_stride]).unwrap();
                    let reversed_t =
                        TensorView::load(stream, &initial, [nq + 3, output_stride]).unwrap();
                    let output_view = |t: &TensorView<bf16>| {
                        let (_, t) = t.slice(1..nq + 1).split_at_col(8);
                        t.split_at_col(width).0
                    };
                    let spill =
                        TensorView::<f32>::calloc(stream, [nq.next_multiple_of(128), width])
                            .unwrap();
                    unsafe {
                        reference
                            .launch(
                                &kernels,
                                stream,
                                &output_view(&expected_t),
                                &q,
                                &k,
                                &pe,
                                &v,
                                &spill,
                                nq,
                                nk,
                            )
                            .unwrap();
                        forward
                            .launch(
                                &kernels,
                                stream,
                                &output_view(&forward_t),
                                &q,
                                &k,
                                &pe,
                                &blocked_v,
                                &spill,
                                nq,
                                nk,
                            )
                            .unwrap();
                        reversed
                            .launch(
                                &kernels,
                                stream,
                                &output_view(&reversed_t),
                                &qr,
                                &k,
                                &pe,
                                &blocked_v,
                                &spill,
                                nq,
                                nk,
                            )
                            .unwrap();
                    }
                    let expected = expected_t.to_page_locked_vec(stream).unwrap();
                    let f = forward_t.to_page_locked_vec(stream).unwrap();
                    let r = reversed_t.to_page_locked_vec(stream).unwrap();
                    stream.sync().unwrap();
                    for row in 0..nq + 3 {
                        for col in 0..output_stride {
                            let index = row * output_stride + col;
                            if row >= 1 && row <= nq && col >= 8 && col < width + 8 {
                                let reverse_index = (nq + 1 - row) * output_stride + col;
                                assert!(
                                    expected[index].is_finite()
                                        && f[index].is_finite()
                                        && r[reverse_index].is_finite()
                                );
                                assert_eq!(
                                    f[index].to_bits(),
                                    expected[index].to_bits(),
                                    "blocked forward heads={heads} revision={revision} nq={nq} nk={nk} row={row} col={col}"
                                );
                                assert_eq!(
                                    r[reverse_index].to_bits(),
                                    expected[index].to_bits(),
                                    "blocked reversed heads={heads} revision={revision} nq={nq} nk={nk} row={row} col={col}"
                                );
                            } else {
                                for output in [&expected, &f, &r] {
                                    assert_eq!(
                                        output[index].to_bits(),
                                        sentinel.to_bits(),
                                        "output guard heads={heads} revision={revision} nq={nq} nk={nk} row={row} col={col}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn native_fp8_fa3_long_pack_attention_unpack() {
        const HEADS: usize = 8;
        const QK_NOPE: usize = 128;
        const QK_ROPE: usize = 64;
        const QK: usize = QK_NOPE + QK_ROPE;
        const V: usize = 128;
        const NQ: usize = 49152;
        const NK: usize = NQ;
        const PREFIX: usize = NK / 2;

        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        let pack_q = Fp8Fa3PackQKernelLauncher::<bf16>::new(HEADS * QK);
        let pack_kv = Fp8Fa3PackKvKernelLauncher::<bf16>::new(HEADS, QK_NOPE, QK_ROPE, V);
        let native_attn = NativeFp8MlaPrefillDirect::new(HEADS, QK, V);
        let unpack_o = Fa3MlaUnpackOKernelLauncher::<bf16>::new(HEADS * V);
        let kernels = KernelCompiler::new([
            &pack_q as &dyn KernelLauncher,
            &pack_kv as &dyn KernelLauncher,
            &native_attn as &dyn KernelLauncher,
            &unpack_o as &dyn KernelLauncher,
        ])
        .compile()
        .unwrap()
        .load_onto_device(&ctx)
        .unwrap();
        let params = (0..NQ / 64)
            .map(|chunk| PrefillInstruction {
                slot: 7,
                len: PrefillInstruction::encode_len(64),
                position: (NQ - (chunk + 1) * 64) as u32,
                batch_position: (chunk * 64) as u32,
            })
            .collect::<Vec<_>>();
        let q_src_t =
            TensorView::load(stream, &vec![bf16::ZERO; NQ * HEADS * QK], [NQ, HEADS * QK]).unwrap();
        let mut kv_up = vec![bf16::from_f32(1.0); NK * HEADS * (QK_NOPE + V)];
        for row in 0..NK {
            let value_base = row * HEADS * (QK_NOPE + V) + HEADS * QK_NOPE;
            for head in 0..HEADS {
                for col in 0..V {
                    let level = 1 + 2 * (row % 2) + (col / 32) % 2;
                    kv_up[value_base + head * V + col] = bf16::from_f32(level as f32 * 0.25);
                }
            }
        }
        let kv_up_t = TensorView::load(stream, &kv_up, [NK, HEADS * (QK_NOPE + V)]).unwrap();
        let (k_nope_t, v_src_t) = kv_up_t.split_at_col(HEADS * QK_NOPE);
        let k_pe_t = TensorView::load(
            stream,
            &vec![bf16::from_f32(1.0); NK * QK_ROPE],
            [NK, QK_ROPE],
        )
        .unwrap();
        let params_t = TensorView::load(stream, &params, [params.len()]).unwrap();
        let q_t = TensorView::<u8>::calloc(stream, [NQ, HEADS * QK]).unwrap();
        let k_t = TensorView::<u8>::calloc(stream, [NK, HEADS * QK_NOPE]).unwrap();
        let k_pe_fp8_t = TensorView::<u8>::calloc(stream, [NK, QK_ROPE]).unwrap();
        let v_t = TensorView::<u8>::calloc(stream, [NK, HEADS * V]).unwrap();
        let out_t = TensorView::<bf16>::calloc(stream, [NQ, HEADS * V]).unwrap();
        let out_batch_t = TensorView::<bf16>::calloc(stream, [NQ, HEADS * V]).unwrap();
        let spill_t = TensorView::<f32>::calloc(stream, [NQ, HEADS * V]).unwrap();

        unsafe {
            pack_q
                .launch(&kernels, stream, &q_t, &q_src_t, &params_t, params.len())
                .unwrap();
            pack_kv
                .launch_at(
                    &kernels,
                    stream,
                    &k_t.slice(..PREFIX),
                    &k_pe_fp8_t.slice(..PREFIX),
                    &v_t.slice(..PREFIX),
                    &k_nope_t.slice(..PREFIX),
                    &k_pe_t.slice(..PREFIX),
                    &v_src_t.slice(..PREFIX),
                    PREFIX,
                    0,
                )
                .unwrap();
            pack_kv
                .launch_at(
                    &kernels,
                    stream,
                    &k_t.slice(PREFIX..NK),
                    &k_pe_fp8_t.slice(PREFIX..NK),
                    &v_t.slice(PREFIX..NK),
                    &k_nope_t.slice(PREFIX..NK),
                    &k_pe_t.slice(PREFIX..NK),
                    &v_src_t.slice(PREFIX..NK),
                    NK - PREFIX,
                    0,
                )
                .unwrap();
            native_attn
                .launch(
                    &kernels,
                    stream,
                    &out_t,
                    &q_t,
                    &k_t,
                    &k_pe_fp8_t,
                    &v_t,
                    &spill_t,
                    NQ,
                    NK,
                )
                .unwrap();
            unpack_o
                .launch(
                    &kernels,
                    stream,
                    &out_batch_t,
                    &out_t,
                    &params_t,
                    params.len(),
                )
                .unwrap();
        }
        let packed_out = out_t.to_page_locked_vec(stream).unwrap();
        let out = out_batch_t.to_page_locked_vec(stream).unwrap();
        stream.sync().unwrap();
        let invalid = out.iter().enumerate().find(|(_, value)| {
            let value = value.to_f32();
            !value.is_finite() || value <= 0.0 || value > 1.0
        });
        assert!(invalid.is_none(), "first invalid value: {invalid:?}");
        for row in [0, 63, 64, 127, NQ - 1] {
            let rows = row + 1;
            let even_rows = rows.div_ceil(2);
            let odd_rows = rows / 2;
            for head in 0..HEADS {
                for col in 0..V {
                    let col_level = (col / 32) % 2;
                    let expected =
                        (even_rows * (1 + col_level) + odd_rows * (3 + col_level)) as f32 * 0.25
                            / rows as f32;
                    let actual = packed_out[(row * HEADS + head) * V + col].to_f32();
                    assert!(
                        (actual - expected).abs() <= 0.01,
                        "row={row} head={head} col={col}: {actual} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn native_fp8_fa3_long_partial_tiles() {
        const HEADS: usize = 1;
        const QK_NOPE: usize = 128;
        const QK_ROPE: usize = 64;
        const QK: usize = QK_NOPE + QK_ROPE;
        const V: usize = 128;
        const NQ: usize = 129;
        const NK: usize = 256001;

        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        let native_attn = NativeFp8MlaPrefillDirect::new(HEADS, QK, V);
        let kernels = KernelCompiler::new([&native_attn as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();

        let q = vec![0u8; NQ * HEADS * QK];
        let k = vec![0u8; NK * HEADS * QK_NOPE];
        let k_pe = vec![0u8; NK * QK_ROPE];
        let levels = [0x28, 0x30, 0x34, 0x38];
        let mut v = vec![0u8; NK * HEADS * V];
        for row in 0..NK {
            for col in 0..V {
                v[row * V + col] = levels[2 * (row % 2) + (col / 32) % 2];
            }
        }
        let q_t = TensorView::load(stream, &q, [NQ, HEADS * QK]).unwrap();
        let k_t = TensorView::load(stream, &k, [NK, HEADS * QK_NOPE]).unwrap();
        let k_pe_fp8_t = TensorView::load(stream, &k_pe, [NK, QK_ROPE]).unwrap();
        let v_t = TensorView::load(stream, &v, [NK, HEADS * V]).unwrap();
        let out_t = TensorView::<bf16>::calloc(stream, [NQ, HEADS * V]).unwrap();
        let spill_t = TensorView::<f32>::calloc(stream, [256, HEADS * V]).unwrap();
        unsafe {
            native_attn
                .launch(
                    &kernels,
                    stream,
                    &out_t,
                    &q_t,
                    &k_t,
                    &k_pe_fp8_t,
                    &v_t,
                    &spill_t,
                    NQ,
                    NK,
                )
                .unwrap();
        }
        let out = out_t.to_page_locked_vec(stream).unwrap();
        stream.sync().unwrap();
        let prefix = NK - NQ;
        for row in [0, 63, 64, 127, 128] {
            let rows = prefix + row + 1;
            let even_rows = rows.div_ceil(2);
            let odd_rows = rows / 2;
            for col in 0..V {
                let col_level = (col / 32) % 2;
                let expected = (even_rows * (1 + col_level) + odd_rows * (3 + col_level)) as f32
                    * 0.25
                    / rows as f32;
                let actual = out[row * V + col].to_f32();
                assert!(
                    (actual - expected).abs() <= 0.01,
                    "row={row} col={col}: {actual} != {expected}"
                );
            }
        }
    }

    #[test]
    fn fp8_fa3_single_slot_matches_cpu_reference() {
        const HEADS: usize = 2;
        const QK_NOPE: usize = 128;
        const QK_ROPE: usize = 64;
        const QK: usize = QK_NOPE + QK_ROPE;
        const V: usize = 128;
        const NQ: usize = 256;
        const NK: usize = 1280;
        const PREFIX: usize = NK - NQ;

        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        let pack_q = Fp8Fa3PackQKernelLauncher::<bf16>::new(HEADS * QK);
        let pack_kv = Fp8Fa3PackKvKernelLauncher::<bf16>::new(HEADS, QK_NOPE, QK_ROPE, V);
        let native_attn = NativeFp8MlaPrefillDirect::new(HEADS, QK, V);
        let launchers = [
            &pack_q as &dyn KernelLauncher,
            &pack_kv as &dyn KernelLauncher,
            &native_attn as &dyn KernelLauncher,
        ];
        let kernels = KernelCompiler::new(launchers)
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();

        let q_forward = (0..NQ * HEADS * QK)
            .map(|i| bf16::from_f32(((i * 17 + 3) as f32 * 0.013).sin() * 0.25))
            .collect::<Vec<_>>();
        let mut q_batch = vec![bf16::ZERO; q_forward.len()];
        for row in 0..NQ {
            let src = row * HEADS * QK;
            let dst = (NQ - 1 - row) * HEADS * QK;
            q_batch[dst..dst + HEADS * QK].copy_from_slice(&q_forward[src..src + HEADS * QK]);
        }
        let k_nope = (0..NK * HEADS * QK_NOPE)
            .map(|i| bf16::from_f32(((i * 11 + 5) as f32 * 0.009).cos() * 0.25))
            .collect::<Vec<_>>();
        let k_pe = (0..NK * QK_ROPE)
            .map(|i| bf16::from_f32(((i * 7 + 1) as f32 * 0.017).sin() * 0.25))
            .collect::<Vec<_>>();
        let value = (0..NK * HEADS * V)
            .map(|i| bf16::from_f32(((i * 13 + 9) as f32 * 0.007).sin() * 0.5))
            .collect::<Vec<_>>();
        let params = (0..NQ / 64)
            .map(|chunk| PrefillInstruction {
                slot: 7,
                len: PrefillInstruction::encode_len(64),
                position: (PREFIX + NQ - (chunk + 1) * 64) as u32,
                batch_position: (chunk * 64) as u32,
            })
            .collect::<Vec<_>>();

        let q_src_t = TensorView::load(stream, &q_batch, [NQ, HEADS * QK]).unwrap();
        // Match production's split column views of one combined GEMM output;
        // both sources retain the wider row stride.
        let mut kv_up = vec![bf16::ZERO; NK * HEADS * (QK_NOPE + V)];
        for row in 0..NK {
            let dst = row * HEADS * (QK_NOPE + V);
            kv_up[dst..dst + HEADS * QK_NOPE]
                .copy_from_slice(&k_nope[row * HEADS * QK_NOPE..(row + 1) * HEADS * QK_NOPE]);
            kv_up[dst + HEADS * QK_NOPE..dst + HEADS * (QK_NOPE + V)]
                .copy_from_slice(&value[row * HEADS * V..(row + 1) * HEADS * V]);
        }
        let kv_up_t = TensorView::load(stream, &kv_up, [NK, HEADS * (QK_NOPE + V)]).unwrap();
        let (k_nope_t, v_src_t) = kv_up_t.split_at_col(HEADS * QK_NOPE);
        let k_pe_t = TensorView::load(stream, &k_pe, [NK, QK_ROPE]).unwrap();
        let params_t = TensorView::load(stream, &params, [params.len()]).unwrap();
        let q_t = TensorView::<u8>::calloc(stream, [NQ, HEADS * QK]).unwrap();
        let k_t = TensorView::<u8>::calloc(stream, [NK, HEADS * QK_NOPE]).unwrap();
        let k_pe_fp8_t = TensorView::<u8>::calloc(stream, [NK, QK_ROPE]).unwrap();
        let v_t = TensorView::<u8>::calloc(stream, [NK, HEADS * V]).unwrap();
        let native_out_t = TensorView::<bf16>::calloc(stream, [NQ, HEADS * V]).unwrap();
        let spill_t = TensorView::<f32>::calloc(stream, [NQ, HEADS * V]).unwrap();

        unsafe {
            pack_q
                .launch(&kernels, stream, &q_t, &q_src_t, &params_t, params.len())
                .unwrap();
            pack_kv
                .launch_at(
                    &kernels,
                    stream,
                    &k_t.slice(..PREFIX),
                    &k_pe_fp8_t.slice(..PREFIX),
                    &v_t.slice(..PREFIX),
                    &k_nope_t.slice(..PREFIX),
                    &k_pe_t.slice(..PREFIX),
                    &v_src_t.slice(..PREFIX),
                    PREFIX,
                    0,
                )
                .unwrap();
            pack_kv
                .launch_at(
                    &kernels,
                    stream,
                    &k_t.slice(PREFIX..NK),
                    &k_pe_fp8_t.slice(PREFIX..NK),
                    &v_t.slice(PREFIX..NK),
                    &k_nope_t.slice(PREFIX..NK),
                    &k_pe_t.slice(PREFIX..NK),
                    &v_src_t.slice(PREFIX..NK),
                    NK - PREFIX,
                    0,
                )
                .unwrap();
            native_attn
                .launch(
                    &kernels,
                    stream,
                    &native_out_t,
                    &q_t,
                    &k_t,
                    &k_pe_fp8_t,
                    &v_t,
                    &spill_t,
                    NQ,
                    NK,
                )
                .unwrap();
        }

        let q_fp8 = q_t.to_page_locked_vec(stream).unwrap();
        let k_fp8 = k_t.to_page_locked_vec(stream).unwrap();
        let k_pe_fp8 = k_pe_fp8_t.to_page_locked_vec(stream).unwrap();
        let v_fp8 = v_t.to_page_locked_vec(stream).unwrap();
        let native_out = native_out_t.to_page_locked_vec(stream).unwrap();
        stream.sync().unwrap();

        let scale = 1.0 / (QK as f32).sqrt();
        let mut reference = vec![bf16::ZERO; NQ * HEADS * V];
        for row in 0..NQ {
            let causal_len = PREFIX + row + 1;
            for head in 0..HEADS {
                let mut scores = vec![0.0f32; causal_len];
                let mut max_score = f32::NEG_INFINITY;
                for (key_row, score) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0;
                    for col in 0..QK {
                        let key = if col < QK_NOPE {
                            k_fp8[(key_row * HEADS + head) * QK_NOPE + col]
                        } else {
                            k_pe_fp8[key_row * QK_ROPE + col - QK_NOPE]
                        };
                        dot +=
                            e4m3_to_f32(q_fp8[(row * HEADS + head) * QK + col]) * e4m3_to_f32(key);
                    }
                    *score = dot * scale;
                    max_score = max_score.max(*score);
                }
                let mut denominator = 0.0;
                for score in &mut scores {
                    *score = (*score - max_score).exp();
                    denominator += *score;
                }
                for col in 0..V {
                    let mut acc = 0.0;
                    for (key_row, score) in scores.iter().enumerate() {
                        acc += *score * e4m3_to_f32(v_fp8[(key_row * HEADS + head) * V + col]);
                    }
                    reference[(row * HEADS + head) * V + col] = bf16::from_f32(acc / denominator);
                }
            }
        }

        compare_vecs_relative_tol(&native_out, &reference, 0.10, 0.025);

        // Also compare against the original BF16 inputs (the production-level
        // accuracy contract), allowing the expected E4M3 quantization error.
        let mut bf16_reference = vec![bf16::ZERO; NQ * HEADS * V];
        for row in 0..NQ {
            let causal_len = PREFIX + row + 1;
            for head in 0..HEADS {
                let mut scores = vec![0.0f32; causal_len];
                let mut max_score = f32::NEG_INFINITY;
                for (key_row, score) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0;
                    for col in 0..QK {
                        let key = if col < QK_NOPE {
                            k_nope[(key_row * HEADS + head) * QK_NOPE + col].to_f32()
                        } else {
                            k_pe[key_row * QK_ROPE + col - QK_NOPE].to_f32()
                        };
                        dot += q_forward[(row * HEADS + head) * QK + col].to_f32() * key;
                    }
                    *score = dot * scale;
                    max_score = max_score.max(*score);
                }
                let mut denominator = 0.0;
                for score in &mut scores {
                    *score = (*score - max_score).exp();
                    denominator += *score;
                }
                for col in 0..V {
                    let mut acc = 0.0;
                    for (key_row, score) in scores.iter().enumerate() {
                        acc += *score * value[(key_row * HEADS + head) * V + col].to_f32();
                    }
                    bf16_reference[(row * HEADS + head) * V + col] =
                        bf16::from_f32(acc / denominator);
                }
            }
        }
        compare_vecs_relative_tol(&native_out, &bf16_reference, 0.20, 0.04);

        // Spot-check that the packed tensors preserve the production layouts:
        // per-head K_nope + shared K_pe, and the strided combined V columns.
        for &(row, head, col) in &[(0, 0, 0), (NK - 1, 1, QK_NOPE - 1)] {
            let packed = e4m3_to_f32(k_fp8[(row * HEADS + head) * QK_NOPE + col]);
            let expected = k_nope[(row * HEADS + head) * QK_NOPE + col].to_f32();
            assert!((packed - expected).abs() <= 0.02);
        }
        for &(row, _head, col) in &[(0, 1, 0), (NK - 1, 0, QK_ROPE - 1)] {
            let packed = e4m3_to_f32(k_pe_fp8[row * QK_ROPE + col]);
            let expected = k_pe[row * QK_ROPE + col].to_f32();
            assert!((packed - expected).abs() <= 0.02);
        }
        for &(row, head, col) in &[(0, 0, 0), (NK - 1, 1, V - 1)] {
            let packed = e4m3_to_f32(v_fp8[(row * HEADS + head) * V + col]);
            let expected = value[(row * HEADS + head) * V + col].to_f32();
            assert!((packed - expected).abs() <= 0.04);
        }

        // CUDA's E4M3 constructor is the saturating finite conversion used by
        // production packing, not a wrapping/reinterpreting cast.
        let mut saturated = vec![bf16::ZERO; NQ * HEADS * QK];
        saturated[(NQ - 1) * HEADS * QK] = bf16::from_f32(1000.0);
        saturated[(NQ - 1) * HEADS * QK + 1] = bf16::from_f32(-1000.0);
        let saturated_t = TensorView::load(stream, &saturated, [NQ, HEADS * QK]).unwrap();
        unsafe {
            pack_q
                .launch(
                    &kernels,
                    stream,
                    &q_t,
                    &saturated_t,
                    &params_t,
                    params.len(),
                )
                .unwrap();
        }
        let saturated_fp8 = q_t.to_page_locked_vec(stream).unwrap();
        stream.sync().unwrap();
        assert_eq!(&saturated_fp8[..2], &[0x7e, 0xfe]);
    }
}
