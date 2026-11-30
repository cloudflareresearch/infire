# infire/src/cuda — Agent Guide

SM90a (H100) inference engine for Llama-3 / Llama-4 / Kimi-K2 with tensor-parallel (TP). All hot paths are custom WGMMA/TMA CUDA kernels compiled at runtime via NVRTC.

## Key files

| File | Role |
|---|---|
| `tensor.rs` | `TensorView<C>` – typed GPU slice; `GpuDTypeSupport` trait used everywhere |
| `context.rs` | `CudaContext<T,K>` – one per GPU: device, `WorkStreamSet`, typed inter-rank events; `CudaContextSet` wraps single or TP set |
| `work_stream_set.rs` | 4 CUDA streams + shared `Event`; `split()` hands sub-sets to MLP/expert phases |
| `compute_tensors.rs` | Arena of named `TensorView`s per batch shape (`hidden_state`, `expert_hs`, …) |
| `transforms.rs` | `Transform<C>` – `forward(ctx, batch)`; `TransformLoader` for build-time kernel/tensor declaration |
| `kernels/mod.rs` | Compiles `inference.cu` via NVRTC, caches cuBLASLt algos, exposes `matmul`/`matmul_add` |
| `loader.rs` | Loads model weights from bundle into GPU tensors |

## CUDA source

All kernels live in **`kernels/inference.cu`** and its NVRTC headers. `peer_allreduce.cuh` contains the direct peer collectives; `ptx.cuh` provides TMA/WGMMA/mbarrier wrappers and `reduce.cuh` provides warp/CTA reductions. Kernels are compiled lazily per model; template instantiations are anchored by `KernelLauncher::name()`.

## Layer transform pipeline

```
llama3_layer / llama4_layer
  ├── embeddings
  ├── self_attention  (QKV proj → flash-attention → O-proj → peer-reduce-RMS)
  ├── peer_reduce_rms (fused post-attn peer-reduce + RMSNorm via peer pointer table)
  ├── mlp / moe
  │     ├── mlp     (gate/up SiLU → down-proj, NCCL all-reduce)
  │     └── experts (router → shuffle → per-shard expert matmuls → peer-unshuffle)
  ├── rmsnorm
  ├── merge_params
  └── output / sample
```

TP cross-rank sync uses direct peer memory reads + CUDA events (`ready_for_hs_in/out`, `hs_in/out_ready`, `expert_route_ready`). NCCL is used only where peer mapping is unavailable.

## Validation — MUST follow exactly

**MUST** run all CUDA tests single-threaded. **NEVER** omit `--test-threads 1`; parallel execution causes GPU conflicts and false failures.

```bash
# Format + compile check (run before every commit):
cargo +nightly fmt --check
cargo check -p infire --tests
git diff --check

# Unit smoke (golden-text assertions may fail due to numerical sensitivity — acceptable;
# the hard invariant is that the haystack test finds "314" and "Ivan"):
cargo test -p infire --release -- --test-threads 1 --nocapture

# Haystack — MUST pass before any kernel change is considered correct:
# Llama-3 (single GPU):
INFIRE_DEFAULT_TEMPLATE=true INFIRE_LLAMA_3_TEST_PATH=/cache/meta-llama/Llama-3.1-8B-Instruct/ \
  cargo test -p infire-server --release e2e_llama3_needle_in_haystack -- --nocapture --test-threads 1

# Llama-4 TP=4 (check free GPUs with nvidia-smi; adjust CUDA_VISIBLE_DEVICES):
INFIRE_DEFAULT_TEMPLATE=true CUDA_VISIBLE_DEVICES=0,1,2,3 \
  INFIRE_LLAMA_3_TEST_PATH=/cache/meta-llama/Llama-4-Scout-17B-16E-Instruct/ \
  INFIRE_TENSOR_PARALLEL=4 \
  cargo test -p infire-server --release e2e_llama3_needle_in_haystack -- --nocapture --test-threads 1

# Llama-4 PP=4:
INFIRE_DEFAULT_TEMPLATE=true CUDA_VISIBLE_DEVICES=0,1,2,3 \
  INFIRE_LLAMA_3_TEST_PATH=/cache/meta-llama/Llama-4-Scout-17B-16E-Instruct/ \
  INFIRE_PIPELINE_PARALLEL=4 \
  cargo test -p infire-server --release e2e_llama3_needle_in_haystack -- --nocapture --test-threads 1
```

## Performance and benchmark records

Pin the model and commit, start from a clean GPU state, and keep complete raw
records for every new measurement. Compare completed-request throughput or
validated steady-decode metrics, never internal enqueue timing. Local
`bench/results/` records are ignored by Git.

## Pitfalls

- **Formatting**: MUST use `cargo +nightly fmt` (workspace uses nightly-only options). Plain `cargo fmt` silently produces wrong output.
- **SMEM > 48 KB**: MUST call `kernel.set_max_smem(smem)` after module load or the kernel will silently fail to launch.
- **`WorkStreamSet::split()`**: both children share the same `sync` `Rc<Event>`. `record_event` on one child clobbers an outstanding `wait_event` on the other. MUST use separate events for truly independent syncs.
- **Stale server processes**: crashed `infire-server` instances hold >100 GB GPU memory. MUST kill them before running tests or the next launch will OOM.
- **Kimi Marlin chunk scheduling**: enabled by default. Set exactly `INFIRE_MOE_MARLIN_CHUNK=0` to restore the previous row/expert-scheduled decode path for A/B testing or recovery.
- **Pure-BF16 Kimi prefill**: set `INFIRE_MLA_PREFILL_BF16_FA3=1` with the default BF16 cache (`INFIRE_KIMI_FP8_KV_CACHE=0`). BF16 FA3 intentionally rejects an FP8 persistent cache. Use `INFIRE_MAX_BATCH_TOKENS=50176` for TP8/PP1 or `16384` for TP4/PP2.
