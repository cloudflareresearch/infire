# Disaggregated Prefill/Decode

## Goal

Infire PD runs one eight-H200 model process per role, plus a router:

- Prefill instance computes full prompt KV cache and samples first output token.
- Decode instance imports KV cache, generates tokens, and owns response stream.
- Router accepts OpenAI-compatible text requests and coordinates both instances.
- Mooncake Transfer Engine moves KV cache directly between GPU memory regions over RDMA.

Current deployment:

- Kimi K2.7 Code at `/workspace/moonshotai/Kimi-K2.7-Code` on both pods. Deploy the same checkpoint and tokenizer; runtime checks FP8 cache layout and prompt token digest, not checkpoint identity.
- Prefill TP4/PP2 with `INFIRE_MAX_BATCH_TOKENS=16384`; decode TP8/PP1 with `INFIRE_MAX_BATCH_TOKENS=4096`.
- FP8 E4M3 transferred KV; prefill reconstructs full-history K/V in shared transient scratch. No projected-prefix persistence, cross-request prefix cache or Mooncake Store.
- Text-only `/v1/completions` (deployed) and `/v1/chat/completions` (implemented for string message content; PD end-to-end validation not established).

## Architecture

```text
Client          Router          Prefill         Decode          Mooncake
  |               |               |               |               |
  | OpenAI request|               |               |               |
  |-------------->|               |               |               |
  |               |prefill request|               |               |
  |               |-------------->|               |               |
  |               |decode request                 |               |
  |               |------------------------------>|               |
  |               |               |  destination  |               |
  |               |               |<--------------|               |
  |               |               | compute N + y0|               |
  |               |               | submit KV + y0 metadata       |
  |               |               |------------------------------>|
  |               |               |               |<--------------|
  |               |               |               | KV cache RDMA |
  |               |prefill success|               |               |
  |               |<--------------|               |               |
  |               |               |               |               |
  |               |               | response stream               |
  |               |<------------------------------|               |
  |<--------------|               |               |               |
  | response stream               |               |               |
  |               |               |               |               |
```

Router carries control traffic only. KV bytes never pass through router or CPU staging buffers.

## Phase Boundary

For prompt tokens `x0..x(N-1)`, prefill writes their KV and samples `y0` from logits after `x(N-1)`. `y0` is output token 0—the first autoregressive token—not prompt token 0. Transfer carries KV for all `N` prompt tokens and a receipt with `y0` and finish status, but no KV for `y0`.

Decode imports prompt KV and `y0` without recomputing any prompt token. Its first model step consumes `y0`, writes `y0` KV, samples `y1`, then continues normal autoregressive decode.

`TransferReceipt` carries `first_token` and `finished`, but no logprob, grammar, or sampler state. Both roles use the same seed; decode skips one ChaCha word per prompt-token draw before sampling further tokens.

For one-token prompts, prefill processes that token, transfers its KV and `y0`, and decode starts from `y0`. If `y0` already finishes the request, decode returns it without a model forward pass.

## Router

`infire-server-router` sends each request to fixed prefill and decode roles with one `request_id`. `--execution-mode prefill` and `--execution-mode decode` select process-level CUDA policies; request bodies do not select a phase. Build with `cargo build --release -p infire-server --features disagg-pd`. Without that feature, there is no router, Mooncake, or bootstrap listener. With the feature but no `--mooncake-peer-name`, the server runs standalone and PD handoffs fail.

For Mooncake-backed PD, startup requires prefill PP2 and decode PP1. Standalone prefill PP1 remains supported.

## Implementation Details

### Deployment

- Run prefill with `--tensor-parallel-size 4 --pipeline-parallel-size 2 --execution-mode prefill` and `INFIRE_MAX_BATCH_TOKENS=16384`; decode with `--tensor-parallel-size 8 --pipeline-parallel-size 1 --execution-mode decode` and `INFIRE_MAX_BATCH_TOKENS=4096`.
- On both pods set `INFIRE_KIMI_FP8_KV_CACHE=1`, pass `--mooncake-peer-name "$(hostname -i)"`, and bind private inference HTTP with `--listen-ip` and `--listen-port 3000`. On prefill, the private control listener uses `--bootstrap-ip` and `--prefill-port` (default `8998`).
- Prefill reconstructs full-history K/V in shared transient scratch; decode imports native FP8 KV. Neither role allocates projected-prefix persistence buffers.
- Set `--prefill-url http://infire-prefill:3000/v1/completions` and `--decode-url http://infire-decode:3000/v1/completions` on the router; pass `--prefill-host` and `--prefill-port` for the private prefill control listener. Keep router, bootstrap, Mooncake, and RDMA/RoCE traffic within peer allowlists/NetworkPolicy.
- Mooncake advertises its private peer address. Pin HCAs with `--mooncake-hca` (`ibp0` by default; one device or a comma-separated device per GPU rank).

### KV Transfer

Transfer Infire's native KV representation directly from prefill GPU memory into decode GPU memory. Decode reserves destination KV storage, shares its addresses with prefill, then installs the transferred pages before generation starts.

For Kimi K2.7 Code, TP4/PP2 prefill partitions 61 Kimi cache layers across two pipeline stages: stage 0 owns layers 0–29; stage 1 owns layers 30–60. Both source stages reserve 31 layer slots per 64-token page, so source page stride is `31 * 64 * 576 = 1,142,784` bytes; stage 0 transfers only its 30 valid layers. Decode TP8/PP1 stores all 61 layers per page: `61 * 64 * 576 = 2,248,704` bytes. Kimi MLA latent cache is replicated across TP ranks. Each decode rank `r` receives stage 0 bytes from source rank `r % 4`, then stage 1 bytes from source rank `4 + (r % 4)` into the corresponding layer offsets. Layer count and row width come from Kimi model config; arena stride must match. Source and destination layouts differ by design; reject mismatched dtype, row width, page size, layer ranges, and unsupported rank topology instead of requiring byte-for-byte layout equality.

For each prompt page, `transfer_pages` builds two writes per decode GPU: one from each prefill pipeline stage. TP8/PP1 therefore contributes 16 transfer tasks per page to **one Mooncake batch per request**; `submit_transfer` submits the full task array, without waiting for one destination rank to complete before submitting another. This describes submission, not measured simultaneous RDMA execution: native Mooncake scheduling and NIC contention determine actual overlap.

### Startup

1. Allocate rank-local cache arenas with plain CUDA allocation.
2. Create one Mooncake `TransferEngine` per Infire process using `P2PHANDSHAKE`.
3. Call `discover_topology()` and pin rank-local HCAs from `--mooncake-hca` with `install_transport_with_matrix("rdma", &matrix)`.
4. Register each rank cache arena separately -> verify: all eight registrations succeed.
5. Publish exact `get_local_addr()` result as peer endpoint. P2P selects a runtime port in `15000..=17000`; configured RPC port is not authoritative.
6. Publish readiness only after all checks pass -> verify: unhealthy transport prevents endpoint admission.

Do not use Mooncake batch memory registration. Current native implementation can hide individual registration failures.

For PD, Kimi FP8's `key_cache_raw` uses `TensorView::calloc_device` (plain `cuMemAlloc`) so Mooncake can register stable GPU arenas. Other cache paths still use stream-ordered `cuMemAllocAsync`; do not register those allocations without proven DMA-BUF support for the target driver, CUDA, and Mooncake build.

With `disagg-pd`, model parsing asserts Kimi K2. A node configured with `--mooncake-peer-name` requires `INFIRE_KIMI_FP8_KV_CACHE=1` and rejects `INFIRE_MLA_PREFILL_BF16_FA3` unless unset or `0`, before CUDA model loading. This guard applies to Mooncake-backed PD, not standalone inference from a binary built with `disagg-pd`. It restricts stored/transferred KV dtype and the explicit pure-BF16 attention mode; short FP8-cache prompts can still use temporary BF16 compute scratch without changing stored KV. Both roles validate KV arena geometry at startup. Decode alone checks RDMA import visibility before readiness; its destination uses a full 61-layer PP1 page, while PP2 is supported only as a stage-local prefill source.

PD prefill TP4/PP2 reconstructs full-history K/V in shared transient scratch on each pipeline stage; PD decode TP8/PP1 imports native FP8 KV. Interleaved requests do not depend on a retained projected prefix. Single-slot submissions can use direct attention; multi-slot submissions retain the absorbed-attention fallback.

For Kimi K2.7 Code, verified TP8/PP1 FP8 layout is contiguous `[physical_page][layer][64][576]`, with a 2,248,704-byte full page and no separate value-cache allocation. TP4/PP2 source pages use the same row format with two stage-local 31-slot pages; each destination page still receives exactly 61 valid layers.

### Batcher Flow

Each server has its own model-thread `Batcher` and two bounded command queues. The diagram follows one `request_id`; prefill and decode state live on different nodes, not in a shared in-memory map.

`DisaggState` stays with `Batcher`: it owns the Mooncake manager, cache arenas/layout, prefill export and destination maps, and decode sessions. It is not exclusively prefill or decode state.

```text
                 PREFILL NODE                             DECODE NODE
router POST -> HTTP service                  router POST -> HTTP service
                 | AdmitPrefill                           | PrepareDecode
                 v                                        v
          admission queue                          admission queue
                 | reserve source slot/pages              | reserve destination slot/pages
                 v                                        v
          Batcher.prefill_tasks                     Batcher.decode_sessions[id]
                 | do_forward (PP2), sample y0            | destination descriptor
                 v                                        | HTTP PUT /prefills/{id}/destination
          exported_prefills[id] <-- control queue <--------+
                 |                 AttachPrefillDestination
                 | match by id; early PUT waits in pending_destinations[id]
                 v
          Mooncake worker -- FP8 KV RDMA ----------------> reserved decode pages
                 | terminal result
                 +-- KvTransferFinished --> control queue --> release source
                 |                                           --> prefill HTTP 2xx
                 `-- PUT receipt --------------------------> decode orchestrator
                                                            | StartDecode
                                                            v
                                                       control queue
                                                            | install page map, emit y0
                                                            v
                                                       generation -> response stream
```

`AdmissionChannel` carries new `Generate`, `AdmitPrefill`, or `PrepareDecode` work. `ControlChannel` carries destination attachment, transfer completion, decode start, and cancellation even when admission is blocked. The Mooncake worker queues `KvTransferFinished` before replying to the destination PUT, but the decode node can receive that receipt before the prefill batcher handles the queued completion. Source KV pages stay owned until the batcher handles it.

Admission reserves prefill capacity for `ceil((prompt_tokens + 1) / 64) + 16` pages and decode capacity for `ceil((prompt_tokens + max_tokens) / 64)` pages; decode allocates prompt pages before sharing destination addresses. Prefill retains source pages through native transfer drain. After an ambiguous destination PUT failure, decode keeps its pages until the transfer is definitively finished.

Completed single-slot FP8-cache prefills below 7,936 prompt tokens may use temporary BF16 direct-attention scratch; stored and transferred KV remains FP8. Other eligible single-slot prompts use FP8 direct attention. Short exports stay separate to preserve that path; other PD prefills can share a microbatch. `INFIRE_MLA_PREFILL_FP8_FA3=0` disables the automatic short path.

### Transfer Lifecycle

`MooncakeTransferManager` runs on a dedicated thread. It registers arenas, keeps up to four **request batches** in flight (each spans all eight destination GPUs), polls each task to terminal status, and frees its batch ID. The batcher owns `KVCacheSlot` and `KVCachePage` RAII guards; the worker receives only numeric addresses.

On shutdown, the manager drains transfers and unregisters arenas before the executor frees CUDA allocations. If drainage is unprovable or shutdown exceeds 300 seconds, the process aborts rather than reuse in-flight pages.

Early destinations and sampled exports expire after 300 idle seconds before native submission; unsubmitted exports release their pages. Once submitted, source pages remain pinned until every task is terminal. A Mooncake `Timeout` does not free a batch; an unresolved batch at 300 seconds aborts the prefill process.

Allocate a Mooncake batch only after source export and destination descriptor exist. Its states describe native transfer, not prefill computation:

```text
Allocated -> Submitted -> Draining -> Completed -> Freed
                                \-> Failed ----/
```

No direct `Submitted -> Freed` transition.

### CUDA Ordering

Before submit:

- Synchronize every source CUDA context after prefill cache writes and before Mooncake submits RDMA reads.

At decode startup:

- Require `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING >= CU_GPU_DIRECT_RDMA_WRITES_ORDERING_OWNER` on every rank; fail readiness otherwise. This deployment targets H200 only.

After Mooncake transfer completes:

- Native owner-context ordering makes imported writes visible without a per-request attribute query or host flush.
- Upload reserved physical page IDs into the task's existing `alloc_map` row.
- Admit the task only after page-map installation completes.

### Control API

Prefill and decode roles are fixed at server startup. Router sends the same inference payload and `request_id` to both; decode also receives the selected prefill control address.

```json
{
  "request_id": "0199...",
  "prefill_host": "infire-prefill",
  "prefill_port": 8998,
  "prompt": "...",
  "max_tokens": 256,
  "temperature": 0.7,
  "stream": true
}
```

`prefill_port` addresses the prefill node's private control listener (`--prefill-port`), not its inference HTTP port.

Prefill and decode independently tokenize text. `prompt_token_digest` hashes ordered prompt token IDs encoded as little-endian `u32` values with SHA-256, prefixed by `sha256:`.

#### Decode Bootstrap

Decode keeps the tokenized prompt and generation parameters, reserves prompt KV pages, then sends `PUT /prefills/{request_id}/destination` to prefill's private HTTP listener at `prefill_host:prefill_port`. The path carries `request_id`; the JSON body carries protocol version, prompt token count/digest, decode cache layout, Mooncake endpoint, and per-rank destination GPU addresses and page IDs.

Decode request remains open while bootstrap, transfer, imported-token commit, and generation run. It emits no response token before KV transfer succeeds.

#### Prefill And Transfer

Router sends both requests concurrently. Prefill admission reserves source KV, processes the prompt, and samples `y0` without waiting for decode's destination descriptor. If the descriptor arrives later, prefill holds the sampled export and its KV pages until attachment or the 300-second idle expiry. Mooncake transfer starts only after the destination is attached and validated.

Prefill validates room, token digest, compatible source/destination layouts, rank mapping, addresses, and page ranges. It transfers each source stage's valid layer span to every corresponding TP8 decode rank and returns a `TransferReceipt` with version, request ID, status, transferred token/byte counts, `first_token`, and `finished`; it sends no logprob or sampler/grammar metadata. Transfer success means every Mooncake request reached terminal completion and the batch ID was freed.

Prefill keeps its HTTP request open through transfer. On success it releases source pages and returns successful `2xx`; its response body is discarded. Decode checks the transfer receipt, enqueues page-map uploads on each rank's decode stream, and commits `y0`. The same-stream ordering makes each upload complete before decode reads the imported KV without synchronizing every rank on the model thread. If `y0` does not finish the request, decode continues generation.

Control messages and prefill compute may arrive in either order. Both sides retain state by `request_id` until terminal success, failure, or fully drained abort.

PD bootstrap carries raw GPU addresses. Bind HTTP and bootstrap to private interfaces with `--listen-ip` and `--bootstrap-ip`; bootstrap defaults to `0.0.0.0`, so restrict router, bootstrap, Mooncake, and RDMA/RoCE traffic with NetworkPolicy and peer allowlists. No application-layer authentication exists. Unknown `request_id` is a protocol error, not an identity check.

#### Router Proxy

Router sends the same request to prefill and decode concurrently with one `request_id`. Queued requests wait without a router response-header deadline. Router returns immediately on either upstream failure: decode HTTP errors keep their status and body, while prefill errors return `502`. Successful requests wait for both headers before forwarding decode's status, headers, and body. Dropping the sibling HTTP request closes its response waiter; model work and any in-flight DMA still need safe cleanup on the owning node.

Decode shares one pooled HTTP client across bootstrap PUTs. Each PUT has a 300-second deadline through the transfer receipt body; streamed decode output has no overall deadline.

