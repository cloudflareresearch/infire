// NVRTC peer collectives for the single-process TP decode path. The including
// translation unit provides CUDA headers plus the bf16/u16/u32/u64 aliases.
// Sum over [rows, width] bf16 across ranks with phase-counter or Lamport-slot
// synchronization that remains safe under CUDA graph replay.
constexpr u32 kLamportSlots = 3;
namespace rows1 {
constexpr u32 kRanks = 8;
constexpr u32 kWidth = 7168;
constexpr u32 kBlocks = 4;
constexpr u32 kThreads = 224;
constexpr u32 kSlots = kLamportSlots;
constexpr u32 kValuesPerThread = sizeof(uint4) / sizeof(bf16);
constexpr u32 kWarps = kThreads / 32;
static_assert(kBlocks == 4, "cluster dimensions must match the block count");
static_assert(kThreads % 32 == 0, "rows1 block must contain whole warps");
static_assert(kBlocks * kThreads * kValuesPerThread == kWidth,
              "rows1 blocks must cover the fixed width exactly");
}  // namespace rows1
namespace lowrows {
constexpr u32 kRanks = 8;
constexpr u32 kWidth = 7168;
constexpr u32 kBlocks = 8;
constexpr u32 kThreads = 112;
constexpr u32 kSlots = kLamportSlots;
constexpr u32 kValuesPerThread = sizeof(uint4) / sizeof(bf16);
static_assert(kBlocks * kThreads * kValuesPerThread == kWidth);
}  // namespace lowrows

// One 16B store fanned out by the fabric to every bound device's copy of a
// multicast buffer (NVLS): replaces the per-peer unicast store loop in the
// push collectives. `multimem.st.weak` matches the plain-store memory
// ordering of the unicast path (the Lamport sentinel provides readiness).
__device__ __forceinline__ void multimem_st_16B(void *mc_addr, uint4 v) {
  asm volatile("multimem.st.weak.v4.f32 [%4], {%0, %1, %2, %3};" ::
                   "f"(__uint_as_float(v.x)),
               "f"(__uint_as_float(v.y)), "f"(__uint_as_float(v.z)),
               "f"(__uint_as_float(v.w)), "l"(mc_addr));
}

// flags[rank] layout: [flag_round1, flag_round2]
// Per-(rank, block) self-incrementing flag words: every block bumps its own
// flag (flags[rank][block]) once per launch, so counters stay in lockstep and
// each block's post-increment value IS the phase. TWO rounds per collective:
// round 1 (flags[0..NB)) = "my input is final"; round 2 (flags[NB..2NB)) =
// "my reads of every peer are done" -- the follow-up copy kernel (scratch ->
// hidden_state) may only overwrite the shared input after ALL ranks' reads
// complete, or a fast rank's copy races a slow rank's reads.
__global__ void peer_allreduce_k(bf16 *__restrict__ my_out,
                                 bf16 *const *__restrict__ peer_in,
                                 u32 *__restrict__ my_flags,
                                 u32 *const *__restrict__ peer_flags_base,
                                 u32 rank, u32 ranks, u32 rows, u32 width) {
  const u32 nb = gridDim.x;
  // round 1: publish input-ready, wait for all ranks' blocks
  __shared__ u32 phase_sh;
  if (threadIdx.x == 0) {
    __threadfence_system();  // prior kernels' writes (my input) visible sys-wide
    const u32 ph = atomicAdd(my_flags + blockIdx.x, 1u) + 1;
    phase_sh = ph;
  }
  __syncthreads();
  const u32 ph = phase_sh;
  if (threadIdx.x == 0) {
    // wait all (rank, block) round-1 flags >= ph
    bool done = false;
    while (!done) {
      done = true;
      for (u32 r = 0; r < ranks; r++) {
        u32 vals[8];
#pragma unroll
        for (u32 b = 0; b < 8; b++) {
          vals[b] = 0;
          if (b < nb)
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(vals[b])
                         : "l"(peer_flags_base[r] + b)
                         : "memory");
        }
#pragma unroll
        for (u32 b = 0; b < 8; b++)
          if (b < nb && vals[b] < ph) done = false;
      }
      if (!done) {
        __nanosleep(128);
      }
    }
  }
  __syncthreads();
  // reduce: all blocks stride the [rows, width] grid
  const u32 total8 = rows * width / 8;
  for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < total8;
       i += gridDim.x * blockDim.x) {
    const u32 row = (i * 8) / width;
    const u32 col8 = (i * 8) % width;
    const size_t off = row * (size_t)width + col8;
    float acc[8];
#pragma unroll
    for (u32 k = 0; k < 8; k++) acc[k] = 0.0f;
    for (u32 r = 0; r < ranks; r++) {
      // ld.global.cg: bypass L1 -- the barrier's acquire only invalidates at
      // system scope, and a weak load could hit a stale L1 line cached from a
      // previous collective's read of the same peer address.
      uint4 v;
      asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                   : "l"(peer_in[r] + off)
                   : "memory");
      const bf16 *b = reinterpret_cast<const bf16 *>(&v);
#pragma unroll
      for (u32 k = 0; k < 8; k++) acc[k] += __bfloat162float(b[k]);
    }
    uint4 o;
    bf16 *ob = reinterpret_cast<bf16 *>(&o);
#pragma unroll
    for (u32 k = 0; k < 8; k++) ob[k] = __float2bfloat16(acc[k]);
    *reinterpret_cast<uint4 *>(my_out + off) = o;
  }
  // round 2: my reads are done; wait for every rank's reads before exiting so
  // the follow-up copy cannot overwrite a shared input mid-read
  __syncthreads();
  if (threadIdx.x == 0) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(my_flags + nb + blockIdx.x), "r"(ph) : "memory");
    bool done = false;
    while (!done) {
      done = true;
      for (u32 r = 0; r < ranks; r++) {
        u32 vals[8];
#pragma unroll
        for (u32 b = 0; b < 8; b++) {
          vals[b] = 0;
          if (b < nb)
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(vals[b])
                         : "l"(peer_flags_base[r] + nb + b)
                         : "memory");
        }
#pragma unroll
        for (u32 b = 0; b < 8; b++)
          if (b < nb && vals[b] < ph) done = false;
      }
      if (!done) {
        __nanosleep(128);
      }
    }
  }
  __syncthreads();
}

// Fused one-round peer allreduce + residual write + RMSNorm (decode path).
// Double-buffered residual: peers' inputs are read from the parity buffer in
// `peer_in`, the reduced residual is written to `my_res` (the OTHER parity
// buffer) and the normed output (`rms(x) * weight`) to `my_norm`. The input
// buffer is never written in place, so a single barrier round suffices: a
// rank only rewrites this parity buffer two collectives later, and every rank
// must pass the intervening collective's barrier before that (which
// program-orders after its reads here).
//
// One block per row, 512 threads. The 8 peer loads of each 16B vector are
// issued back-to-back via __ldcg (L1 bypass for the cross-collective
// stale-line hazard) WITHOUT the volatile/"memory" clobber that serialized
// peer_allreduce_k's loads: ~64KB in flight per block instead of ~8KB.
//
// Barrier (push model): each block bumps its local phase word
// (`my_flags[blockIdx.x]`, self-incrementing per launch, phase = post-inc
// value), then increments EVERY rank's per-block arrive counter with a
// system-scope release remote-add, then spins on its LOCAL arrive word
// (fast local polls; target = ranks * phase). The release red orders this
// rank's prior writes (the partials from earlier kernels, made sys-visible
// by the threadfence) before the arrive mark; the local acquire read orders
// the subsequent peer data reads. Polling every peer's flags with
// ld.acquire.sys over virtualized NVLink measured ~25us/collective. The fan-out
// is issued by `ranks` threads IN PARALLEL (one remote add each) rather than
// a single thread looping serially: each remote round-trip is independent, so
// concurrent issue pipelines them instead of paying `ranks` sequential
// latencies -- only thread 0 then spins on the (fast, local) arrive word.
// Ranks <= 8 (fan-out threads share warp 0 with the spinning thread).
// --- Push-based (Lamport-marker) fused allreduce+RMSNorm ("oneshot") ------
//
// Matches sglang/FlashInfer's `allreduce_fusion_kernel_oneshot_lamport`
// (trtllm_allreduce_fusion.cuh): the ABOVE peer_allreduce_rms_k does 8-way
// REMOTE READS per element (every rank pulls every peer's buffer over
// NVLink -- a round trip per access) plus a separate barrier round-trip
// before those reads are safe. This kernel instead does REMOTE WRITES
// (posted stores, no round-trip needed to "complete" from the writer's
// point of view) followed by PURELY LOCAL reads: every rank pushes its row
// into a dedicated per-source-rank slot of every peer's mailbox, then reads
// ONLY its own mailbox (already-received copies of everyone's contribution,
// same-GPU memory). There is no separate atomic barrier at all: readiness
// is signaled by the data itself (a reserved -0.0 bit pattern marks a slot
// "not yet written"; real -0.0 inputs are remapped to +0.0 before pushing).
//
// Buffering: each ROW-BLOCK independently self-increments its OWN phase
// counter (my_phase[row], same technique as peer_allreduce_rms_k's
// per-block flags) and uses phase%3 to select one of 3 rotating mailbox
// slots -- triple, not double, buffering is required: completing round N
// requires having observed every rank's round-N push, which requires every
// rank to have at least REACHED round N's push (i.e. finished round N-1),
// so the fastest and slowest rank are never more than ~1 round apart at any
// wall-clock moment. A slot 2 rounds stale (cleared by the round that just
// started) is therefore guaranteed unused by any rank. Since each row-block
// manages its own phase independently (no shared kernel-wide counter), this
// needs none of FlashInfer's separate cross-block rendezvous (SyncComm) --
// the existing per-row invariant our fused kernel already relies on (every
// rank's block `row` runs this kernel the same number of times, in the same
// order, for a given logical collective site) is sufficient on its own.
//
// Mailbox layout (per rank, per row): [3 slots][ranks source-rank
// sub-buffers][width] bf16, contiguous. `my_mailbox` is what OTHER ranks
// write into (my inbox); `peer_mailbox[r]` is rank r's inbox (I write my
// contribution there).
__global__ void peer_allreduce_rms_push_k(
    bf16 *__restrict__ my_res, bf16 *__restrict__ my_norm,
    const bf16 *__restrict__ my_input, bf16 *const *__restrict__ peer_mailbox,
    bf16 *__restrict__ my_mailbox, u64 *__restrict__ my_phase,
    const bf16 *__restrict__ weight, u32 rank, u32 ranks, u32 width,
    float eps, bf16 *__restrict__ mailbox_mc, u32 backoff_cap) {
  const u32 row = blockIdx.x;
  __shared__ u64 phase_sh;
  if (threadIdx.x == 0) phase_sh = atomicAdd(my_phase + row, 1ull) + 1;
  __syncthreads();
  const u64 phase = phase_sh;
  const u32 slot = phase % kLamportSlots;
  const u32 clear_slot = (phase + kLamportSlots - 1) % kLamportSlots;

  const u32 nvec = width / 8;
  const size_t row_off = (size_t)row * width;
  const size_t mailbox_row_stride = (size_t)kLamportSlots * ranks * width;
  const size_t mailbox_slot_stride = (size_t)ranks * width;
  const size_t mailbox_base = (size_t)row * mailbox_row_stride;

  constexpr u16 kNegZero = 0x8000u;
  constexpr u16 kPosZero = 0x0000u;

  // Stage 1: push my row (remapping real -0.0, the sentinel, to +0.0) into
  // every peer's mailbox slot for this phase. With a multicast object bound
  // to the mailboxes (NVLS), ONE multimem store per vector lands in every
  // rank's copy (the fabric does the fan-out); otherwise `ranks` unicast
  // stores.
  for (u32 j = threadIdx.x; j < nvec; j += blockDim.x) {
    uint4 v = *reinterpret_cast<const uint4 *>(my_input + row_off + j * 8);
    bf16 *b = reinterpret_cast<bf16 *>(&v);
#pragma unroll
    for (u32 k = 0; k < 8; k++)
      if (__bfloat16_as_ushort(b[k]) == kNegZero) b[k] = __ushort_as_bfloat16(kPosZero);
    const size_t dst_off =
        mailbox_base + (size_t)slot * mailbox_slot_stride + (size_t)rank * width + j * 8;
    if (mailbox_mc != nullptr) {
      multimem_st_16B(mailbox_mc + dst_off, v);
    } else {
#pragma unroll
      for (u32 r = 0; r < ranks; r++)
        *reinterpret_cast<uint4 *>(peer_mailbox[r] + dst_off) = v;
    }
  }

  // Stage 3: poll + reduce + RMSNorm, reading ONLY my own (local) mailbox.
  // __ldcg (bypass L1): a peer's write lands in this GPU's DRAM/L2 directly:
  // stale L1 lines from an earlier collective's read of the same address are
  // the hazard (same reasoning as peer_allreduce_k's peer reads).
  //
  // The weighted values (reduced * weight) live in REGISTERS, not the
  // historical [width]-f32 smem staging buffer: at width 7168 / 512 threads
  // each thread owns at most 2 vectors = 16 floats, so the smem round-trip
  // (28KB write + read between the reduce and the norm write) is pure
  // overhead. The t loop MUST fully unroll with constant vw_reg indices --
  // a runtime vector index would demote the array to local memory (slower
  // than the smem it replaces). The block-wide rms reduction still needs its
  // two __syncthreads. Requires width/8 <= 2 * blockDim (host asserts).
  float vw_reg[2][8]; // [vector slot per thread][bf16 lane]: reduced * weight
  float rms = 0.f;
#pragma unroll
  for (u32 t = 0; t < 2; t++) {
    const u32 j = threadIdx.x + t * blockDim.x;
    if (j >= nvec) break;
    const size_t base = mailbox_base + (size_t)slot * mailbox_slot_stride + j * 8;
    uint4 v[8];
    bool done;
    u32 fails = 0;
    do {
      done = true;
#pragma unroll
      for (u32 r = 0; r < ranks; r++) {
        v[r] = __ldcg(reinterpret_cast<const uint4 *>(my_mailbox + base + (size_t)r * width));
        const bf16 *b = reinterpret_cast<const bf16 *>(&v[r]);
#pragma unroll
        for (u32 k = 0; k < 8; k++)
          if (__bfloat16_as_ushort(b[k]) == kNegZero) done = false;
      }
      // Adaptive backoff: the first few sweeps stay flat-out (tight arrivals
      // resolve immediately); only a sustained wait
      // (arrival skew) sleeps, capping the spinner ranks' mailbox re-read
      // traffic (64 rows x 114KB __ldcg sweeps per rank, flat out) that
      // otherwise hammers L2/DRAM on every parked GPU for the whole wait.
      if (!done) {
        if (backoff_cap != 0 && fails >= 4)
          __nanosleep(min(64u << (fails - 4 > 4 ? 4 : fails - 4), backoff_cap));
        fails++;
      }
    } while (!done);

    float acc[8];
#pragma unroll
    for (u32 k = 0; k < 8; k++) acc[k] = 0.0f;
    for (u32 r = 0; r < ranks; r++) {
      const bf16 *b = reinterpret_cast<const bf16 *>(&v[r]);
#pragma unroll
      for (u32 k = 0; k < 8; k++) acc[k] += __bfloat162float(b[k]);
    }
    uint4 o;
    bf16 *ob = reinterpret_cast<bf16 *>(&o);
#pragma unroll
    for (u32 k = 0; k < 8; k++) {
      ob[k] = __float2bfloat16(acc[k]);
      const float val = __bfloat162float(ob[k]);
      vw_reg[t][k] = val * __bfloat162float(weight[j * 8 + k]);
      rms += val * val;
    }
    *reinterpret_cast<uint4 *>(my_res + row_off + j * 8) = o;
  }

  // Stage 2 (moved here, after the poll+reduce): clear the previous round's
  // slot in MY OWN mailbox (the slot every peer will target 2 rounds from
  // now), so it's ready for reuse. Independent memory from `slot` (always a
  // different rotating slot -- see `clear_slot`'s definition), so ordering
  // vs stage 3 is a pure performance choice, not a correctness one. Placed
  // AFTER the poll+reduce loop rather than before it: these are fire-and-
  // forget local stores with no reader in this launch, so their instruction
  // issue cost no longer sits in front of the spin-wait's first read -- a
  // thread whose peer data already arrived starts polling immediately, and
  // the clear's stores are issued (and can retire in the background) while
  // other warps in the block are still spinning, instead of delaying every
  // thread's first poll attempt.
  uint4 neg_zero_vec;
  {
    bf16 *nz = reinterpret_cast<bf16 *>(&neg_zero_vec);
#pragma unroll
    for (u32 k = 0; k < 8; k++) nz[k] = __ushort_as_bfloat16(kNegZero);
  }
  for (u32 j = threadIdx.x; j < nvec; j += blockDim.x) {
    const size_t base =
        mailbox_base + (size_t)clear_slot * mailbox_slot_stride + j * 8;
#pragma unroll
    for (u32 r = 0; r < ranks; r++)
      *reinterpret_cast<uint4 *>(my_mailbox + base + (size_t)r * width) = neg_zero_vec;
  }

  __shared__ float red[33];
  const u32 lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
  for (u32 d = 16; d > 0; d >>= 1) rms += __shfl_xor_sync(0xffffffffu, rms, d);
  if (lane == 0) red[wid] = rms;
  __syncthreads();
  const u32 warps = blockDim.x >> 5;
  rms = (threadIdx.x < warps) ? red[threadIdx.x] : 0.f;
  if (wid == 0) {
#pragma unroll
    for (u32 d = 16; d > 0; d >>= 1) rms += __shfl_xor_sync(0xffffffffu, rms, d);
    if (lane == 0) red[32] = rms;
  }
  __syncthreads();
  const float scale = rsqrtf(red[32] / (float)width + eps);

#pragma unroll
  for (u32 t = 0; t < 2; t++) {
    const u32 j = threadIdx.x + t * blockDim.x;
    if (j >= nvec) break;
    uint4 o;
    bf16 *ob = reinterpret_cast<bf16 *>(&o);
#pragma unroll
    for (u32 k = 0; k < 8; k++) ob[k] = __float2bfloat16(vw_reg[t][k] * scale);
    *reinterpret_cast<uint4 *>(my_norm + row_off + (size_t)j * 8) = o;
  }
}

// TP8/width7168 rows=1 specialization. Four 224-thread CTAs each own one
// disjoint 224-vector chunk of the row. The fixed SM90 cluster guarantees that
// all four blocks are co-scheduled and makes their partial-sum rendezvous a
// CUDA-supported cluster barrier rather than a software global barrier.
//
// This specialization has a dedicated mailbox and per-block Lamport counters,
// so alternating rows=1 and rows>1 shapes cannot alias slots across protocols.
// Stream-ordered launches keep the four independent phase chains in lockstep.
__global__ __launch_bounds__(224, 4) __cluster_dims__(4,1,1)
void peer_allreduce_rms_push_rows1_4cta_k(
    bf16 *__restrict__ my_res, bf16 *__restrict__ my_norm,
    const bf16 *__restrict__ my_input, bf16 *const *__restrict__ peer_mailbox,
    bf16 *__restrict__ my_mailbox, u64 *__restrict__ my_phase,
    float *__restrict__ partials, const bf16 *__restrict__ weight, u32 rank,
    float eps, bf16 *__restrict__ mailbox_mc, u32 backoff_cap) {
  constexpr u16 kNegZero = 0x8000u;
  constexpr u16 kPosZero = 0x0000u;

  const u32 block = blockIdx.x;
  const u32 j = block * rows1::kThreads + threadIdx.x;
  __shared__ u64 phase_sh;
  if (threadIdx.x == 0)
    phase_sh = atomicAdd(my_phase + block, 1ull) + 1;
  __syncthreads();
  const u64 phase = phase_sh;
  const u32 slot = phase % rows1::kSlots;
  const u32 clear_slot = (phase + rows1::kSlots - 1) % rows1::kSlots;
  const size_t slot_stride = (size_t)rows1::kRanks * rows1::kWidth;

  // Push exactly one 16-byte vector per thread. Real -0.0 is reserved by the
  // Lamport data sentinel and is canonicalized to +0.0, as in the rows>1
  // kernel.
  uint4 mine = *reinterpret_cast<const uint4 *>(
      my_input + (size_t)j * rows1::kValuesPerThread);
  bf16 *mine_b = reinterpret_cast<bf16 *>(&mine);
#pragma unroll
  for (u32 k = 0; k < rows1::kValuesPerThread; k++)
    if (__bfloat16_as_ushort(mine_b[k]) == kNegZero)
      mine_b[k] = __ushort_as_bfloat16(kPosZero);
  const size_t dst_off = (size_t)slot * slot_stride +
                         (size_t)rank * rows1::kWidth +
                         (size_t)j * rows1::kValuesPerThread;
  if (mailbox_mc != nullptr) {
    multimem_st_16B(mailbox_mc + dst_off, mine);
  } else {
#pragma unroll
    for (u32 r = 0; r < rows1::kRanks; r++)
      *reinterpret_cast<uint4 *>(peer_mailbox[r] + dst_off) = mine;
  }

  // Poll and reduce only the local inbox. Rank accumulation order is fixed
  // at 0..7 and the residual is rounded to bf16 before RMS accumulation,
  // matching the existing fused paths.
  const size_t base = (size_t)slot * slot_stride +
                      (size_t)j * rows1::kValuesPerThread;
  uint4 v[rows1::kRanks];
  bool ready;
  u32 fails = 0;
  do {
    ready = true;
#pragma unroll
    for (u32 r = 0; r < rows1::kRanks; r++) {
      v[r] = __ldcg(reinterpret_cast<const uint4 *>(
          my_mailbox + base + (size_t)r * rows1::kWidth));
      const bf16 *b = reinterpret_cast<const bf16 *>(&v[r]);
#pragma unroll
      for (u32 k = 0; k < rows1::kValuesPerThread; k++)
        if (__bfloat16_as_ushort(b[k]) == kNegZero) ready = false;
    }
    if (!ready) {
      if (backoff_cap != 0 && fails >= 4)
        __nanosleep(min(64u << (fails - 4 > 4 ? 4 : fails - 4), backoff_cap));
      fails++;
    }
  } while (!ready);

  float weighted[rows1::kValuesPerThread];
  float rms = 0.f;
  float acc[rows1::kValuesPerThread];
#pragma unroll
  for (u32 k = 0; k < rows1::kValuesPerThread; k++) acc[k] = 0.f;
#pragma unroll
  for (u32 r = 0; r < rows1::kRanks; r++) {
    const bf16 *b = reinterpret_cast<const bf16 *>(&v[r]);
#pragma unroll
    for (u32 k = 0; k < rows1::kValuesPerThread; k++)
      acc[k] += __bfloat162float(b[k]);
  }
  uint4 residual;
  bf16 *res_b = reinterpret_cast<bf16 *>(&residual);
#pragma unroll
  for (u32 k = 0; k < rows1::kValuesPerThread; k++) {
    res_b[k] = __float2bfloat16(acc[k]);
    const float rounded = __bfloat162float(res_b[k]);
    weighted[k] = rounded * __bfloat162float(
                                 weight[(size_t)j * rows1::kValuesPerThread + k]);
    rms += rounded * rounded;
  }
  *reinterpret_cast<uint4 *>(
      my_res + (size_t)j * rows1::kValuesPerThread) = residual;

  // Clear only this block's chunk in the previous slot. The same triple-slot
  // bounded-skew argument as the existing push kernel applies independently
  // to each block's phase chain.
  uint4 neg_zero_vec;
  bf16 *nz = reinterpret_cast<bf16 *>(&neg_zero_vec);
#pragma unroll
  for (u32 k = 0; k < rows1::kValuesPerThread; k++)
    nz[k] = __ushort_as_bfloat16(kNegZero);
  const size_t clear_base = (size_t)clear_slot * slot_stride +
                            (size_t)j * rows1::kValuesPerThread;
#pragma unroll
  for (u32 r = 0; r < rows1::kRanks; r++)
    *reinterpret_cast<uint4 *>(my_mailbox + clear_base +
                               (size_t)r * rows1::kWidth) = neg_zero_vec;

  // Deterministic block partial: lanes, then warps, in fixed order.
  __shared__ float red[rows1::kWarps];
  const u32 lane = threadIdx.x & 31;
  const u32 warp = threadIdx.x >> 5;
#pragma unroll
  for (u32 d = 16; d > 0; d >>= 1)
    rms += __shfl_xor_sync(0xffffffffu, rms, d);
  if (lane == 0) red[warp] = rms;
  __syncthreads();
  if (warp == 0) {
    rms = lane < rows1::kWarps ? red[lane] : 0.f;
#pragma unroll
    for (u32 d = 16; d > 0; d >>= 1)
      rms += __shfl_xor_sync(0xffffffffu, rms, d);
    if (lane == 0) red[0] = rms;
  }
  __syncthreads();

  if (threadIdx.x == 0) partials[block] = red[0];
  const auto cluster = cg::this_cluster();
  cluster.sync();

  __shared__ float scale_sh;
  if (threadIdx.x == 0) {
    float total = 0.f;
#pragma unroll
    for (u32 b = 0; b < rows1::kBlocks; b++) total += partials[b];
    scale_sh = rsqrtf(total / (float)rows1::kWidth + eps);
  }
  __syncthreads();

  uint4 normed;
  bf16 *norm_b = reinterpret_cast<bf16 *>(&normed);
#pragma unroll
  for (u32 k = 0; k < rows1::kValuesPerThread; k++)
    norm_b[k] = __float2bfloat16(weighted[k] * scale_sh);
  *reinterpret_cast<uint4 *>(
      my_norm + (size_t)j * rows1::kValuesPerThread) = normed;
}

__global__ __cluster_dims__(8,1,1)
void peer_allreduce_rms_push_cluster8_k(
    bf16 *__restrict__ my_res, bf16 *__restrict__ my_norm,
    const bf16 *__restrict__ my_input, bf16 *const *__restrict__ peer_mailbox,
    bf16 *__restrict__ my_mailbox, u64 *__restrict__ my_phase,
    float *__restrict__ partials, const bf16 *__restrict__ weight, u32 rank,
    float eps,
    bf16 *__restrict__ mailbox_mc, u32 backoff_cap) {
  constexpr u16 kNegZero = 0x8000u;
  constexpr u16 kPosZero = 0x0000u;
  const auto cluster = cg::this_cluster();
  const u32 part = cluster.block_rank();
  const u32 row = blockIdx.x / lowrows::kBlocks;
  const u32 j = part * lowrows::kThreads + threadIdx.x;

  __shared__ u64 phase_sh;
  if (part == 0 && threadIdx.x == 0)
    phase_sh = atomicAdd(my_phase + row, 1ull) + 1;
  cluster.sync();
  const u64 phase = *cluster.map_shared_rank(&phase_sh, 0);
  const u32 slot = phase % lowrows::kSlots;
  const u32 clear_slot = (phase + lowrows::kSlots - 1) % lowrows::kSlots;
  const size_t mailbox_row_stride =
      (size_t)lowrows::kSlots * lowrows::kRanks * lowrows::kWidth;
  const size_t mailbox_slot_stride = (size_t)lowrows::kRanks * lowrows::kWidth;
  const size_t mailbox_base = (size_t)row * mailbox_row_stride;
  const size_t row_off = (size_t)row * lowrows::kWidth;

  uint4 mine = *reinterpret_cast<const uint4 *>(
      my_input + row_off + (size_t)j * lowrows::kValuesPerThread);
  bf16 *mine_b = reinterpret_cast<bf16 *>(&mine);
#pragma unroll
  for (u32 k = 0; k < lowrows::kValuesPerThread; k++)
    if (__bfloat16_as_ushort(mine_b[k]) == kNegZero)
      mine_b[k] = __ushort_as_bfloat16(kPosZero);
  const size_t dst_off = mailbox_base + (size_t)slot * mailbox_slot_stride +
                         (size_t)rank * lowrows::kWidth +
                         (size_t)j * lowrows::kValuesPerThread;
  if (mailbox_mc != nullptr) {
    multimem_st_16B(mailbox_mc + dst_off, mine);
  } else {
#pragma unroll
    for (u32 r = 0; r < lowrows::kRanks; r++)
      *reinterpret_cast<uint4 *>(peer_mailbox[r] + dst_off) = mine;
  }

  const size_t base = mailbox_base + (size_t)slot * mailbox_slot_stride +
                      (size_t)j * lowrows::kValuesPerThread;
  uint4 v[lowrows::kRanks];
  bool ready;
  u32 fails = 0;
  do {
    ready = true;
#pragma unroll
    for (u32 r = 0; r < lowrows::kRanks; r++) {
      v[r] = __ldcg(reinterpret_cast<const uint4 *>(
          my_mailbox + base + (size_t)r * lowrows::kWidth));
      const bf16 *b = reinterpret_cast<const bf16 *>(&v[r]);
#pragma unroll
      for (u32 k = 0; k < lowrows::kValuesPerThread; k++)
        if (__bfloat16_as_ushort(b[k]) == kNegZero) ready = false;
    }
    if (!ready) {
      if (backoff_cap != 0 && fails >= 4)
        __nanosleep(min(64u << (fails - 4 > 4 ? 4 : fails - 4), backoff_cap));
      fails++;
    }
  } while (!ready);

  float weighted[lowrows::kValuesPerThread];
  float rms = 0.f;
  float acc[lowrows::kValuesPerThread];
#pragma unroll
  for (u32 k = 0; k < lowrows::kValuesPerThread; k++) acc[k] = 0.f;
#pragma unroll
  for (u32 r = 0; r < lowrows::kRanks; r++) {
    const bf16 *b = reinterpret_cast<const bf16 *>(&v[r]);
#pragma unroll
    for (u32 k = 0; k < lowrows::kValuesPerThread; k++)
      acc[k] += __bfloat162float(b[k]);
  }
  uint4 residual;
  bf16 *res_b = reinterpret_cast<bf16 *>(&residual);
#pragma unroll
  for (u32 k = 0; k < lowrows::kValuesPerThread; k++) {
    res_b[k] = __float2bfloat16(acc[k]);
    const float rounded = __bfloat162float(res_b[k]);
    weighted[k] = rounded * __bfloat162float(
                                 weight[(size_t)j * lowrows::kValuesPerThread + k]);
    rms += rounded * rounded;
  }
  *reinterpret_cast<uint4 *>(
      my_res + row_off + (size_t)j * lowrows::kValuesPerThread) = residual;

  uint4 neg_zero_vec;
  bf16 *nz = reinterpret_cast<bf16 *>(&neg_zero_vec);
#pragma unroll
  for (u32 k = 0; k < lowrows::kValuesPerThread; k++)
    nz[k] = __ushort_as_bfloat16(kNegZero);
  const size_t clear_base = mailbox_base + (size_t)clear_slot * mailbox_slot_stride +
                            (size_t)j * lowrows::kValuesPerThread;
#pragma unroll
  for (u32 r = 0; r < lowrows::kRanks; r++)
    *reinterpret_cast<uint4 *>(my_mailbox + clear_base +
                               (size_t)r * lowrows::kWidth) = neg_zero_vec;

  __shared__ float red[lowrows::kThreads];
  red[threadIdx.x] = rms;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.f;
#pragma unroll
    for (u32 t = 0; t < lowrows::kThreads; t++) total += red[t];
    partials[(size_t)row * lowrows::kBlocks + part] = total;
  }
  __syncthreads();
  cluster.sync();

  __shared__ float scale_sh;
  if (threadIdx.x == 0) {
    float total = 0.f;
#pragma unroll
    for (u32 b = 0; b < lowrows::kBlocks; b++)
      total += partials[(size_t)row * lowrows::kBlocks + b];
    scale_sh = rsqrtf(total / (float)lowrows::kWidth + eps);
  }
  __syncthreads();

  uint4 normed;
  bf16 *norm_b = reinterpret_cast<bf16 *>(&normed);
#pragma unroll
  for (u32 k = 0; k < lowrows::kValuesPerThread; k++)
    norm_b[k] = __float2bfloat16(weighted[k] * scale_sh);
  *reinterpret_cast<uint4 *>(
      my_norm + row_off + (size_t)j * lowrows::kValuesPerThread) = normed;
}

// --- Two-shot PULL fused allreduce ("reduce-scatter + broadcast") ----------
//
// Matches sglang's `all_reduce_two_shot_kernel` structure (their measured
// 16.5us/call in-context at bs=64 on this box vs our one-shot push's ~52us
// effective), adapted to the double-buffered parity protocol with ZERO
// copies: the input is read straight out of the peers' parity buffers and
// the reduced chunk is broadcast-written straight into the peers' residual
// (parity-out) buffers. The RMSNorm is NOT fused: it runs as a separate
// (NVRTC) kernel right after -- sglang does the same (their
// fused_add_rmsnorm). Fusing it into this kernel needs a grid-wide exit
// barrier before any row's norm (the reduce grid-strides a rank's chunk
// across its whole grid), and the per-block-index exit barrier is only
// grid-wide-safe across a KERNEL boundary (a rank's kernel exits only when
// every block index has arrived on every rank).
//
// Why pull beats push here (measured 2026-08-19): the push one's posted
// stores take ~17-20us to become VISIBLE at the peer (this virtualized
// fabric's store->visible latency, roughly size-independent) and the poll
// then re-reads `ranks` full copies locally; a pull read transfers on demand
// at load latency + bandwidth. The flat row-major chunk split
// (`total_vec/ranks` per rank) caps remote traffic at 2x the payload per
// rank (1/ranks of every peer read + the reduced chunk written to every
// peer) instead of the one-shot's ranks x payload mailbox fan-out and
// full-pull's ranks x payload remote reads.
//
// Barriers: two rounds of the same per-block self-incrementing flag and
// parallel remote-add arrive pattern as peer_allreduce_rms_k. The system-scope
// release atomic orders the data stores. Round 1 (entry): every rank's input
// parity buffer is final.
// Round 2 (exit): my broadcast writes are system-visible before my arrive,
// so once every rank's round-2 arrives, every rank's residual buffer holds
// the complete reduced matrix and the norm may read it locally. Reuse
// safety is the pull kernel's parity-alternation argument: a buffer is next
// written only after every rank passes the intervening collective's round-1
// barrier, which program-orders after its round-2 here.
//
// Grid = rows blocks x 512 threads. The reduce grid-strides over this rank's
// flat chunk. The per-element reduce order (ranks ascending) matches the
// push/pull kernels exactly -> bit-identical residual.
__global__ void peer_allreduce_rms_2sp_k(
    bf16 *__restrict__ my_res, bf16 *const *__restrict__ peer_in,
    bf16 *const *__restrict__ peer_res, u32 *__restrict__ my_flags,
    u32 *__restrict__ my_arrive1, u32 *const *__restrict__ peer_arrives1,
    u32 *__restrict__ my_arrive2, u32 *const *__restrict__ peer_arrives2,
    u32 rank, u32 ranks, u32 rows, u32 width) {
  const u32 nb = gridDim.x;
  // Round 1 (entry): pure rendezvous ("every rank's producer kernel has
  // completed") -- the input's system visibility comes from the producing
  // kernel's COMPLETION (a system sync point), not from this barrier, so the
  // entry marks are RELAXED (sglang's semaphore does the same: plain
  // atom.global.add + ld.volatile for the non-fence stage; the release/
  // acquire discipline is needed only for the exit round, which publishes
  // THIS kernel's broadcast writes).
  __shared__ u32 phase_sh;
  if (threadIdx.x == 0) {
    phase_sh = atomicAdd(my_flags + blockIdx.x, 1u) + 1;
  }
  __syncthreads();
  const u32 ph = phase_sh;
  if (threadIdx.x < ranks) {
    asm volatile("red.global.add.u32 [%0], %1;" ::"l"(
                     peer_arrives1[threadIdx.x] + blockIdx.x),
                 "r"(1u)
                 : "memory");
  }
  if (threadIdx.x == 0) {
    const u32 target = ranks * ph;
    u32 v;
    do {
      asm volatile("ld.volatile.global.u32 %0, [%1];"
                   : "=r"(v)
                   : "l"(my_arrive1 + blockIdx.x)
                   : "memory");
      if (v < target) __nanosleep(64);
    } while (v < target);
  }
  __syncthreads();

  // Reduce this rank's flat chunk of the [rows, width] matrix: 8 remote
  // reads (all peers' inputs) + 8 remote writes (the reduced chunk into all
  // peers' residual buffers) per 16B vector.
  const u32 total_vec = rows * (width / 8);
  const u32 per_rank = (total_vec + ranks - 1) / ranks;
  const u32 v0 = min(rank * per_rank, total_vec);
  const u32 v1 = min(v0 + per_rank, total_vec);
  for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < v1 - v0;
       i += nb * blockDim.x) {
    const size_t off = (size_t)(v0 + i) * 8;
    float acc[8];
#pragma unroll
    for (u32 k = 0; k < 8; k++) acc[k] = 0.0f;
#pragma unroll
    for (u32 r = 0; r < ranks; r++) {
      // ld.global.cg: L1 bypass -- a peer's write lands in my DRAM/L2
      // directly; stale L1 lines from an earlier collective's read of the
      // same peer address are the hazard (same as peer_allreduce_rms_k).
      const uint4 v4 =
          __ldcg(reinterpret_cast<const uint4 *>(peer_in[r] + off));
      const bf16 *b = reinterpret_cast<const bf16 *>(&v4);
#pragma unroll
      for (u32 k = 0; k < 8; k++) acc[k] += __bfloat162float(b[k]);
    }
    uint4 o;
    bf16 *ob = reinterpret_cast<bf16 *>(&o);
#pragma unroll
    for (u32 k = 0; k < 8; k++) ob[k] = __float2bfloat16(acc[k]);
#pragma unroll
    for (u32 r = 0; r < ranks; r++)
      *reinterpret_cast<uint4 *>(peer_res[r] + off) = o;
  }
  __syncthreads();

  // Round 2 (exit): my broadcast writes are published before my arrive mark
  // (the red.release.sys by a thread that passed the __syncthreads carries
  // the block's prior writes transitively -- the same idiom as
  // peer_allreduce_k's round 2 and sglang's fenced sync. Once all ranks
  // arrive, my residual buffer is complete and the norm may read it
  // (locally).
  if (threadIdx.x < ranks) {
    asm volatile("red.release.sys.global.add.u32 [%0], %1;" ::"l"(
                     peer_arrives2[threadIdx.x] + blockIdx.x),
                 "r"(1u)
                 : "memory");
  }
  if (threadIdx.x == 0) {
    const u32 target = ranks * ph;
    u32 v;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                   : "=r"(v)
                   : "l"(my_arrive2 + blockIdx.x)
                   : "memory");
      if (v < target) __nanosleep(64);
    } while (v < target);
  }
  __syncthreads();
}

__global__ void peer_allreduce_rms_k(bf16 *__restrict__ my_res,
                                     bf16 *__restrict__ my_norm,
                                     bf16 *const *__restrict__ peer_in,
                                     const bf16 *__restrict__ weight,
                                     u32 *__restrict__ my_flags,
                                     u32 *__restrict__ my_arrive,
                                     u32 *const *__restrict__ peer_arrives,
                                     u32 rank, u32 ranks, u32 width, float eps) {
  const u32 row = blockIdx.x;
  __shared__ u32 phase_sh;
  if (threadIdx.x == 0) {
    __threadfence_system();  // my input (prior kernels' writes) visible sys-wide
    phase_sh = atomicAdd(my_flags + blockIdx.x, 1u) + 1;
  }
  __syncthreads();
  const u32 ph = phase_sh;
  // Publish arrival to every rank's arrive word (including my own), one
  // release per thread so the round trips overlap.
  if (threadIdx.x < ranks) {
    asm volatile("red.release.sys.global.add.u32 [%0], %1;" ::"l"(
                     peer_arrives[threadIdx.x] + blockIdx.x),
                 "r"(1u)
                 : "memory");
  }
  if (threadIdx.x == 0) {
    // Spin on the LOCAL arrive word: all ranks arrived at this phase.
    const u32 target = ranks * ph;
    u32 v;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                   : "=r"(v)
                   : "l"(my_arrive + blockIdx.x)
                   : "memory");
      if (v < target) __nanosleep(64);
    } while (v < target);
  }
  __syncthreads();

  extern __shared__ float vw[];  // [width] f32: staged (reduced * weight)
  const size_t row_off = (size_t)row * width;
  const u32 nvec = width / 8;
  float rms = 0.f;
  for (u32 j = threadIdx.x; j < nvec; j += blockDim.x) {
    const size_t off = row_off + (size_t)j * 8;
    uint4 v[8];
#pragma unroll
    for (u32 r = 0; r < 8; r++)
      if (r < ranks)
        v[r] = __ldcg(reinterpret_cast<const uint4 *>(peer_in[r] + off));
    float acc[8];
#pragma unroll
    for (u32 k = 0; k < 8; k++) acc[k] = 0.0f;
    for (u32 r = 0; r < ranks; r++) {
      const bf16 *b = reinterpret_cast<const bf16 *>(&v[r]);
#pragma unroll
      for (u32 k = 0; k < 8; k++) acc[k] += __bfloat162float(b[k]);
    }
    uint4 o;
    bf16 *ob = reinterpret_cast<bf16 *>(&o);
#pragma unroll
    for (u32 k = 0; k < 8; k++) {
      ob[k] = __float2bfloat16(acc[k]);
      // The norm runs on the ROUNDED residual values (bit-matching the
      // reduce-then-rmsnorm sequence).
      const float val = __bfloat162float(ob[k]);
      vw[j * 8 + k] = val * __bfloat162float(weight[j * 8 + k]);
      rms += val * val;
    }
    *reinterpret_cast<uint4 *>(my_res + off) = o;
  }

  // Block reduce (ranks' partial sums) -> broadcast scale.
  __shared__ float red[33];
  const u32 lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
  for (u32 d = 16; d > 0; d >>= 1) rms += __shfl_xor_sync(0xffffffffu, rms, d);
  if (lane == 0) red[wid] = rms;
  __syncthreads();
  const u32 warps = blockDim.x >> 5;
  rms = (threadIdx.x < warps) ? red[threadIdx.x] : 0.f;
  if (wid == 0) {
#pragma unroll
    for (u32 d = 16; d > 0; d >>= 1) rms += __shfl_xor_sync(0xffffffffu, rms, d);
    if (lane == 0) red[32] = rms;
  }
  __syncthreads();
  const float scale = rsqrtf(red[32] / (float)width + eps);

  for (u32 j = threadIdx.x; j < nvec; j += blockDim.x) {
    uint4 o;
    bf16 *ob = reinterpret_cast<bf16 *>(&o);
#pragma unroll
    for (u32 k = 0; k < 8; k++) ob[k] = __float2bfloat16(vw[j * 8 + k] * scale);
    *reinterpret_cast<uint4 *>(my_norm + row_off + (size_t)j * 8) = o;
  }
}

// Local row copy (device->device through SM; driver memcpys are not
// graph-capturable on some hosts).
__global__ void copy_bf16_k(bf16 *__restrict__ dst, const bf16 *__restrict__ src, unsigned n8) {
  for (unsigned i = threadIdx.x; i < n8; i += blockDim.x)
    reinterpret_cast<uint4 *>(dst)[i] = reinterpret_cast<const uint4 *>(src)[i];
}

// Broadcast [n] u32 tokens from `root` to all ranks. Root waits for the
// previous round's acks before publishing (monotonic phases; readers ack via
// remote atomic -- write-only cross-rank op). flags[rank][0] is the publish
// flag; ack lives on the root.
__global__ void peer_broadcast_k(u32 *__restrict__ my_tokens,
                                 u32 *const *__restrict__ peer_tokens,
                                 u32 *__restrict__ my_flag, u32 *__restrict__ my_phase,
                                 u32 *const *__restrict__ peer_flags,
                                 u32 *__restrict__ root_ack,
                                 u32 rank, u32 ranks, u32 root, u32 n) {
  if (threadIdx.x == 0) {
    const u32 phase = atomicAdd(my_phase, 1u) + 1;
    if (rank == root) {
      // previous round's readers must be done before the tokens are overwritten
      // (the tokens were written by the prior kernel on this stream)
      if (phase > 1) {
        while (atomicAdd(root_ack, 0u) < (ranks - 1) * (phase - 1)) {
          __nanosleep(128);
        }
      }
    }
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(my_flag), "r"(phase) : "memory");
    if (rank != root) {
      u32 v = 0;
      do {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(peer_flags[root]) : "memory");
        if (v < phase) {
          __nanosleep(128);
        }
      } while (v < phase);
    }
  }
  __syncthreads();
  if (rank != root) {
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
      u32 v;
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(peer_tokens[root] + i) : "memory");
      my_tokens[i] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(root_ack, 1u);
  }
}

// Gather [rows, k] f32 + u32 candidate lists from every rank into root's
// [ranks*rows, k] buffers. Senders write their slice remotely and ack
// (release); root spins on its arrive counter. Senders do not wait: the
// decode allreduce chain orders the next step's gather write after root's
// read (root joins step n+1's first allreduce only after sampling step n).
__global__ void peer_gather_k(const u32* __restrict__ my_logits,
                              const u32* __restrict__ my_indices,
                              u32* root_logits,   // root's gathered base (4-byte words)
                              u32* root_indices,
                              u32* root_arrive,
                              u32* my_phase,
                              u32 rank, u32 ranks, u32 root, u32 rows, u32 k,
                              u32 k_log) {
  const u32 n = rows * k_log;      // logits words
  const u32 n_idx = rows * k;      // index words
  if (rank == root) {
    u32 phase = 0;
    if (threadIdx.x == 0) phase = atomicAdd(my_phase, 1u) + 1;
    // The root's local and gathered allocations are distinct. All threads
    // copy its slice; restricting these strided loops to thread zero leaves
    // every other word stale, including greedy padding and sampled candidates.
    for (u32 i = threadIdx.x; i < n; i += blockDim.x)
      root_logits[rank * n + i] = my_logits[i];
    for (u32 i = threadIdx.x; i < n_idx; i += blockDim.x)
      root_indices[rank * n_idx + i] = my_indices[i];
    __syncthreads();
    if (threadIdx.x == 0) {
      while (atomicAdd(root_arrive, 0u) < (ranks - 1) * phase) {
        __nanosleep(64);
      }
    }
    return;
  }
  for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;"
                 :: "l"(root_logits + rank * n + i), "r"(my_logits[i]) : "memory");
  }
  for (u32 i = threadIdx.x; i < n_idx; i += blockDim.x) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;"
                 :: "l"(root_indices + rank * n_idx + i), "r"(my_indices[i]) : "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicAdd(my_phase, 1u);
    asm volatile("red.release.sys.global.add.u32 [%0], %1;" :: "l"(root_arrive), "r"(1u) : "memory");
  }
}
