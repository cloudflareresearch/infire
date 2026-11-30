// Singleton-equivalent INT4 continuation kernels. Grouping changes only weight
// reuse and physical scheduling: every row retains the native direct gate/down
// FMA chains, BF16 cutpoints and original routed-order f32 top-k accumulation.

// Preserve raw router selections/scales. Sources contain original routed-pair
// indices, so grouped rows can write directly back into routed-order scratch.
template <usize N_EXPERTS, usize TOP_K, usize ROWS>
__global__ void expert_continuation_map(
    u32 *__restrict__ counts, u32 *__restrict__ offsets,
    const u32 *__restrict__ selection, u32 *__restrict__ tasks,
    u32 *__restrict__ sources, const __grid_constant__ usize routed) {
  static_assert(N_EXPERTS < 4096 && TOP_K == 8);
  static_assert(ROWS == 2 || ROWS == 4);
  __shared__ u32 scan[N_EXPERTS];
  __shared__ u32 chunk_scan[N_EXPERTS];
  __shared__ u32 cursor[N_EXPERTS];
  const usize tid = threadIdx.x;
  if (tid < N_EXPERTS)
    scan[tid] = 0;
  __syncthreads();
  for (usize pair = tid; pair < routed; pair += blockDim.x)
    atomicAdd(&scan[selection[pair]], 1);
  __syncthreads();
  const u32 count = tid < N_EXPERTS ? scan[tid] : 0;
  if (tid < N_EXPERTS) {
    counts[tid] = count;
    chunk_scan[tid] = (count + ROWS - 1) / ROWS;
  }
  __syncthreads();
  for (usize stride = 1; stride < N_EXPERTS; stride <<= 1) {
    u32 rows = 0, chunks = 0;
    if (tid >= stride && tid < N_EXPERTS) {
      rows = scan[tid - stride];
      chunks = chunk_scan[tid - stride];
    }
    __syncthreads();
    if (tid < N_EXPERTS) {
      scan[tid] += rows;
      chunk_scan[tid] += chunks;
    }
    __syncthreads();
  }
  if (tid < N_EXPERTS) {
    const usize begin = tid == 0 ? 0 : scan[tid - 1];
    const usize chunk_begin = tid == 0 ? 0 : chunk_scan[tid - 1];
    cursor[tid] = begin;
    offsets[tid] = scan[tid];
    for (usize row = 0; row < count; row += ROWS) {
      const u32 length = min((usize)ROWS, count - row);
      tasks[chunk_begin + row / ROWS] =
          (begin + row) | (tid << 16) | ((length - 1) << 28);
    }
  }
  const usize capacity = min(
      routed, (usize)N_EXPERTS +
                  (routed > N_EXPERTS ? (routed - N_EXPERTS) / ROWS : 0));
  for (usize task = chunk_scan[N_EXPERTS - 1] + tid; task < capacity;
       task += blockDim.x)
    tasks[task] = 0xffffffffu;
  __syncthreads();
  for (usize pair = tid; pair < routed; pair += blockDim.x) {
    const usize target = atomicAdd(&cursor[selection[pair]], 1);
    sources[target] = pair;
  }
}

// The native four K-quarter gate/up warp pairs and two FMA chains are retained.
// Only rows using the same expert share each dequantized weight group.
template <usize N_EXPERTS, usize TOP_K, usize ROWS>
__global__ __launch_bounds__(256, ROWS == 2 ? 3 : 2) void
matmul_experts_int4_continuation_gate(
    bf16 *__restrict__ out, const bf16 *__restrict__ state,
    const u32 *__restrict__ packed, const bf16 *__restrict__ scale,
    const u32 *__restrict__ tasks, const u32 *__restrict__ sources,
    const __grid_constant__ usize out_stride,
    const __grid_constant__ usize state_stride, const __grid_constant__ usize n,
    const __grid_constant__ usize k) {
  static_assert(TOP_K == 8 && (ROWS == 2 || ROWS == 4));
  constexpr usize COLS = 4;
  const u32 task = tasks[blockIdx.y];
  if (task == 0xffffffffu)
    return;
  const usize begin = task & 0xffff;
  const usize expert = (task >> 16) & 0xfff;
  const usize rows = (task >> 28) + 1;
  const usize col0 = blockIdx.x * COLS;
  if (expert >= N_EXPERTS || col0 >= n)
    return;
  const usize lane = threadIdx.x & 31;
  const usize warp = threadIdx.x >> 5;
  const usize k_packed = k >> 3;
  const usize k_scale = k >> 5;
  const usize state_words = k_scale * 17;
  extern __shared__ __align__(16) u32 state_shared[];
  const usize state_vecs = k >> 3;
  for (usize item = threadIdx.x; item < rows * state_vecs; item += blockDim.x) {
    const usize row = item / state_vecs;
    const usize vec = item % state_vecs;
    const usize source = sources[begin + row] / TOP_K;
    const uint4 values = *reinterpret_cast<const uint4 *>(
        state + source * state_stride + (vec << 3));
    u32 *destination = state_shared + row * state_words +
                       (vec >> 2) * 17 + (vec & 3) * 4;
    destination[0] = values.x;
    destination[1] = values.y;
    destination[2] = values.z;
    destination[3] = values.w;
  }
  __syncthreads();
  const bool is_up = warp >= 4;
  const usize kw = warp & 3;
  const usize words_per = k_packed >> 2;
  const usize groups_per = words_per >> 2;
  const usize group_base = (kw * words_per) >> 2;
  f32 acc[ROWS][COLS], acc2[ROWS][COLS];
#pragma unroll
  for (usize row = 0; row < ROWS; row++) {
#pragma unroll
    for (usize ci = 0; ci < COLS; ci++) {
      acc[row][ci] = 0.0f;
      acc2[row][ci] = 0.0f;
    }
  }
  for (usize grp = lane; grp < groups_per; grp += 32) {
    u32 words[COLS][4];
    f32 scales[COLS];
#pragma unroll
    for (usize ci = 0; ci < COLS; ci++) {
      const usize col = col0 + ci;
      if (col < n) {
        const usize w_col = is_up ? n + col : col;
        const usize packed_base =
            (expert * (n << 1) + w_col) * k_packed + kw * words_per;
        const usize scale_base =
            (expert * (n << 1) + w_col) * k_scale + group_base;
        const uint4 weight = *reinterpret_cast<const uint4 *>(
            packed + packed_base + grp * 4);
        words[ci][0] = weight.x;
        words[ci][1] = weight.y;
        words[ci][2] = weight.z;
        words[ci][3] = weight.w;
        scales[ci] = (f32)scale[scale_base + grp];
      }
    }
    // Load/expand each state pair once for all columns. Moving the independent
    // column loop inside j leaves every row/column's two FMA chains unchanged.
#pragma unroll
    for (usize j = 0; j < 4; j++) {
      f32 input[ROWS][8];
#pragma unroll
      for (usize row = 0; row < ROWS; row++) {
        if (row < rows) {
          const u32 *source = state_shared + row * state_words +
                              (group_base + grp) * 17;
#pragma unroll
          for (usize b = 0; b < 4; b++) {
            const u32 pair = source[j + 4 * b];
            input[row][b] = (f32)__ushort_as_bfloat16((u16)pair);
            input[row][b + 4] =
                (f32)__ushort_as_bfloat16((u16)(pair >> 16));
          }
        }
      }
#pragma unroll
      for (usize ci = 0; ci < COLS; ci++) {
        if (col0 + ci < n) {
          f32 dq[8];
          int4x8_dequant_f32(words[ci][j], scales[ci], dq);
#pragma unroll
          for (usize row = 0; row < ROWS; row++) {
            if (row < rows) {
#pragma unroll
              for (usize i = 0; i < 8; i++) {
                if (i < 4)
                  acc[row][ci] += input[row][i] * dq[i];
                else
                  acc2[row][ci] += input[row][i] * dq[i];
              }
            }
          }
        }
      }
    }
  }
  __shared__ f32 partials[8][ROWS][COLS];
#pragma unroll
  for (usize row = 0; row < ROWS; row++) {
    if (row < rows) {
#pragma unroll
      for (usize ci = 0; ci < COLS; ci++) {
        const f32 value = warp_reduce_sum(acc[row][ci] + acc2[row][ci]);
        if (lane == 0)
          partials[warp][row][ci] = value;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (usize row = 0; row < ROWS; row++) {
      if (row < rows) {
        const usize target = sources[begin + row];
#pragma unroll
        for (usize ci = 0; ci < COLS; ci++) {
          const usize col = col0 + ci;
          if (col < n) {
            const bf16 gate = (bf16)(partials[0][row][ci] + partials[1][row][ci] +
                                     partials[2][row][ci] + partials[3][row][ci]);
            const bf16 up = (bf16)(partials[4][row][ci] + partials[5][row][ci] +
                                   partials[6][row][ci] + partials[7][row][ci]);
            const bf16 act = (bf16)silu_one((f32)gate);
            out[target * out_stride + col] = (bf16)((f32)act * (f32)up);
          }
        }
      }
    }
  }
}

// Native down dots, grouped only to reuse the expert's dequantized weights.
// Write unweighted BF16 dots in original routed order; the final kernel keeps
// the native BF16 scale/product followed by f32 top-k sum and residual add.
template <usize N_EXPERTS, usize ROWS>
__global__ __launch_bounds__(256, 3) void matmul_experts_int4_continuation_down(
    bf16 *__restrict__ out, const bf16 *__restrict__ state,
    const u32 *__restrict__ packed, const bf16 *__restrict__ scale,
    const u32 *__restrict__ tasks, const u32 *__restrict__ sources,
    const __grid_constant__ usize out_stride,
    const __grid_constant__ usize state_stride, const __grid_constant__ usize n,
    const __grid_constant__ usize k,
    const __grid_constant__ usize routed) {
  static_assert(ROWS == 2 || ROWS == 4);
  constexpr usize COLS = 4;
  constexpr usize WARPS = 8;
  // Visit the compact task list with a bounded grid. The map fills its unused
  // tail with sentinels, so a CTA exits without scheduling every padded slot.
  const usize capacity = min(
      routed, (usize)N_EXPERTS +
                  (routed > N_EXPERTS ? (routed - N_EXPERTS) / ROWS : 0));
  for (usize task_index = blockIdx.y; task_index < capacity;
       task_index += gridDim.y) {
    const u32 task = tasks[task_index];
    if (task == 0xffffffffu)
      return;
    const usize begin = task & 0xffff;
    const usize expert = (task >> 16) & 0xfff;
    const usize rows = (task >> 28) + 1;
    const usize tile = blockIdx.x * WARPS * COLS;
    if (expert >= N_EXPERTS || tile >= n)
      return;
    const usize lane = threadIdx.x & 31;
    const usize warp = threadIdx.x >> 5;
    const usize n0 = tile + warp * COLS;
    const usize k_packed = k >> 3;
    const usize k_scale = k >> 5;
    extern __shared__ __align__(16) u32 pairs[];
    for (usize pair = threadIdx.x; pair < rows * (k >> 1); pair += blockDim.x) {
      const usize row = pair / (k >> 1);
      const usize p = pair % (k >> 1);
      const usize group = p >> 4;
      const usize b = (p >> 2) & 3;
      const usize j = p & 3;
      const bf16 *source = state + sources[begin + row] * state_stride;
      pairs[(row * 4 + b) * k_packed + group * 4 + j] =
          *reinterpret_cast<const u32 *>(source + 2 * p);
    }
    __syncthreads();
    f32 acc[ROWS][COLS];
#pragma unroll
    for (usize row = 0; row < ROWS; row++) {
#pragma unroll
      for (usize ci = 0; ci < COLS; ci++)
        acc[row][ci] = 0.0f;
    }
#pragma unroll
    for (usize ci = 0; ci < COLS; ci++) {
      const usize col = n0 + ci;
      if (col < n) {
        const usize packed_base = (expert * n + col) * k_packed;
        const usize scale_base = (expert * n + col) * k_scale;
        for (usize pack = lane; pack < k_packed; pack += 32) {
          const u32 word = packed[packed_base + pack];
          const f32 s = (f32)scale[scale_base + (pack >> 2)];
          f32 dq[8];
          int4x8_dequant_f32(word, s, dq);
#pragma unroll
          for (usize row = 0; row < ROWS; row++) {
            if (row < rows) {
              f32 a2 = 0.0f;
#pragma unroll
              for (usize b = 0; b < 4; b++) {
                const u32 xp = pairs[(row * 4 + b) * k_packed + pack];
                const f32 x = (f32)__ushort_as_bfloat16((u16)xp);
                const f32 x4 = (f32)__ushort_as_bfloat16((u16)(xp >> 16));
                acc[row][ci] += x * dq[b];
                a2 += x4 * dq[b + 4];
              }
              acc[row][ci] += a2;
            }
          }
        }
      }
    }
#pragma unroll
    for (usize row = 0; row < ROWS; row++) {
      if (row < rows) {
#pragma unroll
        for (usize ci = 0; ci < COLS; ci++) {
          const f32 value = warp_reduce_sum(acc[row][ci]);
          const usize col = n0 + ci;
          if (lane == 0 && col < n)
            out[sources[begin + row] * out_stride + col] = (bf16)value;
        }
      }
    }
    // Finish shared-state consumers before the next compact task overwrites it.
    __syncthreads();
  }
}

template <usize TOP_K>
__global__ void expert_continuation_add_topk(
    bf16 *__restrict__ residual, const bf16 *__restrict__ dots,
    const f32 *__restrict__ scales,
    const __grid_constant__ usize residual_stride,
    const __grid_constant__ usize dots_stride,
    const __grid_constant__ usize rows, const __grid_constant__ usize n) {
  static_assert(TOP_K == 8);
  const usize row = blockIdx.y;
  if (row >= rows)
    return;
  const usize end = min((blockIdx.x + 1) * (usize)1024, n);
  for (usize col = blockIdx.x * 1024 + threadIdx.x; col < end;
       col += blockDim.x) {
    f32 total = 0.0f;
#pragma unroll
    for (usize top = 0; top < TOP_K; top++) {
      const usize routed = row * TOP_K + top;
      const bf16 dot = dots[routed * dots_stride + col];
      const bf16 scale = (bf16)scales[routed];
      total += (f32)((bf16)((f32)dot * (f32)scale));
    }
    const usize target = row * residual_stride + col;
    residual[target] = (bf16)((f32)residual[target] + total);
  }
}
