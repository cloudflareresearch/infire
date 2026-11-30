
namespace cg = cooperative_groups;

#define CUDART_MAX_NORMAL_BF16 __ushort_as_bfloat16((unsigned short)0x7F7FU)

template <typename T>
__device__ __forceinline__ T min_value();

template <>
__device__ __forceinline__ bf16 min_value()
{
    return -CUDART_MAX_NORMAL_BF16;
}

template <>
__device__ __forceinline__ uint32_t min_value()
{
    return 0;
}

template <typename T>
__device__ __forceinline__ T neg_inf_value();

template <>
__device__ __forceinline__ bf16 neg_inf_value()
{
    return __ushort_as_bfloat16(0xff80);
}

__device__ __forceinline__ bf16 max(bf16 a, bf16 b)
{
    return __hmax(a, b);
}

/// Reduce max
template <typename T>
__device__ __forceinline__ T warp_reduce_max(T val)
{
    for (int offset = 16; offset > 0; offset /= 2)
        val = max(val, __shfl_xor_sync(0xffffffff, val, offset));

    return val;
}

template <typename T>
__device__ __forceinline__ T block_reduce_max(T val)
{
    __shared__ T shared[32 + 1];
    usize wid = threadIdx.x / 32;
    usize lane = threadIdx.x % 32;
    usize warp_cnt = blockDim.x / 32;

    val = warp_reduce_max(val);

    if (lane == 0)
    {
        shared[wid] = val;
    }

    __syncthreads();

    val = (lane < warp_cnt) ? shared[lane] : min_value<T>();

    return warp_reduce_max(val);
}

template <typename T, usize CLUSTER_SIZE>
__device__ __forceinline__ T cluster_reduce_max(T thread_max)
{
    T block_max = block_reduce_max(thread_max);

    if constexpr (CLUSTER_SIZE == 1)
    {
        return block_max;
    }

    cg::cluster_group g = cg::this_cluster();

    __shared__ T cluster_max;
    __shared__ T this_max;

    if (threadIdx.x == 0)
    {
        cluster_max = block_max;
    }

    g.sync();

    if (threadIdx.x == 0)
    {
        block_max = 0.;
        for (int ii = 0; ii < CLUSTER_SIZE; ++ii)
        {
            block_max = max(block_max, *g.map_shared_rank(&cluster_max, ii));
        }
        this_max = block_max;
    }

    g.sync();

    thread_max = this_max;

    return thread_max;
}

/// Reduce sum

template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T val)
{
    for (usize offset = 16; offset > 0; offset /= 2)
        val += __shfl_xor_sync(0xffffffff, val, offset);

    return val;
}

template <typename T>
__device__ __forceinline__ T block_reduce_sum(T val)
{
    __shared__ T shared[32 + 1];
    usize wid = threadIdx.x / 32;
    usize lane = threadIdx.x % 32;
    usize warp_cnt = blockDim.x / 32;

    val = warp_reduce_sum(val);

    if (lane == 0)
    {
        shared[wid] = val;
    }

    __syncthreads();

    val = (lane < warp_cnt) ? shared[lane] : T();

    return warp_reduce_sum(val);
}

template <typename T, usize CLUSTER_SIZE>
__device__ __forceinline__ T cluster_reduce_sum(T thread_sum)
{
    T block_sum = block_reduce_sum(thread_sum);

    if constexpr (CLUSTER_SIZE == 1)
    {
        return block_sum;
    }

    cg::cluster_group g = cg::this_cluster();

    __shared__ T cluster_sum;
    __shared__ T this_sum;

    if (threadIdx.x == 0)
    {
        cluster_sum = block_sum;
    }

    g.sync();

    if (threadIdx.x == 0)
    {
        block_sum = 0.;
        for (int ii = 0; ii < CLUSTER_SIZE; ++ii)
        {
            block_sum += *g.map_shared_rank(&cluster_sum, ii);
        }
        this_sum = block_sum;
    }

    g.sync();

    thread_sum = this_sum;

    return thread_sum;
}

// Reduce argmax
template <typename T>
__device__ __forceinline__ T warp_reduce_argmax(T val, usize *idx)
{
    usize max_idx = *idx;

    for (usize offset = 16; offset > 0; offset /= 2)
    {
        T other_val = __shfl_xor_sync(0xffffffff, val, offset);
        usize other_idx = __shfl_xor_sync(0xffffffff, max_idx, offset);

        // Although not strictly needed, this adds determinism to the sampling regardless the partitioning.
        if (other_val == val)
        {
            max_idx = min(max_idx, other_idx);
        }
        else if (other_val > val)
        {
            val = other_val;
            max_idx = other_idx;
        }
    }

    *idx = max_idx;
    return val;
}

template <typename T>
__device__ __forceinline__ T block_reduce_argmax(T val, usize *idx)
{
    __shared__ alignas(16) T shared_max[32 + 1];
    __shared__ alignas(16) usize shared_idx[32 + 1];

    const int wid = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    val = warp_reduce_argmax(val, idx);

    if (lane == 0)
    {
        shared_max[wid] = val;
        shared_idx[wid] = *idx;
    }

    __syncthreads();

    val = shared_max[lane];
    *idx = shared_idx[lane];

    return warp_reduce_argmax(val, idx);
}
