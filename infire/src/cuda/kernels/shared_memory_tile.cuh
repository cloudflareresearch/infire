#pragma once

#include <cooperative_groups.h>

#include "barrier.cuh"
#include "wgmma_acc.cuh"

namespace cg = cooperative_groups;

template <typename T, usize X, usize Y, Swizzle SW, Majority MAJ>
class SharedMemoryTile {
  alignas(1024) T data[X * Y];

public:
  using value_type = T;
  static constexpr usize k_dim = MAJ == Majority::K ? X : Y;
  static constexpr usize nm_dim = MAJ == Majority::MN ? X : Y;
  static constexpr Swizzle swizzle = SW;
  static constexpr Majority majority = MAJ;
  static constexpr usize elem_count = X * Y;
  static constexpr usize tx_bytes = sizeof(T) * elem_count;

private:
  template <Swizzle S>
  __device__ static __forceinline__ usize swizzle_offset(usize offset) {
    if constexpr (S == Swizzle::None) {
      return offset;
    } else {
      constexpr usize BBits =
          S == Swizzle::Swizzle128B ? 3 : (S == Swizzle::Swizzle64B ? 2 : 1);
      constexpr usize MBase = 4;
      constexpr usize SShift = 3;
      constexpr usize bit_msk = (1 << BBits) - 1;
      constexpr usize yyy_msk = bit_msk << (MBase + SShift);

      return offset ^ ((offset & yyy_msk) >> SShift);
    }
  }

  template <Swizzle S>
  __device__ static __forceinline__ usize phys_idx(usize logical_idx) {
    return swizzle_offset<S>(logical_idx * sizeof(T)) / sizeof(T);
  }

  template <Majority M>
  __device__ static __forceinline__ usize encode_logical_idx(usize mn,
                                                             usize k) {
    if constexpr (M == Majority::K)
      return mn * k_dim + k;
    else
      return k * nm_dim + mn;
  }

  template <Swizzle S> __device__ static constexpr u64 wgmma_swizzle_code() {
    static_assert(S != Swizzle::None,
                  "wgmma currently requires swizzled shared-memory tiles");
    return S == Swizzle::Swizzle128B ? 1 : (S == Swizzle::Swizzle64B ? 2 : 3);
  }

  template <Swizzle S> __device__ static constexpr u64 wgmma_desc_bytes() {
    constexpr u64 swizzle_code = wgmma_swizzle_code<S>();
    return 1024 / (1llu << (swizzle_code - 1));
  }

public:
  __device__ SharedMemoryTile &operator=(const SharedMemoryTile &) = delete;
  __device__ SharedMemoryTile &operator=(SharedMemoryTile &&) = delete;

  __device__ __forceinline__ T *raw_data() { return data; }
  __device__ __forceinline__ const T *raw_data() const { return data; }

  __device__ __forceinline__ T get(usize mn, usize k) const {
    return data[phys_idx<SW>(encode_logical_idx<MAJ>(mn, k))];
  }

  __device__ __forceinline__ void set(usize mn, usize k, T value) {
    data[phys_idx<SW>(encode_logical_idx<MAJ>(mn, k))] = value;
  }
};

template <typename T, usize X, usize Y, Swizzle SW, Majority MAJ>
class TmaMap<SharedMemoryTile<T, X, Y, SW, MAJ>> {
  CUtensorMap map;

  // Compute the descriptor's (axis-0, axis-1) element coords from logical
  // (mn, k) block indices. For K-major tiles the inner axis is K, for
  // MN-major tiles it is MN, so the two coordinate slots swap. Shared
  // between load_async and store_async to keep the two TMA paths in sync.
  __device__ static __forceinline__ void
  coords_from_blocks(int mn, int k, int32_t (&coords)[2]) {
    if constexpr (Tile::majority == Majority::K) {
      coords[0] = static_cast<int32_t>(k * Tile::k_dim);
      coords[1] = static_cast<int32_t>(mn * Tile::nm_dim);
    } else {
      coords[0] = static_cast<int32_t>(mn * Tile::nm_dim);
      coords[1] = static_cast<int32_t>(k * Tile::k_dim);
    }
  }

public:
  using Tile = SharedMemoryTile<T, X, Y, SW, MAJ>;

  __device__ const CUtensorMap *raw() const { return &map; }

  // 2D TMA load from global into `shared`. `mn`/`k` are block indices
  // converted to element coords via the tile shape.
  __device__ void load_async(Tile &shared, uint64_t *bar, int mn, int k) const {
    int32_t coords[2];
    coords_from_blocks(mn, k, coords);
    ptx::cp_async_bulk_tensor(ptx::space_shared, ptx::space_global,
                              shared.raw_data(), &map, coords, bar);
  }

  __device__ void load_async(Tile &shared, uint64_t *bar, int mn, int k,
                             uint16_t cluster_mask) const {
    int32_t coords[2];
    coords_from_blocks(mn, k, coords);
    ptx::cp_async_bulk_tensor(ptx::space_cluster, ptx::space_global,
                              shared.raw_data(), &map, coords, bar,
                              cluster_mask);
  }

  // 2D TMA store from `shared` back to global. Symmetric with load_async:
  // same (mn, k) block-index API, same coord layout. Caller is responsible
  // for issuing cp.async.bulk.commit_group + cp.async.bulk.wait_group_read
  // (no mbarrier on the store path).
  __device__ void store_async(const Tile &shared, int mn, int k) const {
    int32_t coords[2];
    coords_from_blocks(mn, k, coords);
    ptx::cp_async_bulk_tensor(ptx::space_global, ptx::space_shared, &map,
                              coords, shared.raw_data());
  }

  // Raw multi-dimensional TMA load: copy the descriptor box at the given
  // global element coordinates (in descriptor axis order) into `dst`,
  // signalling completion on `bar`. For tiles whose backing global tensor has
  // a higher rank than the 2-D (mn, k) block API above (e.g. the 5-D paged KV
  // cache), where the box shape is fixed by the descriptor.
  template <typename... Coords>
  __device__ void load_async(void *dst, Barrier &bar, Coords... coords) const {
    int32_t c[] = {static_cast<int32_t>(coords)...};
    ptx::cp_async_bulk_tensor(ptx::space_shared, ptx::space_global, dst, &map,
                              c, bar.raw());
  }

  // Raw multi-dimensional TMA store: copy `src` (shared) to the descriptor box
  // at the given global element coordinates. Caller issues tma_store_commit /
  // tma_store_wait_read.
  template <typename... Coords>
  __device__ void store_async(const void *src, Coords... coords) const {
    int32_t c[] = {static_cast<int32_t>(coords)...};
    ptx::cp_async_bulk_tensor(ptx::space_global, ptx::space_shared, &map, c,
                              src);
  }
};

// N copies of Tile stacked contiguously along the non-K (MN) dimension.
// Layout is bit-for-bit identical to an array Tile[N]: useful for TMA tiles
// whose shared-memory image is logically a stack of per-consumer sub-tiles.
template <class Tile, usize N, bool PADDED_TMA = true> class StackedTile {
  Tile tiles[N];

public:
  using tile_type = Tile;
  using value_type = typename Tile::value_type;
  static constexpr usize stack_count = N;
  static constexpr bool padded_tma = PADDED_TMA;
  static constexpr usize k_dim = Tile::k_dim;
  static constexpr usize nm_dim = Tile::nm_dim * N;
  static constexpr Swizzle swizzle = Tile::swizzle;
  static constexpr Majority majority = Tile::majority;
  static constexpr usize elem_count = Tile::elem_count * N;
  static constexpr usize tx_bytes = sizeof(value_type) * elem_count;

  __device__ value_type *raw_data() { return tiles[0].raw_data(); }
  __device__ const value_type *raw_data() const { return tiles[0].raw_data(); }

  __device__ Tile &operator[](usize i) { return tiles[i]; }
  __device__ const Tile &operator[](usize i) const { return tiles[i]; }
};

template <class Tile, usize N, bool PADDED_TMA>
class TmaMap<StackedTile<Tile, N, PADDED_TMA>> {
  CUtensorMap map;

public:
  using Stacked = StackedTile<Tile, N, PADDED_TMA>;

  __device__ const CUtensorMap *raw() const { return &map; }

  // 2D TMA load. Destination is an array of N sub-tiles laid out contiguously
  // in shared memory (identical layout to StackedTile<Tile, N>).
  __device__ void load_async(Tile (&shared)[N], uint64_t *bar, int z, int mn,
                             int k) const {
    int32_t coords[PADDED_TMA ? 3 : 2];
    if constexpr (PADDED_TMA) {
      if constexpr (Tile::majority == Majority::K) {
        coords[0] = static_cast<int32_t>(k * Tile::k_dim);
        coords[1] = static_cast<int32_t>(mn * Tile::nm_dim);
        coords[2] = static_cast<int32_t>(z * N);
      } else {
        coords[0] = static_cast<int32_t>(mn * Tile::nm_dim);
        coords[1] = static_cast<int32_t>(z * N);
        coords[2] = static_cast<int32_t>(k * Tile::k_dim);
      }
    } else if constexpr (Tile::majority == Majority::K) {
      coords[0] = static_cast<int32_t>(k * Tile::k_dim);
      coords[1] = static_cast<int32_t>((z * N + mn) * Tile::nm_dim);
    } else {
      coords[0] = static_cast<int32_t>((z * N + mn) * Tile::nm_dim);
      coords[1] = static_cast<int32_t>(k * Tile::k_dim);
    }
    ptx::cp_async_bulk_tensor(ptx::space_shared, ptx::space_global,
                              shared[0].raw_data(), &map, coords, bar);
  }

  __device__ void load_async(Tile (&shared)[N], uint64_t *bar, int z, int mn,
                             int k, uint16_t cluster_mask) const {
    int32_t coords[PADDED_TMA ? 3 : 2];
    if constexpr (PADDED_TMA) {
      if constexpr (Tile::majority == Majority::K) {
        coords[0] = static_cast<int32_t>(k * Tile::k_dim);
        coords[1] = static_cast<int32_t>(mn * Tile::nm_dim);
        coords[2] = static_cast<int32_t>(z * N);
      } else {
        coords[0] = static_cast<int32_t>(mn * Tile::nm_dim);
        coords[1] = static_cast<int32_t>(z * N);
        coords[2] = static_cast<int32_t>(k * Tile::k_dim);
      }
    } else if constexpr (Tile::majority == Majority::K) {
      coords[0] = static_cast<int32_t>(k * Tile::k_dim);
      coords[1] = static_cast<int32_t>((z * N + mn) * Tile::nm_dim);
    } else {
      coords[0] = static_cast<int32_t>((z * N + mn) * Tile::nm_dim);
      coords[1] = static_cast<int32_t>(k * Tile::k_dim);
    }
    ptx::cp_async_bulk_tensor(ptx::space_cluster, ptx::space_global,
                              shared[0].raw_data(), &map, coords, bar,
                              cluster_mask);
  }

  // Raw multi-dimensional TMA load into `dst` (a stacked-tile image), with the
  // global element coordinates given explicitly in descriptor axis order.
  // Used where the per-stack indexing differs from the (z, mn, k) block API.
  template <typename... Coords>
  __device__ void load_async(void *dst, Barrier &bar, Coords... coords) const {
    int32_t c[] = {static_cast<int32_t>(coords)...};
    ptx::cp_async_bulk_tensor(ptx::space_shared, ptx::space_global, dst, &map,
                              c, bar.raw());
  }
};
