#pragma once

enum class Swizzle { None, Swizzle128B, Swizzle64B, Swizzle32B };
enum class Majority { K, MN };

template <typename Tile> class TmaMap;
template <typename T, usize X, usize Y, Swizzle SW, Majority MAJ> class SharedMemoryTile;
template <typename T, usize M, usize N> class WgmmaAcc;

template <typename A, typename B> struct SameType
{
    static constexpr bool value = false;
};

template <typename A> struct SameType<A, A>
{
    static constexpr bool value = true;
};
