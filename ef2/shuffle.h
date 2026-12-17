// std::shuffle as libstdc++ does it, over a std::mt19937_64 - so the Mac (libc++) draws the rows cuda/ef2 (g++,
// libstdc++) draws. 🔴 THE TWO LIBRARIES SHUFFLE DIFFERENTLY FROM ONE SEED: libc++ takes one uniform_int a swap, libstdc++
// two swaps from one draw where the generator's range allows it, and each its own uniform_int; so msaEncode's row draw
// past msaMaxDepth (or --msa-max-depth) and its slot donors picked other rows here than on CUDA. Measured: every
// (depth, seed) of 20 apart (dev/PARITY.md, Log). Their uniform_real_distribution<float> agrees (400,000 of 400,000), so
// the column mask was never affected.
//
// libstdc++'s bits/stl_algo.h shuffle and bits/uniform_int_dist.h (GCC 11 on: Lemire's nearly-divisionless downscale
// in 128 bits for a 64-bit generator), written out; ef2/check_shuffle.sh holds it to g++'s own std::shuffle.
#pragma once
#include <cstdint>
#include <random>
#include <utility>

namespace ef2 {
// uniform_int_distribution<uint64_t>{0, range - 1}(g) for a full 64-bit generator (range >= 1)
inline uint64_t gnuUniform(std::mt19937_64& g, uint64_t range) {
  unsigned __int128 product = (unsigned __int128)g() * range;
  uint64_t low = (uint64_t)product;
  if (low < range) {
    const uint64_t threshold = -range % range;
    while (low < threshold) { product = (unsigned __int128)g() * range; low = (uint64_t)product; }
  }
  return (uint64_t)(product >> 64);
}
// uniform_int_distribution{a, b}(g)
inline uint64_t gnuUniform(std::mt19937_64& g, uint64_t a, uint64_t b) {
  const uint64_t urange = b - a;
  if (urange == UINT64_MAX) return g();
  return a + gnuUniform(g, urange + 1);
}
template <typename It>
void gnuShuffle(It first, It last, std::mt19937_64& g) {
  if (first == last) return;
  const uint64_t urngrange = UINT64_MAX, urange = (uint64_t)(last - first);
  if (urngrange / urange >= urange) {       // two swap positions from one draw
    It i = first + 1;
    if (urange % 2 == 0) std::iter_swap(i++, first + gnuUniform(g, 0, 1));
    while (i != last) {
      const uint64_t b0 = (uint64_t)(i - first) + 1, b1 = b0 + 1;
      const uint64_t x = gnuUniform(g, 0, b0 * b1 - 1);
      std::iter_swap(i++, first + x / b1);
      std::iter_swap(i++, first + x % b1);
    }
    return;
  }
  for (It i = first + 1; i != last; ++i) std::iter_swap(i, first + gnuUniform(g, 0, (uint64_t)(i - first)));
}
}  // namespace ef2
