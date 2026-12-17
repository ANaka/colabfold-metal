#!/bin/bash
# ef2/shuffle.h's gnuShuffle against libstdc++'s own std::shuffle (cuda/ef2's, built by g++): 840 (depth, seed) cases,
# each order and the generator's next draw after it. Needs a g++ with libstdc++ (Homebrew's gcc: g++-15 and so on).
set -e
cd "$(dirname "$0")"
GXX=${GXX:-$(ls /opt/homebrew/bin/g++-[0-9]* /usr/local/bin/g++-[0-9]* 2>/dev/null | sort -V | tail -1)}
[ -n "$GXX" ] || { echo "no g++ with libstdc++ (brew install gcc), skipped"; exit 0; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cat > "$T/t.cpp" <<'C'
#include "shuffle.h"
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <vector>
int main() {
  for (int depth = 1; depth <= 3000; depth += (depth < 40 ? 1 : 37))
    for (uint64_t seed : {0ull, 1ull, 7ull, 42ull, 0x4d5341ull, 123456789ull, 0xffffffffffffffffull}) {
      std::vector<int> a(depth); std::iota(a.begin(), a.end(), 0);
      std::mt19937_64 g(seed);
#ifdef STD
      std::shuffle(a.begin(), a.end(), g);
#else
      ef2::gnuShuffle(a.begin(), a.end(), g);
#endif
      for (int v : a) printf("%d ", v);
      printf("| %llu\n", (unsigned long long)g());
    }
}
C
"$GXX" -std=c++17 -O2 -DSTD -I. "$T/t.cpp" -o "$T/std"
clang++ -std=c++17 -O2 -I. "$T/t.cpp" -o "$T/ours"
if cmp -s <("$T/std") <("$T/ours"); then echo "gnuShuffle matches $("$GXX" -dumpfullversion)'s std::shuffle: $("$T/std" | wc -l | tr -d ' ') cases"
else echo "gnuShuffle DIFFERS from $GXX's std::shuffle"; exit 1; fi
