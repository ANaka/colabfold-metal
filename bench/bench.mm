// bench/: the shipped GEMM, attention and LayerNorm timed at a shape, interleaved where there are arms (this laptop's
// clock drifts over minutes).
//   ./cf-bench <out> <rows> <in> [arms: plain, beta, ext - comma-separated, default plain] [types: hhh|hhf|fhf] [reps]
//     plain  gemm() as a port calls it: lf_gemm, or the matrix units' GEMM where the GPU has them
//     beta   the same with beta 1 and float accumulation - the output read back and added into, as a residual stream's
//            GEMMs do
//     ext    an extended epilogue (gemmMulH, Y *= X W, hhh only): lf_gemm's extended instance on Apple9 and later, the
//            matrix units' on an M5; "not taken" on Apple8, where the extended epilogues are off
// (The bench's forcing arms - an EP's bits, a K step, a tile, lf_gemm on an M5, lf_gemm_x's free-standing shapes, the
// widest LayerNorm, the attention's v1/v2 and its tiles - went with the LOCALFOLD_* switches they set, in the knob
// cleanup: it measures what ships.)
#include "core.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern const char* PORT_SOURCE;
using namespace mt;

// `attn <n> <heads> <D> <rows> [strided] [arms]`: the flash attention as shipped; arm 2: the bias padded with -inf to a
// whole key tile (Attention::biasPadInf: the no-branch kernels), 0 not
static int attnBench(int argc, char** argv) {
  int n = atoi(argv[2]), H = atoi(argv[3]), D = atoi(argv[4]), rows = atoi(argv[5]);
  bool strided = argc > 6 && atoi(argv[6]);
  std::vector<int> arms;
  { std::string a = argc > 7 ? argv[7] : "0"; size_t p = 0;
    while (p <= a.size()) { size_t q = a.find(',', p); if (q == std::string::npos) q = a.size(); arms.push_back(atoi(a.substr(p, q - p).c_str())); p = q + 1; } }
  int W = H * D;
  size_t qn = (size_t)rows * n * 4 * W;
  int bs = (n + 63) / 64 * 64;       // (padded with -inf past n to a whole tile: the NT kernel's layout)
  std::vector<half> q(qn), b((size_t)H * n * bs);
  for (size_t i = 0; i < qn; ++i) q[i] = (half)((float)((i * 2654435761u) % 1000) / 1000.f - 0.5f);
  for (size_t i = 0; i < b.size(); ++i) b[i] = (int)(i % bs) >= n ? (half)-INFINITY : (half)((float)((i * 40503u) % 1000) / 500.f - 1.f);
  half* dq = uploadNew(q.data(), qn); half* db = uploadNew(b.data(), b.size()); half* dout = allocT<half>((size_t)rows * n * W);
  Attention A{}; A.qkvg = dq; A.out = dout; A.n = n; A.heads = H; A.D = D; A.rows = rows; A.scale = 1.f / sqrtf((float)D);
  A.bias = db; A.biasStride = bs;
  if (strided) { A.rowStride = 4 * W; A.posStride = (int64_t)rows * 4 * W; A.outRowStride = W; A.outPosStride = (int64_t)rows * W; }
  double flops = 4.0 * rows * H * (double)n * n * D;
  std::vector<std::vector<double>> times(arms.size());
  std::vector<half> first;
  for (int round = 0; round < 7; ++round)
    for (size_t k = 0; k < arms.size(); ++k) {
      A.biasStride = bs; A.biasPadInf = (arms[k] & 2) != 0;
      // An unwritten element must not inherit a valid result from the previous arm.
      if (round == 0) fill(dout, 0xff, (size_t)rows * n * W * sizeof(*dout));
      attention(A); sync();
      if (round == 0) {
        std::vector<half> o = download(dout, (size_t)rows * n * W);
        if (k == 0) first = o;
        double num = 0, den = 0;
        for (size_t i = 0; i < o.size(); ++i) { double d = (double)o[i] - (double)first[i]; num += d * d; den += (double)first[i] * first[i]; }
        // A NaN in either output makes an ordered threshold comparison false, even on the first arm.
        const double rel = sqrt(num / std::max(den, 1e-30));
        if (!std::isfinite(rel) || rel > 1e-2) {
          fprintf(stderr, "  arm %d: WRONG (relRMS %.2e against the first)\n", arms[k], rel);
          return 1;
        }
      }
      double t0 = now();
      for (int r = 0; r < 10; ++r) attention(A);
      sync();
      if (round) times[k].push_back((now() - t0) / 10);
    }
  for (size_t k = 0; k < arms.size(); ++k) {
    std::sort(times[k].begin(), times[k].end());
    double t = times[k][times[k].size() / 2];
    printf("  arm %-4d %8.3f ms  %5.2f TFLOP/s\n", arms[k], t * 1e3, flops / t / 1e12);
  }
  return 0;
}

// `ln <rows> <C>`: a LayerNorm, float32 in and float16 out: GB/s moved
static int lnBench(int argc, char** argv) {
  size_t rows = strtoull(argv[2], nullptr, 10); int C = atoi(argv[3]);
  std::vector<float> x(rows * C), sc(C, 1.f), of(C, 0.f);
  for (size_t i = 0; i < x.size(); ++i) x[i] = (float)((i * 2654435761u) % 1000) / 1000.f - 0.5f;
  float* dx = uploadNew(x.data(), x.size()); float* ds = uploadNew(sc.data(), C); float* dof = uploadNew(of.data(), C);
  half* dy = allocT<half>(rows * C);
  double bytes = rows * C * 6.0;
  std::vector<double> t;
  for (int round = 0; round < 7; ++round) {
    double t0 = now();
    for (int r = 0; r < 10; ++r) layerNorm(dx, dy, rows, C, ds, dof, 1e-5f, 0, 0);
    sync();
    if (round) t.push_back((now() - t0) / 10);
  }
  std::sort(t.begin(), t.end());
  printf("  %8.3f ms  %6.1f GB/s\n", t[3] * 1e3, bytes / t[3] / 1e9);
  return 0;
}

// `peak <TM> <TN> <K> [float|half] [one]`: the matrix units' issue ceiling (gemm_tensor.metal's lf_mm_peak; `one`: a
// simdgroup its own tile, lf_mm_peak1). `bw <MiB>`: a device copy's bandwidth, read + write (the M5: 76 / 102 / 127 GB/s
// at 16 / 64 / 256 MiB)
static int peakBench(int argc, char** argv) {
  int TM = atoi(argv[2]), TN = atoi(argv[3]), KK = atoi(argv[4]); const char* acc = argc > 5 ? argv[5] : "float"; const bool one = argc > 6;
  const int R = 64, G = 4096;
  float* out = allocT<float>((size_t)G * 128);
  char name[96], decl[320];
  snprintf(name, sizeof name, "gemmt_peak%s_%d_%d_%d_%s", one ? "1" : "", TM, TN, KK, acc);
  snprintf(decl, sizeof decl, "template [[host_name(\"%s\")]] kernel void lf_mm_peak%s<%d, %d, %d, %d, %s>(constant GemmArgs&, uint3, uint%s);", name, one ? "1" : "", TM, TN, KK, R, acc, one ? ", uint" : "");
  GemmArgs a{}; a.D = (uint64_t)out;
  std::vector<double> t;
  for (int round = 0; round < 6; ++round) {
    double t0 = now();
    dispatchInstance(name, decl, &a, sizeof a, Grid{(uint32_t)G, 1, 1}, 128); sync();
    if (round) t.push_back(now() - t0);
  }
  std::sort(t.begin(), t.end());
  double flops = 2.0 * TM * TN * KK * R * G * (one ? 4 : 1);
  printf("  %dx%dx%d %s: %.3f ms  %.2f TFLOP/s\n", TM, TN, KK, acc, t[t.size() / 2] * 1e3, flops / t[t.size() / 2] / 1e12);
  return 0;
}
static int bwBench(int argc, char** argv) {
  size_t bytes = (size_t)atoll(argv[2]) << 20;
  void* a = alloc(bytes); void* b = alloc(bytes); fill(a, 0, bytes); fill(b, 0, bytes); sync();
  std::vector<double> t;
  for (int r = 0; r < 8; ++r) { double t0 = now(); for (int i = 0; i < 10; ++i) copy(b, a, bytes); sync(); if (r) t.push_back((now() - t0) / 10); }
  std::sort(t.begin(), t.end());
  printf("  copy %zu MiB: %.3f ms  %.1f GB/s (read + write)\n", bytes >> 20, t[t.size() / 2] * 1e3, 2.0 * bytes / t[t.size() / 2] / 1e9);
  return 0;
}

int main(int argc, char** argv) {
  if (argc > 1 && !strcmp(argv[1], "bw")) { setSource("bench", PORT_SOURCE); return bwBench(argc, argv); }
  if (argc > 1 && !strcmp(argv[1], "peak")) { setSource("bench", PORT_SOURCE); return peakBench(argc, argv); }
  if (argc > 1 && !strcmp(argv[1], "attn")) { setSource("bench", PORT_SOURCE); return attnBench(argc, argv); }
  if (argc > 1 && !strcmp(argv[1], "ln")) { setSource("bench", PORT_SOURCE); return lnBench(argc, argv); }
  if (argc < 4) { fprintf(stderr, "usage: cf-bench <out> <rows> <in> [plain,beta,ext] [hhh|hhf|fhf] [reps]\n"); return 1; }
  setSource("bench", PORT_SOURCE);
  int out = atoi(argv[1]); size_t rows = strtoull(argv[2], nullptr, 10); int in = atoi(argv[3]);
  std::vector<std::string> arms;
  { std::string a = argc > 4 ? argv[4] : "plain"; size_t p = 0;
    while (p <= a.size()) { size_t q = a.find(',', p); if (q == std::string::npos) q = a.size(); arms.push_back(a.substr(p, q - p)); p = q + 1; } }
  std::string types = argc > 5 ? argv[5] : "hhf";
  int reps = argc > 6 ? atoi(argv[6]) : 10;
  DT tx = types[0] == 'h' ? F16 : F32, tw = types[1] == 'h' ? F16 : F32, ty = types[2] == 'h' ? F16 : F32;
  for (auto& arm : arms)
    if (arm != "plain" && arm != "beta" && arm != "ext") { fprintf(stderr, "cf-bench: no arm %s (plain, beta, ext)\n", arm.c_str()); return 1; }
    else if (arm == "ext" && types != "hhh") { fprintf(stderr, "cf-bench: the ext arm is hhh\n"); return 1; }
  void* X = alloc(rows * in * (tx == F16 ? 2 : 4)); void* W = alloc((size_t)in * out * (tw == F16 ? 2 : 4));
  void* Y = alloc(rows * out * (ty == F16 ? 2 : 4));
  double flops = 2.0 * rows * in * out;
  {   // inputs: values, not whatever the allocation held
    std::vector<float> xs(rows * in), ws((size_t)in * out);
    for (size_t i = 0; i < xs.size(); ++i) xs[i] = (float)((i * 2654435761u) % 1000) / 1000.f - 0.5f;
    for (size_t i = 0; i < ws.size(); ++i) ws[i] = ((float)((i * 40503u) % 1000) / 1000.f - 0.5f) * 0.1f;
    if (tx == F16) { std::vector<half> h(xs.begin(), xs.end()); upload(X, h.data(), h.size() * 2); } else upload(X, xs.data(), xs.size() * 4);
    if (tw == F16) { std::vector<half> h(ws.begin(), ws.end()); upload(W, h.data(), h.size() * 2); } else upload(W, ws.data(), ws.size() * 4);
  }
  std::vector<bool> taken(arms.size(), true);
  std::vector<std::vector<double>> times(arms.size());
  for (int round = 0; round < 7; ++round)
    for (size_t k = 0; k < arms.size(); ++k) {
      if (!taken[k]) continue;
      Gemm g{}; g.X = X; g.tx = tx; g.W = W; g.tw = tw; g.Y = Y; g.ty = ty; g.rows = rows; g.in = in; g.out = out; g.half = true;
      if (arms[k] == "beta") { g.beta = 1.f; g.accFloat = true; }
      fill(Y, 0, rows * out * (ty == F16 ? 2 : 4));
      auto runOnce = [&] {
        if (arms[k] == "ext") return gemmMulH((const half*)X, (const half*)W, (half*)Y, rows, in, out, "bench");
        gemm(g);
        return true;
      };
      if (!runOnce()) { taken[k] = false; continue; }      // (warm: compiles)
      sync();
      double t0 = now();
      for (int r = 0; r < reps; ++r) runOnce();
      sync();
      if (round) times[k].push_back((now() - t0) / reps);
    }
  for (size_t k = 0; k < arms.size(); ++k) {
    if (!taken[k]) { printf("  %-6s not taken here\n", arms[k].c_str()); continue; }
    std::sort(times[k].begin(), times[k].end());
    double t = times[k][times[k].size() / 2];
    printf("  %-6s %8.3f ms  %5.2f TFLOP/s\n", arms[k].c_str(), t * 1e3, flops / t / 1e12);
  }
  return 0;
}
