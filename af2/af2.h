// Native AlphaFold 2 on Metal: the stages' declarations (af2/*.mm). cuda/af2 is the reading - af3-any-model's AF2
// multimer graph, one graph for monomer and multimer checkpoints - on core/: the Evoformer's projections f16
// with f32 accumulation, attention on the core's flash kernel, residual streams f32 (the evoformer's half where the
// matrix units run: main.mm).
#pragma once
#include "core.h"
#include "kernels.h"
#include "model.h"
#include <string>
#include <vector>

using namespace mt;

// a haiku parameter, "w/<module>/<param>"; `block` picks one slice of a layer-stacked one
inline int64_t dimW(const std::string& name, int k) { return M.dim("w/" + name, k); }
inline const float* P(const std::string& name, int block = -1) {
  const float* base = M.f("w/" + name);
  return block < 0 ? base : base + M.len("w/" + name) / dimW(name, 0) * block;
}
inline const half* PH(const std::string& name, int block = -1) {
  const half* base = M.h("w/" + name);
  return block < 0 ? base : base + M.len("w/" + name) / dimW(name, 0) * block;
}
inline const float* In(const std::string& n) { return M.f(n); }
inline const int* Ii(const std::string& n) { return M.i(n); }

// Y = X W + bias (relu): a named haiku linear ("<module>" with /weights and /bias), X f32 or f16, its operands
// multiplied in half; beta: + beta Y
void linearB(const float* X, const std::string& w, int block, float* Y, size_t rows, int in, int out, bool relu = false,
             float beta = 0.f);
void linearB(const half* X, const std::string& w, int block, float* Y, size_t rows, int in, int out, bool relu = false,
             float beta = 0.f);
void linearB(const half* X, const std::string& w, int block, half* Y, size_t rows, int in, int out, bool relu = false,
             float beta = 0.f);
void layerNormW(const float* x, float* y, size_t rows, int C, const std::string& w, int block = -1);
void layerNormW(const float* x, half* y, size_t rows, int C, const std::string& w, int block = -1);
void layerNormW(const float* x, float* y, half* yh, size_t rows, int C, const std::string& w, int block = -1);
void layerNormW(const half* x, half* y, size_t rows, int C, const std::string& w, int block = -1);
void prepareWeights();

struct Trunk {
  int L, N, E;                  // residues, MSA rows, extra MSA rows
  int T = 0;                    // template rows appended to the MSA, after N
  float* msa;                   // [N + T, L, 256]
  float* extra;                 // [E, L, 64]
  float* pair;                  // [L, L, 128]
  float* msaMask;               // [N + T, L]
  float* extraMask;             // [E, L]
  float* pairMask;              // [L, L]
  bool opmFirst;
  bool msaOnes = false, extraOnes = false, pairOnes = false;     // all ones: no mask read
  const float* normOf[2] = {};  // the outer product's mask norm, per stack (main, extra): the mask it was taken of this pass
  struct { half *msa = nullptr, *extra = nullptr, *pair = nullptr; } h;   // the evoformer's half activations, where used
};
// --use-dropout (main.mm): ColabFold's eval_dropout on the monomer's extra MSA, Evoformer and template stacks, this
// pass's keep masks (cuda/af2's dropout.cuh: a block's four pair sites [L][pairC] each, then the MSA row's [L][msaC]);
// none drawn, null, and every update adds straight into its residual as before
enum DropSite { DropOutgoing, DropIncoming, DropStarting, DropEnding, DropMsaRow };
struct DropMasks {
  unsigned char* data = nullptr; size_t stride = 0; int L = 0, pairC = 0, msaC = 0, count = 0;
  const unsigned char* site(int blk, DropSite s) const {
    return data ? data + (size_t)blk * stride + (size_t)s * L * pairC : nullptr;
  }
};
extern DropMasks DROP_EXTRA, DROP_MAIN, DROP_TEMPLATE;
void embed(Trunk& t, int pass, const float* prevMsaRow, const float* prevPos);
void evoformerBlock(Trunk& t, bool extraStack, int blk, const std::string& nextPairNorm = "", int nextPairBlk = 0);
// the pair modules, shared with the template stacks
// nextNorm: the next update's pair norm, emitted by this one's last GEMM where the matrix units run it
// keep: this update's dropout mask (DropMasks::site), its update then added masked and rescaled (and no next norm emitted)
void triangleMultiplication(float* pair, const float* pairMask, int L, int C, const std::string& S, int blk, bool outgoing,
                            const std::string& nextNorm = "", const unsigned char* keep = nullptr);
void triangleAttention(float* pair, const float* pairMask, int L, int C, const std::string& S, int blk, bool starting, bool pairOnes,
                       const std::string& nextNorm = "", const unsigned char* keep = nullptr);
void transition(float* x, size_t rows, int C, const std::string& T, int blk,
                const std::string& nextNorm = "", int nextBlk = 0);

// templates (templates.mm)
void templateEmbedding(float* pair, const float* pairMask, int L);
void templateEmbeddingMonomer(float* pair, const float* pairMask, int L, int T);
void templateRows(int L, int T, bool multimer, float* rows, float* rowMask);

// the structure module (structure.mm)
struct StructureOut { float* act; float* rigid; float* pos37; float* pos14; float* angles; };
StructureOut structureModule(const float* single, const float* pair, int L, float positionScale);
