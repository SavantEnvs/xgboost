// Shared helpers for the xgboost C API fuzz harnesses. Everything goes through the public
// C API in include/xgboost/c_api.h; harness-owned buffers back every array interface.
#pragma once
#include <xgboost/c_api.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace fz {

// Process-global configuration (verbosity, use_rmm, use_cuda_async_pool). Inputs CAN change it:
// booster parameters, a JSON config or a loaded model/snapshot carrying those keys pass through
// LearnerConfiguration::Configure -> ConsoleLogger::Configure (src/learner.cc), which writes the
// global store. So every harness calls this at the top of each input, not only once, and each
// input starts from the same global state.
inline void ResetGlobal() {
  XGBSetGlobalConfig("{\"verbosity\":0,\"use_rmm\":false,\"use_cuda_async_pool\":false}");
}
inline void InitQuiet() { ResetGlobal(); }

inline std::string Ptr(const void* p) {
  return std::to_string(static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p)));
}

// Array-interface JSON for a harness-owned buffer.
inline std::string ArrayInf(const void* p, const char* typestr, size_t rows, size_t cols = 0) {
  std::string s = "{\"data\":[" + Ptr(p) + ",true],\"shape\":[" + std::to_string(rows);
  if (cols) s += "," + std::to_string(cols);
  s += "],\"typestr\":\"" + std::string(typestr) + "\",\"version\":3}";
  return s;
}

// Scratch file in $TMPDIR (falls back to /tmp); removed by the destructor.
struct TempFile {
  std::string path;
  TempFile(const uint8_t* data, size_t size, const char* suffix) {
    const char* dir = getenv("TMPDIR");
    std::string tmpl = std::string(dir && *dir ? dir : "/tmp") + "/xgbfuzz-XXXXXX" + suffix;
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int fd = mkstemps(buf.data(), static_cast<int>(strlen(suffix)));
    if (fd < 0) abort();
    size_t off = 0;
    while (off < size) {
      ssize_t n = write(fd, data + off, size - off);
      if (n <= 0) abort();
      off += static_cast<size_t>(n);
    }
    close(fd);
    path = buf.data();
  }
  ~TempFile() { unlink(path.c_str()); }
};

constexpr const char* kPredictCfg =
    "{\"type\":0,\"training\":false,\"iteration_begin\":0,\"iteration_end\":0,"
    "\"strict_shape\":false,\"missing\":NaN}";

// Inplace prediction on a small fixed dense matrix with the booster's feature count.
inline void PredictFixed(BoosterHandle b) {
  bst_ulong nfeat = 0;
  if (XGBoosterGetNumFeature(b, &nfeat) != 0 || nfeat == 0 || nfeat > 4096) return;
  const size_t rows = 3;
  std::vector<float> m(rows * nfeat);
  for (size_t i = 0; i < m.size(); ++i) m[i] = (i % 7 == 3) ? NAN : static_cast<float>(i % 5) - 1.f;
  std::string inf = ArrayInf(m.data(), "<f4", rows, nfeat);
  bst_ulong const* shape;
  bst_ulong dim;
  float const* out;
  XGBoosterPredictFromDense(b, inf.c_str(), kPredictCfg, nullptr, &shape, &dim, &out);
  // Leaf/contribution predictions walk different tree code.
  const char* contrib =
      "{\"type\":2,\"training\":false,\"iteration_begin\":0,\"iteration_end\":0,"
      "\"strict_shape\":false}";
  DMatrixHandle d;
  if (XGDMatrixCreateFromDense(inf.c_str(), "{\"missing\":NaN,\"nthread\":1}", &d) == 0) {
    XGBoosterPredictFromDMatrix(b, d, contrib, &shape, &dim, &out);
    XGDMatrixFree(d);
  }
}

// fmap: path of a feature-map text file ("" = names/types from the booster).
inline void Dump(BoosterHandle b, const char* fmap = "") {
  const char* fmts[] = {"text", "json", "dot"};
  for (const char* f : fmts) {
    bst_ulong n;
    const char** arr;
    XGBoosterDumpModelEx(b, fmap, 1, f, &n, &arr);
  }
}

inline void Inspect(BoosterHandle b) {
  Dump(b);
  PredictFixed(b);
  bst_ulong nf, dim;
  char const** fn;
  bst_ulong const* shape;
  float const* sc;
  XGBoosterFeatureScore(b, "{\"importance_type\":\"weight\"}", &nf, &fn, &dim, &shape, &sc);
  XGBoosterFeatureScore(b, "{\"importance_type\":\"total_gain\"}", &nf, &fn, &dim, &shape, &sc);
  bst_ulong len;
  const char* buf;
  XGBoosterSaveModelToBuffer(b, "{\"format\":\"json\"}", &len, &buf);
  XGBoosterSaveModelToBuffer(b, "{\"format\":\"ubj\"}", &len, &buf);
  BoosterHandle s;
  if (XGBoosterSlice(b, 0, 1, 1, &s) == 0) {
    Dump(s);
    XGBoosterFree(s);
  }
  CategoriesHandle c;
  if (XGBoosterGetCategories(b, nullptr, &c) == 0) XGBCategoriesFree(c);
}

}  // namespace fz
