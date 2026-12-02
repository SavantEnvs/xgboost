// Training on categorical features: a dense matrix (any float bit pattern, including negative,
// huge, NaN and inf values) with fuzz-chosen columns marked 'c' via XGDMatrixSetStrFeatureInfo,
// then XGBoosterUpdateOneIter with hist/approx and categorical split parameters, prediction and a
// model dump. Reaches the quantile sketch, categorical split evaluation and category validation.
#include <fuzzer/FuzzedDataProvider.h>

#include "common.h"

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  fz::InitQuiet();
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fz::ResetGlobal();
  FuzzedDataProvider p(data, size);
  const size_t rows = p.ConsumeIntegralInRange<size_t>(1, 48);
  const size_t cols = p.ConsumeIntegralInRange<size_t>(1, 6);
  const uint8_t catmask = p.ConsumeIntegral<uint8_t>();
  const char* method = p.ConsumeBool() ? "hist" : "approx";
  const std::string onehot = std::to_string(p.ConsumeIntegralInRange<int>(0, 8));
  const std::string maxbin = std::to_string(p.ConsumeIntegralInRange<int>(2, 64));
  const std::string depth = std::to_string(p.ConsumeIntegralInRange<int>(1, 4));
  const std::string maxcat = std::to_string(p.ConsumeIntegralInRange<int>(1, 64));
  const int obj = p.ConsumeIntegralInRange<int>(0, 2);
  const int rounds = p.ConsumeIntegralInRange<int>(1, 3);

  std::vector<float> m(rows * cols), label(rows);
  for (auto& v : m) {
    // Small integers most of the time so categorical columns hold plausible codes.
    if (p.ConsumeBool()) {
      v = static_cast<float>(p.ConsumeIntegralInRange<int>(-2, 40));
    } else {
      uint32_t bits = p.ConsumeIntegral<uint32_t>();
      memcpy(&v, &bits, sizeof v);
    }
  }
  for (auto& l : label) l = static_cast<float>(p.ConsumeIntegralInRange<int>(0, 2));

  std::string inf = fz::ArrayInf(m.data(), "<f4", rows, cols);
  DMatrixHandle d;
  if (XGDMatrixCreateFromDense(inf.c_str(), "{\"missing\":NaN,\"nthread\":1}", &d) != 0) return 0;
  XGDMatrixSetFloatInfo(d, "label", label.data(), rows);
  std::vector<const char*> types(cols);
  for (size_t c = 0; c < cols; ++c) types[c] = (catmask >> c) & 1 ? "c" : "q";
  XGDMatrixSetStrFeatureInfo(d, "feature_type", types.data(), cols);

  BoosterHandle b;
  if (XGBoosterCreate(&d, 1, &b) == 0) {
    XGBoosterSetParam(b, "nthread", "1");
    XGBoosterSetParam(b, "tree_method", method);
    XGBoosterSetParam(b, "max_cat_to_onehot", onehot.c_str());
    XGBoosterSetParam(b, "max_bin", maxbin.c_str());
    XGBoosterSetParam(b, "max_depth", depth.c_str());
    XGBoosterSetParam(b, "max_cat_threshold", maxcat.c_str());
    if (obj == 1) {
      XGBoosterSetParam(b, "objective", "multi:softprob");
      XGBoosterSetParam(b, "num_class", "3");
    } else if (obj == 2) {
      XGBoosterSetParam(b, "objective", "reg:absoluteerror");
    }
    bool ok = true;
    for (int i = 0; i < rounds && ok; ++i) ok = XGBoosterUpdateOneIter(b, i, d) == 0;
    if (ok) {
      bst_ulong const* shape;
      bst_ulong dim;
      float const* out;
      XGBoosterPredictFromDMatrix(b, d, fz::kPredictCfg, &shape, &dim, &out);
      fz::Inspect(b);
      // Round-trip the trained categorical model through the UBJSON loader.
      bst_ulong len;
      const char* buf;
      if (XGBoosterSaveModelToBuffer(b, "{\"format\":\"ubj\"}", &len, &buf) == 0) {
        std::string copy(buf, len);
        BoosterHandle r;
        if (XGBoosterCreate(nullptr, 0, &r) == 0) {
          if (XGBoosterLoadModelFromBuffer(r, copy.data(), copy.size()) == 0)
            XGBoosterPredictFromDMatrix(r, d, fz::kPredictCfg, &shape, &dim, &out);
          XGBoosterFree(r);
        }
      }
    }
    XGBoosterFree(b);
  }
  XGDMatrixFree(d);
  return 0;
}
