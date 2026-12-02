// Regenerates the model/snapshot/binary-DMatrix seeds under mayhem/<target>/testsuite/.
// Not built by build.sh; run by hand inside the commit image:
//   clang++ -std=c++17 -Iinclude -Idmlc-core/include mayhem/tools/gen_seeds.cc \
//     build_tests/libxgboost.a build_tests/dmlc-core/libdmlc.a -lpthread -o /tmp/gen && /tmp/gen <outdir>
#include <xgboost/c_api.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static void Write(const std::string& p, const char* d, size_t n) {
  FILE* f = fopen(p.c_str(), "wb");
  fwrite(d, 1, n, f);
  fclose(f);
}

static BoosterHandle Train(DMatrixHandle d, const char* method, int rounds, bool multi) {
  BoosterHandle b;
  XGBoosterCreate(&d, 1, &b);
  XGBoosterSetParam(b, "nthread", "1");
  XGBoosterSetParam(b, "tree_method", method);
  XGBoosterSetParam(b, "max_depth", "2");
  if (multi) {
    XGBoosterSetParam(b, "objective", "multi:softprob");
    XGBoosterSetParam(b, "num_class", "3");
  }
  for (int i = 0; i < rounds; ++i) XGBoosterUpdateOneIter(b, i, d);
  return b;
}

static void Save(BoosterHandle b, const std::string& out, const std::string& name) {
  bst_ulong len;
  const char* buf;
  XGBoosterSaveModelToBuffer(b, "{\"format\":\"json\"}", &len, &buf);
  Write(out + "/fuzz_model_json/testsuite/" + name + ".json", buf, len);
  XGBoosterSaveModelToBuffer(b, "{\"format\":\"ubj\"}", &len, &buf);
  Write(out + "/fuzz_model_ubj/testsuite/" + name + ".ubj", buf, len);
  XGBoosterSerializeToBuffer(b, &len, &buf);
  Write(out + "/fuzz_unserialize/testsuite/" + name + ".snapshot", buf, len);
}

int main(int argc, char** argv) {
  std::string out = argv[1];
  XGBSetGlobalConfig("{\"verbosity\":0}");
  // Small numeric matrix with a categorical column.
  const int R = 24, C = 3;
  std::vector<float> x(R * C), y(R);
  for (int i = 0; i < R; ++i) {
    x[i * C] = static_cast<float>(i % 4);
    x[i * C + 1] = static_cast<float>((i * 7) % 5) * 0.5f;
    x[i * C + 2] = (i % 6 == 0) ? NAN : static_cast<float>(i);
    y[i] = static_cast<float>(i % 3);
  }
  char inf[256];
  snprintf(inf, sizeof inf,
           "{\"data\":[%llu,true],\"shape\":[%d,%d],\"typestr\":\"<f4\",\"version\":3}",
           (unsigned long long)(uintptr_t)x.data(), R, C);
  DMatrixHandle d;
  XGDMatrixCreateFromDense(inf, "{\"missing\":NaN}", &d);
  XGDMatrixSetFloatInfo(d, "label", y.data(), R);
  BoosterHandle num = Train(d, "hist", 2, false);
  Save(num, out, "numeric_hist");
  BoosterHandle mc = Train(d, "approx", 2, true);
  Save(mc, out, "multiclass_approx");
  const char* types[] = {"c", "q", "q"};
  XGDMatrixSetStrFeatureInfo(d, "feature_type", types, 3);
  BoosterHandle cat = Train(d, "hist", 2, false);
  Save(cat, out, "categorical_hist");
  std::string bin = out + "/fuzz_dmatrix_binary/testsuite/dense_cat.buffer";
  XGDMatrixSaveBinary(d, bin.c_str(), 1);
  // A sparse one from libsvm text.
  DMatrixHandle s;
  XGDMatrixCreateFromURI("{\"uri\":\"mayhem/fuzz_dmatrix_text/testsuite/small.libfm?format=libfm\",\"silent\":1}", &s);
  return 0;
}
