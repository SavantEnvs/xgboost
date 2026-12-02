// Feature-map files: XGBoosterDumpModelEx(handle, fmap, ...) and XGBoosterDumpModel take the path
// of a user-supplied feature map (`fmap.txt`: "<id> <name> <type>" lines), which the library
// parses with FeatureMap::LoadText (include/xgboost/feature_map.h) and then uses to name and
// type every split in the text/JSON/dot dumps. The input is written to a scratch file and passed
// as that path. The model is fixed: trained once in LLVMFuzzerInitialize on a 64x4 matrix with
// a quantitative, a categorical, an indicator (0/1) and an integer column, and only read by the
// dumps afterwards, so every input dumps the same trees.
#include "common.h"

namespace {
BoosterHandle g_booster = nullptr;
std::vector<float> g_x(64 * 4), g_y(64);
}  // namespace

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  fz::InitQuiet();
  for (size_t r = 0; r < 64; ++r) {
    g_x[r * 4 + 0] = static_cast<float>((r * 37) % 17) / 4.f - 1.f;  // q
    g_x[r * 4 + 1] = static_cast<float>(r % 5);                      // c
    g_x[r * 4 + 2] = static_cast<float>((r / 3) % 2);                // i
    g_x[r * 4 + 3] = static_cast<float>((r * 7) % 9);                // int
    g_y[r] = static_cast<float>((r % 5 == 2) ^ ((r / 3) % 2) ^ (r % 9 > 5));
  }
  std::string inf = fz::ArrayInf(g_x.data(), "<f4", 64, 4);
  DMatrixHandle d;
  if (XGDMatrixCreateFromDense(inf.c_str(), "{\"missing\":NaN,\"nthread\":1}", &d) != 0) abort();
  XGDMatrixSetFloatInfo(d, "label", g_y.data(), g_y.size());
  const char* types[] = {"q", "c", "q", "q"};
  XGDMatrixSetStrFeatureInfo(d, "feature_type", types, 4);
  if (XGBoosterCreate(&d, 1, &g_booster) != 0) abort();
  XGBoosterSetParam(g_booster, "nthread", "1");
  XGBoosterSetParam(g_booster, "tree_method", "hist");
  XGBoosterSetParam(g_booster, "max_depth", "4");
  XGBoosterSetParam(g_booster, "max_cat_to_onehot", "1");
  XGBoosterSetParam(g_booster, "min_child_weight", "0");
  for (int i = 0; i < 4; ++i)
    if (XGBoosterUpdateOneIter(g_booster, i, d) != 0) abort();
  XGDMatrixFree(d);
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fz::ResetGlobal();
  fz::TempFile fmap(data, size, ".txt");
  fz::Dump(g_booster, fmap.path.c_str());
  bst_ulong n;
  const char** arr;
  XGBoosterDumpModel(g_booster, fmap.path.c_str(), 0, &n, &arr);
  return 0;
}
