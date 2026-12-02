// Known-answer functional checks of the xgboost C API (the code the fuzz targets reach).
// Prints "PASS <name>" / "FAIL <name>: <why>" per check; mayhem/test.sh counts them.
// Usage: xgb_selftest <repo root>
#include <xgboost/c_api.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int g_fail = 0;
static void Report(const char* name, bool ok, const std::string& why = "") {
  if (ok) {
    printf("PASS %s\n", name);
  } else {
    printf("FAIL %s: %s %s\n", name, why.c_str(), XGBGetLastError());
    ++g_fail;
  }
}

static std::string Ptr(const void* p) {
  return std::to_string(static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p)));
}
static std::string Inf(const void* p, const char* t, size_t r, size_t c = 0) {
  std::string s = "{\"data\":[" + Ptr(p) + ",true],\"shape\":[" + std::to_string(r);
  if (c) s += "," + std::to_string(c);
  return s + "],\"typestr\":\"" + t + "\",\"version\":3}";
}
static const char* kPred =
    "{\"type\":0,\"training\":false,\"iteration_begin\":0,\"iteration_end\":0,"
    "\"strict_shape\":false}";

static DMatrixHandle Load(const std::string& root, const char* rel, const char* fmt) {
  std::string cfg = "{\"uri\":\"" + root + "/" + rel + "?format=" + fmt + "\",\"silent\":1}";
  DMatrixHandle d = nullptr;
  if (XGDMatrixCreateFromURI(cfg.c_str(), &d) != 0) return nullptr;
  return d;
}

int main(int argc, char** argv) {
  std::string root = argc > 1 ? argv[1] : ".";
  XGBSetGlobalConfig("{\"verbosity\":0}");

  // 1. libsvm parsing: agaricus has 6513 rows x 127 columns (feature ids 1..126) and 143286 entries.
  DMatrixHandle tr = Load(root, "demo/data/agaricus.txt.train", "libsvm");
  DMatrixHandle te = Load(root, "demo/data/agaricus.txt.test", "libsvm");
  bst_ulong rows = 0, cols = 0, nnz = 0;
  if (tr) {
    XGDMatrixNumRow(tr, &rows);
    XGDMatrixNumCol(tr, &cols);
    XGDMatrixNumNonMissing(tr, &nnz);
  }
  Report("libsvm_shape", tr && te && rows == 6513 && cols == 127 && nnz == 143286,
         "rows=" + std::to_string(rows) + " cols=" + std::to_string(cols) +
             " nnz=" + std::to_string(nnz));
  bst_ulong llen = 0;
  const float* lab = nullptr;
  float lsum = 0;
  if (tr && XGDMatrixGetFloatInfo(tr, "label", &llen, &lab) == 0)
    for (bst_ulong i = 0; i < llen; ++i) lsum += lab[i];
  Report("libsvm_labels", llen == 6513 && lsum == 3140.f, "sum=" + std::to_string(lsum));

  // 2. Training: two depth-2 hist rounds reach < 5% error on agaricus.test.
  BoosterHandle b = nullptr;
  std::string eval;
  if (tr && te && XGBoosterCreate(&tr, 1, &b) == 0) {
    XGBoosterSetParam(b, "nthread", "1");
    XGBoosterSetParam(b, "tree_method", "hist");
    XGBoosterSetParam(b, "objective", "binary:logistic");
    XGBoosterSetParam(b, "eval_metric", "error");
    XGBoosterSetParam(b, "max_depth", "2");
    XGBoosterSetParam(b, "eta", "1");
    bool ok = XGBoosterUpdateOneIter(b, 0, tr) == 0 && XGBoosterUpdateOneIter(b, 1, tr) == 0;
    const char* names[] = {"test"};
    const char* res = nullptr;
    if (ok && XGBoosterEvalOneIter(b, 2, &te, names, 1, &res) == 0) eval = res;
  }
  double err = 1;
  size_t at = eval.find("test-error:");
  if (at != std::string::npos) err = atof(eval.c_str() + at + 11);
  Report("train_eval", b && err < 0.05, "eval='" + eval + "'");

  // 3. Prediction values are probabilities and match after a JSON and a UBJSON round trip.
  std::vector<float> p0;
  if (b) {
    bst_ulong const* shape;
    bst_ulong dim;
    const float* out;
    if (XGBoosterPredictFromDMatrix(b, te, kPred, &shape, &dim, &out) == 0) p0.assign(out, out + shape[0]);
  }
  bool prob = p0.size() == 1611;
  for (float v : p0) prob = prob && v > 0.f && v < 1.f;
  Report("predict_probabilities", prob, "n=" + std::to_string(p0.size()));
  for (const char* fmt : {"json", "ubj"}) {
    bool same = false;
    std::string name = std::string("roundtrip_") + fmt;
    std::string cfg = std::string("{\"format\":\"") + fmt + "\"}";
    bst_ulong len;
    const char* buf;
    if (b && XGBoosterSaveModelToBuffer(b, cfg.c_str(), &len, &buf) == 0) {
      std::string copy(buf, len);
      BoosterHandle r;
      XGBoosterCreate(nullptr, 0, &r);
      bst_ulong const* shape;
      bst_ulong dim;
      const float* out;
      if (XGBoosterLoadModelFromBuffer(r, copy.data(), copy.size()) == 0 &&
          XGBoosterPredictFromDMatrix(r, te, kPred, &shape, &dim, &out) == 0 && shape[0] == p0.size()) {
        same = !p0.empty();
        for (size_t i = 0; i < p0.size(); ++i) same = same && out[i] == p0[i];
      }
      XGBoosterFree(r);
    }
    Report(name.c_str(), same);
  }

  // 4. Model dump: two trees, the first splits on feature 29 (odor=none) at the root.
  {
    bst_ulong n = 0;
    const char** arr = nullptr;
    bool ok = b && XGBoosterDumpModelEx(b, "", 0, "text", &n, &arr) == 0 && n == 2 &&
              strncmp(arr[0], "0:[f29<", 7) == 0;
    Report("dump_text", ok, n ? std::string("tree0=") + std::string(arr[0]).substr(0, 20) : "");
  }

  // 5. Categorical training: label is 1 exactly for category 2; one round with one-hot splits
  //    must separate it.
  {
    std::vector<float> x(40), y(40);
    for (int i = 0; i < 40; ++i) {
      x[i] = static_cast<float>(i % 4);
      y[i] = (i % 4 == 2) ? 1.f : 0.f;
    }
    std::string inf = Inf(x.data(), "<f4", 40, 1);
    DMatrixHandle d;
    bool ok = XGDMatrixCreateFromDense(inf.c_str(), "{\"missing\":NaN}", &d) == 0;
    std::vector<float> pred;
    if (ok) {
      XGDMatrixSetFloatInfo(d, "label", y.data(), 40);
      const char* types[] = {"c"};
      XGDMatrixSetStrFeatureInfo(d, "feature_type", types, 1);
      BoosterHandle cb;
      XGBoosterCreate(&d, 1, &cb);
      XGBoosterSetParam(cb, "nthread", "1");
      XGBoosterSetParam(cb, "tree_method", "hist");
      XGBoosterSetParam(cb, "max_cat_to_onehot", "8");
      XGBoosterSetParam(cb, "eta", "1");
      XGBoosterSetParam(cb, "base_score", "0.5");
      XGBoosterSetParam(cb, "lambda", "0");
      XGBoosterSetParam(cb, "min_child_weight", "0");
      bst_ulong const* shape;
      bst_ulong dim;
      const float* out;
      if (XGBoosterUpdateOneIter(cb, 0, d) == 0 &&
          XGBoosterPredictFromDMatrix(cb, d, kPred, &shape, &dim, &out) == 0)
        pred.assign(out, out + 40);
      XGBoosterFree(cb);
      XGDMatrixFree(d);
    }
    bool sep = pred.size() == 40;
    for (int i = 0; i < 40 && sep; ++i) sep = std::fabs(pred[i] - y[i]) < 1e-3f;
    Report("categorical_split", sep, pred.empty() ? "no prediction" : "p[2]=" + std::to_string(pred[2]));
  }

  // 6. Columnar string categories: the exported Arrow categories carry the dictionary.
  {
    int32_t offsets[] = {0, 3, 8};
    const char values[] = "redgreen";
    int8_t codes[] = {0, 1, 1, 0};
    std::string js = "[[{\"offsets\":" + Inf(offsets, "<i4", 3) + ",\"values\":" +
                     Inf(values, "|u1", 8) + "}," + Inf(codes, "<i1", 4) + "]]";
    DMatrixHandle d;
    std::string exported;
    bst_ulong r = 0;
    if (XGDMatrixCreateFromColumnar(js.c_str(), "{\"missing\":NaN}", &d) == 0) {
      XGDMatrixNumRow(d, &r);
      CategoriesHandle c;
      const char* e;
      if (XGDMatrixGetCategoriesExportToArrow(d, nullptr, &c, &e) == 0) {
        exported = e ? e : "";
        XGBCategoriesFree(c);
      }
      XGDMatrixFree(d);
    }
    Report("columnar_categories", r == 4 && !exported.empty(), "rows=" + std::to_string(r) + " export=" + exported);
  }

  if (b) XGBoosterFree(b);
  if (tr) XGDMatrixFree(tr);
  if (te) XGDMatrixFree(te);
  printf("SELFTEST_DONE failures=%d\n", g_fail);
  return g_fail ? 1 : 0;
}
