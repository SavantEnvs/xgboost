// Columnar (Arrow-style) ingestion with string categories: XGDMatrixCreateFromColumnar, the
// category getters (DMatrix and Booster, plain and Arrow export, including the empty container),
// training, then XGBoosterPredictFromColumnar on a second frame whose category dictionary differs,
// which forces a recode. All buffers are harness-owned and consistent (offsets monotonic, codes
// in [-1, ncats) as the Arrow/pandas dictionary contract requires); the fuzzer controls the
// category names (arbitrary bytes, not necessarily UTF-8), codes, numeric values and layout.
#include <fuzzer/FuzzedDataProvider.h>

#include <memory>

#include "common.h"

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  fz::InitQuiet();
  return 0;
}

namespace {

struct Column {
  bool cat = false;
  std::vector<float> num;
  std::vector<int32_t> offsets;
  std::vector<uint8_t> values;
  int width = 4;  // bytes per code
  std::vector<uint8_t> codes;
};

struct Frame {
  std::vector<Column> cols;
  std::string json;
};

void BuildFrame(FuzzedDataProvider& p, Frame& f, const std::vector<bool>& kinds, size_t rows) {
  f.cols.resize(kinds.size());
  f.json = "[";
  for (size_t i = 0; i < kinds.size(); ++i) {
    Column& c = f.cols[i];
    c.cat = kinds[i];
    if (i) f.json += ",";
    if (!c.cat) {
      c.num.resize(rows);
      for (auto& v : c.num) {
        uint32_t bits = p.ConsumeIntegral<uint32_t>();
        memcpy(&v, &bits, sizeof v);
      }
      f.json += fz::ArrayInf(c.num.data(), "<f4", rows);
      continue;
    }
    const size_t ncats = p.ConsumeIntegralInRange<size_t>(0, 8);
    c.offsets.push_back(0);
    for (size_t k = 0; k < ncats; ++k) {
      std::string s = p.ConsumeRandomLengthString(8);
      c.values.insert(c.values.end(), s.begin(), s.end());
      c.offsets.push_back(static_cast<int32_t>(c.values.size()));
    }
    if (c.values.empty()) c.values.push_back(0);  // keep a valid pointer; shape says how many
    static const int kWidths[] = {1, 2, 4, 8};
    c.width = kWidths[p.ConsumeIntegralInRange<int>(0, 3)];
    c.codes.resize(rows * c.width);
    for (size_t r = 0; r < rows; ++r) {
      int64_t code = ncats ? p.ConsumeIntegralInRange<int64_t>(-1, ncats - 1) : -1;
      // Little-endian store at the declared width.
      for (int b = 0; b < c.width; ++b) c.codes[r * c.width + b] = (code >> (8 * b)) & 0xff;
    }
    static const char* kTypes[] = {"<i1", "", "<i2", "", "<i4", "", "", "", "<i8"};
    f.json += "[{\"offsets\":" + fz::ArrayInf(c.offsets.data(), "<i4", c.offsets.size()) +
              ",\"values\":" + fz::ArrayInf(c.values.data(), "|u1", c.offsets.back()) + "}," +
              fz::ArrayInf(c.codes.data(), kTypes[c.width], rows) + "]";
  }
  f.json += "]";
}

void Cats(DMatrixHandle d) {
  CategoriesHandle c;
  if (XGDMatrixGetCategories(d, nullptr, &c) == 0) XGBCategoriesFree(c);
  const char* exp;
  if (XGDMatrixGetCategoriesExportToArrow(d, nullptr, &c, &exp) == 0) XGBCategoriesFree(c);
}

void Cats(BoosterHandle b, bool) {
  CategoriesHandle c;
  if (XGBoosterGetCategories(b, nullptr, &c) == 0) XGBCategoriesFree(c);
  const char* exp;
  if (XGBoosterGetCategoriesExportToArrow(b, nullptr, &c, &exp) == 0) XGBCategoriesFree(c);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fz::ResetGlobal();
  FuzzedDataProvider p(data, size);
  const size_t ncols = p.ConsumeIntegralInRange<size_t>(1, 3);
  const size_t rows = p.ConsumeIntegralInRange<size_t>(1, 16);
  std::vector<bool> kinds(ncols);
  for (size_t i = 0; i < ncols; ++i) kinds[i] = p.ConsumeBool();
  const char* method = p.ConsumeBool() ? "hist" : "approx";
  const std::string onehot = std::to_string(p.ConsumeIntegralInRange<int>(0, 8));

  Frame train;
  BuildFrame(p, train, kinds, rows);
  std::vector<float> label(rows);
  for (auto& l : label) l = static_cast<float>(p.ConsumeIntegralInRange<int>(0, 3));

  DMatrixHandle d;
  if (XGDMatrixCreateFromColumnar(train.json.c_str(), "{\"missing\":NaN,\"nthread\":1}", &d) != 0)
    return 0;
  std::vector<const char*> types(ncols);
  for (size_t i = 0; i < ncols; ++i) types[i] = kinds[i] ? "c" : "q";
  XGDMatrixSetStrFeatureInfo(d, "feature_type", types.data(), ncols);
  XGDMatrixSetFloatInfo(d, "label", label.data(), rows);
  Cats(d);

  BoosterHandle b;
  if (XGBoosterCreate(&d, 1, &b) == 0) {
    XGBoosterSetParam(b, "nthread", "1");
    XGBoosterSetParam(b, "tree_method", method);
    XGBoosterSetParam(b, "max_depth", "3");
    XGBoosterSetParam(b, "max_cat_to_onehot", onehot.c_str());
    if (XGBoosterUpdateOneIter(b, 0, d) == 0) {
      Cats(b, true);
      // A second frame with the same schema but its own dictionaries: inplace prediction has to
      // recode its categories to the ones the model was trained with.
      const size_t rows2 = p.ConsumeIntegralInRange<size_t>(1, 16);
      Frame test;
      BuildFrame(p, test, kinds, rows2);
      bst_ulong const* shape;
      bst_ulong dim;
      float const* out;
      XGBoosterPredictFromColumnar(b, test.json.c_str(), fz::kPredictCfg, nullptr, &shape, &dim,
                                   &out);
      XGBoosterPredictFromDMatrix(b, d, fz::kPredictCfg, &shape, &dim, &out);
      bst_ulong len;
      const char* buf;
      const char* fmt = p.ConsumeBool() ? "{\"format\":\"json\"}" : "{\"format\":\"ubj\"}";
      if (XGBoosterSaveModelToBuffer(b, fmt, &len, &buf) == 0) {
        std::string copy(buf, len);
        BoosterHandle r;
        if (XGBoosterCreate(nullptr, 0, &r) == 0) {
          if (XGBoosterLoadModelFromBuffer(r, copy.data(), copy.size()) == 0) {
            XGBoosterSetParam(r, "nthread", "1");
            Cats(r, true);
            XGBoosterPredictFromColumnar(r, test.json.c_str(), fz::kPredictCfg, nullptr, &shape,
                                         &dim, &out);
          }
          XGBoosterFree(r);
        }
      }
    }
    XGBoosterFree(b);
  }
  XGDMatrixFree(d);
  return 0;
}
