// Booster configuration from untrusted strings: name/value pairs through XGBoosterSetParam and a
// JSON document through XGBoosterLoadJsonConfig, then one training step, evaluation and
// XGBoosterSaveJsonConfig on a fixed 32x4 dense DMatrix. Input layout: NUL-separated
// name\0value\0... pairs, a 0xFF byte, then the JSON config. nthread is forced to 1 after the
// fuzz parameters so the run stays single-threaded (a thread count is not a parser input).
#include "common.h"

namespace {
std::vector<float> g_x(32 * 4), g_y(32);
}

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  fz::InitQuiet();
  for (size_t i = 0; i < g_x.size(); ++i) g_x[i] = static_cast<float>((i * 37) % 11) - 3.f;
  for (size_t i = 0; i < g_y.size(); ++i) g_y[i] = static_cast<float>(i % 2);
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fz::ResetGlobal();
  const uint8_t* sep = static_cast<const uint8_t*>(memchr(data, 0xFF, size));
  size_t plen = sep ? static_cast<size_t>(sep - data) : size;
  std::string params(reinterpret_cast<const char*>(data), plen);
  std::string json = sep ? std::string(reinterpret_cast<const char*>(sep + 1), size - plen - 1) : "";

  std::string inf = fz::ArrayInf(g_x.data(), "<f4", 32, 4);
  DMatrixHandle d;
  if (XGDMatrixCreateFromDense(inf.c_str(), "{\"missing\":NaN,\"nthread\":1}", &d) != 0) return 0;
  XGDMatrixSetFloatInfo(d, "label", g_y.data(), g_y.size());
  BoosterHandle b;
  if (XGBoosterCreate(&d, 1, &b) != 0) {
    XGDMatrixFree(d);
    return 0;
  }
  size_t pos = 0;
  std::vector<std::string> parts;
  while (pos <= params.size() && !params.empty()) {
    size_t e = params.find('\0', pos);
    if (e == std::string::npos) e = params.size();
    parts.push_back(params.substr(pos, e - pos));
    pos = e + 1;
  }
  for (size_t i = 0; i + 1 < parts.size(); i += 2) XGBoosterSetParam(b, parts[i].c_str(), parts[i + 1].c_str());
  if (!json.empty()) XGBoosterLoadJsonConfig(b, json.c_str());
  XGBoosterSetParam(b, "nthread", "1");
  if (XGBoosterUpdateOneIter(b, 0, d) == 0) {
    const char* names[] = {"train"};
    const char* res;
    XGBoosterEvalOneIter(b, 1, &d, names, 1, &res);
    bst_ulong len;
    const char* cfg;
    XGBoosterSaveJsonConfig(b, &len, &cfg);
    fz::Dump(b);
  }
  XGBoosterFree(b);
  XGDMatrixFree(d);
  return 0;
}
