// Full booster snapshot: XGBoosterUnserializeFromBuffer (Learner::Load: model + internal
// configuration of every gbm/updater/objective). On success the config is re-emitted, the snapshot
// re-serialized, and the booster inspected.
#include "common.h"

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  fz::InitQuiet();
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fz::ResetGlobal();
  BoosterHandle b;
  if (XGBoosterCreate(nullptr, 0, &b) != 0) return 0;
  if (XGBoosterUnserializeFromBuffer(b, data, size) == 0) {
    XGBoosterSetParam(b, "nthread", "1");
    bst_ulong len;
    const char* cfg;
    XGBoosterSaveJsonConfig(b, &len, &cfg);
    const char* buf;
    XGBoosterSerializeToBuffer(b, &len, &buf);
    fz::Inspect(b);
  }
  XGBoosterFree(b);
  return 0;
}
