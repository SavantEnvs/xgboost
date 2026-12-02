// Binary DMatrix files (the XGDMatrixSaveBinary format): XGDMatrixCreateFromURI without a format
// routes to the binary loader (MetaInfo::LoadBinary, SparsePage raw read, categories).
#include "dmatrix_common.h"

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  fz::InitQuiet();
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fz::ResetGlobal();
  fz::TempFile tf(data, size, ".buffer");
  std::string cfg = "{\"uri\":\"" + tf.path + "\",\"silent\":1,\"nthread\":1}";
  DMatrixHandle d;
  if (XGDMatrixCreateFromURI(cfg.c_str(), &d) == 0) {
    fz::ExerciseDMatrix(d);
    XGDMatrixFree(d);
  }
  return 0;
}
