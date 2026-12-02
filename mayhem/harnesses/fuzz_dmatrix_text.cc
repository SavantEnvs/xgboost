// Text data files: XGDMatrixCreateFromURI with ?format=libsvm|csv|libfm (dmlc-core text parsers,
// FileAdapter, SimpleDMatrix). The first input byte picks the format; the rest is the file.
#include "dmatrix_common.h"

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  fz::InitQuiet();
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fz::ResetGlobal();
  if (size < 1) return -1;
  static const char* kFormats[] = {"libsvm", "csv", "libfm"};
  const char* fmt = kFormats[data[0] % 3];
  fz::TempFile tf(data + 1, size - 1, ".txt");
  std::string uri = tf.path + "?format=" + fmt;
  if (data[0] % 3 == 1 && (data[0] & 0x80)) uri += "&label_column=0";
  std::string cfg = "{\"uri\":\"" + uri + "\",\"silent\":1,\"nthread\":1}";
  DMatrixHandle d;
  if (XGDMatrixCreateFromURI(cfg.c_str(), &d) == 0) {
    fz::ExerciseDMatrix(d);
    XGDMatrixFree(d);
  }
  return 0;
}
