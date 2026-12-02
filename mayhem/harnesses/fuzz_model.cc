// Model loading: XGBoosterLoadModelFromBuffer. The library picks the decoder in
// DispatchModelType (src/c_api/c_api.cc): it skips byte 0, takes the first non-space byte after
// it, and uses the JSON reader if that byte is '"', the UBJSON reader if it is a letter, and
// rejects the buffer otherwise. Two targets share this file so each decoder gets its own corpus:
// FUZZ_UBJ selects the binary one. Each keeps only the inputs the library routes to its decoder. On success the loaded model is
// dumped, re-saved, sliced, scored and used for prediction.
#include <cctype>

#include "common.h"

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  fz::InitQuiet();
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fz::ResetGlobal();
  // Same routing as DispatchModelType: first non-space byte after data[0].
  size_t i = 1;
  while (i < size && std::isspace(data[i])) ++i;
  if (i >= size) return -1;  // no routing byte: the library rejects the buffer
#ifdef FUZZ_UBJ
  if (!std::isalpha(data[i])) return -1;  // not routed to the UBJSON reader
#else
  if (data[i] != '"') return -1;  // not routed to the JSON reader
#endif
  BoosterHandle b;
  if (XGBoosterCreate(nullptr, 0, &b) != 0) return 0;
  XGBoosterSetParam(b, "nthread", "1");
  if (XGBoosterLoadModelFromBuffer(b, data, size) == 0) {
    XGBoosterSetParam(b, "nthread", "1");
    fz::Inspect(b);
  }
  XGBoosterFree(b);
  return 0;
}
