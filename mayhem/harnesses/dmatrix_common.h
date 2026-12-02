#pragma once
#include "common.h"

namespace fz {

// Read back everything a loaded DMatrix exposes, then train one shallow round on it.
inline void ExerciseDMatrix(DMatrixHandle d) {
  bst_ulong rows = 0, cols = 0, nnz = 0;
  XGDMatrixNumRow(d, &rows);
  XGDMatrixNumCol(d, &cols);
  if (XGDMatrixNumNonMissing(d, &nnz) == 0 && rows < (1u << 20) && nnz < (1u << 22)) {
    std::vector<bst_ulong> indptr(rows + 1);
    std::vector<unsigned> idx(nnz);
    std::vector<float> val(nnz);
    XGDMatrixGetDataAsCSR(d, "{}", indptr.data(), idx.data(), val.data());
  }
  bst_ulong len;
  const float* f;
  XGDMatrixGetFloatInfo(d, "label", &len, &f);
  XGDMatrixGetFloatInfo(d, "weight", &len, &f);
  const unsigned* u;
  XGDMatrixGetUIntInfo(d, "group_ptr", &len, &u);
  CategoriesHandle c;
  if (XGDMatrixGetCategories(d, nullptr, &c) == 0) XGBCategoriesFree(c);
  const char* exp;
  if (XGDMatrixGetCategoriesExportToArrow(d, nullptr, &c, &exp) == 0) XGBCategoriesFree(c);
  if (rows > 0) {
    int sel[2] = {0, static_cast<int>(rows - 1)};
    DMatrixHandle s;
    if (XGDMatrixSliceDMatrix(d, sel, 2, &s) == 0) XGDMatrixFree(s);
  }
  if (rows == 0 || rows > 4096 || cols > 1024) return;
  BoosterHandle b;
  if (XGBoosterCreate(&d, 1, &b) != 0) return;
  XGBoosterSetParam(b, "nthread", "1");
  XGBoosterSetParam(b, "max_depth", "2");
  XGBoosterSetParam(b, "tree_method", "hist");
  if (XGBoosterUpdateOneIter(b, 0, d) == 0) {
    const char* names[] = {"train"};
    const char* res;
    XGBoosterEvalOneIter(b, 1, &d, names, 1, &res);
    bst_ulong const* shape;
    bst_ulong dim;
    float const* out;
    XGBoosterPredictFromDMatrix(b, d, kPredictCfg, &shape, &dim, &out);
  }
  XGBoosterFree(b);
}

}  // namespace fz
