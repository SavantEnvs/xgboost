#!/usr/bin/env bash
#
# mayhem/build.sh — build xgboost's fuzz harnesses (sanitized) and the C API self-test (normal flags).
# Runs in the commit image as `mayhem` in /mayhem; the base exports CC/CXX/SANITIZER_FLAGS/
# LIB_FUZZING_ENGINE/STANDALONE_FUZZ_MAIN. Needs the dmlc-core submodule (checked out by CI).
# Offline and re-runnable: no fetches, and both CMake trees are reconfigured in place.
set -euo pipefail
[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH

: "${SANITIZER_FLAGS=-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer}"
: "${DEBUG_FLAGS:=-g -gdwarf-3}"
: "${CC:=clang}" ; : "${CXX:=clang++}" ; : "${LIB_FUZZING_ENGINE:=-fsanitize=fuzzer}"
: "${STANDALONE_FUZZ_MAIN:=/opt/mayhem/StandaloneFuzzTargetMain.c}"
: "${MAYHEM_JOBS:=$(nproc)}"
: "${COVERAGE_FLAGS=}"
export CC CXX

cd "$SRC"
[ -f dmlc-core/CMakeLists.txt ] || { echo "dmlc-core submodule missing (git submodule update --init)" >&2; exit 1; }

# Coverage for the library itself: SanCov needs fuzzer-no-link on the project objects, which only
# makes sense when the fuzzing engine is libFuzzer.
COV=""
case "$LIB_FUZZING_ENGINE" in *-fsanitize=fuzzer*) COV="-fsanitize=fuzzer-no-link" ;; esac
# UBSan relaxation (one check): nonnull-attribute. xgboost's stream reader
# (src/common/io.cc PeekableInStream::Read) does memcpy(dst, nullptr, 0) whenever the input is
# empty or exhausted, so this check fires on the empty input libFuzzer runs first and every
# loader target would stop there. ASan and every other UBSan check stay on and halting.
case "$SANITIZER_FLAGS" in *undefined*) SANITIZER_FLAGS="$SANITIZER_FLAGS -fno-sanitize=nonnull-attribute" ;; esac
FUZZ_FLAGS="-O1 $SANITIZER_FLAGS $COV $DEBUG_FLAGS"

common=(-G Ninja -DBUILD_STATIC_LIB=ON -DUSE_OPENMP=OFF -DKEEP_BUILD_ARTIFACTS_IN_BINARY_DIR=ON
        -DGOOGLE_TEST=OFF -DADD_PKGCONFIG=OFF)

# 1) The sanitized + coverage-instrumented library (build/ is gitignored upstream).
cmake -S . -B build "${common[@]}" -DCMAKE_BUILD_TYPE=None \
      -DCMAKE_C_FLAGS="$FUZZ_FLAGS" -DCMAKE_CXX_FLAGS="$FUZZ_FLAGS"
cmake --build build -j"$MAYHEM_JOBS" --target xgboost
LIBS=("$(find build -name libxgboost.a | head -1)" "$(find build -name libdmlc.a | head -1)")
INC=(-I"$SRC/include" -I"$SRC/dmlc-core/include")

# 2) Harnesses: a libFuzzer binary and a run-once -standalone reproducer each.
$CXX $SANITIZER_FLAGS $DEBUG_FLAGS -c "$SRC/mayhem/lsan_off.cc" -o build/lsan_off.o
$CC $SANITIZER_FLAGS $DEBUG_FLAGS -c "$STANDALONE_FUZZ_MAIN" -o build/standalone_main.o
build_fuzzer() {  # name source [extra flags]
  local name="$1" src="$2"; shift 2
  $CXX -std=c++17 -O1 $SANITIZER_FLAGS $DEBUG_FLAGS "$@" "${INC[@]}" $LIB_FUZZING_ENGINE \
       "$SRC/mayhem/harnesses/$src" build/lsan_off.o "${LIBS[@]}" -lpthread -o "/mayhem/$name"
  $CXX -std=c++17 -O1 $SANITIZER_FLAGS $DEBUG_FLAGS "$@" "${INC[@]}" \
       "$SRC/mayhem/harnesses/$src" build/standalone_main.o build/lsan_off.o "${LIBS[@]}" -lpthread \
       -o "/mayhem/$name-standalone"
}
build_fuzzer fuzz_model_json fuzz_model.cc
build_fuzzer fuzz_model_ubj fuzz_model.cc -DFUZZ_UBJ
build_fuzzer fuzz_unserialize fuzz_unserialize.cc
build_fuzzer fuzz_dmatrix_text fuzz_dmatrix_text.cc
build_fuzzer fuzz_dmatrix_binary fuzz_dmatrix_binary.cc
build_fuzzer fuzz_train_categorical fuzz_train_categorical.cc
build_fuzzer fuzz_columnar_categories fuzz_columnar_categories.cc
build_fuzzer fuzz_config fuzz_config.cc
build_fuzzer fuzz_dump_fmap fuzz_dump_fmap.cc

# 3) The functional self-test, against a separate library built with upstream's normal Release
#    flags (build_tests/ is gitignored upstream).
cmake -S . -B build_tests "${common[@]}" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_FLAGS="$COVERAGE_FLAGS" -DCMAKE_CXX_FLAGS="$COVERAGE_FLAGS"
cmake --build build_tests -j"$MAYHEM_JOBS" --target xgboost
TLIBS=("$(find build_tests -name libxgboost.a | head -1)" "$(find build_tests -name libdmlc.a | head -1)")
$CXX -std=c++17 -O2 $COVERAGE_FLAGS "${INC[@]}" "$SRC/mayhem/selftest.cc" "${TLIBS[@]}" -lpthread \
     -o build_tests/xgb_selftest
