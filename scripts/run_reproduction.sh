#!/usr/bin/env sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
BUILD="$ROOT/build-research"
RESULTS="$ROOT/reproduction-results"
mkdir -p "$RESULTS"
cmake -S "$ROOT" -B "$BUILD" -DTATARUS_BUILD_CORTEX=OFF -DTATARUS_BUILD_SHARED=OFF -DTATARUS_BUILD_EXAMPLES=OFF -DTATARUS_BUILD_TESTS=ON
cmake --build "$BUILD" --config Release --parallel
"$BUILD/tatarus_nervus_tests" 2>&1 | tee "$RESULTS/tatarus_nervus_tests.log"
"$BUILD/tatarus_social_appraisal_tests" 2>&1 | tee "$RESULTS/tatarus_social_appraisal_tests.log"
sha256sum "$RESULTS"/*.log > "$RESULTS/SHA256SUMS.txt"
