#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"

echo "=== Building sigma-primitives ==="
cd "$ROOT"
make clean
make all

echo ""
echo "=== Running tests ==="
./build/test_vectors

EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "ALL TESTS PASSED"
else
    echo ""
    echo "TESTS FAILED (exit code $EXIT_CODE)"
fi

exit $EXIT_CODE
