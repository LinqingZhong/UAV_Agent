#!/bin/bash
# Copy the extra test cases of this repository (ambiguous relative descriptions) into the benchmark.
source "$(dirname "$0")/env.sh"
cp -v "$REPO"/cases/*.json "$BENCH/benchmark/cases/"
