#!/usr/bin/env bash
# Run with the same OpenCL ICD, affinity and worker count as the normal benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."
host=$(rustc -vV | sed -n 's/^host: //p')
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target/pgo}"
mkdir -p "$CARGO_TARGET_DIR"
dir=$(mktemp -d "$CARGO_TARGET_DIR/profiles.XXXXXXXX")
dir=$(realpath "$dir")
build=(--release --target "$host" --features context-2k --locked)
bench=(cargo test "${build[@]}" stress_decode -- --ignored --nocapture)
flags=${RUSTFLAGS:-}
export RUSTFLAGS="$flags -Cprofile-generate=$dir"
"${bench[@]}"
llvm-profdata merge -o "$dir/merged.profdata" "$dir"/*.profraw
export RUSTFLAGS="$flags -Cprofile-use=$dir/merged.profdata"
cargo build "${build[@]}"
echo "PGO server: $CARGO_TARGET_DIR/$host/release/falconrs --server"
"${bench[@]}"
