#!/usr/bin/env bash
set -euo pipefail

echo "==> formatting check"
cargo fmt --check

echo "==> clippy"
cargo clippy --all-targets --all-features -- -D warnings

echo "==> tests"
cargo test --all-targets

echo "==> release build"
cargo build --release

echo
echo "All checks passed."
