#!/usr/bin/env bash

set -euo pipefail
cargo fmt

cargo fmt --all -- --check

cargo clippy \
  --all-targets \
  --all-features \
  -- \
  -D warnings

cargo test

cargo run --bin magic-engine