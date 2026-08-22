#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(
    cd "$(dirname "${BASH_SOURCE[0]}")/.." &&
    pwd
)"

cd "$ROOT_DIR"

echo "magic-engine RAM sweep"
echo "======================"
echo

echo "building..."
cargo build --quiet

if [[ -x "target/debug/magic-engine.exe" ]]; then
    BIN="target/debug/magic-engine.exe"
elif [[ -x "target/debug/magic-engine" ]]; then
    BIN="target/debug/magic-engine"
else
    echo "error: magic-engine binary not found" >&2
    exit 1
fi

#
# Current observed disk-backed decoded working set
# is 136 bytes.
#
# Sweep below, around, and exactly at that boundary.
#
BUDGETS=(
    0
    8
    16
    24
    32
    48
    64
    80
    96
    112
    120
    128
    136
)

printf "%-8s %-7s %-10s %-7s %-7s %-10s %-9s\n" \
    "RAM" \
    "READS" \
    "DISK_BYTES" \
    "HITS" \
    "MISSES" \
    "EVICTIONS" \
    "BYPASSES"

printf "%-8s %-7s %-10s %-7s %-7s %-10s %-9s\n" \
    "--------" \
    "-------" \
    "----------" \
    "-------" \
    "-------" \
    "----------" \
    "---------"

for budget in "${BUDGETS[@]}"; do
    output="$(
        MAGIC_RAM_CACHE_BYTES="$budget" \
        MAGIC_PLACEMENT="lru" \
        "$BIN"
    )"

    disk_reads="$(
        printf '%s\n' "$output" |
        sed -n 's/^disk reads: //p' |
        head -n 1
    )"

    disk_bytes="$(
        printf '%s\n' "$output" |
        sed -n 's/^disk bytes read: //p' |
        head -n 1
    )"

    cache_hits="$(
        printf '%s\n' "$output" |
        sed -n 's/^cache hits: //p' |
        head -n 1
    )"

    cache_misses="$(
        printf '%s\n' "$output" |
        sed -n 's/^cache misses: //p' |
        head -n 1
    )"

    cache_evictions="$(
        printf '%s\n' "$output" |
        sed -n 's/^cache evictions: //p' |
        head -n 1
    )"

    cache_bypasses="$(
        printf '%s\n' "$output" |
        sed -n 's/^cache bypasses: //p' |
        head -n 1
    )"

    generated_tokens="$(
        printf '%s\n' "$output" |
        sed -n 's/^generated tokens: //p' |
        head -n 1
    )"

    if [[ -z "$disk_reads" ]] ||
       [[ -z "$disk_bytes" ]] ||
       [[ -z "$cache_hits" ]] ||
       [[ -z "$cache_misses" ]] ||
       [[ -z "$cache_evictions" ]] ||
       [[ -z "$cache_bypasses" ]]; then
        echo
        echo "error: failed to parse runtime metrics for RAM=$budget" >&2
        echo >&2
        printf '%s\n' "$output" >&2
        exit 1
    fi

    if [[ "$generated_tokens" != "[0, 2, 1, 0, 2]" ]]; then
        echo
        echo "error: generation changed at RAM=$budget" >&2
        echo "got: $generated_tokens" >&2
        exit 1
    fi

    printf "%-8s %-7s %-10s %-7s %-7s %-10s %-9s\n" \
        "$budget" \
        "$disk_reads" \
        "$disk_bytes" \
        "$cache_hits" \
        "$cache_misses" \
        "$cache_evictions" \
        "$cache_bypasses"
done

echo
echo "requirements from current traced workload"
echo "========================================="
echo "stable encoded bytes / token : 90"
echo "variable encoded bytes / token: 8"
echo "total required bytes / token  : 98"
echo
echo "full decoded disk-backed working-set boundary: 136 bytes"