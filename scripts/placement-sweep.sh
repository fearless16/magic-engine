#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(
    cd "$(dirname "${BASH_SOURCE[0]}")/.." &&
    pwd
)"

cd "$ROOT_DIR"

echo "magic-engine placement sweep"
echo "============================"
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

BUDGETS=(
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

POLICIES=(
    lru
    pinned-attention
    auto
)

printf "%-6s %-18s %-7s %-10s %-7s %-7s %-10s\n" \
    "RAM" \
    "POLICY" \
    "READS" \
    "DISK_BYTES" \
    "HITS" \
    "MISSES" \
    "EVICTIONS"

printf "%-6s %-18s %-7s %-10s %-7s %-7s %-10s\n" \
    "------" \
    "------------------" \
    "-------" \
    "----------" \
    "-------" \
    "-------" \
    "----------"

for budget in "${BUDGETS[@]}"; do
    for policy in "${POLICIES[@]}"; do
        output="$(
            MAGIC_RAM_CACHE_BYTES="$budget" \
            MAGIC_PLACEMENT="$policy" \
            "$BIN"
        )"

        disk_reads="$(
            printf '%s\n' "$output" |
            sed -n 's/^disk reads: //p' |
            tail -n 1
        )"

        disk_bytes="$(
            printf '%s\n' "$output" |
            sed -n 's/^disk bytes read: //p' |
            tail -n 1
        )"

        cache_hits="$(
            printf '%s\n' "$output" |
            sed -n 's/^cache hits: //p' |
            tail -n 1
        )"

        cache_misses="$(
            printf '%s\n' "$output" |
            sed -n 's/^cache misses: //p' |
            tail -n 1
        )"

        cache_evictions="$(
            printf '%s\n' "$output" |
            sed -n 's/^cache evictions: //p' |
            tail -n 1
        )"

        generated_tokens="$(
            printf '%s\n' "$output" |
            sed -n 's/^generated tokens: //p' |
            tail -n 1
        )"

        if [[ -z "$disk_reads" ]] ||
           [[ -z "$disk_bytes" ]] ||
           [[ -z "$cache_hits" ]] ||
           [[ -z "$cache_misses" ]] ||
           [[ -z "$cache_evictions" ]]; then
            echo
            echo "error: failed to parse metrics" >&2
            echo "RAM=$budget POLICY=$policy" >&2
            echo >&2
            printf '%s\n' "$output" >&2
            exit 1
        fi

        if [[ "$generated_tokens" != "[0, 2, 1, 0, 2]" ]]; then
            echo
            echo "error: generation changed" >&2
            echo "RAM=$budget POLICY=$policy" >&2
            echo "got: $generated_tokens" >&2
            exit 1
        fi

        printf "%-6s %-18s %-7s %-10s %-7s %-7s %-10s\n" \
            "$budget" \
            "$policy" \
            "$disk_reads" \
            "$disk_bytes" \
            "$cache_hits" \
            "$cache_misses" \
            "$cache_evictions"
    done

    echo
done