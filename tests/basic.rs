use std::process::Command;

#[test]
fn binary_loads_model_and_generates() {
    let exe = env!("CARGO_BIN_EXE_magic-engine");

    let output = Command::new(exe)
        .env_remove("MAGIC_RAM_CACHE_BYTES")
        .env_remove("MAGIC_PLACEMENT")
        .output()
        .expect("failed to execute magic-engine");

    assert!(output.status.success(), "magic-engine exited with failure");

    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(stdout.contains("ram cache budget: 136 bytes"));

    assert!(stdout.contains("placement policy: lru"));

    assert!(stdout.contains("generated tokens: [0, 2, 1, 0, 2]"));

    assert!(stdout.contains("disk reads: 8"));

    assert!(stdout.contains("disk bytes read: 136"));

    assert!(stdout.contains("cache hits: 24"));

    assert!(stdout.contains("cache misses: 8"));
}

#[test]
fn pinned_placement_beats_lru_thrashing() {
    let exe = env!("CARGO_BIN_EXE_magic-engine");

    let output = Command::new(exe)
        .env("MAGIC_RAM_CACHE_BYTES", "64")
        .env("MAGIC_PLACEMENT", "pinned-attention")
        .output()
        .expect("failed to execute magic-engine");

    assert!(output.status.success(), "magic-engine exited with failure");

    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(stdout.contains("ram cache budget: 64 bytes"));

    assert!(stdout.contains("placement policy: pinned-attention"));

    assert!(stdout.contains("generated tokens: [0, 2, 1, 0, 2]"));

    assert!(stdout.contains("tensor accesses: 48"));

    assert!(stdout.contains("total bytes touched: 672"));

    assert!(
        stdout.contains("disk reads: 16"),
        "unexpected disk reads:\n{stdout}"
    );

    assert!(
        stdout.contains("disk bytes read: 288"),
        "unexpected disk bytes:\n{stdout}"
    );

    assert!(stdout.contains("cache hits: 0"));

    assert!(stdout.contains("cache misses: 16"));

    assert!(stdout.contains("cache inserts: 0"));

    assert!(stdout.contains("cache evictions: 0"));

    assert!(stdout.contains("cache bypasses: 16"));
}
