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

    assert!(stdout.contains("placement policy: pinned-attention"));

    assert!(stdout.contains("generated tokens: [0, 2, 1, 0, 2]"));

    assert!(
        stdout.contains("disk reads: 16"),
        "unexpected disk reads:\n{stdout}"
    );

    assert!(
        stdout.contains("disk bytes read: 288"),
        "unexpected disk bytes:\n{stdout}"
    );
}

#[test]
fn automatic_placement_uses_simulated_total_storage_cost() {
    let exe = env!("CARGO_BIN_EXE_magic-engine");

    let output = Command::new(exe)
        .env("MAGIC_RAM_CACHE_BYTES", "64")
        .env("MAGIC_PLACEMENT", "auto")
        .output()
        .expect("failed to execute magic-engine");

    assert!(output.status.success(), "magic-engine exited with failure");

    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(stdout.contains("placement policy: auto"));

    assert!(stdout.contains("calibration disk reads: 32"));

    assert!(stdout.contains("calibration disk bytes read: 544"));

    assert!(stdout.contains("observed lru bytes required: 136"));

    assert!(stdout.contains("placement budget: 64 bytes"));

    assert!(stdout.contains("placement used: 64 bytes"));

    assert!(stdout.contains("placement pinned tensors: 4"));

    assert!(stdout.contains("baseline total disk bytes: 544"));

    assert!(stdout.contains("predicted preload disk bytes: 64"));

    assert!(stdout.contains("predicted inference disk bytes: 288"));

    assert!(stdout.contains("predicted total disk bytes: 352"));

    assert!(stdout.contains("predicted total disk reads: 20"));

    assert!(stdout.contains("predicted saved disk bytes: 192"));

    assert!(stdout.contains("generated tokens: [0, 2, 1, 0, 2]"));

    /*
    Runtime I/O counters are intentionally
    inference-only. The simulator separately
    accounts for the 64-byte preload.
    */
    assert!(
        stdout.contains("disk reads: 16"),
        "unexpected final disk reads:\n{stdout}"
    );

    assert!(
        stdout.contains("disk bytes read: 288"),
        "unexpected final disk bytes:\n{stdout}"
    );

    assert!(stdout.contains("cache misses: 16"));

    assert!(stdout.contains("cache bypasses: 16"));
}
