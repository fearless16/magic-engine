use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static MODEL_ID: AtomicU64 = AtomicU64::new(0);

fn temp_model_path() -> PathBuf {
    let id = MODEL_ID.fetch_add(1, Ordering::Relaxed);

    std::env::temp_dir().join(format!(
        "magic-engine-integration-{}-{id}.mge",
        std::process::id(),
    ))
}

fn run_engine(ram_cache_bytes: Option<&str>, placement: Option<&str>) -> Output {
    let exe = env!("CARGO_BIN_EXE_magic-engine");

    let model_path = temp_model_path();

    let mut command = Command::new(exe);

    command.env("MAGIC_MODEL_PATH", &model_path);

    match ram_cache_bytes {
        Some(value) => {
            command.env("MAGIC_RAM_CACHE_BYTES", value);
        }

        None => {
            command.env_remove("MAGIC_RAM_CACHE_BYTES");
        }
    }

    match placement {
        Some(value) => {
            command.env("MAGIC_PLACEMENT", value);
        }

        None => {
            command.env_remove("MAGIC_PLACEMENT");
        }
    }

    let output = command.output().expect("failed to execute magic-engine");

    if model_path.exists() {
        fs::remove_file(&model_path).expect("failed to remove temporary model");
    }

    output
}

fn assert_success(output: &Output) {
    assert!(
        output.status.success(),
        "magic-engine exited with failure\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout,),
        String::from_utf8_lossy(&output.stderr,),
    );
}

#[test]
fn binary_loads_model_and_generates() {
    let output = run_engine(None, None);

    assert_success(&output);

    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(stdout.contains("placement policy: lru"));

    assert!(stdout.contains("generated tokens: [0, 2, 1, 0, 2]"));

    /*
    Resident working set is still 136 B,
    so the full cache reads every encoded
    tensor once.

    Seven 2x2 Q8 matrices:
    7 * 8 = 56 B

    Q8 lm_head:
    10 B

    total = 66 B
    */
    assert!(stdout.contains("disk reads: 8"));

    assert!(
        stdout.contains("disk bytes read: 66"),
        "unexpected disk traffic:\n{stdout}"
    );

    assert!(stdout.contains("cache hits: 24"));

    assert!(stdout.contains("cache misses: 8"));
}

#[test]
fn pinned_placement_beats_lru_thrashing() {
    let output = run_engine(Some("64"), Some("pinned-attention"));

    assert_success(&output);

    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(stdout.contains("placement policy: pinned-attention"));

    assert!(stdout.contains("generated tokens: [0, 2, 1, 0, 2]"));

    /*
    Four attention matrices are pinned.

    Their RAM cost:
    4 * 16 = 64 B

    Remaining disk-backed weights per token:

    gate = 8
    up   = 8
    down = 8
    head = 10

    = 34 B/token

    4 tokens = 136 B.
    */
    assert!(
        stdout.contains("disk reads: 16"),
        "unexpected disk reads:\n{stdout}"
    );

    assert!(
        stdout.contains("disk bytes read: 136"),
        "unexpected disk bytes:\n{stdout}"
    );
}

#[test]
fn automatic_placement_uses_quantized_storage_cost() {
    let output = run_engine(Some("64"), Some("auto"));

    assert_success(&output);

    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(stdout.contains("placement policy: auto"));

    /*
    Zero-cache calibration:

    one token =
    7 * 8 B matrices
    +
    10 B lm_head
    =
    66 B

    4 tokens = 264 B.
    */
    assert!(stdout.contains("calibration disk reads: 32"));

    assert!(
        stdout.contains("calibration disk bytes read: 264"),
        "unexpected calibration traffic:\n{stdout}"
    );

    /*
    Logical decoded RAM working set remains
    unchanged by storage quantization.
    */
    assert!(stdout.contains("observed lru bytes required: 136"));

    assert!(stdout.contains("placement budget: 64 bytes"));

    assert!(stdout.contains("placement used: 64 bytes"));

    assert!(stdout.contains("placement pinned tensors: 4"));

    assert!(stdout.contains("baseline total disk bytes: 264"));

    /*
    Four pinned Q8 attention matrices:

    4 * 8 B encoded preload = 32 B.
    */
    assert!(stdout.contains("predicted preload disk bytes: 32"));

    /*
    Remaining 34 encoded bytes per token:

    34 * 4 = 136 B.
    */
    assert!(stdout.contains("predicted inference disk bytes: 136"));

    assert!(stdout.contains("predicted total disk bytes: 168"));

    assert!(stdout.contains("predicted total disk reads: 20"));

    assert!(stdout.contains("predicted saved disk bytes: 96"));

    assert!(stdout.contains("generated tokens: [0, 2, 1, 0, 2]"));

    /*
    Runtime counters exclude pinned preload,
    exactly as before.
    */
    assert!(
        stdout.contains("disk reads: 16"),
        "unexpected final disk reads:\n{stdout}"
    );

    assert!(
        stdout.contains("disk bytes read: 136"),
        "unexpected final disk bytes:\n{stdout}"
    );

    assert!(stdout.contains("cache misses: 16"));

    assert!(stdout.contains("cache bypasses: 16"));
}
