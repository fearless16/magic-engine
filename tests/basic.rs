use std::process::Command;

#[test]
fn binary_loads_model_and_generates() {
    let exe = env!("CARGO_BIN_EXE_magic-engine");

    let output = Command::new(exe)
        .output()
        .expect("failed to execute magic-engine");

    assert!(output.status.success(), "magic-engine exited with failure");

    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(stdout.contains("magic-engine"), "missing engine header");

    assert!(
        stdout.contains("model file :"),
        "model file was not inspected"
    );

    assert!(stdout.contains("model loaded"), "model was not loaded");

    assert!(
        stdout.contains("generated tokens: [0, 2, 1, 0, 2]"),
        "disk-loaded model generated unexpected tokens"
    );

    assert!(
        stdout.contains("layer 0 cache entries: 4"),
        "wrong kv cache length"
    );

    assert!(
        stdout.contains("tensor accesses: 48"),
        "wrong tensor access count"
    );

    assert!(
        stdout.contains("total bytes touched: 672"),
        "wrong bytes touched"
    );

    assert!(stdout.contains("trace summary"), "missing trace summary");
}
