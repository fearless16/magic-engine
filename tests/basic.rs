use std::process::Command;

#[test]
fn binary_runs() {
    let exe = env!("CARGO_BIN_EXE_magic-engine");

    let output = Command::new(exe)
        .output()
        .expect("failed to execute magic-engine");

    assert!(output.status.success(), "magic-engine exited with failure");

    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(stdout.contains("magic-engine"), "missing engine header");

    assert!(stdout.contains("start token: 0"), "missing start token");

    assert!(
        stdout.contains("max new tokens: 4"),
        "missing generation length"
    );

    assert!(
        stdout.contains("generated tokens:"),
        "missing generated tokens"
    );

    assert!(
        stdout.contains("layer 0 cache entries: 4"),
        "wrong kv cache length"
    );

    assert!(
        stdout.contains("tensor accesses:"),
        "missing trace access count"
    );

    assert!(
        stdout.contains("total bytes touched:"),
        "missing trace byte count"
    );

    assert!(stdout.contains("trace summary"), "missing trace summary");
}
