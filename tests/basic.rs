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

    assert!(stdout.contains("input:"), "missing input output");

    assert!(stdout.contains("after layer0:"), "missing layer0 output");

    assert!(stdout.contains("after relu:"), "missing relu output");

    assert!(stdout.contains("output:"), "missing final output");

    assert!(
        stdout.contains("tensor accesses: 2"),
        "wrong tensor access count"
    );

    assert!(
        stdout.contains("total bytes touched: 32"),
        "wrong total bytes touched"
    );

    assert!(stdout.contains("trace summary"), "missing trace summary");

    assert!(stdout.contains("layer0.weight"), "missing layer0 trace");

    assert!(stdout.contains("layer1.weight"), "missing layer1 trace");
}
