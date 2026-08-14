use std::process::Command;

#[test]
fn binary_loads_model_and_generates() {
    let exe = env!("CARGO_BIN_EXE_magic-engine");

    let output = Command::new(exe)
        .output()
        .expect("failed to execute magic-engine");

    assert!(output.status.success(), "magic-engine exited with failure");

    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(stdout.contains("magic-engine"));

    assert!(stdout.contains("model loaded"));

    assert!(stdout.contains("generated tokens: [0, 2, 1, 0, 2]"));

    assert!(stdout.contains("layer 0 cache entries: 4"));

    assert!(stdout.contains("tensor accesses: 48"));

    assert!(stdout.contains("total bytes touched: 672"));

    assert!(
        stdout.contains("disk reads: 32"),
        "unexpected disk read count:\n{stdout}"
    );

    assert!(
        stdout.contains("disk bytes read: 544"),
        "unexpected disk bytes:\n{stdout}"
    );

    assert!(stdout.contains("trace summary"));

    assert!(stdout.contains("disk io summary"));
}
