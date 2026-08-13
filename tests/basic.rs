use std::process::Command;

#[test]
fn binary_runs() {
    let exe = env!("CARGO_BIN_EXE_magic-engine");

    let output = Command::new(exe)
        .output()
        .expect("failed to execute magic-engine");

    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(stdout.contains("magic-engine"));
    assert!(stdout.contains("output: [11.0, 22.0]"));
    assert!(stdout.contains("tensor accesses: 1"));
}
