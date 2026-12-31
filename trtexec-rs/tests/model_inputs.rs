use std::fs;
use std::process::Command;

#[test]
fn cached_engine_cannot_bypass_json_rejection() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("graph.json");
    fs::write(&model, "{}").unwrap();

    // A cache hit with --skip-inference would otherwise succeed without reading the model.
    let key = md5::compute(model.canonicalize().unwrap().to_string_lossy().as_bytes());
    fs::write(dir.path().join(format!("{key:x}.engine")), b"cached").unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_trtexec-rs"))
        .args(["--skip-inference", "--engine-dir"])
        .arg(dir.path())
        .arg(&model)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(
        stderr.contains("Unsupported model") && stderr.contains("graph.json"),
        "{stderr}"
    );
}
