//! Which crate may know Python.

use std::process::Command;

use serde_json::Value;

/// An engine that cannot call Python cannot come to need it on the data path.
#[test]
fn only_the_binding_depends_on_python() {
    let output = Command::new(env!("CARGO"))
        .args(["metadata", "--format-version=1", "--no-deps", "--offline", "--manifest-path"])
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/../Cargo.toml"))
        .output()
        .unwrap();
    let metadata: Value = serde_json::from_slice(&output.stdout).unwrap();
    let mut users = vec![];
    for package in metadata["packages"].as_array().unwrap() {
        let is_python = |d: &Value| d["name"].as_str().unwrap().starts_with("pyo3");
        if package["dependencies"].as_array().unwrap().iter().any(is_python) {
            users.push(package["name"].as_str().unwrap());
        }
    }
    assert_eq!(users, ["nautilus-py"]);
}
