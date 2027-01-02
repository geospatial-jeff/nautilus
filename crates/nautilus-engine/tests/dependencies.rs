//! Which crate may know Python, and which the connections between processes.

use std::process::Command;

use serde_json::Value;

/// The crates of the workspace that depend on a crate whose name `is_wanted` accepts, in the order of the workspace.
fn users_of(is_wanted: impl Fn(&str) -> bool) -> Vec<String> {
    let output = Command::new(env!("CARGO"))
        .args(["metadata", "--format-version=1", "--no-deps", "--offline", "--manifest-path"])
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.toml"))
        .output()
        .unwrap();
    let metadata: Value = serde_json::from_slice(&output.stdout).unwrap();
    let mut users = vec![];
    for package in metadata["packages"].as_array().unwrap() {
        let is_wanted = |d: &Value| is_wanted(d["name"].as_str().unwrap());
        if package["dependencies"].as_array().unwrap().iter().any(is_wanted) {
            users.push(package["name"].as_str().unwrap().to_string());
        }
    }
    users
}

/// An engine that cannot call Python cannot come to need it on the data path.
#[test]
fn only_the_binding_depends_on_python() {
    assert_eq!(users_of(|name| name.starts_with("pyo3")), ["nautilus-py"]);
}

/// The runtime, the operators and the formats see the other processes of a run only through what the runtime
/// defines for it, so none of them can come to wait for a connection on a compute thread.
#[test]
fn only_the_engine_and_the_binding_may_depend_on_the_connections() {
    let users = users_of(|name| name == "nautilus-net");
    assert!(users.iter().any(|user| user == "nautilus-engine"), "{users:?}");
    let may = ["nautilus-engine", "nautilus-py"];
    let others: Vec<_> = users.iter().filter(|user| !may.contains(&user.as_str())).collect();
    assert!(others.is_empty(), "{others:?} must not depend on nautilus-net");
}
