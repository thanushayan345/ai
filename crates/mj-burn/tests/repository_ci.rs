use std::path::{Path, PathBuf};

fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .find(|directory| directory.join(".github/workflows/ci.yml").is_file())
        .map(Path::to_path_buf)
        .expect("repository root with .github/workflows/ci.yml must be reachable from the crate")
}

fn read(relative: &str) -> String {
    let path = repository_root().join(relative);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()))
}

#[test]
fn rust_toolchain_is_pinned_with_rustfmt() {
    let toolchain = read("rust-toolchain.toml");

    assert!(
        toolchain.contains(r#"channel = "1.99.0""#),
        "the tested toolchain must stay pinned, got:\n{toolchain}"
    );
    assert!(
        toolchain.contains("rustfmt"),
        "the pinned toolchain must include rustfmt, got:\n{toolchain}"
    );
}

#[test]
fn ci_workflow_runs_the_required_checks() {
    let workflow = read(".github/workflows/ci.yml");

    assert!(
        workflow.contains("runs-on: ubuntu-latest"),
        "CI must use a stable Ubuntu runner"
    );
    for command in [
        "cargo fmt --all -- --check",
        "cargo check --workspace --all-targets",
        "cargo test --workspace",
    ] {
        assert!(
            workflow.contains(command),
            "CI is missing the required command: {command}"
        );
    }
    assert!(
        !workflow.contains("continue-on-error"),
        "required CI checks must not be allowed to fail"
    );
}
