use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use mesh_gen::{generate_hex_box, HexParams};
use mesh_toml::write_mesh_toml_file;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "zoxide-advection-{tag}-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn advection_case_text() -> &'static str {
    r#"
schema_version = 1

[mesh]
path = "cube.toml"

[flow]
velocity = [1.0, 0.0, 0.0]

[boundaries.left]
field = "T"
kind = "dirichlet"
value = 0.0

[boundaries.right]
field = "T"
kind = "dirichlet"
value = 1.0

[boundaries.other]
field = "T"
kind = "neumann"
value = 0.0

[solver]
method = "bicgstab"
tolerance = 1e-12
max_iterations = 1000

[output]
vtk = "out/advection.vtk"
"#
}

fn write_case(dir: &Path) -> PathBuf {
    let mesh = generate_hex_box(&HexParams {
        origin: [0.0; 3],
        lengths: [1.0; 3],
        cells: [4, 2, 2],
    })
    .expect("mesh generation");
    write_mesh_toml_file(dir.join("cube.toml"), &mesh).expect("write mesh");
    let case_path = dir.join("case.toml");
    fs::write(&case_path, advection_case_text()).expect("write case");
    case_path
}

#[test]
fn cli_binary_solves_advection_case_and_reports_usage() {
    let dir = unique_temp_dir("cli");
    let case_path = write_case(&dir);

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_zoxide-advection"))
        .arg(&case_path)
        .output()
        .expect("run binary");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("cells: 16"), "stdout: {stdout}");
    assert!(stdout.contains("field: T"), "stdout: {stdout}");
    assert!(stdout.contains("converged: true"), "stdout: {stdout}");
    assert!(stdout.contains("vtk:"), "stdout: {stdout}");
    assert!(dir.join("out/advection.vtk").exists(), "vtk output missing");

    let missing = std::process::Command::new(env!("CARGO_BIN_EXE_zoxide-advection"))
        .output()
        .expect("run binary");
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr)
        .to_lowercase()
        .contains("usage"));

    let extra = std::process::Command::new(env!("CARGO_BIN_EXE_zoxide-advection"))
        .args([&case_path, &case_path])
        .output()
        .expect("run binary");
    assert!(!extra.status.success());
    assert!(String::from_utf8_lossy(&extra.stderr)
        .to_lowercase()
        .contains("usage"));

    fs::remove_dir_all(&dir).expect("cleanup");
}

#[test]
fn cli_binary_reports_error_for_missing_case_file() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_zoxide-advection"))
        .arg("definitely-missing-case.toml")
        .output()
        .expect("run binary");
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr)
        .to_lowercase()
        .contains("error"));
}

#[test]
fn cli_binary_reports_missing_flow_as_structured_error() {
    let dir = unique_temp_dir("noflow");
    let mesh = generate_hex_box(&HexParams {
        origin: [0.0; 3],
        lengths: [1.0; 3],
        cells: [2, 2, 2],
    })
    .expect("mesh generation");
    write_mesh_toml_file(dir.join("cube.toml"), &mesh).expect("write mesh");
    let case_text = advection_case_text().replace("[flow]\nvelocity = [1.0, 0.0, 0.0]\n\n", "");
    let case_path = dir.join("case.toml");
    fs::write(&case_path, case_text).expect("write case");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_zoxide-advection"))
        .arg(&case_path)
        .output()
        .expect("run binary");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr).to_lowercase();
    assert!(stderr.contains("flow"), "stderr: {stderr}");
    assert!(!stderr.contains("panicked"), "must not panic: {stderr}");
    fs::remove_dir_all(&dir).expect("cleanup");
}

#[test]
fn runner_non_convergence_message_names_bicgstab() {
    let dir = unique_temp_dir("noconv");
    let mesh = generate_hex_box(&HexParams {
        origin: [0.0; 3],
        lengths: [1.0; 3],
        cells: [4, 2, 2],
    })
    .expect("mesh generation");
    write_mesh_toml_file(dir.join("cube.toml"), &mesh).expect("write mesh");
    let case_text = advection_case_text()
        .replace("tolerance = 1e-12", "tolerance = 1e-30")
        .replace("max_iterations = 1000", "max_iterations = 1");
    let case_path = dir.join("case.toml");
    fs::write(&case_path, case_text).expect("write case");
    let err = zoxide_laplace::run_case(&case_path, pde_dsl::advection_diffusion())
        .expect_err("under-iterated case must fail");
    assert!(
        err.message().contains("bicgstab"),
        "message: {}",
        err.message()
    );
    fs::remove_dir_all(&dir).expect("cleanup");
}
