use std::fs;
use std::path::PathBuf;

const BIN: &str = env!("CARGO_BIN_EXE_zoxide-advection");

fn advection_case_text() -> String {
    test_support::advection_case_text(
        Some([1.0, 0.0, 0.0]),
        test_support::ADVECTION_BOUNDARIES,
        "out/advection.vtk",
    )
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    test_support::unique_temp_dir("zoxide-advection", tag)
}

#[test]
fn cli_binary_solves_advection_case_and_reports_usage() {
    let dir = unique_temp_dir("cli");
    let case_path = test_support::write_hex_case(&dir, [4, 2, 2], &advection_case_text());

    let stdout = test_support::run_cli_with_case(BIN, &case_path);
    assert!(stdout.contains("cells: 16"), "stdout: {stdout}");
    assert!(stdout.contains("field: T"), "stdout: {stdout}");
    assert!(stdout.contains("converged: true"), "stdout: {stdout}");
    assert!(stdout.contains("vtk:"), "stdout: {stdout}");
    assert!(dir.join("out/advection.vtk").exists(), "vtk output missing");

    test_support::assert_cli_usage_errors(BIN, &case_path);

    fs::remove_dir_all(&dir).expect("cleanup");
}

#[test]
fn cli_binary_reports_error_for_missing_case_file() {
    let output = std::process::Command::new(BIN)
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
    let case_text = advection_case_text().replace("[flow]\nvelocity = [1.0, 0.0, 0.0]\n\n", "");
    let case_path = test_support::write_hex_case(&dir, [2, 2, 2], &case_text);
    let output = std::process::Command::new(BIN)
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
    let case_text = advection_case_text()
        .replace("tolerance = 1e-12", "tolerance = 1e-30")
        .replace("max_iterations = 1000", "max_iterations = 1");
    let case_path = test_support::write_hex_case(&dir, [4, 2, 2], &case_text);
    let err = zoxide_laplace::run_case(&case_path, pde_dsl::advection_diffusion())
        .expect_err("under-iterated case must fail");
    assert!(
        err.message().contains("bicgstab"),
        "message: {}",
        err.message()
    );
    fs::remove_dir_all(&dir).expect("cleanup");
}
