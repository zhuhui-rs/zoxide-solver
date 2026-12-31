use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use mesh_core::MeshData;
use mesh_gen::{generate_hex_box, HexParams};
use mesh_toml::{write_mesh_toml_file, write_mesh_toml_str};
use zoxide_laplace::{run_laplace_case, vtk, LaplacianRunError};

fn unique_temp_dir(tag: &str) -> PathBuf {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "zoxide-laplace-{tag}-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn valid_case_text(solver_block: &str) -> String {
    format!(
        r#"
schema_version = 1

[mesh]
path = "cube.toml"

[boundaries.left]
field = "U"
kind = "dirichlet"
value = 1.0

[boundaries.right]
field = "U"
kind = "dirichlet"
value = 0.0

[boundaries.other]
field = "U"
kind = "neumann"
value = 0.0

{solver_block}

[output]
vtk = "out/laplace.vtk"
"#
    )
}

const DEFAULT_SOLVER: &str = r#"
[solver]
method = "pcg"
tolerance = 1e-12
max_iterations = 1000
"#;

fn write_case(dir: &Path, case_text: &str) -> PathBuf {
    let mesh: MeshData = generate_hex_box(&HexParams::cube(2)).expect("mesh generation");
    write_mesh_toml_file(dir.join("cube.toml"), &mesh).expect("write mesh");
    let case_path = dir.join("case.toml");
    fs::write(&case_path, case_text).expect("write case");
    case_path
}

#[test]
fn runner_solves_case_writes_deterministic_vtk_and_reports_residuals() {
    let dir = unique_temp_dir("success");
    let case_path = write_case(&dir, &valid_case_text(DEFAULT_SOLVER));

    let report = run_laplace_case(&case_path).expect("runner must succeed");
    assert_eq!(report.n_cells, 8);
    assert!(report.converged);
    assert_eq!(report.vtk_path, dir.join("out/laplace.vtk"));
    assert_eq!(
        report.residual_norm,
        *report.residual_history.last().unwrap()
    );
    assert!(!report.residual_history.is_empty());

    let vtk_text = fs::read_to_string(&report.vtk_path).expect("read vtk");
    assert!(vtk_text.starts_with(
        "# vtk DataFile Version 3.0\nzoxide-laplace\nASCII\nDATASET UNSTRUCTURED_GRID\n"
    ));
    assert!(vtk_text.contains("POINTS 8 double\n"));
    assert!(vtk_text.contains("CELLS 8 16\n1 0\n1 1\n"));
    assert!(vtk_text.contains("CELL_TYPES 8\n1\n"));
    assert!(vtk_text.contains("CELL_DATA 8\nSCALARS U double 1\nLOOKUP_TABLE default\n"));

    let values_section = vtk_text
        .split("LOOKUP_TABLE default\n")
        .nth(1)
        .expect("values section");
    let values: Vec<f64> = values_section
        .split_whitespace()
        .map(|text| text.parse::<f64>().expect("float value"))
        .collect();
    assert_eq!(values.len(), 8);
    for value in &values[..4] {
        assert!((*value - 0.75).abs() <= 1e-10, "value: {value}");
    }
    for value in &values[4..] {
        assert!((*value - 0.25).abs() <= 1e-10, "value: {value}");
    }

    let first_bytes = fs::read(&report.vtk_path).expect("read first vtk");
    let second_report = run_laplace_case(&case_path).expect("second run must succeed");
    assert_eq!(second_report.residual_history, report.residual_history);
    assert_eq!(
        fs::read(&second_report.vtk_path).expect("read second vtk"),
        first_bytes
    );

    fs::remove_dir_all(&dir).expect("cleanup");
}

#[test]
fn runner_reports_missing_or_invalid_case_and_mesh_files() {
    let dir = unique_temp_dir("errors");
    let missing_case = dir.join("missing-case.toml");
    let err = run_laplace_case(&missing_case).expect_err("missing case must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("case config"),
        "message: {}",
        err.message()
    );
    assert!(format!("{err}").contains(err.message()));
    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<LaplacianRunError>();

    let missing_mesh_case = dir.join("missing-mesh.toml");
    fs::write(&missing_mesh_case, valid_case_text(DEFAULT_SOLVER)).expect("write case");
    let err = run_laplace_case(&missing_mesh_case).expect_err("missing mesh must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("mesh"),
        "message: {}",
        err.message()
    );

    let bad_case_path = dir.join("bad-case.toml");
    fs::write(&bad_case_path, "schema_version = 1\nbogus = 1\n").expect("write bad case");
    let err = run_laplace_case(&bad_case_path).expect_err("invalid case must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("case config"),
        "message: {}",
        err.message()
    );

    let bad_mesh_dir = unique_temp_dir("badmesh");
    let mut mesh: MeshData = generate_hex_box(&HexParams::cube(1)).expect("mesh generation");
    mesh.owner.pop();
    let mesh_text = write_mesh_toml_str(&mesh).expect("write mesh text");
    fs::write(bad_mesh_dir.join("cube.toml"), mesh_text).expect("write bad mesh");
    let bad_mesh_case = bad_mesh_dir.join("case.toml");
    fs::write(&bad_mesh_case, valid_case_text(DEFAULT_SOLVER)).expect("write case");
    let err = run_laplace_case(&bad_mesh_case).expect_err("invalid mesh must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("topology"),
        "message: {}",
        err.message()
    );
    fs::remove_dir_all(&bad_mesh_dir).expect("cleanup");

    fs::remove_dir_all(&dir).expect("cleanup");
}

#[test]
fn runner_reports_non_converged_pcg() {
    let dir = unique_temp_dir("noconv");
    let solver = r#"
[solver]
method = "pcg"
tolerance = 1e-30
max_iterations = 1
"#;
    let case_path = write_case(&dir, &valid_case_text(solver));
    let err = run_laplace_case(&case_path).expect_err("non-converged run must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("converge"),
        "message: {}",
        err.message()
    );
    fs::remove_dir_all(&dir).expect("cleanup");
}

#[test]
fn vtk_writer_reproduces_expected_ascii_and_rejects_length_mismatch() {
    let dir = unique_temp_dir("vtk");
    let path = dir.join("field.vtk");
    let centers = [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]];
    vtk::write_cell_scalar_vtk(&path, &centers, "U", &[0.5, 1.5]).expect("write vtk");
    let text = fs::read_to_string(&path).expect("read vtk");
    let expected = concat!(
        "# vtk DataFile Version 3.0\n",
        "zoxide-laplace\n",
        "ASCII\n",
        "DATASET UNSTRUCTURED_GRID\n",
        "POINTS 2 double\n",
        "0.00000000000000000e0 0.00000000000000000e0 0.00000000000000000e0\n",
        "1.00000000000000000e0 2.00000000000000000e0 3.00000000000000000e0\n",
        "CELLS 2 4\n",
        "1 0\n",
        "1 1\n",
        "CELL_TYPES 2\n",
        "1\n",
        "1\n",
        "CELL_DATA 2\n",
        "SCALARS U double 1\n",
        "LOOKUP_TABLE default\n",
        "5.00000000000000000e-1\n",
        "1.50000000000000000e0\n",
    );
    assert_eq!(text, expected);

    let err = vtk::write_cell_scalar_vtk(&path, &centers, "U", &[0.5]).expect_err("mismatch fails");
    assert!(err.to_string().to_lowercase().contains("length"));

    let direct_path = Path::new("zoxide-laplace-vtk-direct.tmp");
    vtk::write_cell_scalar_vtk(direct_path, &centers, "U", &[0.5, 1.5]).expect("direct path");
    fs::remove_file(direct_path).expect("cleanup direct file");
    fs::remove_dir_all(&dir).expect("cleanup");
}

#[test]
fn cli_binary_runs_case_and_reports_usage_on_bad_arguments() {
    let dir = unique_temp_dir("cli");
    let case_path = write_case(&dir, &valid_case_text(DEFAULT_SOLVER));
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_zoxide-laplace"))
        .arg(&case_path)
        .output()
        .expect("run binary");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("cells: 8"), "stdout: {stdout}");
    assert!(stdout.contains("iterations:"), "stdout: {stdout}");
    assert!(stdout.contains("residual[0]"), "stdout: {stdout}");
    assert!(stdout.contains("vtk:"), "stdout: {stdout}");

    let bad = std::process::Command::new(env!("CARGO_BIN_EXE_zoxide-laplace"))
        .output()
        .expect("run binary");
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr)
        .to_lowercase()
        .contains("usage"));

    let extra = std::process::Command::new(env!("CARGO_BIN_EXE_zoxide-laplace"))
        .args([&case_path, &case_path])
        .output()
        .expect("run binary");
    assert!(!extra.status.success());
    assert!(String::from_utf8_lossy(&extra.stderr)
        .to_lowercase()
        .contains("usage"));
    fs::remove_dir_all(&dir).expect("cleanup");
}
