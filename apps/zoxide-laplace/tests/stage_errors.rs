use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use mesh_core::MeshData;
use mesh_gen::{generate_hex_box, HexParams};
use mesh_toml::write_mesh_toml_file;
use zoxide_laplace::run_laplace_case;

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

fn valid_case_text() -> String {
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

[solver]
method = "pcg"
tolerance = 1e-12
max_iterations = 1000

[output]
vtk = "out/laplace.vtk"
"#
    .to_owned()
}

fn write_case(dir: &Path, case_text: &str) -> PathBuf {
    let mesh: MeshData = generate_hex_box(&HexParams::cube(2)).expect("mesh generation");
    write_mesh_toml_file(dir.join("cube.toml"), &mesh).expect("write mesh");
    let case_path = dir.join("case.toml");
    fs::write(&case_path, case_text).expect("write case");
    case_path
}

#[test]
fn runner_reports_geometry_binding_solve_and_vtk_stage_errors() {
    let dir = unique_temp_dir("stage-errors");

    let geometry_dir = unique_temp_dir("geometry");
    let mut mesh: MeshData = generate_hex_box(&HexParams::cube(1)).expect("mesh generation");
    for value in &mut mesh.nodes.z {
        *value = 0.0;
    }
    write_mesh_toml_file(geometry_dir.join("cube.toml"), &mesh).expect("write mesh");
    let geometry_case = geometry_dir.join("case.toml");
    fs::write(&geometry_case, valid_case_text()).expect("write case");
    let err = run_laplace_case(&geometry_case).expect_err("degenerate geometry must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("geometry"),
        "message: {}",
        err.message()
    );
    fs::remove_dir_all(&geometry_dir).expect("cleanup geometry dir");

    let binding_case = write_case(
        &dir,
        &valid_case_text().replace("field = \"U\"", "field = \"V\""),
    );
    let err = run_laplace_case(&binding_case).expect_err("binding error must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("binding"),
        "message: {}",
        err.message()
    );

    let solve_dir = unique_temp_dir("solve-stage");
    let single_cell: MeshData =
        generate_hex_box(&HexParams::cube(1)).expect("single cell mesh generation");
    write_mesh_toml_file(solve_dir.join("cube.toml"), &single_cell).expect("write mesh");
    let neumann_only = r#"
schema_version = 1

[mesh]
path = "cube.toml"

[boundaries.other]
field = "U"
kind = "neumann"
value = 1.0

[solver]
method = "pcg"
tolerance = 1e-12
max_iterations = 100

[output]
vtk = "out.vtk"
"#;
    let solve_case = solve_dir.join("case.toml");
    fs::write(&solve_case, neumann_only).expect("write solve case");
    let err = run_laplace_case(&solve_case).expect_err("singular system must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("solve"),
        "message: {}",
        err.message()
    );
    fs::remove_dir_all(&solve_dir).expect("cleanup solve dir");

    fs::create_dir_all(dir.join("blocked")).expect("create blocked dir");
    let vtk_case = write_case(
        &dir,
        &valid_case_text().replace("vtk = \"out/laplace.vtk\"", "vtk = \"blocked\""),
    );
    let err = run_laplace_case(&vtk_case).expect_err("vtk directory target must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("vtk output"),
        "message: {}",
        err.message()
    );

    fs::remove_dir_all(&dir).expect("cleanup");
}

#[test]
fn cli_reports_error_for_missing_case_file() {
    let dir = unique_temp_dir("cli-error");
    let missing_case = dir.join("missing.toml");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_zoxide-laplace"))
        .arg(&missing_case)
        .output()
        .expect("run binary");
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("error:"));
    fs::remove_dir_all(&dir).expect("cleanup");
}
