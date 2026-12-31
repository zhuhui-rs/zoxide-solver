use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use solver::case_config::{
    parse_case_config_file, parse_case_config_str, BoundaryConfig, BoundaryKind, CaseConfigError,
    MeshConfig, OutputConfig, SolverConfig, SolverMethod,
};

const VALID: &str = r#"
schema_version = 1

[mesh]
path = "meshes/cube.toml"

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
"#;

fn without_first(input: &str, needle: &str) -> String {
    input.replacen(needle, "", 1)
}

fn expect_rejected(input: &str, needle: &str) -> CaseConfigError {
    let err = parse_case_config_str(input, Path::new("case")).expect_err("config must be rejected");
    let message = err.message().to_ascii_lowercase();
    let needle = needle.to_ascii_lowercase();
    assert!(message.contains(&needle), "message: {}", err.message());
    assert!(format!("{err}").contains(err.message()));
    err
}

#[test]
fn parses_valid_case_config_and_resolves_relative_paths() {
    let base = Path::new("cases").join("laplace");
    let config = parse_case_config_str(VALID, &base).expect("valid config must parse");

    assert_eq!(config.schema_version, 1);
    assert_eq!(
        config.mesh,
        MeshConfig {
            path: base.join("meshes/cube.toml"),
        }
    );
    assert_eq!(config.boundaries.len(), 3);
    assert_eq!(
        config.boundaries.get("left"),
        Some(&BoundaryConfig {
            field: "U".to_owned(),
            kind: BoundaryKind::Dirichlet,
            value: 1.0,
        })
    );
    assert_eq!(
        config.boundaries.get("right"),
        Some(&BoundaryConfig {
            field: "U".to_owned(),
            kind: BoundaryKind::Dirichlet,
            value: 0.0,
        })
    );
    assert_eq!(
        config.boundaries.get("other"),
        Some(&BoundaryConfig {
            field: "U".to_owned(),
            kind: BoundaryKind::Neumann,
            value: 0.0,
        })
    );
    assert_eq!(
        config.solver,
        SolverConfig {
            method: SolverMethod::Pcg,
            tolerance: 1e-12,
            max_iterations: 1000,
        }
    );
    assert_eq!(
        config.output,
        OutputConfig {
            vtk: base.join("out/laplace.vtk"),
        }
    );
}

#[test]
fn parses_case_file_relative_to_its_directory_and_reports_read_errors() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "zoxide-solver-case-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp case dir");
    let case_path = dir.join("case.toml");
    fs::write(&case_path, VALID).expect("write case file");

    let config = parse_case_config_file(&case_path).expect("case file must parse");
    assert_eq!(config.mesh.path, dir.join("meshes/cube.toml"));
    assert_eq!(config.output.vtk, dir.join("out/laplace.vtk"));

    fs::remove_dir_all(&dir).expect("cleanup temp case dir");

    let missing = std::env::temp_dir().join(format!("zoxide-solver-missing-case-{unique}.toml"));
    let err = parse_case_config_file(&missing).expect_err("missing file must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("read"),
        "message: {}",
        err.message()
    );
}

#[test]
fn rejects_wrong_or_missing_schema_version() {
    expect_rejected(
        &VALID.replace("schema_version = 1", "schema_version = 2"),
        "schema_version",
    );
    expect_rejected(
        &without_first(
            VALID,
            "schema_version = 1
",
        ),
        "schema_version",
    );
}

#[test]
fn rejects_unknown_fields_everywhere_and_initial_block() {
    let top_level = VALID.replace("schema_version = 1", "schema_version = 1\nbogus = 1");
    expect_rejected(&top_level, "bogus");

    let mesh = VALID.replace("[mesh]\npath =", "[mesh]\nextra = 1\npath =");
    expect_rejected(&mesh, "extra");

    let boundary = VALID.replace("value = 1.0\n", "value = 1.0\nextra = 1\n");
    expect_rejected(&boundary, "extra");

    let solver = VALID.replace(
        "max_iterations = 1000\n",
        "max_iterations = 1000\nextra = 1\n",
    );
    expect_rejected(&solver, "extra");

    let output = VALID.replace("vtk = ", "extra = 1\nvtk = ");
    expect_rejected(&output, "extra");

    let initial = format!("{VALID}\n[initial]\nU = 0.0\n");
    expect_rejected(&initial, "initial");
}

#[test]
fn rejects_missing_required_sections_and_fields() {
    expect_rejected(
        &without_first(VALID, "path = \"meshes/cube.toml\"\n"),
        "path",
    );
    expect_rejected(&without_first(VALID, "field = \"U\"\n"), "field");
    expect_rejected(&without_first(VALID, "kind = \"dirichlet\"\n"), "kind");
    expect_rejected(&without_first(VALID, "value = 1.0\n"), "value");
    expect_rejected(&without_first(VALID, "method = \"pcg\"\n"), "method");
    expect_rejected(&without_first(VALID, "tolerance = 1e-12\n"), "tolerance");
    expect_rejected(
        &without_first(VALID, "max_iterations = 1000\n"),
        "max_iterations",
    );
    expect_rejected(&without_first(VALID, "vtk = \"out/laplace.vtk\"\n"), "vtk");

    let without_mesh = VALID.replace("[mesh]\npath = \"meshes/cube.toml\"\n\n", "");
    expect_rejected(&without_mesh, "mesh");

    let without_solver = VALID.replace(
        "[solver]\nmethod = \"pcg\"\ntolerance = 1e-12\nmax_iterations = 1000\n\n",
        "",
    );
    expect_rejected(&without_solver, "solver");

    let without_output = VALID.replace("[output]\nvtk = \"out/laplace.vtk\"\n", "");
    expect_rejected(&without_output, "output");
}

#[test]
fn rejects_empty_boundaries_table() {
    let input = VALID
        .replace(
            "[boundaries.left]\nfield = \"U\"\nkind = \"dirichlet\"\nvalue = 1.0\n\n",
            "",
        )
        .replace(
            "[boundaries.right]\nfield = \"U\"\nkind = \"dirichlet\"\nvalue = 0.0\n\n",
            "",
        )
        .replace(
            "[boundaries.other]\nfield = \"U\"\nkind = \"neumann\"\nvalue = 0.0\n\n",
            "",
        )
        .replace("[solver]", "[boundaries]\n\n[solver]");
    expect_rejected(&input, "boundar");
}

#[test]
fn rejects_unknown_boundary_kind_and_solver_method() {
    let bad_kind = VALID.replace("kind = \"dirichlet\"", "kind = \"robin\"");
    expect_rejected(&bad_kind, "robin");

    let bad_method = VALID.replace("method = \"pcg\"", "method = \"gmres\"");
    expect_rejected(&bad_method, "gmres");
}

#[test]
fn parses_bicgstab_solver_method() {
    let input = VALID.replace("method = \"pcg\"", "method = \"bicgstab\"");
    let config = parse_case_config_str(&input, Path::new("case")).expect("bicgstab must parse");
    assert_eq!(config.solver.method, SolverMethod::Bicgstab);
}

#[test]
fn rejects_invalid_solver_parameters() {
    let cases = [
        (
            VALID.replace("tolerance = 1e-12", "tolerance = 0.0"),
            "tolerance",
        ),
        (
            VALID.replace("tolerance = 1e-12", "tolerance = -1.0"),
            "tolerance",
        ),
        (
            VALID.replace("tolerance = 1e-12", "tolerance = nan"),
            "tolerance",
        ),
        (
            VALID.replace("max_iterations = 1000", "max_iterations = 0"),
            "max_iterations",
        ),
    ];
    for (input, needle) in cases {
        expect_rejected(&input, needle);
    }
}

#[test]
fn rejects_invalid_boundary_values() {
    let string_value = VALID.replace("value = 1.0", "value = \"1.0\"");
    let err = parse_case_config_str(&string_value, Path::new("case"))
        .expect_err("string boundary value must fail");
    assert!(!err.message().is_empty());

    let nan_value = VALID.replace("value = 1.0", "value = nan");
    expect_rejected(&nan_value, "value");
}

#[test]
fn error_exposes_message_display_and_std_error() {
    let err = parse_case_config_str("schema_version = 2", Path::new("case"))
        .expect_err("invalid config must fail");
    assert!(!err.message().is_empty());
    assert!(format!("{err}").contains(err.message()));

    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<CaseConfigError>();
}

#[test]
fn parses_optional_flow_velocity_section() {
    let with_flow = VALID.replace(
        "[solver]",
        "[flow]\nvelocity = [1.0, 0.5, 0.0]\n\n[solver]",
    );
    let config = parse_case_config_str(&with_flow, Path::new("case")).expect("flow must parse");
    assert_eq!(
        config.flow,
        Some(solver::case_config::FlowConfig {
            velocity: [1.0, 0.5, 0.0],
        })
    );

    let without_flow = parse_case_config_str(VALID, Path::new("case")).expect("no flow parses");
    assert_eq!(without_flow.flow, None);
}

#[test]
fn rejects_non_finite_flow_velocity() {
    let input = VALID.replace(
        "[solver]",
        "[flow]\nvelocity = [1.0, 0.0, nan]\n\n[solver]",
    );
    expect_rejected(&input, "velocity");
}

#[test]
fn rejects_flow_with_wrong_arity() {
    let input = VALID.replace("[solver]", "[flow]\nvelocity = [1.0, 0.0]\n\n[solver]");
    expect_rejected(&input, "velocity");
}
