use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use solver::case_config::{
    parse_case_config_file, parse_case_config_str, BoundaryConfig, BoundaryKind, CaseConfigError,
    ConvergenceConfig, MaterialsConfig, MeshConfig, OutputConfig, PressureReferenceConfig,
    RoleSolverConfig, SolverConfig, SolverMethod,
};

fn valid() -> String {
    r#"schema_version = 2

[mesh]
path = "meshes/cube.toml"

[materials]
density = 1.0
viscosity = 0.1

[initial]
Ux = 0.0
P = 0.0

[boundaries.left]
kind = "velocity_inlet"

[boundaries.left.values]
Ux = 1.0
Uy = 0.0
Uz = 0.0

[boundaries.right]
kind = "pressure_outlet"

[boundaries.right.values]
P = 0.0

[boundaries.other]
kind = "wall"

[boundaries.other.values]
Ux = 0.0
Uy = 0.0
Uz = 0.0

[solver.momentum]
method = "bicgstab"
tolerance = 1e-12
max_iterations = 2000
relaxation = 0.7

[solver.pressure_correction]
method = "pcg"
tolerance = 1e-12
max_iterations = 2000
relaxation = 0.3

[convergence]
momentum_tolerance = 1e-4
continuity_tolerance = 1e-6
continuity_absolute_tolerance = 1e-10

[pressure_reference]
cell = 0
value = 0.0

[output]
vtk = "out/flow.vtk"
"#
    .to_owned()
}

fn scalar_v2() -> String {
    r#"schema_version = 2

[mesh]
path = "meshes/cube.toml"

[boundaries.other]
kind = "neumann"

[boundaries.other.values]
U = 0.0

[solver.scalar]
method = "pcg"
tolerance = 1e-12
max_iterations = 100
relaxation = 1.0

[output]
vtk = "out/laplace.vtk"
"#
    .to_owned()
}

fn without_first(input: &str, needle: &str) -> String {
    input.replacen(needle, "", 1)
}

fn expect_rejected(input: &str, needle: &str) -> CaseConfigError {
    let err = parse_case_config_str(input, Path::new("case")).expect_err("config must be rejected");
    test_support::assert_error_contains!(err, needle)
}

#[test]
fn parses_valid_v2_config_and_resolves_relative_paths() {
    let base = Path::new("cases").join("flow");
    let config = parse_case_config_str(&valid(), &base).expect("valid v2 config must parse");

    assert_eq!(config.schema_version, 2);
    assert_eq!(
        config.mesh,
        MeshConfig {
            path: base.join("meshes/cube.toml"),
        }
    );
    assert_eq!(
        config.materials,
        Some(MaterialsConfig {
            density: 1.0,
            viscosity: 0.1,
        })
    );
    assert_eq!(config.initial.get("Ux"), Some(&0.0));
    assert_eq!(config.initial.get("P"), Some(&0.0));
    assert_eq!(
        config.boundaries.get("left"),
        Some(&BoundaryConfig {
            kind: BoundaryKind::VelocityInlet,
            values: [
                ("Ux".to_owned(), 1.0),
                ("Uy".to_owned(), 0.0),
                ("Uz".to_owned(), 0.0),
            ]
            .into_iter()
            .collect(),
        })
    );
    assert_eq!(
        config.boundaries.get("right").map(|boundary| boundary.kind),
        Some(BoundaryKind::PressureOutlet)
    );
    assert_eq!(
        config.boundaries.get("other").map(|boundary| boundary.kind),
        Some(BoundaryKind::Wall)
    );
    assert_eq!(
        config.solver.get("momentum"),
        Some(&RoleSolverConfig {
            method: SolverMethod::Bicgstab,
            tolerance: 1e-12,
            max_iterations: 2000,
            relaxation: 0.7,
        })
    );
    assert_eq!(
        config.solver.get("pressure_correction"),
        Some(&RoleSolverConfig {
            method: SolverMethod::Pcg,
            tolerance: 1e-12,
            max_iterations: 2000,
            relaxation: 0.3,
        })
    );
    assert_eq!(
        config
            .role_solver("momentum")
            .map(RoleSolverConfig::linear_config),
        Some(SolverConfig {
            method: SolverMethod::Bicgstab,
            tolerance: 1e-12,
            max_iterations: 2000,
        })
    );
    assert_eq!(config.role_solver("missing"), None);
    assert_eq!(
        config.convergence,
        Some(ConvergenceConfig {
            momentum_tolerance: 1e-4,
            continuity_tolerance: 1e-6,
            continuity_absolute_tolerance: 1e-10,
        })
    );
    assert_eq!(
        config.pressure_reference,
        Some(PressureReferenceConfig {
            cell: 0,
            value: 0.0,
        })
    );
    assert_eq!(
        config.output,
        OutputConfig {
            vtk: base.join("out/flow.vtk"),
        }
    );
    assert_eq!(config.flow, None);
    let dump = config.dump();
    assert!(dump.contains("momentum: method=bicgstab"), "dump: {dump}");
    assert!(
        dump.contains("pressure_correction: method=pcg"),
        "dump: {dump}"
    );
}

#[test]
fn optional_sections_may_be_omitted() {
    let config = parse_case_config_str(&scalar_v2(), Path::new("case")).expect("scalar v2 parses");
    assert_eq!(config.materials, None);
    assert!(config.initial.is_empty());
    assert_eq!(config.convergence, None);
    assert_eq!(config.pressure_reference, None);
    assert_eq!(config.flow, None);
    assert_eq!(
        config.role_solver("scalar").map(|role| role.method),
        Some(SolverMethod::Pcg)
    );
}

#[test]
fn parses_physical_and_scalar_boundary_kinds() {
    let kinds = [
        ("wall", BoundaryKind::Wall),
        ("velocity_inlet", BoundaryKind::VelocityInlet),
        ("pressure_outlet", BoundaryKind::PressureOutlet),
        ("pressure_inlet", BoundaryKind::PressureInlet),
        ("dirichlet", BoundaryKind::Dirichlet),
        ("neumann", BoundaryKind::Neumann),
    ];
    for (name, expected) in kinds {
        let input = scalar_v2().replace("kind = \"neumann\"", &format!("kind = \"{name}\""));
        let config = parse_case_config_str(&input, Path::new("case")).expect("kind parses");
        assert_eq!(config.boundaries["other"].kind, expected);
        assert_eq!(expected.as_str(), name);
    }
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
    fs::write(&case_path, valid()).expect("write case file");

    let config = parse_case_config_file(&case_path).expect("case file must parse");
    assert_eq!(config.mesh.path, dir.join("meshes/cube.toml"));
    assert_eq!(config.output.vtk, dir.join("out/flow.vtk"));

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
fn rejects_v1_schema_version_explicitly() {
    let v1_shaped = r#"schema_version = 1

[mesh]
path = "cube.toml"

[boundaries.other]
field = "U"
kind = "neumann"
value = 0.0

[solver]
method = "pcg"
tolerance = 1e-12
max_iterations = 100

[output]
vtk = "out.vtk"
"#;
    let err = expect_rejected(v1_shaped, "schema_version");
    assert!(
        err.message().contains("no longer supported"),
        "message: {}",
        err.message()
    );
    let v1_version = valid().replace("schema_version = 2", "schema_version = 1");
    let err = parse_case_config_str(&v1_version, Path::new("case"))
        .expect_err("v1 schema must be rejected");
    assert!(err.message().contains("schema_version"));
    let v3_version = valid().replace("schema_version = 2", "schema_version = 3");
    expect_rejected(&v3_version, "schema_version");
    let missing_version = without_first(&valid(), "schema_version = 2\n");
    expect_rejected(&missing_version, "schema_version");
}

#[test]
fn rejects_unknown_fields_everywhere() {
    let top = valid().replace("schema_version = 2", "schema_version = 2\nbogus = 1");
    expect_rejected(&top, "bogus");

    let mesh = valid().replace("[mesh]\npath =", "[mesh]\nextra = 1\npath =");
    expect_rejected(&mesh, "extra");

    let materials = valid().replace("density = 1.0", "density = 1.0\nextra = 1");
    expect_rejected(&materials, "extra");

    let boundary = valid().replace("kind = \"wall\"", "kind = \"wall\"\nextra = 1");
    expect_rejected(&boundary, "extra");

    let solver = valid().replace("relaxation = 0.7", "relaxation = 0.7\nextra = 1");
    expect_rejected(&solver, "extra");

    let convergence = valid().replace(
        "continuity_absolute_tolerance = 1e-10",
        "continuity_absolute_tolerance = 1e-10\nextra = 1",
    );
    expect_rejected(&convergence, "extra");

    let reference = valid().replace(
        "value = 0.0\n\n[output]",
        "value = 0.5\nextra = 1\n\n[output]",
    );
    expect_rejected(&reference, "extra");

    let output = valid().replace("vtk = ", "extra = 1\nvtk = ");
    expect_rejected(&output, "extra");

    let flow = format!(
        "{}\n[flow]\nvelocity = [1.0, 0.0, 0.0]\nextra = 1\n",
        valid()
    );
    expect_rejected(&flow, "extra");
}

#[test]
fn rejects_missing_required_sections_and_fields() {
    expect_rejected(
        &without_first(&valid(), "path = \"meshes/cube.toml\"\n"),
        "path",
    );
    expect_rejected(
        &without_first(&valid(), "kind = \"velocity_inlet\"\n"),
        "kind",
    );
    expect_rejected(
        &without_first(
            &valid(),
            "[boundaries.left.values]\nUx = 1.0\nUy = 0.0\nUz = 0.0\n",
        ),
        "values",
    );
    expect_rejected(
        &without_first(&valid(), "method = \"bicgstab\"\n"),
        "method",
    );
    expect_rejected(&without_first(&valid(), "tolerance = 1e-12\n"), "tolerance");
    expect_rejected(
        &without_first(&valid(), "max_iterations = 2000\n"),
        "max_iterations",
    );
    expect_rejected(&without_first(&valid(), "relaxation = 0.7\n"), "relaxation");
    expect_rejected(
        &without_first(&valid(), "momentum_tolerance = 1e-4\n"),
        "momentum_tolerance",
    );
    expect_rejected(
        &without_first(&valid(), "continuity_tolerance = 1e-6\n"),
        "continuity_tolerance",
    );
    expect_rejected(
        &without_first(&valid(), "continuity_absolute_tolerance = 1e-10\n"),
        "continuity_absolute_tolerance",
    );
    expect_rejected(&without_first(&valid(), "cell = 0\n"), "cell");
    expect_rejected(&without_first(&valid(), "value = 0.0\n\n[output]"), "value");
    expect_rejected(&without_first(&valid(), "vtk = \"out/flow.vtk\"\n"), "vtk");

    let without_mesh = valid().replace("[mesh]\npath = \"meshes/cube.toml\"\n\n", "");
    expect_rejected(&without_mesh, "mesh");

    let without_solver = valid()
        .replace(
            "[solver.momentum]\nmethod = \"bicgstab\"\ntolerance = 1e-12\nmax_iterations = 2000\nrelaxation = 0.7\n\n",
            "",
        )
        .replace(
            "[solver.pressure_correction]\nmethod = \"pcg\"\ntolerance = 1e-12\nmax_iterations = 2000\nrelaxation = 0.3\n\n",
            "",
        );
    expect_rejected(&without_solver, "solver");

    let without_output = valid().replace("[output]\nvtk = \"out/flow.vtk\"\n", "");
    expect_rejected(&without_output, "output");
}

#[test]
fn rejects_empty_boundaries_solver_and_boundary_values() {
    let empty_boundaries = valid()
        .replace(
            "[boundaries.left]\nkind = \"velocity_inlet\"\n\n[boundaries.left.values]\nUx = 1.0\nUy = 0.0\nUz = 0.0\n\n",
            "",
        )
        .replace(
            "[boundaries.right]\nkind = \"pressure_outlet\"\n\n[boundaries.right.values]\nP = 0.0\n\n",
            "",
        )
        .replace(
            "[boundaries.other]\nkind = \"wall\"\n\n[boundaries.other.values]\nUx = 0.0\nUy = 0.0\nUz = 0.0\n\n",
            "",
        )
        .replace("[mesh]", "[boundaries]\n\n[mesh]");
    expect_rejected(&empty_boundaries, "boundar");

    let empty_solver = valid()
        .replace(
            "[solver.momentum]\nmethod = \"bicgstab\"\ntolerance = 1e-12\nmax_iterations = 2000\nrelaxation = 0.7\n\n",
            "",
        )
        .replace(
            "[solver.pressure_correction]\nmethod = \"pcg\"\ntolerance = 1e-12\nmax_iterations = 2000\nrelaxation = 0.3\n\n",
            "",
        )
        .replace("[mesh]", "[solver]\n\n[mesh]");
    expect_rejected(&empty_solver, "solver");

    let empty_values = scalar_v2().replace(
        "[boundaries.other.values]\nU = 0.0\n",
        "[boundaries.other.values]\n",
    );
    expect_rejected(&empty_values, "values");
}

#[test]
fn rejects_unknown_boundary_kind_and_solver_method() {
    expect_rejected(
        &scalar_v2().replace("kind = \"neumann\"", "kind = \"robin\""),
        "robin",
    );
    expect_rejected(
        &scalar_v2().replace("method = \"pcg\"", "method = \"gmres\""),
        "gmres",
    );
}

#[test]
fn parses_both_solver_methods_in_either_role() {
    let swapped = valid()
        .replace("method = \"bicgstab\"", "method = \"pcg\"")
        .replace(
            "method = \"pcg\"\ntolerance = 1e-12\nmax_iterations = 2000\nrelaxation = 0.3",
            "method = \"bicgstab\"\ntolerance = 1e-12\nmax_iterations = 2000\nrelaxation = 0.3",
        );
    let config = parse_case_config_str(&swapped, Path::new("case")).expect("methods parse");
    assert_eq!(config.solver["momentum"].method, SolverMethod::Pcg);
    assert_eq!(
        config.solver["pressure_correction"].method,
        SolverMethod::Bicgstab
    );
}

#[test]
fn rejects_invalid_role_solver_parameters() {
    let cases = [
        (
            valid().replace("tolerance = 1e-12", "tolerance = 0.0"),
            "tolerance",
        ),
        (
            valid().replace("tolerance = 1e-12", "tolerance = -1.0"),
            "tolerance",
        ),
        (
            valid().replace("tolerance = 1e-12", "tolerance = nan"),
            "tolerance",
        ),
        (
            valid().replace("max_iterations = 2000", "max_iterations = 0"),
            "max_iterations",
        ),
        (
            valid().replace("relaxation = 0.7", "relaxation = 0.0"),
            "relaxation",
        ),
        (
            valid().replace("relaxation = 0.7", "relaxation = -0.1"),
            "relaxation",
        ),
        (
            valid().replace("relaxation = 0.7", "relaxation = 1.5"),
            "relaxation",
        ),
        (
            valid().replace("relaxation = 0.7", "relaxation = nan"),
            "relaxation",
        ),
        (
            valid().replace("[solver.momentum]", "[solver.\"\"]"),
            "role",
        ),
    ];
    for (input, needle) in cases {
        expect_rejected(&input, needle);
    }
}

#[test]
fn rejects_invalid_materials_convergence_and_pressure_reference() {
    let materials = [
        (valid().replace("density = 1.0", "density = 0.0"), "density"),
        (valid().replace("density = 1.0", "density = nan"), "density"),
        (
            valid().replace("viscosity = 0.1", "viscosity = -1.0"),
            "viscosity",
        ),
        (without_first(&valid(), "viscosity = 0.1\n"), "viscosity"),
    ];
    for (input, needle) in materials {
        expect_rejected(&input, needle);
    }

    let convergence = [
        (
            valid().replace("momentum_tolerance = 1e-4", "momentum_tolerance = 0.0"),
            "momentum_tolerance",
        ),
        (
            valid().replace(
                "continuity_tolerance = 1e-6",
                "continuity_tolerance = -1e-6",
            ),
            "continuity_tolerance",
        ),
        (
            valid().replace(
                "continuity_absolute_tolerance = 1e-10",
                "continuity_absolute_tolerance = -1.0",
            ),
            "continuity_absolute_tolerance",
        ),
        (
            without_first(&valid(), "continuity_absolute_tolerance = 1e-10\n"),
            "continuity_absolute_tolerance",
        ),
    ];
    for (input, needle) in convergence {
        expect_rejected(&input, needle);
    }

    expect_rejected(
        &valid().replace("value = 0.0\n\n[output]", "value = nan\n\n[output]"),
        "pressure reference value",
    );
    expect_rejected(
        &valid().replace("cell = 0\nvalue", "cell = -1\nvalue"),
        "cell",
    );
}

#[test]
fn zero_continuity_floor_is_allowed() {
    let input = valid().replace(
        "continuity_absolute_tolerance = 1e-10",
        "continuity_absolute_tolerance = 0.0",
    );
    let config = parse_case_config_str(&input, Path::new("case")).expect("zero floor valid");
    assert_eq!(
        config.convergence.map(|c| c.continuity_absolute_tolerance),
        Some(0.0)
    );
}

#[test]
fn rejects_invalid_boundary_values() {
    let string_value = scalar_v2().replace("U = 0.0", "U = \"0.0\"");
    let err = parse_case_config_str(&string_value, Path::new("case"))
        .expect_err("string boundary value must fail");
    assert!(!err.message().is_empty());

    let nan_value = scalar_v2().replace("U = 0.0", "U = nan");
    expect_rejected(&nan_value, "value");

    let inf_value = scalar_v2().replace("U = 0.0", "U = inf");
    expect_rejected(&inf_value, "value");
}

#[test]
fn rejects_invalid_initial_values() {
    let nan_initial = valid().replace("Ux = 0.0\nP = 0.0", "Ux = nan\nP = 0.0");
    expect_rejected(&nan_initial, "initial");
    let inf_initial = valid().replace("Ux = 0.0\nP = 0.0", "Ux = 0.0\nP = inf");
    expect_rejected(&inf_initial, "initial");
    let empty_name = valid().replace("Ux = 0.0\nP = 0.0", "\"\" = 1.0");
    expect_rejected(&empty_name, "initial field name");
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
    let with_flow = format!("{}\n[flow]\nvelocity = [1.0, 0.5, 0.0]\n", valid());
    let config = parse_case_config_str(&with_flow, Path::new("case")).expect("flow must parse");
    assert_eq!(
        config.flow,
        Some(solver::case_config::FlowConfig {
            velocity: [1.0, 0.5, 0.0],
        })
    );

    let without = parse_case_config_str(&valid(), Path::new("case")).expect("no flow parses");
    assert_eq!(without.flow, None);
}

#[test]
fn rejects_non_finite_flow_velocity() {
    let input = format!("{}\n[flow]\nvelocity = [1.0, 0.0, nan]\n", valid());
    expect_rejected(&input, "velocity");
}

#[test]
fn rejects_flow_with_wrong_arity() {
    let input = format!("{}\n[flow]\nvelocity = [1.0, 0.0]\n", valid());
    expect_rejected(&input, "velocity");
}
