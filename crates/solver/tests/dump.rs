use std::path::Path;

use solver::case_config::parse_case_config_str;

const CASE: &str = r#"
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

#[test]
fn dumps_case_config_with_resolved_paths_in_stable_format() {
    let base = Path::new("cases").join("laplace");
    let config = parse_case_config_str(CASE, &base).expect("valid case config");

    let expected = format!(
        concat!(
            "schema_version = 1\n",
            "mesh.path = {}\n",
            "boundaries:\n",
            "  left: field=U kind=dirichlet value=1.0\n",
            "  other: field=U kind=neumann value=0.0\n",
            "  right: field=U kind=dirichlet value=0.0\n",
            "solver.method = pcg\n",
            "solver.tolerance = 1e-12\n",
            "solver.max_iterations = 1000\n",
            "output.vtk = {}\n",
        ),
        base.join("meshes/cube.toml").display(),
        base.join("out/laplace.vtk").display(),
    );
    assert_eq!(config.dump(), expected);
}

#[test]
fn dumps_flow_velocity_when_present() {
    let with_flow = CASE.replace(
        "[solver]",
        "[flow]
velocity = [1.0, 0.5, 0.0]

[solver]",
    );
    let base = Path::new("cases").join("laplace");
    let config = parse_case_config_str(&with_flow, &base).expect("valid case config");
    let dump = config.dump();
    assert!(
        dump.contains(
            "flow.velocity = [1.0, 0.5, 0.0]
"
        ),
        "dump: {dump}"
    );
}
