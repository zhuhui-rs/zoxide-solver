use std::path::Path;

use solver::case_config::parse_case_config_str;

#[test]
fn dumps_case_config_with_resolved_paths_in_stable_format() {
    let base = Path::new("cases").join("laplace");
    let case = test_support::laplace_case_text();
    let config = parse_case_config_str(&case, &base).expect("valid case config");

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
    let case = test_support::laplace_case_text();
    let with_flow = case.replace(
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
