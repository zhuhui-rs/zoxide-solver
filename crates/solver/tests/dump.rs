use std::path::Path;

use solver::case_config::parse_case_config_str;

#[test]
fn dumps_case_config_with_resolved_paths_in_stable_format() {
    let base = Path::new("cases").join("laplace");
    let case = test_support::laplace_case_text();
    let config = parse_case_config_str(&case, &base).expect("valid case config");

    let expected = format!(
        concat!(
            "schema_version = 2\n",
            "mesh.path = {}\n",
            "boundaries:\n",
            "  left: kind=dirichlet values={{U=1.0}}\n",
            "  other: kind=neumann values={{U=0.0}}\n",
            "  right: kind=dirichlet values={{U=0.0}}\n",
            "solver:\n",
            "  scalar: method=pcg tolerance=1e-12 max_iterations=1000 relaxation=1.0\n",
            "output.vtk = {}\n",
        ),
        base.join("meshes/cube.toml").display(),
        base.join("out/laplace.vtk").display(),
    );
    assert_eq!(config.dump(), expected);
}

#[test]
fn dumps_optional_sections_and_flow_velocity_when_present() {
    let case = test_support::laplace_case_text().replace(
        "[solver.scalar]",
        "[flow]\nvelocity = [1.0, 0.5, 0.0]\n\n[solver.scalar]",
    );
    let case = format!(
        "{}\n[materials]\ndensity = 1.0\nviscosity = 0.1\n\n[initial]\nU = 2.0\n\n[convergence]\nmomentum_tolerance = 1e-4\ncontinuity_tolerance = 1e-6\ncontinuity_absolute_tolerance = 1e-10\n\n[pressure_reference]\ncell = 0\nvalue = 0.0\n",
        case
    );
    let base = Path::new("cases").join("laplace");
    let config = parse_case_config_str(&case, &base).expect("valid case config");
    let dump = config.dump();
    assert!(
        dump.contains("flow.velocity = [1.0, 0.5, 0.0]\n"),
        "dump: {dump}"
    );
    assert!(dump.contains("materials.density = 1.0\n"), "dump: {dump}");
    assert!(dump.contains("materials.viscosity = 0.1\n"), "dump: {dump}");
    assert!(dump.contains("initial:\n  U = 2.0\n"), "dump: {dump}");
    assert!(
        dump.contains("convergence.momentum_tolerance = 0.0001\n"),
        "dump: {dump}"
    );
    assert!(
        dump.contains("convergence.continuity_absolute_tolerance = 1e-10\n"),
        "dump: {dump}"
    );
    assert!(
        dump.contains("pressure_reference.cell = 0\npressure_reference.value = 0.0\n"),
        "dump: {dump}"
    );
}
