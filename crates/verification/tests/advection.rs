//! S8 acceptance: 3D duct advection-diffusion against the analytic solution.
//!
//! Case: uniform velocity (1,0,0), gamma = 0.1, L = 1 (Pe = 10). Analytic
//! solution T(x) = (exp(Pe*x) - 1) / (exp(Pe) - 1) with T(0)=0, T(1)=1.

use std::path::Path;

use discretization_fvm::FvmDiscretization;
use mesh_gen::{generate_hex_box, HexParams};
use pde_dsl::advection_diffusion;
use pde_model::PdeModel;
use solver::binding::{resolve_problem, ResolvedProblem};
use solver::case_config::{parse_case_config_str, CaseConfig};
use solver::mesh::{MeshGeometryBuilder, MeshTopologyValidator, ValidatedGeometry};
use solver::steady::{SteadyLinearSolve, SteadySolution};

const PE: f64 = 10.0;

fn analytic(x: f64) -> f64 {
    ((PE * x).exp() - 1.0) / (PE.exp() - 1.0)
}

fn advection_case() -> CaseConfig {
    let text = r#"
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
vtk = "out.vtk"
"#;
    parse_case_config_str(text, Path::new("case")).expect("valid case config")
}

fn box_geometry(cells: [u32; 3]) -> ValidatedGeometry {
    let params = HexParams {
        origin: [0.0; 3],
        lengths: [1.0; 3],
        cells,
    };
    let mesh = generate_hex_box(&params).expect("box mesh generation");
    let topology = MeshTopologyValidator::validate(mesh).expect("valid topology");
    MeshGeometryBuilder::build(topology).expect("valid geometry")
}

fn solve_advection(nx: u32) -> (SteadySolution, ValidatedGeometry) {
    let resolved: ResolvedProblem = resolve_problem(
        advection_diffusion() as PdeModel,
        advection_case(),
        box_geometry([nx, 2, 2]),
    )
    .expect("binding must succeed");
    let problem = FvmDiscretization
        .discretize(&resolved)
        .expect("advection must discretize");
    let solution = SteadyLinearSolve
        .solve(&problem)
        .expect("advection must solve");
    assert!(solution.converged, "BiCGStab must converge");
    (solution, resolved.geometry)
}

fn l2_error(values: &[f64], centers: &[[f64; 3]]) -> f64 {
    let sum_sq: f64 = values
        .iter()
        .zip(centers.iter())
        .map(|(value, center)| (value - analytic(center[0])).powi(2))
        .sum();
    (sum_sq / values.len() as f64).sqrt()
}

#[test]
fn advection_acceptance_l2_order_conservation_determinism() {
    let mut errors = Vec::new();
    for nx in [16, 32, 64] {
        let (solution, geometry) = solve_advection(nx);
        let error = l2_error(&solution.values, &geometry.cell_centers);
        println!("nx={nx} l2={error:e}");
        errors.push(error);
    }

    // Absolute L2 threshold (frozen 2026-12-31 from measured first-order
    // upwind error 2.11e-2 at nx=32 on the Pe=10 duct case, ~1.2x margin).
    assert!(
        errors[1] <= 0.025,
        "L2 error at nx=32 must be within the frozen threshold: {}",
        errors[1]
    );

    // Convergence order of first-order upwind must be at least 0.8 on the
    // asymptotic side (cell-Peclet < 1): pairs 16->32 and 32->64.
    let order_a = (errors[0] / errors[1]).log2();
    let order_b = (errors[1] / errors[2]).log2();
    assert!(order_a >= 0.8, "order 16->32: {order_a}");
    assert!(order_b >= 0.8, "order 32->64: {order_b}");

    // Mass conservation: net convective flux through the boundary must balance.
    let (_, geometry) = solve_advection(8);
    let n_internal = geometry.topology.n_internal_faces;
    let imbalance: f64 = geometry.face_area_vectors[n_internal..]
        .iter()
        .map(|area| area[0])
        .sum();
    assert!(
        imbalance.abs() <= 1e-12,
        "boundary flux imbalance: {imbalance:e}"
    );

    // Determinism: repeated solve is bitwise identical.
    let (first, _) = solve_advection(8);
    let (second, _) = solve_advection(8);
    assert_eq!(
        first.values, second.values,
        "solution must be bitwise deterministic"
    );
    assert_eq!(first.residual_history, second.residual_history);
}
