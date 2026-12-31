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

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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

    // Mass conservation: global discrete balance of convective + diffusive
    // fluxes through the Dirichlet boundary, computed from the solved field
    // with an independent recomputation (u = (1,0,0), gamma = 0.1).
    let (solution, geometry) = solve_advection(8);
    let mesh = &geometry.topology.mesh;
    let mut net_flux = 0.0;
    for patch in &mesh.boundaries {
        let dirichlet_value = match patch.name.as_str() {
            "left" => Some(0.0),
            "right" => Some(1.0),
            _ => None,
        };
        let start = patch.start_face as usize;
        let end = start + patch.n_faces as usize;
        for face in start..end {
            let owner = mesh.owner[face] as usize;
            let area_vector = geometry.face_area_vectors[face];
            let phi = area_vector[0];
            let t_cell = solution.values[owner];
            match dirichlet_value {
                Some(boundary_value) => {
                    let t_face = if phi > 0.0 { t_cell } else { boundary_value };
                    let convective = phi * t_face;
                    let area = norm3(area_vector);
                    let distance = norm3(sub3(
                        geometry.face_centers[face],
                        geometry.cell_centers[owner],
                    ));
                    let diffusive = 0.1 * area / distance * (t_cell - boundary_value);
                    net_flux += convective + diffusive;
                }
                None => {
                    // Zero-gradient Neumann patch: face value extrapolates the
                    // cell value; the diffusive flux is the prescribed gradient (0).
                    net_flux += phi * t_cell;
                }
            }
        }
    }
    assert!(
        net_flux.abs() <= 1e-12,
        "net boundary flux imbalance: {net_flux:e}"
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

fn solve_with_velocity(velocity: [f64; 3]) -> (SteadySolution, ValidatedGeometry) {
    let text = format!(
        r#"
schema_version = 1

[mesh]
path = "cube.toml"

[flow]
velocity = [{}, {}, {}]

[boundaries.right]
field = "T"
kind = "dirichlet"
value = 1.0

[boundaries.left]
field = "T"
kind = "neumann"
value = 0.0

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
"#,
        velocity[0], velocity[1], velocity[2]
    );
    let case: CaseConfig = parse_case_config_str(&text, Path::new("case")).expect("case config");
    let resolved = resolve_problem(
        advection_diffusion() as PdeModel,
        case,
        box_geometry([4, 2, 2]),
    )
    .expect("binding must succeed");
    let problem = FvmDiscretization
        .discretize(&resolved)
        .expect("advection must discretize");
    let solution = SteadyLinearSolve
        .solve(&problem)
        .expect("advection must solve");
    assert!(solution.converged);
    (solution, resolved.geometry)
}

#[test]
fn reversed_flow_through_neumann_outlet_preserves_uniform_field() {
    // Reversed flow (negative velocity component): right Dirichlet is the
    // inflow (T=1), left Neumann is the outflow with nonzero normal flux.
    // The physical solution is T=1 everywhere.
    let (solution, _) = solve_with_velocity([-1.0, 0.0, 0.0]);
    for value in &solution.values {
        assert!((value - 1.0).abs() < 1e-10, "value = {value}");
    }
}
