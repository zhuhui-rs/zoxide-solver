use std::collections::BTreeMap;

use discretization_fvm::{
    Discretization, FieldBoundary, FlowFields, FlowPatchBoundary, NsDiscreteProblem,
    NsDiscretization, PressureReference, SimpleSettings, SimpleSolve, SimpleState, SimpleView,
    SimpleViewParts, SimpleWorkspace,
};
use linalg::{solve_pcg, PcgOptions};
use mesh_gen::{generate_hex_box, HexParams};
use solver::case_config::{SolverConfig, SolverMethod};
use solver::mesh::{MeshGeometryBuilder, MeshTopologyValidator, ValidatedGeometry};

const PATCHES: [&str; 6] = ["left", "right", "bottom", "top", "back", "front"];

fn box_geometry(cells: [u32; 3]) -> ValidatedGeometry {
    let mesh = generate_hex_box(&HexParams {
        origin: [0.0; 3],
        lengths: [1.0; 3],
        cells,
    })
    .expect("mesh generation");
    let topology = MeshTopologyValidator::validate(mesh).expect("valid topology");
    MeshGeometryBuilder::build(topology).expect("valid geometry")
}

fn uniform_boundaries(velocity: [f64; 3]) -> BTreeMap<String, FlowPatchBoundary> {
    PATCHES
        .iter()
        .map(|name| {
            (
                (*name).to_owned(),
                FlowPatchBoundary::velocity_dirichlet(velocity),
            )
        })
        .collect()
}

fn base_settings() -> SimpleSettings {
    SimpleSettings {
        density: 1.0,
        viscosity: 0.1,
        velocity_relaxation: 0.7,
        pressure_relaxation: 0.3,
        momentum_tolerance: 1e-4,
        continuity_tolerance: 1e-6,
        continuity_absolute_tolerance: 1e-10,
        max_iterations: 200,
        pressure_reference: Some(PressureReference {
            cell: 0,
            value: 0.0,
        }),
        momentum_solver: SolverConfig {
            method: SolverMethod::Bicgstab,
            tolerance: 1e-12,
            max_iterations: 2000,
        },
        pressure_solver: SolverConfig {
            method: SolverMethod::Pcg,
            tolerance: 1e-12,
            max_iterations: 2000,
        },
    }
}

#[test]
fn build_validates_boundaries_and_settings() {
    let geometry = box_geometry([2, 2, 2]);
    let settings = base_settings();
    let good = uniform_boundaries([0.0; 3]);
    assert!(NsDiscreteProblem::build(&geometry, &good, settings.clone()).is_ok());

    let mut mismatched = good.clone();
    let patch = mismatched.get_mut("top").expect("top patch");
    patch.velocity[1] = FieldBoundary::neumann(0.0);
    let err = NsDiscreteProblem::build(&geometry, &mismatched, settings.clone())
        .expect_err("mismatched kinds must fail");
    test_support::assert_error_contains!(err, "same velocity boundary type");

    let mut neumann_velocity = good.clone();
    let patch = neumann_velocity.get_mut("top").expect("top patch");
    patch.velocity = [
        FieldBoundary::neumann(0.0),
        FieldBoundary::neumann(0.0),
        FieldBoundary::neumann(0.0),
    ];
    let err = NsDiscreteProblem::build(&geometry, &neumann_velocity, settings.clone())
        .expect_err("neumann velocity must fail");
    test_support::assert_error_contains!(err, "Dirichlet");

    let mut non_finite_velocity = good.clone();
    non_finite_velocity.get_mut("top").expect("top").velocity[0] =
        FieldBoundary::dirichlet(f64::NAN);
    let err = NsDiscreteProblem::build(&geometry, &non_finite_velocity, settings.clone())
        .expect_err("non-finite velocity must fail");
    test_support::assert_error_contains!(err, "finite");

    let mut bad_pressure = good.clone();
    bad_pressure.get_mut("top").expect("top").pressure = FieldBoundary::dirichlet(0.0);
    let err = NsDiscreteProblem::build(&geometry, &bad_pressure, settings.clone())
        .expect_err("pressure Dirichlet must fail");
    test_support::assert_error_contains!(err, "Neumann pressure");

    let mut non_zero_pressure = good.clone();
    non_zero_pressure.get_mut("top").expect("top").pressure = FieldBoundary::neumann(1.0);
    let err = NsDiscreteProblem::build(&geometry, &non_zero_pressure, settings.clone())
        .expect_err("non-zero pressure Neumann must fail");
    test_support::assert_error_contains!(err, "Neumann pressure");

    let mut missing_patch = good.clone();
    missing_patch.remove("top");
    let err = NsDiscreteProblem::build(&geometry, &missing_patch, settings.clone())
        .expect_err("missing patch must fail");
    test_support::assert_error_contains!(err, "missing boundary conditions");

    let mut unknown_patch = good.clone();
    unknown_patch.insert(
        "surprise".to_owned(),
        FlowPatchBoundary::velocity_dirichlet([0.0; 3]),
    );
    let err = NsDiscreteProblem::build(&geometry, &unknown_patch, settings.clone())
        .expect_err("unknown patch must fail");
    test_support::assert_error_contains!(err, "unknown boundary patch");

    // Settings validation branches.
    let mut bad = settings.clone();
    bad.density = 0.0;
    test_support::assert_error_contains!(
        NsDiscreteProblem::build(&geometry, &good, bad).expect_err("density"),
        "density"
    );
    let mut bad = settings.clone();
    bad.viscosity = f64::NAN;
    test_support::assert_error_contains!(
        NsDiscreteProblem::build(&geometry, &good, bad).expect_err("viscosity"),
        "viscosity"
    );
    let mut bad = settings.clone();
    bad.velocity_relaxation = 1.5;
    test_support::assert_error_contains!(
        NsDiscreteProblem::build(&geometry, &good, bad).expect_err("relaxation"),
        "velocity_relaxation"
    );
    let mut bad = settings.clone();
    bad.pressure_relaxation = 0.0;
    test_support::assert_error_contains!(
        NsDiscreteProblem::build(&geometry, &good, bad).expect_err("pressure relaxation"),
        "pressure_relaxation"
    );
    let mut bad = settings.clone();
    bad.momentum_tolerance = 0.0;
    test_support::assert_error_contains!(
        NsDiscreteProblem::build(&geometry, &good, bad).expect_err("tolerance"),
        "momentum_tolerance"
    );
    let mut bad = settings.clone();
    bad.continuity_absolute_tolerance = -1.0;
    test_support::assert_error_contains!(
        NsDiscreteProblem::build(&geometry, &good, bad).expect_err("floor"),
        "continuity_absolute_tolerance"
    );
    let mut bad = settings.clone();
    bad.max_iterations = 0;
    test_support::assert_error_contains!(
        NsDiscreteProblem::build(&geometry, &good, bad).expect_err("max iterations"),
        "max_iterations"
    );
    let mut bad = settings.clone();
    bad.momentum_solver.tolerance = 0.0;
    test_support::assert_error_contains!(
        NsDiscreteProblem::build(&geometry, &good, bad).expect_err("solver tolerance"),
        "momentum_solver"
    );
    let mut bad = settings.clone();
    bad.pressure_solver.max_iterations = 0;
    test_support::assert_error_contains!(
        NsDiscreteProblem::build(&geometry, &good, bad).expect_err("solver iterations"),
        "pressure_solver"
    );
    let mut bad = settings.clone();
    bad.pressure_reference = None;
    test_support::assert_error_contains!(
        NsDiscreteProblem::build(&geometry, &good, bad).expect_err("reference missing"),
        "pressure reference"
    );
    let mut bad = settings.clone();
    bad.pressure_reference = Some(PressureReference {
        cell: 100,
        value: 0.0,
    });
    test_support::assert_error_contains!(
        NsDiscreteProblem::build(&geometry, &good, bad).expect_err("reference cell"),
        "out of range"
    );
    let mut bad = settings.clone();
    bad.pressure_reference = Some(PressureReference {
        cell: 0,
        value: f64::INFINITY,
    });
    test_support::assert_error_contains!(
        NsDiscreteProblem::build(&geometry, &good, bad).expect_err("reference value"),
        "pressure reference value"
    );
}

#[test]
fn momentum_assembly_uses_shared_under_relaxed_matrix_and_component_rhs() {
    let geometry = box_geometry([2, 2, 2]);
    let mut settings = base_settings();
    settings.density = 1.0;
    settings.viscosity = 1.0;
    settings.velocity_relaxation = 0.5;
    let boundaries = uniform_boundaries([0.0; 3]);
    let problem =
        NsDiscreteProblem::build(&geometry, &boundaries, settings).expect("valid problem");
    let mut fields = FlowFields::zeros(problem.n_cells);
    // old velocity contributes under-relaxation source: (1-alpha)/alpha * a_P * u_old
    for value in &mut fields.velocity[0] {
        *value = 1.0;
    }
    let flux = vec![0.0; problem.n_internal_faces];
    let momentum = problem
        .assemble_momentum(&fields, &flux)
        .expect("momentum assembly");
    // corner cell of 2x2x2 cube: 3 internal faces (g=0.5) + 3 boundary faces (g=1) -> 4.5 / 0.5 = 9.0
    assert!(
        (momentum.diagonal[0] - 9.0).abs() < 1e-12,
        "diag={}",
        momentum.diagonal[0]
    );
    assert!(
        (momentum.rhs_x[0] - 4.5).abs() < 1e-12,
        "rhs_x={}",
        momentum.rhs_x[0]
    );
    assert_eq!(momentum.rhs_y, vec![0.0; problem.n_cells]);
    assert_eq!(momentum.rhs_z, vec![0.0; problem.n_cells]);

    // Component RHS differ when boundary velocity has a single component.
    let boundaries = uniform_boundaries([1.0, 0.0, 0.0]);
    let problem =
        NsDiscreteProblem::build(&geometry, &boundaries, base_settings()).expect("valid problem");
    let fields = FlowFields::zeros(problem.n_cells);
    let flux = vec![0.0; problem.n_internal_faces];
    let momentum = problem
        .assemble_momentum(&fields, &flux)
        .expect("momentum assembly");
    assert!(momentum.rhs_x.iter().any(|value| value.abs() > 1e-6));
    assert!(momentum.rhs_y.iter().all(|value| value.abs() < 1e-12));
    assert!(momentum.rhs_z.iter().all(|value| value.abs() < 1e-12));
}

#[test]
fn uniform_flow_is_preserved_by_rhie_chow_and_pressure_correction() {
    let geometry = box_geometry([4, 4, 1]);
    let boundaries = uniform_boundaries([1.0, 0.0, 0.0]);
    let problem =
        NsDiscreteProblem::build(&geometry, &boundaries, base_settings()).expect("valid problem");
    let mut fields = FlowFields::zeros(problem.n_cells);
    for value in &mut fields.velocity[0] {
        *value = 1.0;
    }
    let solution = SimpleSolve.solve(&problem, &fields).expect("SIMPLE solve");
    assert!(
        solution.converged,
        "uniform flow must converge: {solution:?}"
    );
    assert_eq!(solution.iterations, 1);
    for value in &solution.fields.velocity[0] {
        assert!((*value - 1.0).abs() < 1e-10, "ux={value}");
    }
    for value in solution.fields.velocity[1]
        .iter()
        .chain(solution.fields.velocity[2].iter())
    {
        assert!(value.abs() < 1e-10, "transverse velocity={value}");
    }
    assert!(solution
        .fields
        .pressure
        .iter()
        .all(|value| value.abs() < 1e-10));
    assert!(solution.momentum_residual_history[0] < 1e-10);
    assert!(solution.continuity_residual_history[0] < 1e-10);
}

#[test]
fn rhie_chow_flux_cancels_linear_pressure_gradient() {
    let geometry = box_geometry([4, 4, 1]);
    let boundaries = uniform_boundaries([0.0; 3]);
    let problem =
        NsDiscreteProblem::build(&geometry, &boundaries, base_settings()).expect("valid problem");
    let mut fields = FlowFields::zeros(problem.n_cells);
    for (cell, center) in geometry.cell_centers.iter().enumerate() {
        fields.pressure[cell] = 2.0 * center[0] - 3.0 * center[1] + 0.5;
    }
    let gradient = problem
        .compute_gradient(&fields.pressure)
        .expect("gradient");
    let d_momentum = vec![1.0; problem.n_cells];
    let rhie = problem
        .compute_rhie_chow_flux(&fields, &gradient, &d_momentum)
        .expect("rhie-chow flux");
    assert!(
        rhie.internal_flux.iter().all(|value| value.abs() < 1e-12),
        "flux={:?}",
        rhie.internal_flux
    );
}

#[test]
fn pressure_correction_matrix_is_symmetric_pinned_and_spd() {
    let geometry = box_geometry([4, 4, 1]);
    let boundaries = uniform_boundaries([0.0; 3]);
    let problem =
        NsDiscreteProblem::build(&geometry, &boundaries, base_settings()).expect("valid problem");
    let n = problem.n_cells;
    let face_g = vec![1.0; problem.n_internal_faces];
    let mut flux = vec![0.0; problem.n_internal_faces];
    for (index, value) in flux.iter_mut().enumerate() {
        *value = if index % 2 == 0 { 1.0 } else { -0.5 };
    }
    let system = problem
        .assemble_pressure_correction(&face_g, &flux)
        .expect("pressure correction system");
    assert_eq!(system.matrix.pattern().n_rows(), n);
    for row in 0..n {
        for column in 0..n {
            let a = system.matrix.get(row, column).unwrap_or(0.0);
            let b = system.matrix.get(column, row).unwrap_or(0.0);
            assert!(
                (a - b).abs() < 1e-14,
                "asymmetry at ({row},{column}): {a} vs {b}"
            );
        }
    }
    // reference cell 0 is pinned to p' = 0
    assert_eq!(system.matrix.get(0, 0), Some(1.0));
    for column in 1..n {
        assert_eq!(system.matrix.get(0, column).unwrap_or(0.0), 0.0);
        assert_eq!(system.matrix.get(column, 0).unwrap_or(0.0), 0.0);
    }
    assert_eq!(system.rhs[0], 0.0);
    let continuity_sum: f64 = system.continuity.iter().sum();
    assert!(continuity_sum.abs() < 1e-12);
    let solved = solve_pcg(
        &system.matrix,
        &system.rhs,
        None,
        PcgOptions::new(1e-12, 2000),
    )
    .expect("SPD pressure correction must solve with PCG");
    assert!(solved.converged);
    assert_eq!(solved.solution[0], 0.0);
}

#[test]
fn simple_solves_small_lid_driven_cavity_case() {
    let geometry = box_geometry([4, 4, 1]);
    let mut boundaries = uniform_boundaries([0.0; 3]);
    boundaries.insert(
        "top".to_owned(),
        FlowPatchBoundary::velocity_dirichlet([1.0, 0.0, 0.0]),
    );
    let mut settings = base_settings();
    settings.viscosity = 0.2;
    settings.max_iterations = 300;
    let problem =
        NsDiscreteProblem::build(&geometry, &boundaries, settings).expect("valid problem");
    let initial = FlowFields::zeros(problem.n_cells);
    let solution = SimpleSolve.solve(&problem, &initial).expect("SIMPLE solve");
    assert!(
        solution.converged,
        "cavity must converge: iterations={} momentum_tail={:?} continuity_tail={:?}",
        solution.iterations,
        solution.momentum_residual_history.last(),
        solution.continuity_residual_history.last()
    );
    assert!(solution.iterations > 1);
    assert!(solution.fields.velocity[0]
        .iter()
        .all(|value| value.is_finite()));
    assert!(solution
        .fields
        .pressure
        .iter()
        .all(|value| value.is_finite()));
    assert!(solution.fields.velocity[0]
        .iter()
        .any(|value| value.abs() > 1e-3));
    // The velocity field on the lid column should be positive near the lid.
    let lid_positive = solution.fields.velocity[0]
        .iter()
        .any(|&value| value > 0.05);
    assert!(lid_positive, "lid motion must drive positive ux");
}

#[test]
fn public_operators_reject_shape_mismatches() {
    let geometry = box_geometry([2, 2, 2]);
    let boundaries = uniform_boundaries([0.0; 3]);
    let problem =
        NsDiscreteProblem::build(&geometry, &boundaries, base_settings()).expect("valid problem");
    let fields = FlowFields::zeros(problem.n_cells);

    let err = problem
        .compute_gradient(&vec![0.0; problem.n_cells - 1])
        .expect_err("gradient field length mismatch");
    test_support::assert_error_contains!(err, "length");

    let mut bad_fields = fields.clone();
    bad_fields.velocity[1].pop();
    let err = problem
        .assemble_momentum(&bad_fields, &vec![0.0; problem.n_internal_faces])
        .expect_err("velocity length mismatch");
    test_support::assert_error_contains!(err, "velocity component 1");
    bad_fields = fields.clone();
    bad_fields.pressure.pop();
    let err = problem
        .assemble_momentum(&bad_fields, &vec![0.0; problem.n_internal_faces])
        .expect_err("pressure length mismatch");
    test_support::assert_error_contains!(err, "pressure length");

    let err = problem
        .assemble_momentum(&fields, &vec![0.0; problem.n_internal_faces - 1])
        .expect_err("mass flux length mismatch");
    test_support::assert_error_contains!(err, "internal mass flux length");

    let gradient = problem
        .compute_gradient(&fields.pressure)
        .expect("gradient");
    let mut bad_gradient = gradient.clone();
    bad_gradient.x.pop();
    let err = problem
        .compute_rhie_chow_flux(&fields, &bad_gradient, &vec![1.0; problem.n_cells])
        .expect_err("gradient length mismatch");
    test_support::assert_error_contains!(err, "pressure gradient length");
    let err = problem
        .compute_rhie_chow_flux(&fields, &gradient, &vec![1.0; problem.n_cells - 1])
        .expect_err("d_momentum length mismatch");
    test_support::assert_error_contains!(err, "d_momentum length");

    let err = problem
        .assemble_pressure_correction(
            &vec![1.0; problem.n_internal_faces - 1],
            &vec![0.0; problem.n_internal_faces],
        )
        .expect_err("face_g length mismatch");
    test_support::assert_error_contains!(err, "face_g length");
    let err = problem
        .assemble_pressure_correction(
            &vec![1.0; problem.n_internal_faces],
            &vec![0.0; problem.n_internal_faces - 1],
        )
        .expect_err("flux length mismatch");
    test_support::assert_error_contains!(err, "internal flux length");

    let err = SimpleSolve
        .solve(&problem, &bad_fields)
        .expect_err("solve rejects invalid fields");
    test_support::assert_error_contains!(err, "pressure length");
}

#[test]
fn simple_reports_non_converged_linear_solvers() {
    let geometry = box_geometry([4, 4, 1]);
    let mut boundaries = uniform_boundaries([0.0; 3]);
    boundaries.insert(
        "top".to_owned(),
        FlowPatchBoundary::velocity_dirichlet([1.0, 0.0, 0.0]),
    );
    let initial = FlowFields::zeros(16);

    let mut settings = base_settings();
    settings.momentum_solver.max_iterations = 1;
    settings.momentum_solver.tolerance = 1e-30;
    let problem =
        NsDiscreteProblem::build(&geometry, &boundaries, settings).expect("valid problem");
    let err = SimpleSolve
        .solve(&problem, &initial)
        .expect_err("momentum under-iterated solve must fail");
    test_support::assert_error_contains!(err, "momentum component");

    let mut settings = base_settings();
    settings.viscosity = 0.2;
    settings.max_iterations = 2;
    settings.pressure_solver.max_iterations = 1;
    settings.pressure_solver.tolerance = 1e-30;
    let problem =
        NsDiscreteProblem::build(&geometry, &boundaries, settings).expect("valid problem");
    let err = SimpleSolve
        .solve(&problem, &initial)
        .expect_err("pressure under-iterated solve must fail");
    test_support::assert_error_contains!(err, "pressure correction");
}

#[test]
fn simple_maps_internal_linear_solver_and_diagonal_errors() {
    let geometry = box_geometry([4, 4, 1]);
    let mut boundaries = uniform_boundaries([0.0; 3]);
    boundaries.insert(
        "top".to_owned(),
        FlowPatchBoundary::velocity_dirichlet([1.0, 0.0, 0.0]),
    );
    let initial = FlowFields::zeros(16);

    // Mutated post-build settings drive the linear solver error mapping branches.
    let mut problem =
        NsDiscreteProblem::build(&geometry, &boundaries, base_settings()).expect("valid problem");
    problem.settings.momentum_solver.tolerance = 0.0;
    let err = SimpleSolve
        .solve(&problem, &initial)
        .expect_err("invalid momentum solver config must fail");
    test_support::assert_error_contains!(err, "momentum component");

    let mut settings = base_settings();
    settings.viscosity = 0.05;
    let mut problem =
        NsDiscreteProblem::build(&geometry, &boundaries, settings).expect("valid problem");
    problem.settings.pressure_solver.tolerance = 0.0;
    let err = SimpleSolve
        .solve(&problem, &initial)
        .expect_err("invalid pressure solver config must fail");
    test_support::assert_error_contains!(err, "pressure correction solve failed");

    let mut problem =
        NsDiscreteProblem::build(&geometry, &boundaries, base_settings()).expect("valid problem");
    problem.settings.velocity_relaxation = -1.0;
    let err = SimpleSolve
        .solve(&problem, &initial)
        .expect_err("non-positive momentum diagonal must fail");
    test_support::assert_error_contains!(err, "momentum diagonal");
}

fn nonuniform_box_geometry() -> ValidatedGeometry {
    let mut mesh = generate_hex_box(&HexParams {
        origin: [0.0; 3],
        lengths: [3.0, 1.0, 1.0],
        cells: [2, 2, 1],
    })
    .expect("mesh generation");
    // Move the middle x-plane from x = 1.5 to x = 1.0 so cell widths are 1 and 2.
    let nodes_per_plane = (2 + 1) * (1 + 1);
    for (index, x) in mesh.nodes.x.iter_mut().enumerate() {
        if index / nodes_per_plane == 1 {
            *x = 1.0;
        }
    }
    let topology = MeshTopologyValidator::validate(mesh).expect("valid topology");
    MeshGeometryBuilder::build(topology).expect("valid geometry")
}

#[test]
fn nonuniform_orthogonal_face_weights_use_geometric_interpolation() {
    let geometry = nonuniform_box_geometry();
    assert_eq!(geometry.cell_centers.len(), 4);
    let boundaries = uniform_boundaries([0.0; 3]);
    let problem =
        NsDiscreteProblem::build(&geometry, &boundaries, base_settings()).expect("valid problem");
    let mut fields = FlowFields::zeros(problem.n_cells);
    for cell in 0..problem.n_cells {
        fields.velocity[0][cell] = geometry.cell_centers[cell][0];
    }
    let gradient = problem
        .compute_gradient(&fields.pressure)
        .expect("pressure gradient");
    let rhie = problem
        .compute_rhie_chow_flux(&fields, &gradient, &[1.0, 1.0, 3.0, 3.0])
        .expect("rhie-chow flux");
    // Linear u(x) = x is exactly 1.0 at the face x = 1.0; density is 1.
    let area_x = geometry.face_area_vectors[0][0];
    assert!(
        (rhie.internal_flux[0] - area_x).abs() < 1e-12,
        "flux={} expected={}",
        rhie.internal_flux[0],
        area_x
    );
    // Owner weight is d_n / (d_o + d_n) = 1 / (0.5 + 1) = 2/3.
    let expected_face_d = (2.0 / 3.0) * 1.0 + (1.0 / 3.0) * 3.0;
    assert!(
        (rhie.face_d[0] - expected_face_d).abs() < 1e-12,
        "face_d={} expected={}",
        rhie.face_d[0],
        expected_face_d
    );
}

#[test]
fn pressure_reference_is_applied_as_uniform_offset_even_on_early_convergence() {
    let geometry = box_geometry([4, 4, 1]);
    let boundaries = uniform_boundaries([1.0, 0.0, 0.0]);
    let settings = base_settings();
    let problem =
        NsDiscreteProblem::build(&geometry, &boundaries, settings).expect("valid problem");
    let mut fields = FlowFields::zeros(problem.n_cells);
    for value in &mut fields.velocity[0] {
        *value = 1.0;
    }
    for value in &mut fields.pressure {
        *value = 5.0;
    }
    let solution = SimpleSolve.solve(&problem, &fields).expect("solve");
    assert!(solution.converged);
    assert_eq!(solution.iterations, 1);
    assert!(
        solution.fields.pressure.iter().all(|p| p.abs() < 1e-12),
        "pressure={:?}",
        solution.fields.pressure
    );

    let mut settings = base_settings();
    settings.pressure_reference = Some(PressureReference {
        cell: 0,
        value: 2.5,
    });
    let shifted_problem =
        NsDiscreteProblem::build(&geometry, &boundaries, settings).expect("valid problem");
    let shifted = SimpleSolve.solve(&shifted_problem, &fields).expect("solve");
    assert!(shifted.converged);
    assert!(
        shifted
            .fields
            .pressure
            .iter()
            .all(|p| (*p - 2.5).abs() < 1e-12),
        "pressure={:?}",
        shifted.fields.pressure
    );
}

#[test]
fn pressure_reference_value_shifts_the_whole_field_uniformly() {
    let geometry = box_geometry([4, 4, 1]);
    let mut boundaries = uniform_boundaries([0.0; 3]);
    boundaries.insert(
        "top".to_owned(),
        FlowPatchBoundary::velocity_dirichlet([1.0, 0.0, 0.0]),
    );
    let mut base = base_settings();
    base.viscosity = 0.2;
    base.max_iterations = 300;
    let problem0 =
        NsDiscreteProblem::build(&geometry, &boundaries, base.clone()).expect("valid problem");
    let initial = FlowFields::zeros(problem0.n_cells);
    let solution0 = SimpleSolve.solve(&problem0, &initial).expect("solve");
    assert!(solution0.converged);
    let mut settings = base;
    settings.pressure_reference = Some(PressureReference {
        cell: 0,
        value: 1.0,
    });
    let problem1 =
        NsDiscreteProblem::build(&geometry, &boundaries, settings).expect("valid problem");
    let solution1 = SimpleSolve.solve(&problem1, &initial).expect("solve");
    assert!(solution1.converged);
    for (p1, p0) in solution1
        .fields
        .pressure
        .iter()
        .zip(&solution0.fields.pressure)
    {
        assert!((p1 - p0 - 1.0).abs() < 1e-10, "p1={p1} p0={p0}");
    }
}

#[test]
fn build_rejects_solver_methods_incompatible_with_operator_symmetry() {
    let geometry = box_geometry([2, 2, 2]);
    let boundaries = uniform_boundaries([0.0; 3]);
    let mut settings = base_settings();
    settings.momentum_solver.method = SolverMethod::Pcg;
    let err = NsDiscreteProblem::build(&geometry, &boundaries, settings)
        .expect_err("PCG momentum solver must be rejected");
    test_support::assert_error_contains!(err, "bicgstab");
    let mut settings = base_settings();
    settings.pressure_solver.method = SolverMethod::Bicgstab;
    let err = NsDiscreteProblem::build(&geometry, &boundaries, settings)
        .expect_err("BiCGStab pressure solver must be rejected");
    test_support::assert_error_contains!(err, "pcg");
}

struct TestFlowView<'a> {
    problem: &'a NsDiscreteProblem,
    fields: FlowFields,
    workspace: SimpleWorkspace,
}

impl SimpleView for TestFlowView<'_> {
    fn split(&mut self) -> SimpleViewParts<'_> {
        SimpleViewParts {
            problem: self.problem,
            fields: &mut self.fields,
            workspace: &mut self.workspace,
        }
    }
}

#[test]
fn ns_discretization_implements_the_discretization_trait() {
    let resolved = test_support::resolved_laplace(2);
    let discretization = NsDiscretization {
        boundaries: uniform_boundaries([0.0; 3]),
        settings: base_settings(),
    };
    let capabilities = discretization.capabilities();
    assert!(capabilities.laplacian);
    assert!(capabilities.convection);
    assert!(capabilities.dirichlet);
    assert!(capabilities.neumann);
    assert!(capabilities.steady);
    let problem: NsDiscreteProblem = discretization
        .discretize(&resolved)
        .expect("NS discretization");
    assert_eq!(problem.n_cells, resolved.geometry.topology.n_cells);
    assert_eq!(
        problem.n_internal_faces,
        resolved.geometry.topology.n_internal_faces
    );

    let mut boundaries = uniform_boundaries([0.0; 3]);
    boundaries.remove("top");
    let invalid = NsDiscretization {
        boundaries,
        settings: base_settings(),
    };
    let err = invalid
        .discretize(&resolved)
        .expect_err("missing patch must map to discretization error");
    test_support::assert_error_contains!(err, "missing boundary conditions");
}

#[test]
fn simple_strategy_is_generic_over_a_flow_view() {
    let geometry = box_geometry([4, 4, 1]);
    let boundaries = uniform_boundaries([1.0, 0.0, 0.0]);
    let problem =
        NsDiscreteProblem::build(&geometry, &boundaries, base_settings()).expect("valid problem");
    let mut fields = FlowFields::zeros(problem.n_cells);
    for value in &mut fields.velocity[0] {
        *value = 1.0;
    }
    let workspace = SimpleWorkspace::new(problem.n_internal_faces);
    let mut view = TestFlowView {
        problem: &problem,
        fields,
        workspace,
    };
    let solution = SimpleSolve.solve_view(&mut view).expect("view solve");
    assert!(solution.converged);
    assert_eq!(solution.iterations, 1);
    assert!(solution.fields.velocity[0]
        .iter()
        .all(|value| (*value - 1.0).abs() < 1e-10));
    assert_eq!(view.fields.velocity[0], solution.fields.velocity[0]);

    let mut state_fields = FlowFields::zeros(problem.n_cells);
    for value in &mut state_fields.velocity[0] {
        *value = 1.0;
    }
    let mut state = SimpleState {
        problem: &problem,
        fields: state_fields,
        workspace: SimpleWorkspace::new(problem.n_internal_faces),
    };
    let state_solution = SimpleSolve.solve_view(&mut state).expect("state solve");
    assert!(state_solution.converged);
}
