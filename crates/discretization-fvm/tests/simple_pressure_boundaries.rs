use std::collections::BTreeMap;

use discretization_fvm::{
    FieldBoundary, FlowFields, FlowPatchBoundary, NsDiscreteProblem, PressureReference, SimpleSolve,
};
use linalg::{solve_pcg, PcgOptions};
use solver::case_config::BoundaryKind;
use solver::mesh::ValidatedGeometry;

fn pressure_boundaries(p_inlet: f64, p_outlet: f64) -> BTreeMap<String, FlowPatchBoundary> {
    let mut boundaries = test_support::uniform_flow_boundaries([0.0; 3]);
    boundaries.insert(
        "left".to_owned(),
        FlowPatchBoundary::pressure_dirichlet(p_inlet),
    );
    boundaries.insert(
        "right".to_owned(),
        FlowPatchBoundary::pressure_dirichlet(p_outlet),
    );
    boundaries
}

fn pressure_problem(cells: [u32; 3]) -> (ValidatedGeometry, NsDiscreteProblem) {
    let geometry = test_support::box_geometry(cells);
    let mut settings = test_support::simple_settings();
    settings.pressure_reference = None;
    let problem = NsDiscreteProblem::build(&geometry, &pressure_boundaries(1.0, 0.0), settings)
        .expect("pressure-boundary problem must build");
    (geometry, problem)
}

#[test]
fn build_validates_neumann_velocity_and_dirichlet_pressure_pairs() {
    let geometry = test_support::box_geometry([2, 2, 2]);
    let boundaries = pressure_boundaries(1.0, 0.0);
    let mut settings = test_support::simple_settings();
    settings.pressure_reference = None;
    assert!(NsDiscreteProblem::build(&geometry, &boundaries, settings.clone()).is_ok());

    let mut non_zero_gradient = boundaries.clone();
    non_zero_gradient.get_mut("left").expect("left").velocity[0] = FieldBoundary::neumann(0.5);
    let err = NsDiscreteProblem::build(&geometry, &non_zero_gradient, settings.clone())
        .expect_err("non-zero velocity Neumann gradient must fail");
    test_support::assert_error_contains!(err, "zero gradient");

    let mut neumann_pressure = boundaries.clone();
    neumann_pressure.get_mut("left").expect("left").pressure = FieldBoundary::neumann(0.0);
    let err = NsDiscreteProblem::build(&geometry, &neumann_pressure, settings.clone())
        .expect_err("Neumann pressure on pressure patch must fail");
    test_support::assert_error_contains!(err, "Dirichlet pressure");

    let mut non_finite_pressure = pressure_boundaries(f64::NAN, 0.0);
    non_finite_pressure
        .get_mut("right")
        .expect("right")
        .pressure = FieldBoundary::dirichlet(0.0);
    let err = NsDiscreteProblem::build(&geometry, &non_finite_pressure, settings.clone())
        .expect_err("non-finite pressure must fail");
    test_support::assert_error_contains!(err, "pressure value");

    let mut with_reference = settings.clone();
    with_reference.pressure_reference = Some(PressureReference {
        cell: 0,
        value: 0.0,
    });
    let err = NsDiscreteProblem::build(&geometry, &boundaries, with_reference)
        .expect_err("reference with pressure boundaries must fail");
    test_support::assert_error_contains!(err, "pressure reference must not be set");

    let mut closed_settings = test_support::simple_settings();
    closed_settings.pressure_reference = None;
    let err = NsDiscreteProblem::build(
        &geometry,
        &test_support::uniform_flow_boundaries([0.0; 3]),
        closed_settings,
    )
    .expect_err("closed domain without reference must fail");
    test_support::assert_error_contains!(err, "pressure reference is required");

    let mut physical_kind = boundaries;
    physical_kind.get_mut("left").expect("left").velocity = [
        FieldBoundary {
            kind: BoundaryKind::Wall,
            value: 0.0,
        },
        FieldBoundary {
            kind: BoundaryKind::Wall,
            value: 0.0,
        },
        FieldBoundary {
            kind: BoundaryKind::Wall,
            value: 0.0,
        },
    ];
    let err = NsDiscreteProblem::build(&geometry, &physical_kind, settings)
        .expect_err("physical kind must be rejected by primitive SIMPLE core");
    test_support::assert_error_contains!(err, "unsupported velocity boundary kind");
}

#[test]
fn pressure_boundary_rhie_chow_flux_cancels_linear_pressure_and_conductance_matches() {
    let (geometry, problem) = pressure_problem([2, 2, 2]);
    let mut fields = FlowFields::zeros(problem.n_cells);
    for (cell, center) in geometry.cell_centers.iter().enumerate() {
        fields.pressure[cell] = 1.0 - center[0];
    }
    let gradient = problem
        .compute_gradient(&fields.pressure)
        .expect("gradient");
    let d_momentum = vec![1.0; problem.n_cells];
    let conductance = problem
        .pressure_boundary_conductance(&d_momentum)
        .expect("conductance");
    assert_eq!(conductance.len(), 8);
    assert!(
        conductance.iter().all(|value| (*value - 1.0).abs() < 1e-12),
        "conductance={conductance:?}"
    );
    let flux = problem
        .compute_pressure_boundary_flux(&fields, &gradient, &d_momentum)
        .expect("flux");
    assert!(
        flux.iter().all(|value| value.abs() < 1e-12),
        "linear pressure must cancel boundary flux: {flux:?}"
    );

    let zero_fields = FlowFields::zeros(problem.n_cells);
    let zero_gradient = problem
        .compute_gradient(&zero_fields.pressure)
        .expect("zero gradient");
    let flux = problem
        .compute_pressure_boundary_flux(&zero_fields, &zero_gradient, &d_momentum)
        .expect("flux");
    assert!(
        flux[..4].iter().all(|value| (*value + 1.0).abs() < 1e-12),
        "left inflow flux={flux:?}"
    );
    assert!(
        flux[4..].iter().all(|value| value.abs() < 1e-12),
        "right flux={flux:?}"
    );

    let err = problem
        .pressure_boundary_conductance(&vec![1.0; problem.n_cells - 1])
        .expect_err("conductance length mismatch");
    test_support::assert_error_contains!(err, "d_momentum length");
    let mut short_gradient = gradient;
    short_gradient.x.pop();
    let err = problem
        .compute_pressure_boundary_flux(&fields, &short_gradient, &d_momentum)
        .expect_err("gradient length mismatch");
    test_support::assert_error_contains!(err, "pressure gradient length");
}

#[test]
fn pressure_correction_with_pressure_boundaries_is_symmetric_spd_without_pin() {
    let (_geometry, problem) = pressure_problem([2, 2, 2]);
    let n = problem.n_cells;
    let face_g = vec![1.0; problem.n_internal_faces];
    let d_momentum = vec![1.0; n];
    let boundary_g = problem
        .pressure_boundary_conductance(&d_momentum)
        .expect("boundary conductance");
    let boundary_flux = vec![-1.0; boundary_g.len()];
    let internal_flux = vec![0.0; problem.n_internal_faces];
    let system = problem
        .assemble_pressure_correction(&face_g, &boundary_g, &internal_flux, &boundary_flux)
        .expect("pressure correction system");
    assert_eq!(system.matrix.pattern().n_rows(), n);
    for row in 0..n {
        for column in 0..n {
            let a = system.matrix.get(row, column).unwrap_or(0.0);
            let b = system.matrix.get(column, row).unwrap_or(0.0);
            assert!((a - b).abs() < 1e-14, "asymmetry at ({row},{column})");
        }
    }
    let continuity_sum: f64 = system.continuity.iter().sum();
    assert!(
        (continuity_sum + boundary_flux.len() as f64).abs() < 1e-12,
        "continuity sum={continuity_sum}"
    );
    let solved = solve_pcg(
        &system.matrix,
        &system.rhs,
        None,
        PcgOptions::new(1e-12, 2000),
    )
    .expect("pressure correction must be SPD");
    assert!(solved.converged);

    let err = problem
        .assemble_pressure_correction(
            &face_g,
            &vec![1.0; boundary_g.len() - 1],
            &internal_flux,
            &boundary_flux,
        )
        .expect_err("boundary conductance length mismatch");
    test_support::assert_error_contains!(err, "pressure boundary conductance length");
    let err = problem
        .assemble_pressure_correction(
            &face_g,
            &boundary_g,
            &internal_flux,
            &vec![-1.0; boundary_g.len() - 1],
        )
        .expect_err("boundary flux length mismatch");
    test_support::assert_error_contains!(err, "pressure boundary flux length");
}

#[test]
fn momentum_assembly_adds_pressure_boundary_convective_diagonal() {
    let (_geometry, problem) = pressure_problem([2, 2, 2]);
    let fields = FlowFields::zeros(problem.n_cells);
    let internal_flux = vec![0.0; problem.n_internal_faces];
    let zero_boundary = vec![0.0; 8];
    let base = problem
        .assemble_momentum_with_boundaries(&fields, &internal_flux, &zero_boundary)
        .expect("base momentum");
    let boundary = vec![0.5; 8];
    let with_flux = problem
        .assemble_momentum_with_boundaries(&fields, &internal_flux, &boundary)
        .expect("momentum with boundary flux");
    let expected_increment = 0.5 / problem.settings().velocity_relaxation;
    for cell in 0..problem.n_cells {
        assert!(
            (with_flux.diagonal[cell] - base.diagonal[cell] - expected_increment).abs() < 1e-12,
            "cell {cell}: {} vs {}",
            with_flux.diagonal[cell],
            base.diagonal[cell]
        );
    }
    let err = problem
        .assemble_momentum(&fields, &internal_flux)
        .expect_err("pressure boundaries require explicit boundary flux");
    test_support::assert_error_contains!(err, "assemble_momentum_with_boundaries");
    let err = problem
        .assemble_momentum_with_boundaries(&fields, &internal_flux, &[0.0; 7])
        .expect_err("boundary flux length mismatch");
    test_support::assert_error_contains!(err, "pressure boundary flux length");
}

#[test]
fn simple_solves_pressure_driven_duct_with_fixed_pressure_boundaries() {
    let geometry = test_support::box_geometry([4, 4, 1]);
    let boundaries = pressure_boundaries(1.0, 0.0);
    let mut settings = test_support::simple_settings();
    settings.pressure_reference = None;
    settings.max_iterations = 500;
    let problem =
        NsDiscreteProblem::build(&geometry, &boundaries, settings).expect("valid problem");
    let initial = FlowFields::zeros(problem.n_cells);
    let solution = SimpleSolve.solve(&problem, &initial).expect("solve");
    assert!(
        solution.converged,
        "pressure duct must converge: iterations={} momentum_tail={:?} continuity_tail={:?}",
        solution.iterations,
        solution.momentum_residual_history.last(),
        solution.continuity_residual_history.last()
    );
    assert!(solution.fields.velocity[0]
        .iter()
        .any(|value| *value > 1e-3));
    assert!(solution
        .fields
        .velocity
        .iter()
        .flatten()
        .all(|value| value.is_finite()));
    assert!(solution
        .fields
        .pressure
        .iter()
        .all(|value| value.is_finite()));
}
