use discretization_fvm::{DiscretizationError, FvmDiscretization};
use pde_model::{BinaryOp, FieldId, OperatorId, PdeExpr, PdeModel, VectorId};
use solver::binding::{resolve_problem, ResolvedProblem};

const UNIFORM_FLOW_BOUNDARIES: &str = r#"[boundaries.left]
kind = "dirichlet"

[boundaries.left.values]
T = 1.0

[boundaries.right]
kind = "neumann"

[boundaries.right.values]
T = 0.0

[boundaries.other]
kind = "neumann"

[boundaries.other.values]
T = 0.0"#;

fn laplacian_of(field: FieldId) -> PdeExpr {
    PdeExpr::Call(OperatorId::Laplacian, vec![PdeExpr::FieldRef(field)])
}

fn div_call(arguments: Vec<PdeExpr>) -> PdeExpr {
    PdeExpr::Call(OperatorId::Div, arguments)
}

fn advection_residual_with_div(div: PdeExpr, diffusion: PdeExpr) -> PdeExpr {
    PdeExpr::Binary(
        BinaryOp::Sub,
        Box::new(PdeExpr::Binary(
            BinaryOp::Sub,
            Box::new(div),
            Box::new(diffusion),
        )),
        Box::new(PdeExpr::Const(0.0)),
    )
}

fn advection_residual(diffusion: PdeExpr) -> PdeExpr {
    advection_residual_with_div(
        div_call(vec![
            PdeExpr::FieldRef(FieldId::new(0)),
            PdeExpr::VectorRef(VectorId::new(0)),
        ]),
        diffusion,
    )
}

fn model_with_residual(residual: PdeExpr) -> PdeModel {
    let mut model = test_support::advection_model();
    model.equations[0].residual = residual;
    model
}

fn resolved_with_residual(residual: PdeExpr) -> ResolvedProblem {
    resolve_problem(
        model_with_residual(residual),
        test_support::advection_case(true),
        test_support::box_geometry([2, 1, 1]),
    )
    .expect("binding must succeed")
}

fn resolved_advection(cells: [u32; 3], with_flow: bool) -> ResolvedProblem {
    resolve_problem(
        test_support::advection_model(),
        test_support::advection_case(with_flow),
        test_support::box_geometry(cells),
    )
    .expect("binding must succeed")
}

fn expect_error(resolved: &ResolvedProblem, needle: &str) -> DiscretizationError {
    let err = FvmDiscretization
        .discretize(resolved)
        .expect_err("discretization must fail");
    test_support::assert_error_contains!(err, needle)
}

#[test]
fn assembles_advection_diffusion_system_for_two_cell_box() {
    let resolved = resolved_advection([2, 1, 1], true);
    let problem = FvmDiscretization
        .discretize(&resolved)
        .expect("advection must discretize");

    assert_eq!(problem.n_cells, 2);
    let matrix = &problem.matrix;
    let slot = |row: usize, col: usize| matrix.pattern().slot(row, col).expect("slot");
    let value = |row: usize, col: usize| matrix.values()[slot(row, col)];

    // Diffusion: area/distance * gamma = 1/0.5 * 0.1 = 0.2 internal, 1/0.25 * 0.1 = 0.4 boundary.
    // Convection: phi = 1.0 on the internal face (upwind owner), +1 outflow at right boundary.
    let diag_0 = 1.0 + 0.2 + 0.4;
    let diag_1 = 1.0 + 0.2 + 0.4;
    let off_01 = -0.2;
    let off_10 = -1.0 - 0.2;
    assert!(
        (value(0, 0) - diag_0).abs() < 1e-15,
        "A[0][0] = {}",
        value(0, 0)
    );
    assert!(
        (value(1, 1) - diag_1).abs() < 1e-15,
        "A[1][1] = {}",
        value(1, 1)
    );
    assert!(
        (value(0, 1) - off_01).abs() < 1e-15,
        "A[0][1] = {}",
        value(0, 1)
    );
    assert!(
        (value(1, 0) - off_10).abs() < 1e-15,
        "A[1][0] = {}",
        value(1, 0)
    );
    // RHS: right Dirichlet (value 1) contributes g * value = 0.4; left inflow value is 0.
    assert!(
        (problem.rhs[0] - 0.0).abs() < 1e-15,
        "rhs[0] = {}",
        problem.rhs[0]
    );
    assert!(
        (problem.rhs[1] - 0.4).abs() < 1e-15,
        "rhs[1] = {}",
        problem.rhs[1]
    );
    assert_eq!(
        problem.solver.method,
        solver::case_config::SolverMethod::Bicgstab
    );
}

#[test]
fn convection_requires_flow_velocity() {
    let resolved = resolved_advection([2, 1, 1], false);
    expect_error(&resolved, "flow");
}

#[test]
fn convection_rejects_undeclared_vector_reference() {
    let mut model = test_support::advection_model();
    model.vectors.clear();
    let resolved = resolve_problem(
        model,
        test_support::advection_case(true),
        test_support::box_geometry([2, 1, 1]),
    )
    .expect("binding must succeed");
    expect_error(&resolved, "vector");
}

#[test]
fn convection_and_diffusion_must_share_field() {
    let resolved = resolved_with_residual(advection_residual(laplacian_of(FieldId::new(1))));
    expect_error(&resolved, "same field");
}

#[test]
fn nested_constant_multiplication_scales_diffusion() {
    let diffusion = PdeExpr::Binary(
        BinaryOp::Mul,
        Box::new(PdeExpr::Const(2.0)),
        Box::new(PdeExpr::Binary(
            BinaryOp::Mul,
            Box::new(PdeExpr::Const(3.0)),
            Box::new(laplacian_of(FieldId::new(0))),
        )),
    );
    let resolved = resolved_with_residual(advection_residual(diffusion));
    let problem = FvmDiscretization
        .discretize(&resolved)
        .expect("nested multiplication must discretize");
    let slot = problem
        .matrix
        .pattern()
        .slot(0, 1)
        .expect("offdiagonal slot");
    // gamma_total = 2 * 3 = 6; offdiag = -gamma * area / distance = -6 * 2.
    assert!(
        (problem.matrix.values()[slot] + 12.0).abs() < 1e-15,
        "A[0][1] = {}",
        problem.matrix.values()[slot]
    );
}

#[test]
fn normal_flow_through_neumann_boundary_preserves_uniform_solution() {
    use linalg::{solve_bicgstab, BicgstabOptions};
    let text = test_support::advection_case_text(
        Some([1.0, 0.0, 0.0]),
        UNIFORM_FLOW_BOUNDARIES,
        "out.vtk",
    );
    let case = test_support::parse_case_config(&text);
    let resolved = resolve_problem(
        test_support::advection_model(),
        case,
        test_support::box_geometry([2, 1, 1]),
    )
    .expect("binding must succeed");
    let problem = FvmDiscretization.discretize(&resolved).expect("discretize");
    let solution = solve_bicgstab(
        &problem.matrix,
        &problem.rhs,
        None,
        BicgstabOptions::new(1e-12, 100),
    )
    .expect("solve");
    assert!(solution.converged);
    for value in &solution.solution {
        assert!((value - 1.0).abs() < 1e-12, "value = {value}");
    }
}

#[test]
fn rejects_div_with_wrong_arity() {
    let div = div_call(vec![PdeExpr::FieldRef(FieldId::new(0))]);
    let resolved = resolved_with_residual(advection_residual_with_div(
        div,
        laplacian_of(FieldId::new(0)),
    ));
    expect_error(&resolved, "div expects");
}

#[test]
fn rejects_non_constant_diffusion_coefficient() {
    let term = PdeExpr::Binary(
        BinaryOp::Mul,
        Box::new(PdeExpr::FieldRef(FieldId::new(1))),
        Box::new(laplacian_of(FieldId::new(0))),
    );
    let resolved = resolved_with_residual(advection_residual(term));
    expect_error(&resolved, "diffusion coefficient must be a constant");
}

#[test]
fn rejects_non_finite_or_overflowing_diffusion_coefficients() {
    for coefficient in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let term = PdeExpr::Binary(
            BinaryOp::Mul,
            Box::new(PdeExpr::Const(coefficient)),
            Box::new(laplacian_of(FieldId::new(0))),
        );
        let resolved = resolved_with_residual(advection_residual(term));
        expect_error(&resolved, "diffusion coefficient must be finite");
    }

    let nested_overflow = PdeExpr::Binary(
        BinaryOp::Mul,
        Box::new(PdeExpr::Const(1e308)),
        Box::new(PdeExpr::Binary(
            BinaryOp::Mul,
            Box::new(PdeExpr::Const(1e308)),
            Box::new(laplacian_of(FieldId::new(0))),
        )),
    );
    let resolved = resolved_with_residual(advection_residual(nested_overflow));
    expect_error(&resolved, "diffusion coefficient must be finite");
}
