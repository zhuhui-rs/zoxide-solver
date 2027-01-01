use linalg::{solve_bicgstab, BicgstabOptions, BlockCsrMatrix, BlockCsrPattern};

/// Small non-symmetric 3x3 system.
fn nonsym_matrix() -> BlockCsrMatrix {
    let pattern = BlockCsrPattern::from_symmetric_edges(3, &[(0, 1), (1, 2)]).expect("pattern");
    let mut matrix = BlockCsrMatrix::from_pattern(pattern);
    matrix.add(0, 0, 2.0).expect("add");
    matrix.add(0, 1, -0.5).expect("add");
    matrix.add(1, 0, -1.5).expect("add");
    matrix.add(1, 1, 3.0).expect("add");
    matrix.add(1, 2, -0.5).expect("add");
    matrix.add(2, 1, -0.5).expect("add");
    matrix.add(2, 2, 2.0).expect("add");
    matrix
}

fn rhs_for(matrix: &BlockCsrMatrix, x: &[f64]) -> Vec<f64> {
    let mut rhs = vec![0.0; x.len()];
    matrix.spmv(x, &mut rhs).expect("spmv");
    rhs
}

fn options() -> BicgstabOptions {
    BicgstabOptions::new(1e-12, 100)
}

fn assert_solution_close(result: &linalg::BicgstabSolution, exact: [f64; 3]) {
    for (index, expected) in exact.into_iter().enumerate() {
        assert!(
            (result.solution[index] - expected).abs() < 1e-9,
            "component {index}: {} vs {expected}",
            result.solution[index]
        );
    }
}

#[test]
fn bicgstab_converges_on_nonsymmetric_matrix() {
    let matrix = nonsym_matrix();
    let exact = [1.0, 2.0, 3.0];
    let rhs = rhs_for(&matrix, &exact);
    let result = solve_bicgstab(&matrix, &rhs, None, options()).expect("solve");
    assert!(result.converged);
    assert!(result.iterations > 0 && result.iterations <= 100);
    assert_eq!(result.residual_history.len(), result.iterations + 1);
    assert!((result.residual_history[0] - linalg::norm(&rhs)).abs() < 1e-15);
    assert!(result.residual_norm <= 1e-12 * linalg::norm(&rhs));
    assert_solution_close(&result, exact);
}

#[test]
fn bicgstab_converges_from_nonzero_inexact_initial_guess() {
    let matrix = nonsym_matrix();
    let exact = [1.0, 2.0, 3.0];
    let rhs = rhs_for(&matrix, &exact);
    let guess = [0.5, 1.5, 2.0];
    let result = solve_bicgstab(&matrix, &rhs, Some(&guess), options()).expect("solve");
    assert!(result.converged);
    assert!(result.iterations > 0 && result.iterations <= 100);
    assert_solution_close(&result, exact);
}

#[test]
fn bicgstab_reports_zero_iterations_when_guess_is_exact() {
    let matrix = nonsym_matrix();
    let exact = [1.0, 2.0, 3.0];
    let rhs = rhs_for(&matrix, &exact);
    let result = solve_bicgstab(&matrix, &rhs, Some(&exact), options()).expect("solve");
    assert!(result.converged);
    assert_eq!(result.iterations, 0);
    assert_eq!(result.residual_history.len(), 1);
    assert_eq!(result.solution, exact);
}

#[test]
fn bicgstab_reports_non_convergence_at_iteration_limit() {
    let matrix = nonsym_matrix();
    let rhs = rhs_for(&matrix, &[1.0, 2.0, 3.0]);
    let result =
        solve_bicgstab(&matrix, &rhs, None, BicgstabOptions::new(1e-30, 1)).expect("solve");
    assert!(!result.converged);
    assert_eq!(result.iterations, 1);
}

#[test]
fn bicgstab_rejects_invalid_options() {
    let matrix = nonsym_matrix();
    let rhs = rhs_for(&matrix, &[1.0, 2.0, 3.0]);
    for tolerance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let err = solve_bicgstab(&matrix, &rhs, None, BicgstabOptions::new(tolerance, 10))
            .expect_err("invalid tolerance must fail");
        assert!(
            err.message().contains("tolerance"),
            "message: {}",
            err.message()
        );
    }
    let err = solve_bicgstab(&matrix, &rhs, None, BicgstabOptions::new(1e-6, 0))
        .expect_err("zero max_iterations must fail");
    assert!(
        err.message().contains("max_iterations"),
        "message: {}",
        err.message()
    );
}

#[test]
fn bicgstab_rejects_shape_mismatches() {
    let matrix = nonsym_matrix();
    let rhs = rhs_for(&matrix, &[1.0, 2.0, 3.0]);
    let err = solve_bicgstab(&matrix, &rhs[..2], None, options())
        .expect_err("rhs length mismatch must fail");
    assert!(err.message().contains("rhs"), "message: {}", err.message());
    let err = solve_bicgstab(&matrix, &rhs, Some(&[0.0, 0.0]), options())
        .expect_err("guess length mismatch must fail");
    assert!(
        err.message().contains("guess"),
        "message: {}",
        err.message()
    );
}

#[test]
fn bicgstab_rejects_zero_diagonal_for_jacobi() {
    let pattern = BlockCsrPattern::from_symmetric_edges(2, &[(0, 1)]).expect("pattern");
    let mut matrix = BlockCsrMatrix::from_pattern(pattern);
    matrix.add(0, 0, 0.0).expect("add");
    matrix.add(1, 1, 1.0).expect("add");
    let err =
        solve_bicgstab(&matrix, &[1.0, 1.0], None, options()).expect_err("zero diagonal must fail");
    assert!(
        err.message().contains("diagonal"),
        "message: {}",
        err.message()
    );
}

#[test]
fn bicgstab_accepts_negative_diagonal() {
    let pattern = BlockCsrPattern::from_symmetric_edges(2, &[(0, 1)]).expect("pattern");
    let mut matrix = BlockCsrMatrix::from_pattern(pattern);
    matrix.add(0, 0, -2.0).expect("add");
    matrix.add(1, 1, -2.0).expect("add");
    let result = solve_bicgstab(&matrix, &[-2.0, -4.0], None, options()).expect("solve");
    assert!(result.converged);
    assert!((result.solution[0] - 1.0).abs() < 1e-9);
    assert!((result.solution[1] - 2.0).abs() < 1e-9);
}

#[test]
fn bicgstab_rejects_missing_diagonal_slot() {
    let pattern = BlockCsrPattern::new(2, vec![0, 1, 2], vec![1, 0]).expect("offdiag pattern");
    let matrix = BlockCsrMatrix::with_values(pattern, vec![1.0, 1.0]).expect("matrix");
    let err = solve_bicgstab(&matrix, &[1.0, 1.0], None, options())
        .expect_err("missing diagonal slot must fail");
    assert!(
        err.message().contains("diagonal"),
        "message: {}",
        err.message()
    );
}

#[test]
fn bicgstab_converges_at_s_stage_for_identity_like_system() {
    let pattern = BlockCsrPattern::from_symmetric_edges(2, &[(0, 1)]).expect("pattern");
    let mut matrix = BlockCsrMatrix::from_pattern(pattern);
    matrix.add(0, 0, 1.0).expect("add");
    matrix.add(1, 1, 1.0).expect("add");
    let result = solve_bicgstab(&matrix, &[1.0, 2.0], None, options()).expect("solve");
    assert!(result.converged);
    assert_eq!(result.iterations, 1);
    assert_eq!(result.residual_history.len(), 2);
    assert!((result.solution[0] - 1.0).abs() < 1e-12);
    assert!((result.solution[1] - 2.0).abs() < 1e-12);
}

#[test]
fn bicgstab_converges_after_full_t_stage() {
    let matrix = nonsym_matrix();
    let rhs = rhs_for(&matrix, &[1.0, 2.0, 3.0]);
    let result = solve_bicgstab(&matrix, &rhs, None, BicgstabOptions::new(0.1, 10)).expect("solve");
    assert!(result.converged);
    assert_eq!(result.iterations, 1);
    assert_eq!(result.residual_history.len(), 2);
}

#[test]
fn bicgstab_breaks_down_when_residual_shadow_vanishes() {
    // A = [[1, 1], [1, 1]]: first iteration produces v = A p = [0, 0],
    // so r_hat^T v = 0 and the iteration cannot continue.
    let pattern = BlockCsrPattern::from_symmetric_edges(2, &[(0, 1)]).expect("pattern");
    let mut matrix = BlockCsrMatrix::from_pattern(pattern);
    matrix.add(0, 0, 1.0).expect("add");
    matrix.add(0, 1, 1.0).expect("add");
    matrix.add(1, 0, 1.0).expect("add");
    matrix.add(1, 1, 1.0).expect("add");
    let err = solve_bicgstab(&matrix, &[1.0, -1.0], None, options())
        .expect_err("breakdown must be reported");
    assert!(
        err.message().to_ascii_lowercase().contains("breakdown"),
        "message: {}",
        err.message()
    );
}

#[test]
fn bicgstab_does_not_report_false_convergence_for_overflowing_rhs() {
    let identity = test_support::identity_matrix(1);
    let err = solve_bicgstab(&identity, &[1e200], None, BicgstabOptions::new(1e-12, 10))
        .expect_err("overflowing rhs must not converge to the zero solution");
    test_support::assert_error_contains!(err, "breakdown");
}

#[test]
fn bicgstab_breaks_down_on_non_finite_residual() {
    let matrix = nonsym_matrix();
    let err = solve_bicgstab(&matrix, &[f64::NAN, 2.0, 3.0], None, options())
        .expect_err("non-finite residual must break down");
    assert!(
        err.message().to_ascii_lowercase().contains("breakdown"),
        "message: {}",
        err.message()
    );
}
