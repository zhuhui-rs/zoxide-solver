use linalg::{
    solve_bicgstab, BicgstabOptions, BicgstabSolution, BlockCsrMatrix, BlockCsrPattern, LinAlgError,
};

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

fn solve(
    matrix: &BlockCsrMatrix,
    rhs: &[f64],
    guess: Option<&[f64]>,
    options: BicgstabOptions,
) -> BicgstabSolution {
    solve_bicgstab(matrix, rhs, guess, options).expect("solve")
}

fn nonsym_system() -> (BlockCsrMatrix, Vec<f64>) {
    let matrix = nonsym_matrix();
    let rhs = rhs_for(&matrix, &[1.0, 2.0, 3.0]);
    (matrix, rhs)
}

fn assert_converged(result: &BicgstabSolution, rhs: &[f64], exact: &[f64]) {
    assert!(result.converged);
    assert!(result.iterations > 0 && result.iterations <= 100);
    assert!(result.residual_norm <= 1e-12 * linalg::norm(rhs));
    test_support::assert_values_close(&result.solution, exact, 1e-9);
}

fn zero_diagonal_error() -> LinAlgError {
    let matrix = diagonal_matrix([0.0, 1.0]);
    solve_bicgstab(&matrix, &[1.0, 1.0], None, options()).expect_err("zero diagonal must fail")
}

fn diagonal_matrix(diagonal: [f64; 2]) -> BlockCsrMatrix {
    let pattern = BlockCsrPattern::from_symmetric_edges(2, &[(0, 1)]).expect("pattern");
    let mut matrix = BlockCsrMatrix::from_pattern(pattern);
    matrix.add(0, 0, diagonal[0]).expect("add");
    matrix.add(1, 1, diagonal[1]).expect("add");
    matrix
}

#[test]
fn bicgstab_converges_on_nonsymmetric_matrix() {
    let (matrix, rhs) = nonsym_system();
    let result = solve(&matrix, &rhs, None, options());
    assert_converged(&result, &rhs, &[1.0, 2.0, 3.0]);
    assert_eq!(result.residual_history.len(), result.iterations + 1);
    assert!((result.residual_history[0] - linalg::norm(&rhs)).abs() < 1e-15);
}

#[test]
fn bicgstab_converges_from_nonzero_inexact_initial_guess() {
    let (matrix, rhs) = nonsym_system();
    let guess = [0.5, 1.5, 2.0];
    let result = solve(&matrix, &rhs, Some(&guess), options());
    assert_converged(&result, &rhs, &[1.0, 2.0, 3.0]);
}

#[test]
fn bicgstab_reports_zero_iterations_when_guess_is_exact() {
    let (matrix, rhs) = nonsym_system();
    let exact = [1.0, 2.0, 3.0];
    let result = solve(&matrix, &rhs, Some(&exact), options());
    assert!(result.converged);
    assert_eq!(result.iterations, 0);
    assert_eq!(result.residual_history.len(), 1);
    assert_eq!(result.solution, exact);
}

#[test]
fn bicgstab_reports_non_convergence_at_iteration_limit() {
    let (matrix, rhs) = nonsym_system();
    let result = solve(&matrix, &rhs, None, BicgstabOptions::new(1e-30, 1));
    test_support::assert_iteration_limit(
        result.converged,
        result.iterations,
        result.residual_history.len(),
        1,
    );
}

#[test]
fn bicgstab_rejects_invalid_options() {
    let (matrix, rhs) = nonsym_system();
    for tolerance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let err = solve_bicgstab(&matrix, &rhs, None, BicgstabOptions::new(tolerance, 10))
            .expect_err("invalid tolerance must fail");
        test_support::assert_error_contains!(err, "tolerance");
    }
    let err = solve_bicgstab(&matrix, &rhs, None, BicgstabOptions::new(1e-6, 0))
        .expect_err("zero max_iterations must fail");
    test_support::assert_error_contains!(err, "max_iterations");
}

#[test]
fn bicgstab_rejects_shape_mismatches() {
    let (matrix, rhs) = nonsym_system();
    let short_rhs = solve_bicgstab(&matrix, &rhs[..2], None, options())
        .expect_err("rhs length mismatch must fail");
    test_support::assert_error_contains!(short_rhs, "rhs");
    let bad_guess = solve_bicgstab(&matrix, &rhs, Some(&[0.0, 0.0]), options())
        .expect_err("guess length mismatch must fail");
    test_support::assert_error_contains!(bad_guess, "guess");
}

#[test]
fn bicgstab_rejects_zero_diagonal_for_jacobi() {
    let err = zero_diagonal_error();
    test_support::assert_error_contains!(err, "diagonal");
}

#[test]
fn bicgstab_accepts_negative_diagonal() {
    let matrix = diagonal_matrix([-2.0, -2.0]);
    let result = solve(&matrix, &[-2.0, -4.0], None, options());
    assert!(result.converged);
    test_support::assert_values_close(&result.solution, &[1.0, 2.0], 1e-9);
}

#[test]
fn bicgstab_rejects_missing_diagonal_slot() {
    let matrix = test_support::offdiag_only_matrix();
    let err = solve_bicgstab(&matrix, &[1.0, 1.0], None, options())
        .expect_err("missing diagonal slot must fail");
    test_support::assert_error_contains!(err, "diagonal");
}

#[test]
fn bicgstab_converges_at_s_stage_for_identity_like_system() {
    let matrix = diagonal_matrix([1.0, 1.0]);
    let result = solve(&matrix, &[1.0, 2.0], None, options());
    assert!(result.converged);
    assert_eq!(result.iterations, 1);
    assert_eq!(result.residual_history.len(), 2);
    test_support::assert_values_close(&result.solution, &[1.0, 2.0], 1e-12);
}

#[test]
fn bicgstab_converges_after_full_t_stage() {
    let (matrix, rhs) = nonsym_system();
    let result = solve(&matrix, &rhs, None, BicgstabOptions::new(0.1, 10));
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
    for (row, col, value) in [(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)] {
        matrix.add(row, col, value).expect("add");
    }
    let err = solve_bicgstab(&matrix, &[1.0, -1.0], None, options())
        .expect_err("breakdown must be reported");
    test_support::assert_error_contains!(err, "breakdown");
}

#[test]
fn bicgstab_does_not_report_false_convergence_for_overflowing_rhs() {
    let identity = test_support::identity_matrix(1);
    let outcome = solve_bicgstab(&identity, &[1e200], None, BicgstabOptions::new(1e-12, 10));
    let err = outcome.expect_err("overflowing rhs must not converge to the zero solution");
    test_support::assert_error_contains!(err, "breakdown");
}

#[test]
fn bicgstab_breaks_down_on_non_finite_residual() {
    let matrix = nonsym_matrix();
    let err = solve_bicgstab(&matrix, &[f64::NAN, 2.0, 3.0], None, options())
        .expect_err("non-finite residual must break down");
    test_support::assert_error_contains!(err, "breakdown");
}

#[test]
fn bicgstab_error_exposes_message_display_and_std_error() {
    let err = zero_diagonal_error();
    assert!(!err.message().is_empty());

    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<LinAlgError>();
}
