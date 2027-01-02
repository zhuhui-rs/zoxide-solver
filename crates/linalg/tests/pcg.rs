use linalg::{
    norm, solve_pcg, BlockCsrMatrix, BlockCsrPattern, LinAlgError, PcgOptions, PcgSolution,
};

fn expect_pcg_error(
    matrix: &BlockCsrMatrix,
    rhs: &[f64],
    initial: Option<&[f64]>,
    options: PcgOptions,
    needle: &str,
) -> LinAlgError {
    let err = solve_pcg(matrix, rhs, initial, options).expect_err("PCG must fail");
    test_support::assert_error_contains!(err, needle)
}

fn solve_spd(options: PcgOptions) -> PcgSolution {
    let matrix = test_support::spd_matrix();
    let rhs = [2.0, 4.0, 10.0];
    solve_pcg(&matrix, &rhs, None, options).expect("SPD system must solve")
}

fn assert_exact_guess_converges(options: PcgOptions) {
    let matrix = test_support::spd_matrix();
    let rhs = [2.0, 4.0, 10.0];
    let exact = [1.0, 2.0, 3.0];
    let result = solve_pcg(&matrix, &rhs, Some(&exact), options).expect("exact guess must solve");
    assert!(result.converged);
    assert_eq!(result.iterations, 0);
    assert_eq!(result.solution, exact);
}

#[test]
fn pcg_solves_spd_system_and_records_residual_history() {
    let result = solve_spd(PcgOptions::new(1e-12, 100));
    assert!(result.converged);
    assert!(result.iterations > 0 && result.iterations <= 3);
    test_support::assert_values_close(&result.solution, &[1.0, 2.0, 3.0], 1e-10);
    assert!(!result.residual_history.is_empty());
    assert!(result.residual_norm <= 1e-12 * norm(&[2.0, 4.0, 10.0]) + 1e-14);
}

#[test]
fn pcg_accepts_exact_initial_guess_with_zero_iterations() {
    assert_exact_guess_converges(PcgOptions::new(1e-12, 100));
}

#[test]
fn pcg_reports_not_converged_at_iteration_limit() {
    let result = solve_spd(PcgOptions::new(1e-30, 1));
    let history_len = result.residual_history.len();
    test_support::assert_iteration_limit(result.converged, result.iterations, history_len, 1);
}

#[test]
fn pcg_rejects_invalid_options_and_shapes() {
    let matrix = test_support::spd_matrix();
    let rhs = [2.0, 4.0, 10.0];
    for tolerance in [0.0, -1.0, f64::NAN] {
        expect_pcg_error(
            &matrix,
            &rhs,
            None,
            PcgOptions::new(tolerance, 10),
            "tolerance",
        );
    }
    expect_pcg_error(
        &matrix,
        &rhs,
        None,
        PcgOptions::new(1e-12, 0),
        "max_iterations",
    );
    expect_pcg_error(
        &matrix,
        &[1.0, 2.0],
        None,
        PcgOptions::new(1e-12, 10),
        "length",
    );
    expect_pcg_error(
        &matrix,
        &rhs,
        Some(&[0.0, 0.0]),
        PcgOptions::new(1e-12, 10),
        "length",
    );
}

#[test]
fn pcg_rejects_missing_or_nonpositive_diagonal() {
    let no_diag = test_support::offdiag_only_matrix();
    expect_pcg_error(
        &no_diag,
        &[1.0, 1.0],
        None,
        PcgOptions::new(1e-12, 10),
        "diagonal",
    );

    let pattern = BlockCsrPattern::from_symmetric_edges(2, &[(0, 1)]).expect("pattern");
    let zero_diag =
        BlockCsrMatrix::with_values(pattern.clone(), vec![0.0, 1.0, 1.0, 2.0]).expect("matrix");
    let negative_diag =
        BlockCsrMatrix::with_values(pattern, vec![-1.0, 1.0, 1.0, 2.0]).expect("matrix");
    for matrix in [&zero_diag, &negative_diag] {
        expect_pcg_error(
            matrix,
            &[1.0, 1.0],
            None,
            PcgOptions::new(1e-12, 10),
            "positive",
        );
    }
}

#[test]
fn pcg_does_not_report_false_convergence_for_overflowing_rhs() {
    let err = solve_pcg(
        &test_support::identity_matrix(1),
        &[1e200],
        None,
        PcgOptions::new(1e-12, 10),
    )
    .expect_err("overflowing rhs must not converge to the zero solution");
    test_support::assert_error_contains!(err, "breakdown");
}

#[test]
fn pcg_accepts_max_iterations_with_exact_initial_guess() {
    assert_exact_guess_converges(PcgOptions::new(1e-12, usize::MAX));
}

#[test]
fn pcg_accepts_overflowing_threshold_when_residual_is_finite() {
    let identity = test_support::identity_matrix(1);
    let result = solve_pcg(
        &identity,
        &[1e308],
        Some(&[1e308]),
        PcgOptions::new(2.0, 10),
    )
    .expect("overflowing threshold with finite residual must not fail");
    assert!(result.converged);
    assert_eq!(result.iterations, 0);
    assert_eq!(result.solution, [1e308]);
}

#[test]
fn pcg_rejects_overflowing_rhs_norm_even_when_residual_is_finite() {
    let identity = test_support::identity_matrix(2);
    let err = solve_pcg(
        &identity,
        &[f64::MAX, f64::MAX],
        Some(&[f64::MAX, 0.0]),
        PcgOptions::new(1e-12, 10),
    )
    .expect_err("overflowing rhs norm must not be mistaken for convergence");
    test_support::assert_error_contains!(err, "breakdown");
}

#[test]
fn pcg_rejects_non_finite_residual() {
    let matrix = test_support::spd_matrix();
    let err = solve_pcg(
        &matrix,
        &[f64::NAN, 2.0, 3.0],
        None,
        PcgOptions::new(1e-12, 10),
    )
    .expect_err("non-finite residual must fail");
    test_support::assert_error_contains!(err, "breakdown");
}

#[test]
fn pcg_detects_non_spd_breakdown() {
    let pattern = BlockCsrPattern::from_symmetric_edges(2, &[(0, 1)]).expect("pattern");
    let indefinite =
        BlockCsrMatrix::with_values(pattern, vec![1.0, 2.0, 2.0, 1.0]).expect("matrix");
    expect_pcg_error(
        &indefinite,
        &[1.0, -1.0],
        None,
        PcgOptions::new(1e-12, 10),
        "breakdown",
    );
}
