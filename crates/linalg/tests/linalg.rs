use linalg::{
    axpy, copy, csr_spmv, dot, jacobi_apply, norm, norm_sq, scale, BlockCsrMatrix, BlockCsrPattern,
    LinAlgError,
};

fn sample_pattern() -> BlockCsrPattern {
    BlockCsrPattern::from_symmetric_edges(3, &[(0, 1), (1, 2)]).expect("valid pattern")
}

fn expect_pattern_error(
    n_rows: usize,
    row_offsets: Vec<usize>,
    col_indices: Vec<usize>,
    needle: &str,
) -> LinAlgError {
    let err = BlockCsrPattern::new(n_rows, row_offsets, col_indices)
        .expect_err("pattern must be rejected");
    let message = err.message().to_ascii_lowercase();
    assert!(
        message.contains(needle),
        "expected {needle:?} in message: {}",
        err.message()
    );
    assert!(format!("{err}").contains(err.message()));
    err
}

#[test]
fn builds_symmetric_block_csr_pattern_and_queries_slots() {
    let pattern = sample_pattern();
    assert_eq!(pattern.n_rows(), 3);
    assert_eq!(pattern.row_offsets(), &[0, 2, 5, 7]);
    assert_eq!(pattern.col_indices(), &[0, 1, 0, 1, 2, 1, 2]);
    assert_eq!(pattern.nnz(), 7);
    assert_eq!(pattern.slot(1, 2), Some(4));
    assert_eq!(pattern.slot(2, 0), None);

    let with_self_edge =
        BlockCsrPattern::from_symmetric_edges(2, &[(0, 0), (0, 1)]).expect("valid pattern");
    assert_eq!(with_self_edge.row_offsets(), &[0, 2, 4]);
    assert_eq!(with_self_edge.col_indices(), &[0, 1, 0, 1]);
}

#[test]
fn rejects_invalid_block_csr_patterns_and_edges() {
    expect_pattern_error(3, vec![0, 2, 5], vec![0, 1, 0], "row_offsets");
    expect_pattern_error(2, vec![1, 2, 3], vec![0, 1, 0, 1], "0");
    expect_pattern_error(3, vec![0, 2, 1, 4], vec![0, 1, 0, 1], "monotonic");
    expect_pattern_error(2, vec![0, 2, 3], vec![0, 1, 0, 1], "last");
    expect_pattern_error(2, vec![0, 2, 3], vec![0, 2, 1], "column");
    expect_pattern_error(2, vec![0, 2, 4], vec![0, 1, 1, 0], "increasing");
    expect_pattern_error(2, vec![0, 2, 4], vec![0, 1, 0, 0], "increasing");

    let err = BlockCsrPattern::from_symmetric_edges(2, &[(0, 2)])
        .expect_err("out-of-range edge must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("edge")
            || err.message().to_ascii_lowercase().contains("out of range"),
        "message: {}",
        err.message()
    );

    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<LinAlgError>();
}

#[test]
fn block_csr_matrix_stores_updates_and_zeros_values() {
    let pattern = sample_pattern();
    let mut matrix = BlockCsrMatrix::from_pattern(pattern.clone());
    assert_eq!(matrix.values().len(), 7);
    assert_eq!(matrix.get(1, 2), Some(0.0));
    assert_eq!(matrix.get(2, 0), None);

    matrix.add(1, 2, 3.0).expect("existing slot must update");
    matrix
        .add(1, 2, 2.0)
        .expect("existing slot must accumulate");
    assert_eq!(matrix.get(1, 2), Some(5.0));
    let err = matrix.add(2, 0, 1.0).expect_err("missing slot must fail");
    assert!(err.message().to_ascii_lowercase().contains("missing"));

    matrix.zero();
    assert_eq!(matrix.get(1, 2), Some(0.0));

    let err = BlockCsrMatrix::with_values(pattern, vec![0.0; 6])
        .expect_err("wrong value length must fail");
    assert!(err.message().to_ascii_lowercase().contains("values"));
}

#[test]
fn block_csr_spmv_matches_expected_product_and_validates_lengths() {
    let pattern = sample_pattern();
    let matrix =
        BlockCsrMatrix::with_values(pattern.clone(), vec![4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0])
            .expect("valid matrix");

    let x = [1.0, 2.0, 3.0];
    let mut y = [0.0; 3];
    matrix.spmv(&x, &mut y).expect("spmv must succeed");
    assert_eq!(y, [2.0, 4.0, 10.0]);

    let mut direct = [0.0; 3];
    csr_spmv(
        0..3,
        matrix.pattern().row_offsets(),
        matrix.pattern().col_indices(),
        matrix.values(),
        &x,
        &mut direct,
    );
    assert_eq!(direct, y);

    let err = matrix
        .spmv(&[1.0, 2.0], &mut y)
        .expect_err("short x must fail");
    assert!(err.message().contains("length"));
    let err = matrix
        .spmv(&x, &mut [0.0; 2])
        .expect_err("short y must fail");
    assert!(err.message().contains("length"));
}

#[test]
fn vector_kernels_axpy_copy_and_scale_match_reference() {
    let x = [1.0, 2.0, 3.0];
    let y = [4.0, 5.0, 6.0];
    let mut out = [0.0; 3];

    axpy(0..3, &x, &y, &mut out, 0.5);
    assert_eq!(out, [3.0, 4.5, 6.0]);

    copy(0..3, &x, &mut out);
    assert_eq!(out, x);

    scale(0..3, &x, 2.0, &mut out);
    assert_eq!(out, [2.0, 4.0, 6.0]);
}

#[test]
fn reduction_and_jacobi_kernels_match_reference() {
    let a = [1.0, 2.0, 3.0];
    let b = [4.0, 5.0, 6.0];
    let mut sum = 0.0;
    dot(0..3, &a, &b, &mut sum);
    assert_eq!(sum, 32.0);

    let mut sum_sq = 0.0;
    norm_sq(0..3, &a, &mut sum_sq);
    assert_eq!(sum_sq, 14.0);
    assert!((norm(&a) - 14.0_f64.sqrt()).abs() < 1e-15);

    let rhs = [1.0, 2.0, 3.0];
    let diag_inv = [2.0, 4.0, 5.0];
    let mut out = [0.0; 3];
    jacobi_apply(0..3, &diag_inv, &rhs, &mut out);
    assert_eq!(out, [2.0, 8.0, 15.0]);
}

#[test]
fn norm_is_overflow_and_underflow_safe() {
    assert_eq!(norm(&[]), 0.0);
    assert_eq!(norm(&[0.0, 0.0]), 0.0);
    assert_eq!(norm(&[1e200]), 1e200);

    let large = norm(&[3e200, 4e200]);
    assert!(large.is_finite());
    assert!((large - 5e200).abs() <= 1e-15 * 5e200);

    let tiny = norm(&[1e-200, 0.0]);
    assert!(tiny > 0.0);
    assert!((tiny - 1e-200).abs() <= 1e-15 * 1e-200);

    let subnormal_square = norm(&[1e-160]);
    assert!(
        (subnormal_square - 1e-160).abs() <= 1e-15 * 1e-160,
        "norm = {subnormal_square}"
    );

    assert!(norm(&[f64::NAN, 1.0]).is_nan());
    assert_eq!(norm(&[f64::INFINITY]), f64::INFINITY);
    assert_eq!(norm(&[f64::NEG_INFINITY, 1.0]), f64::INFINITY);
}
