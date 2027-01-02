//! Property-based tests for linalg invariants.

use std::collections::{BTreeMap, BTreeSet};

use linalg::{
    axpy, copy, csr_spmv, dot, jacobi_apply, norm, norm_sq, scale, solve_bicgstab, solve_pcg,
    BicgstabOptions, BlockCsrMatrix, BlockCsrPattern, PcgOptions,
};
use proptest::prelude::*;

fn small_f64() -> impl Strategy<Value = f64> {
    (-100i64..=100).prop_map(|value| value as f64 / 4.0)
}

fn pattern_from_rows(rows: &[BTreeSet<usize>]) -> BlockCsrPattern {
    let mut row_offsets = Vec::with_capacity(rows.len() + 1);
    let mut col_indices = Vec::new();
    row_offsets.push(0);
    for row in rows {
        col_indices.extend(row.iter().copied());
        row_offsets.push(col_indices.len());
    }
    BlockCsrPattern::new(rows.len(), row_offsets, col_indices)
        .expect("generated row sets form a valid pattern")
}

fn reference_pattern_is_valid(n_rows: usize, row_offsets: &[usize], col_indices: &[usize]) -> bool {
    if row_offsets.len() != n_rows + 1 {
        return false;
    }
    if row_offsets[0] != 0 || row_offsets[n_rows] != col_indices.len() {
        return false;
    }
    for row in 0..n_rows {
        let start = row_offsets[row];
        let end = row_offsets[row + 1];
        if end < start || end > col_indices.len() {
            return false;
        }
        let columns = &col_indices[start..end];
        if columns.iter().any(|&column| column >= n_rows) {
            return false;
        }
        if columns.windows(2).any(|pair| pair[0] >= pair[1]) {
            return false;
        }
    }
    true
}

fn valid_pattern_from_rows() -> impl Strategy<Value = (BlockCsrPattern, Vec<BTreeSet<usize>>)> {
    (0usize..=10).prop_flat_map(|n_rows| {
        let max_entries = n_rows.min(4);
        let rows = prop::collection::vec(
            prop::collection::btree_set(0usize..n_rows.max(1), 0..=max_entries),
            n_rows,
        );
        rows.prop_map(move |row_sets: Vec<BTreeSet<usize>>| {
            let pattern = pattern_from_rows(&row_sets);
            (pattern, row_sets)
        })
    })
}

fn matrix_case() -> impl Strategy<Value = (BlockCsrMatrix, Vec<f64>)> {
    valid_pattern_from_rows().prop_flat_map(|(pattern, _rows)| {
        let nnz = pattern.nnz();
        let n_rows = pattern.n_rows();
        (
            prop::collection::vec(small_f64(), nnz),
            prop::collection::vec(small_f64(), n_rows),
        )
            .prop_map(move |(values, x)| {
                let matrix =
                    BlockCsrMatrix::with_values(pattern.clone(), values).expect("matching nnz");
                (matrix, x)
            })
    })
}

fn bounded_vectors() -> impl Strategy<Value = (Vec<f64>, Vec<f64>)> {
    (0usize..=16).prop_flat_map(|n| {
        (
            prop::collection::vec(-1000i64..=1000, n),
            prop::collection::vec(-1000i64..=1000, n),
        )
            .prop_map(|(a, b)| {
                (
                    a.into_iter()
                        .map(|value| value as f64)
                        .collect::<Vec<f64>>(),
                    b.into_iter()
                        .map(|value| value as f64)
                        .collect::<Vec<f64>>(),
                )
            })
    })
}

fn vector_case() -> impl Strategy<Value = (Vec<f64>, Vec<f64>, f64)> {
    (0usize..=16).prop_flat_map(|n| {
        (
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(small_f64(), n),
            (-8i64..=8).prop_map(|value| value as f64 / 4.0),
        )
    })
}

fn random_edges(n: usize) -> impl Strategy<Value = Vec<(usize, usize)>> {
    prop::collection::vec((0usize..n, 0usize..n), 0..=2 * n)
        .prop_map(|pairs| pairs.into_iter().filter(|(a, b)| a != b).collect())
}

fn build_symmetric_dd_matrix(pattern: BlockCsrPattern, raw: &[f64]) -> BlockCsrMatrix {
    let n = pattern.n_rows();
    let mut canonical = BTreeMap::new();
    let mut cursor = 0;
    for row in 0..n {
        let start = pattern.row_offsets()[row];
        let end = pattern.row_offsets()[row + 1];
        for &col in &pattern.col_indices()[start..end] {
            if col > row {
                canonical.insert((row, col), raw[cursor]);
                cursor += 1;
            }
        }
    }
    let mut values = vec![0.0; pattern.nnz()];
    let mut row_abs = vec![0.0; n];
    let mut slot = 0;
    for (row, row_abs_slot) in row_abs.iter_mut().enumerate() {
        let start = pattern.row_offsets()[row];
        let end = pattern.row_offsets()[row + 1];
        for &col in &pattern.col_indices()[start..end] {
            if col != row {
                let key = if row < col { (row, col) } else { (col, row) };
                let value = canonical[&key];
                values[slot] = value;
                *row_abs_slot += value.abs();
            }
            slot += 1;
        }
    }
    slot = 0;
    for (row, &row_sum) in row_abs.iter().enumerate() {
        let start = pattern.row_offsets()[row];
        let end = pattern.row_offsets()[row + 1];
        for &col in &pattern.col_indices()[start..end] {
            if col == row {
                values[slot] = row_sum + 1.0;
            }
            slot += 1;
        }
    }
    BlockCsrMatrix::with_values(pattern, values).expect("diagonal is present by construction")
}

fn build_nonsymmetric_dd_matrix(pattern: BlockCsrPattern, raw: &[f64]) -> BlockCsrMatrix {
    let n = pattern.n_rows();
    let mut values = vec![0.0; pattern.nnz()];
    let mut row_abs = vec![0.0; n];
    let mut slot = 0;
    for (row, row_abs_slot) in row_abs.iter_mut().enumerate() {
        let start = pattern.row_offsets()[row];
        let end = pattern.row_offsets()[row + 1];
        for &col in &pattern.col_indices()[start..end] {
            if col != row {
                values[slot] = raw[slot];
                *row_abs_slot += raw[slot].abs();
            }
            slot += 1;
        }
    }
    slot = 0;
    for (row, &row_sum) in row_abs.iter().enumerate() {
        let start = pattern.row_offsets()[row];
        let end = pattern.row_offsets()[row + 1];
        for &col in &pattern.col_indices()[start..end] {
            if col == row {
                values[slot] = row_sum + 1.0 + raw[slot].abs();
            }
            slot += 1;
        }
    }
    BlockCsrMatrix::with_values(pattern, values).expect("diagonal is present by construction")
}

fn spd_system() -> impl Strategy<Value = (BlockCsrMatrix, Vec<f64>, Vec<f64>)> {
    (1usize..=8).prop_flat_map(|n| {
        (
            random_edges(n),
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(small_f64(), n),
        )
            .prop_flat_map(move |(edges, rhs, x_true)| {
                let pattern = BlockCsrPattern::from_symmetric_edges(n, &edges)
                    .expect("generated edges are in range");
                let nnz = pattern.nnz();
                let rhs_owned = rhs.clone();
                let x_owned = x_true.clone();
                prop::collection::vec(small_f64(), nnz).prop_map(move |raw| {
                    let matrix = build_symmetric_dd_matrix(pattern.clone(), &raw);
                    (matrix, rhs_owned.clone(), x_owned.clone())
                })
            })
    })
}

fn nonsymmetric_dd_system() -> impl Strategy<Value = (BlockCsrMatrix, Vec<f64>, Vec<f64>)> {
    (1usize..=6).prop_flat_map(|n| {
        (
            random_edges(n),
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(small_f64(), n),
        )
            .prop_flat_map(move |(edges, rhs, x_true)| {
                let pattern = BlockCsrPattern::from_symmetric_edges(n, &edges)
                    .expect("generated edges are in range");
                let nnz = pattern.nnz();
                let rhs_owned = rhs.clone();
                let x_owned = x_true.clone();
                prop::collection::vec(small_f64(), nnz).prop_map(move |raw| {
                    let matrix = build_nonsymmetric_dd_matrix(pattern.clone(), &raw);
                    (matrix, rhs_owned.clone(), x_owned.clone())
                })
            })
    })
}

proptest! {
    #[test]
    fn block_csr_pattern_validation_matches_reference_spec(
        n_rows in 0usize..=6,
        row_offsets in prop::collection::vec(0usize..=10, 0..=8),
        col_indices in prop::collection::vec(0usize..=8, 0..=10),
    ) {
        let expected = reference_pattern_is_valid(n_rows, &row_offsets, &col_indices);
        let actual = BlockCsrPattern::new(n_rows, row_offsets.clone(), col_indices.clone()).is_ok();
        prop_assert_eq!(
            actual,
            expected,
            "n_rows={}, offsets={:?}, cols={:?}",
            n_rows,
            row_offsets,
            col_indices
        );
    }

    #[test]
    fn valid_pattern_lookup_agrees_with_row_sets(
        (pattern, rows) in valid_pattern_from_rows()
    ) {
        let n = pattern.n_rows();
        prop_assert_eq!(n, rows.len());
        prop_assert_eq!(pattern.row_offsets().len(), n + 1);
        prop_assert_eq!(pattern.row_offsets()[0], 0);
        prop_assert_eq!(*pattern.row_offsets().last().unwrap(), pattern.nnz());
        prop_assert_eq!(pattern.nnz(), rows.iter().map(BTreeSet::len).sum::<usize>());
        for (row, expected_row) in rows.iter().enumerate() {
            let start = pattern.row_offsets()[row];
            let end = pattern.row_offsets()[row + 1];
            let columns = &pattern.col_indices()[start..end];
            let expected_columns: Vec<usize> = expected_row.iter().copied().collect();
            prop_assert!(columns.windows(2).all(|pair| pair[0] < pair[1]));
            prop_assert_eq!(columns, expected_columns.as_slice());
            for col in 0..n {
                let slot = pattern.slot(row, col);
                prop_assert_eq!(slot.is_some(), expected_row.contains(&col));
                if let Some(slot) = slot {
                    prop_assert!(slot >= start && slot < end);
                    prop_assert_eq!(pattern.col_indices()[slot], col);
                }
            }
        }
        prop_assert_eq!(pattern.slot(n, 0), None);
        prop_assert_eq!(pattern.slot(0, n), None);
    }

    #[test]
    fn from_symmetric_edges_matches_edge_oracle(
        n_rows in 0usize..=8,
        raw_edges in prop::collection::vec((0usize..=8, 0usize..=8), 0..=16),
    ) {
        let in_range = raw_edges.iter().all(|&(a, b)| a < n_rows && b < n_rows);
        let result = BlockCsrPattern::from_symmetric_edges(n_rows, &raw_edges);
        prop_assert_eq!(result.is_ok(), in_range);
        if in_range {
            let pattern = result.expect("in-range edges must build a pattern");
            let mut expected: Vec<BTreeSet<usize>> =
                (0..n_rows).map(|row| BTreeSet::from([row])).collect();
            for &(a, b) in &raw_edges {
                expected[a].insert(b);
                expected[b].insert(a);
            }
            let expected_nnz: usize = expected.iter().map(BTreeSet::len).sum();
            prop_assert_eq!(pattern.nnz(), expected_nnz);
            for (row, expected_row) in expected.iter().enumerate() {
                for col in 0..n_rows {
                    prop_assert_eq!(
                        pattern.slot(row, col).is_some(),
                        expected_row.contains(&col)
                    );
                }
            }
        }
    }

    #[test]
    fn block_csr_matrix_matches_dense_oracle((matrix, x) in matrix_case()) {
        let pattern = matrix.pattern();
        let n = pattern.n_rows();
        let values = matrix.values();
        let mut dense = vec![vec![0.0; n]; n];
        let mut value_slot = 0;
        for (row, dense_row) in dense.iter_mut().enumerate() {
            let start = pattern.row_offsets()[row];
            let end = pattern.row_offsets()[row + 1];
            for &col in &pattern.col_indices()[start..end] {
                dense_row[col] = values[value_slot];
                value_slot += 1;
            }
        }
        for (row, dense_row) in dense.iter().enumerate() {
            for (col, &value) in dense_row.iter().enumerate() {
                let expected = if pattern.slot(row, col).is_some() {
                    Some(value)
                } else {
                    None
                };
                prop_assert_eq!(matrix.get(row, col), expected);
            }
        }
        let mut y = vec![0.0; n];
        matrix.spmv(&x, &mut y).expect("matching lengths");
        for row in 0..n {
            let expected: f64 = (0..n).map(|col| dense[row][col] * x[col]).sum();
            prop_assert!(
                (y[row] - expected).abs() <= 1e-9 * (1.0 + expected.abs()),
                "row {}: {} vs {}",
                row,
                y[row],
                expected
            );
        }
        let mut direct = vec![0.0; n];
        csr_spmv(
            0..n,
            pattern.row_offsets(),
            pattern.col_indices(),
            values,
            &x,
            &mut direct,
        );
        prop_assert_eq!(&direct, &y);
        let short_len = if values.is_empty() { 1 } else { values.len() - 1 };
        prop_assert!(BlockCsrMatrix::with_values(pattern.clone(), vec![0.0; short_len]).is_err());
        prop_assert!(
            BlockCsrMatrix::with_values(pattern.clone(), vec![0.0; values.len() + 1]).is_err()
        );
        if n > 0 {
            let mut short_y = vec![0.0; n - 1];
            prop_assert!(matrix.spmv(&x[..n - 1], &mut y).is_err());
            prop_assert!(matrix.spmv(&x, &mut short_y).is_err());
        }
    }

    #[test]
    fn block_csr_add_and_zero_follow_pattern((matrix, _x) in matrix_case()) {
        let pattern = matrix.pattern().clone();
        let n = pattern.n_rows();
        let mut target = BlockCsrMatrix::from_pattern(pattern.clone());
        for row in 0..n {
            for col in 0..n {
                let delta = row as f64 - 2.0 * col as f64 + 0.5;
                if pattern.slot(row, col).is_some() {
                    target.add(row, col, delta).expect("present slot");
                    prop_assert_eq!(target.get(row, col), Some(delta));
                } else {
                    prop_assert!(target.add(row, col, delta).is_err());
                    prop_assert_eq!(target.get(row, col), None);
                }
            }
        }
        target.zero();
        prop_assert!(target.values().iter().all(|&value| value == 0.0));
    }

    #[test]
    fn vector_kernels_match_scalar_reference((x, y, alpha) in vector_case()) {
        let n = x.len();
        let mut out = vec![0.0; n];
        axpy(0..n, &x, &y, &mut out, alpha);
        for i in 0..n {
            prop_assert!((out[i] - (x[i] + alpha * y[i])).abs() <= 1e-9);
        }
        copy(0..n, &x, &mut out);
        prop_assert_eq!(&out, &x);
        scale(0..n, &x, alpha, &mut out);
        for i in 0..n {
            prop_assert!((out[i] - alpha * x[i]).abs() <= 1e-9);
        }
        let mut dot_value = 0.0;
        dot(0..n, &x, &y, &mut dot_value);
        let expected_dot: f64 = (0..n).map(|i| x[i] * y[i]).sum();
        prop_assert!((dot_value - expected_dot).abs() <= 1e-9 * (1.0 + expected_dot.abs()));
        let mut sum_sq = 0.0;
        norm_sq(0..n, &x, &mut sum_sq);
        let expected_sum_sq: f64 = x.iter().map(|value| value * value).sum();
        prop_assert!((sum_sq - expected_sum_sq).abs() <= 1e-9 * (1.0 + expected_sum_sq.abs()));
        jacobi_apply(0..n, &y, &x, &mut out);
        for i in 0..n {
            prop_assert!((out[i] - y[i] * x[i]).abs() <= 1e-9);
        }
    }

    #[test]
    fn norm_is_homogeneous_for_power_of_two_scaling(
        raw in prop::collection::vec(-10i64..=10, 0..=16),
        exponent in -500i32..=500,
    ) {
        let x: Vec<f64> = raw.iter().map(|&value| value as f64).collect();
        let factor = 2.0_f64.powi(exponent);
        let scaled: Vec<f64> = x.iter().map(|value| value * factor).collect();
        let expected = norm(&x) * factor;
        let actual = norm(&scaled);
        prop_assert!(actual.is_finite(), "norm overflowed for exponent {exponent}");
        prop_assert!(
            (actual - expected).abs() <= 1e-9 * expected.abs().max(f64::MIN_POSITIVE),
            "{} vs {}",
            actual,
            expected
        );
    }

    #[test]
    fn norm_is_nonnegative_and_subadditive((a_raw, b_raw) in bounded_vectors()) {
        let a = a_raw;
        let b = b_raw;
        let sum: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        let norm_a = norm(&a);
        let norm_b = norm(&b);
        prop_assert!(norm_a >= 0.0 && norm_b >= 0.0);
        prop_assert!(norm(&sum) <= norm_a + norm_b + 1e-9);
        let neg: Vec<f64> = a.iter().map(|value| -value).collect();
        prop_assert!((norm(&neg) - norm_a).abs() <= 1e-9 * (1.0 + norm_a));
    }

    #[test]
    fn norm_is_zero_for_zero_vectors(n in 0usize..=16) {
        let zero = vec![0.0; n];
        prop_assert_eq!(norm(&zero), 0.0);
    }

    #[test]
    fn solvers_reject_bad_tolerances_and_zero_iterations(
        bad_tolerance in prop_oneof![
            Just(0.0_f64),
            Just(-0.0_f64),
            Just(-1.0_f64),
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
            (-64i64..0).prop_map(|value| value as f64),
        ],
    ) {
        let matrix = BlockCsrPattern::from_symmetric_edges(2, &[(0, 1)])
            .and_then(|pattern| BlockCsrMatrix::with_values(pattern, vec![2.0, -1.0, -1.0, 2.0]))
            .expect("valid SPD matrix");
        let rhs = [1.0, 2.0];
        prop_assert!(solve_pcg(&matrix, &rhs, None, PcgOptions::new(bad_tolerance, 10)).is_err());
        prop_assert!(
            solve_bicgstab(&matrix, &rhs, None, BicgstabOptions::new(bad_tolerance, 10)).is_err()
        );
        prop_assert!(solve_pcg(&matrix, &rhs, None, PcgOptions::new(1e-8, 0)).is_err());
        prop_assert!(solve_bicgstab(&matrix, &rhs, None, BicgstabOptions::new(1e-8, 0)).is_err());
    }

    #[test]
    fn solvers_reject_bad_shapes_and_missing_diagonals(
        n in 1usize..=8,
        diag_raw in prop::collection::vec(-5i64..=5, 1),
    ) {
        let diag = diag_raw[0];
        let rows: Vec<BTreeSet<usize>> = (0..n).map(|row| BTreeSet::from([row])).collect();
        let diag_pattern = pattern_from_rows(&rows);
        let values: Vec<f64> = (0..n)
            .map(|row| if row == 0 { diag as f64 } else { 2.0 })
            .collect();
        let matrix =
            BlockCsrMatrix::with_values(diag_pattern, values).expect("diagonal values");
        let rhs = vec![1.0; n];
        let short = vec![1.0; n - 1];
        let long = vec![1.0; n + 1];
        prop_assert!(solve_pcg(&matrix, &short, None, PcgOptions::new(1e-8, 10)).is_err());
        prop_assert!(solve_bicgstab(&matrix, &short, None, BicgstabOptions::new(1e-8, 10)).is_err());
        prop_assert!(solve_pcg(&matrix, &long, None, PcgOptions::new(1e-8, 10)).is_err());
        prop_assert!(solve_bicgstab(&matrix, &long, None, BicgstabOptions::new(1e-8, 10)).is_err());
        prop_assert!(
            solve_pcg(&matrix, &rhs, Some(&short), PcgOptions::new(1e-8, 10)).is_err()
        );
        prop_assert!(
            solve_bicgstab(&matrix, &rhs, Some(&short), BicgstabOptions::new(1e-8, 10)).is_err()
        );

        let rows_without_diag: Vec<BTreeSet<usize>> = (0..n)
            .map(|row| (0..n).filter(|&col| col != row).collect())
            .collect();
        let no_diag = BlockCsrMatrix::from_pattern(pattern_from_rows(&rows_without_diag));
        prop_assert!(solve_pcg(&no_diag, &rhs, None, PcgOptions::new(1e-8, 10)).is_err());
        prop_assert!(
            solve_bicgstab(&no_diag, &rhs, None, BicgstabOptions::new(1e-8, 10)).is_err()
        );
    }

    #[test]
    fn solvers_follow_diagonal_sign_rules(
        case in (1usize..=8).prop_flat_map(|n| {
            (
                prop::collection::vec(-5i64..=5, n),
                prop::collection::vec(small_f64(), n),
            )
        }),
    ) {
        let (diag_raw, rhs) = case;
        let n = diag_raw.len();
        let pattern = pattern_from_rows(
            &(0..n)
                .map(|row| BTreeSet::from([row]))
                .collect::<Vec<_>>(),
        );
        let values: Vec<f64> = diag_raw.iter().map(|&value| value as f64).collect();
        let matrix = BlockCsrMatrix::with_values(pattern, values).expect("diagonal values");
        let all_positive = diag_raw.iter().all(|&value| value > 0);
        let all_nonzero = diag_raw.iter().all(|&value| value != 0);
        let pcg = solve_pcg(&matrix, &rhs, None, PcgOptions::new(1e-8, 10));
        prop_assert_eq!(pcg.is_ok(), all_positive);
        if let Ok(solution) = pcg {
            prop_assert!(solution.converged);
        }
        let bicgstab = solve_bicgstab(&matrix, &rhs, None, BicgstabOptions::new(1e-8, 10));
        prop_assert_eq!(bicgstab.is_ok(), all_nonzero);
        if let Ok(solution) = bicgstab {
            prop_assert!(solution.converged);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn pcg_converges_on_spd_system((matrix, rhs, _x_true) in spd_system()) {
        let tolerance = 1e-10;
        let max_iterations = 200;
        let solution = solve_pcg(
            &matrix,
            &rhs,
            None,
            PcgOptions::new(tolerance, max_iterations),
        )
        .expect("valid SPD solve");
        prop_assert!(
            solution.converged,
            "PCG did not converge: iterations={}, residual={}",
            solution.iterations,
            solution.residual_norm
        );
        prop_assert!(solution.iterations <= max_iterations);
        prop_assert_eq!(solution.solution.len(), matrix.pattern().n_rows());
        prop_assert_eq!(solution.residual_history.len(), solution.iterations + 1);
        let rhs_norm = norm(&rhs);
        prop_assert!(solution.residual_norm <= tolerance * rhs_norm + 1e-300);
        let mut ax = vec![0.0; rhs.len()];
        matrix.spmv(&solution.solution, &mut ax).expect("lengths match");
        let true_residual: Vec<f64> = ax.iter().zip(&rhs).map(|(a, b)| a - b).collect();
        let true_residual_norm = norm(&true_residual);
        prop_assert!(
            true_residual_norm <= 10.0 * tolerance * rhs_norm.max(1.0) + 1e-12,
            "true residual {} too large",
            true_residual_norm
        );
    }

    #[test]
    fn pcg_returns_exact_initial_guess_without_iterating((matrix, _rhs, x_true) in spd_system()) {
        let mut exact_rhs = vec![0.0; x_true.len()];
        matrix.spmv(&x_true, &mut exact_rhs).expect("lengths match");
        let options = PcgOptions::new(1e-12, 10);
        let solution = solve_pcg(&matrix, &exact_rhs, Some(&x_true), options)
            .expect("valid SPD solve");
        prop_assert!(solution.converged);
        prop_assert_eq!(solution.iterations, 0);
        prop_assert_eq!(solution.solution, x_true);
        prop_assert_eq!(solution.residual_norm, 0.0);
    }

    #[test]
    fn bicgstab_converges_on_diagonally_dominant_system(
        (matrix, rhs, _x_true) in nonsymmetric_dd_system()
    ) {
        let tolerance = 1e-8;
        let max_iterations = 500;
        let solution = solve_bicgstab(
            &matrix,
            &rhs,
            None,
            BicgstabOptions::new(tolerance, max_iterations),
        )
        .expect("valid diagonally dominant solve");
        prop_assert!(
            solution.converged,
            "BiCGStab did not converge: iterations={}, residual={}",
            solution.iterations,
            solution.residual_norm
        );
        prop_assert!(solution.iterations <= max_iterations);
        prop_assert_eq!(solution.solution.len(), matrix.pattern().n_rows());
        prop_assert_eq!(solution.residual_history.len(), solution.iterations + 1);
        let rhs_norm = norm(&rhs);
        prop_assert!(solution.residual_norm <= tolerance * rhs_norm + 1e-300);
        let mut ax = vec![0.0; rhs.len()];
        matrix.spmv(&solution.solution, &mut ax).expect("lengths match");
        let true_residual: Vec<f64> = ax.iter().zip(&rhs).map(|(a, b)| a - b).collect();
        let true_residual_norm = norm(&true_residual);
        prop_assert!(
            true_residual_norm <= 10.0 * tolerance * rhs_norm.max(1.0) + 1e-10,
            "true residual {} too large",
            true_residual_norm
        );
    }

    #[test]
    fn bicgstab_returns_exact_initial_guess_without_iterating(
        (matrix, _rhs, x_true) in nonsymmetric_dd_system()
    ) {
        let mut exact_rhs = vec![0.0; x_true.len()];
        matrix.spmv(&x_true, &mut exact_rhs).expect("lengths match");
        let options = BicgstabOptions::new(1e-12, 10);
        let solution = solve_bicgstab(&matrix, &exact_rhs, Some(&x_true), options)
            .expect("valid diagonally dominant solve");
        prop_assert!(solution.converged);
        prop_assert_eq!(solution.iterations, 0);
        prop_assert_eq!(solution.solution, x_true);
        prop_assert_eq!(solution.residual_norm, 0.0);
    }
}
