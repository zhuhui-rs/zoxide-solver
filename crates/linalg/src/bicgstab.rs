//! Jacobi-preconditioned BiCGStab solver for non-symmetric systems.

use crate::{axpy, copy, dot, jacobi_apply, norm, scale, BlockCsrMatrix, LinAlgError};

/// BiCGStab termination options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BicgstabOptions {
    pub tolerance: f64,
    pub max_iterations: usize,
}

impl BicgstabOptions {
    /// Construct BiCGStab options.
    pub fn new(tolerance: f64, max_iterations: usize) -> Self {
        Self {
            tolerance,
            max_iterations,
        }
    }
}

/// BiCGStab solution and convergence diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct BicgstabSolution {
    pub solution: Vec<f64>,
    pub iterations: usize,
    pub residual_norm: f64,
    pub residual_history: Vec<f64>,
    pub converged: bool,
}

/// Solve A x = b with Jacobi-preconditioned BiCGStab.
pub fn solve_bicgstab(
    matrix: &BlockCsrMatrix,
    rhs: &[f64],
    initial_guess: Option<&[f64]>,
    options: BicgstabOptions,
) -> Result<BicgstabSolution, LinAlgError> {
    if !options.tolerance.is_finite() || options.tolerance <= 0.0 {
        return Err(LinAlgError::new(format!(
            "invalid BiCGStab tolerance {}: must be finite and positive",
            options.tolerance
        )));
    }
    if options.max_iterations == 0 {
        return Err(LinAlgError::new(
            "invalid BiCGStab max_iterations: must be greater than 0",
        ));
    }
    let n = matrix.pattern().n_rows();
    if rhs.len() != n {
        return Err(LinAlgError::new(format!(
            "BiCGStab rhs length {} does not match n_rows {n}",
            rhs.len()
        )));
    }
    if let Some(guess) = initial_guess {
        if guess.len() != n {
            return Err(LinAlgError::new(format!(
                "BiCGStab initial guess length {} does not match n_rows {n}",
                guess.len()
            )));
        }
    }

    let mut diag_inv = vec![0.0; n];
    for (row, diag_inv_slot) in diag_inv.iter_mut().enumerate() {
        let Some(slot) = matrix.pattern().slot(row, row) else {
            return Err(LinAlgError::new(format!(
                "BiCGStab requires a diagonal entry for row {row}"
            )));
        };
        let diagonal = matrix.values()[slot];
        if !diagonal.is_finite() || diagonal == 0.0 {
            return Err(LinAlgError::new(format!(
                "BiCGStab requires nonzero diagonal entries: row {row} has {diagonal}"
            )));
        }
        *diag_inv_slot = 1.0 / diagonal;
    }

    let mut x = match initial_guess {
        Some(guess) => guess.to_vec(),
        None => vec![0.0; n],
    };
    let threshold = options.tolerance * norm(rhs);
    let mut r = vec![0.0; n];
    let mut r_hat = vec![0.0; n];
    let mut p = vec![0.0; n];
    let mut ph = vec![0.0; n];
    let mut v = vec![0.0; n];
    let mut s = vec![0.0; n];
    let mut sh = vec![0.0; n];
    let mut t = vec![0.0; n];
    let mut tmp = vec![0.0; n];

    matrix.spmv(&x, &mut v)?;
    scale(0..n, &v, -1.0, &mut tmp);
    axpy(0..n, rhs, &tmp, &mut r, 1.0);
    let mut residual_norm = norm(&r);
    let mut residual_history = Vec::with_capacity(options.max_iterations + 1);
    residual_history.push(residual_norm);
    if residual_norm <= threshold {
        return Ok(BicgstabSolution {
            solution: x,
            iterations: 0,
            residual_norm,
            residual_history,
            converged: true,
        });
    }

    copy(0..n, &r, &mut r_hat);
    let mut rho_prev = 1.0;
    let mut alpha = 1.0;
    let mut omega = 1.0;
    let mut iterations = 0;

    while iterations < options.max_iterations {
        let rho = dot_value(&r_hat, &r);
        if !rho.is_finite() || rho == 0.0 {
            return Err(LinAlgError::new(format!("BiCGStab breakdown: rho = {rho}")));
        }
        let beta = rho / rho_prev * alpha / omega;
        axpy(0..n, &p, &v, &mut tmp, -omega);
        axpy(0..n, &r, &tmp, &mut p, beta);
        jacobi_apply(0..n, &diag_inv, &p, &mut ph);
        matrix.spmv(&ph, &mut v)?;
        let denom = dot_value(&r_hat, &v);
        if !denom.is_finite() || denom == 0.0 {
            return Err(LinAlgError::new(format!(
                "BiCGStab breakdown: r_hat^T v = {denom}"
            )));
        }
        alpha = rho / denom;
        axpy(0..n, &r, &v, &mut s, -alpha);
        axpy(0..n, &x, &ph, &mut tmp, alpha);
        std::mem::swap(&mut x, &mut tmp);
        let s_norm = norm(&s);
        if s_norm <= threshold {
            copy(0..n, &s, &mut r);
            iterations += 1;
            residual_norm = s_norm;
            residual_history.push(residual_norm);
            return Ok(BicgstabSolution {
                solution: x,
                iterations,
                residual_norm,
                residual_history,
                converged: true,
            });
        }
        jacobi_apply(0..n, &diag_inv, &s, &mut sh);
        matrix.spmv(&sh, &mut t)?;
        let ts = dot_value(&t, &s);
        let tt = dot_value(&t, &t);
        if !tt.is_finite() || tt == 0.0 {
            return Err(LinAlgError::new(format!(
                "BiCGStab breakdown: t^T t = {tt}"
            )));
        }
        omega = ts / tt;
        axpy(0..n, &x, &sh, &mut tmp, omega);
        std::mem::swap(&mut x, &mut tmp);
        axpy(0..n, &s, &t, &mut r, -omega);
        iterations += 1;
        residual_norm = norm(&r);
        residual_history.push(residual_norm);
        if residual_norm <= threshold {
            return Ok(BicgstabSolution {
                solution: x,
                iterations,
                residual_norm,
                residual_history,
                converged: true,
            });
        }
        rho_prev = rho;
    }

    Ok(BicgstabSolution {
        solution: x,
        iterations,
        residual_norm,
        residual_history,
        converged: false,
    })
}

fn dot_value(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    dot(0..a.len(), a, b, &mut sum);
    sum
}
