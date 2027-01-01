//! Jacobi-preconditioned BiCGStab solver for non-symmetric systems.

use crate::iterative::{dot_value, prepare_iterative_solve, DiagonalRequirement, IterativeSetup};
use crate::{axpy, copy, jacobi_apply, norm, BlockCsrMatrix, LinAlgError};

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
    let IterativeSetup {
        mut x,
        diag_inv,
        residual: mut r,
        mut residual_norm,
        mut residual_history,
        threshold,
    } = prepare_iterative_solve(
        matrix,
        rhs,
        initial_guess,
        options.tolerance,
        options.max_iterations,
        "BiCGStab",
        DiagonalRequirement::NonZero,
    )?;
    let n = x.len();
    if residual_norm <= threshold {
        return Ok(BicgstabSolution {
            solution: x,
            iterations: 0,
            residual_norm,
            residual_history,
            converged: true,
        });
    }

    let mut r_hat = vec![0.0; n];
    let mut p = vec![0.0; n];
    let mut ph = vec![0.0; n];
    let mut v = vec![0.0; n];
    let mut s = vec![0.0; n];
    let mut sh = vec![0.0; n];
    let mut t = vec![0.0; n];
    let mut tmp = vec![0.0; n];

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
