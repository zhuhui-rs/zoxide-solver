//! Jacobi-preconditioned BiCGStab solver for non-symmetric systems.

use crate::iterative::{define_solution, dot_value, prepare_iterative_solve, DiagonalRequirement};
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

define_solution!(
    /// BiCGStab solution and convergence diagnostics.
    BicgstabSolution
);

/// Solve A x = b with Jacobi-preconditioned BiCGStab.
pub fn solve_bicgstab(
    matrix: &BlockCsrMatrix,
    rhs: &[f64],
    initial_guess: Option<&[f64]>,
    options: BicgstabOptions,
) -> Result<BicgstabSolution, LinAlgError> {
    let mut setup = prepare_iterative_solve(
        matrix,
        rhs,
        initial_guess,
        options.tolerance,
        options.max_iterations,
        "BiCGStab",
        DiagonalRequirement::NonZero,
    )?;
    let n = setup.x.len();
    if setup.residual_norm <= setup.threshold {
        return Ok(BicgstabSolution::from_state(
            setup.x,
            0,
            setup.residual_norm,
            setup.residual_history,
            true,
        ));
    }

    let [mut r_hat, mut p, mut ph, mut v, mut s, mut sh, mut t, mut tmp]: [Vec<f64>; 8] =
        std::array::from_fn(|_| vec![0.0; n]);
    copy(0..n, &setup.residual, &mut r_hat);
    let mut rho_prev = 1.0;
    let mut alpha = 1.0;
    let mut omega = 1.0;
    let mut iterations = 0;

    while iterations < options.max_iterations {
        let rho = dot_value(&r_hat, &setup.residual);
        if !rho.is_finite() || rho == 0.0 {
            return Err(LinAlgError::new(format!("BiCGStab breakdown: rho = {rho}")));
        }
        let beta = rho / rho_prev * alpha / omega;
        axpy(0..n, &p, &v, &mut tmp, -omega);
        axpy(0..n, &setup.residual, &tmp, &mut p, beta);
        jacobi_apply(0..n, &setup.diag_inv, &p, &mut ph);
        matrix.spmv(&ph, &mut v)?;
        let denom = dot_value(&r_hat, &v);
        if !denom.is_finite() || denom == 0.0 {
            return Err(LinAlgError::new(format!(
                "BiCGStab breakdown: r_hat^T v = {denom}"
            )));
        }
        alpha = rho / denom;
        axpy(0..n, &setup.residual, &v, &mut s, -alpha);
        axpy(0..n, &setup.x, &ph, &mut tmp, alpha);
        std::mem::swap(&mut setup.x, &mut tmp);
        let s_norm = norm(&s);
        if s_norm <= setup.threshold {
            copy(0..n, &s, &mut setup.residual);
            iterations += 1;
            setup.residual_norm = s_norm;
            setup.residual_history.push(s_norm);
            return Ok(BicgstabSolution::from_state(
                setup.x,
                iterations,
                setup.residual_norm,
                setup.residual_history,
                true,
            ));
        }
        jacobi_apply(0..n, &setup.diag_inv, &s, &mut sh);
        matrix.spmv(&sh, &mut t)?;
        let ts = dot_value(&t, &s);
        let tt = dot_value(&t, &t);
        if !tt.is_finite() || tt == 0.0 {
            return Err(LinAlgError::new(format!(
                "BiCGStab breakdown: t^T t = {tt}"
            )));
        }
        omega = ts / tt;
        axpy(0..n, &setup.x, &sh, &mut tmp, omega);
        std::mem::swap(&mut setup.x, &mut tmp);
        axpy(0..n, &s, &t, &mut setup.residual, -omega);
        iterations += 1;
        let residual_norm = norm(&setup.residual);
        setup.residual_norm = residual_norm;
        setup.residual_history.push(residual_norm);
        if residual_norm <= setup.threshold {
            return Ok(BicgstabSolution::from_state(
                setup.x,
                iterations,
                setup.residual_norm,
                setup.residual_history,
                true,
            ));
        }
        rho_prev = rho;
    }

    Ok(BicgstabSolution::from_state(
        setup.x,
        iterations,
        setup.residual_norm,
        setup.residual_history,
        false,
    ))
}
