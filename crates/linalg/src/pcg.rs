//! Jacobi-preconditioned conjugate gradient solver.

use crate::iterative::{dot_value, prepare_iterative_solve, DiagonalRequirement, IterativeSetup};
use crate::{axpy, copy, jacobi_apply, norm, scale, BlockCsrMatrix, LinAlgError};

/// PCG termination options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PcgOptions {
    pub tolerance: f64,
    pub max_iterations: usize,
}

impl PcgOptions {
    /// Construct PCG options.
    pub fn new(tolerance: f64, max_iterations: usize) -> Self {
        Self {
            tolerance,
            max_iterations,
        }
    }
}

/// PCG solution and convergence diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct PcgSolution {
    pub solution: Vec<f64>,
    pub iterations: usize,
    pub residual_norm: f64,
    pub residual_history: Vec<f64>,
    pub converged: bool,
}

/// Solve A x = b with Jacobi-preconditioned conjugate gradients.
pub fn solve_pcg(
    matrix: &BlockCsrMatrix,
    rhs: &[f64],
    initial_guess: Option<&[f64]>,
    options: PcgOptions,
) -> Result<PcgSolution, LinAlgError> {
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
        "PCG",
        DiagonalRequirement::Positive,
    )?;
    let n = x.len();
    let mut converged = residual_norm <= threshold;
    if converged {
        return Ok(PcgSolution {
            solution: x,
            iterations: 0,
            residual_norm,
            residual_history,
            converged: true,
        });
    }

    let mut z = vec![0.0; n];
    let mut p = vec![0.0; n];
    let mut ap = vec![0.0; n];
    let mut tmp = vec![0.0; n];

    jacobi_apply(0..n, &diag_inv, &r, &mut z);
    copy(0..n, &z, &mut p);
    let mut rz = dot_value(&r, &z);
    let mut iterations = 0;

    while iterations < options.max_iterations {
        matrix.spmv(&p, &mut ap)?;
        let pap = dot_value(&p, &ap);
        if !pap.is_finite() || pap <= 0.0 {
            return Err(LinAlgError::new(format!(
                "PCG breakdown: p^T A p = {pap} is not positive"
            )));
        }
        let alpha = rz / pap;

        axpy(0..n, &x, &p, &mut tmp, alpha);
        std::mem::swap(&mut x, &mut tmp);

        scale(0..n, &ap, -alpha, &mut tmp);
        axpy(0..n, &r, &tmp, &mut ap, 1.0);
        std::mem::swap(&mut r, &mut ap);

        iterations += 1;
        residual_norm = norm(&r);
        residual_history.push(residual_norm);
        if residual_norm <= threshold {
            converged = true;
            break;
        }
        if iterations == options.max_iterations {
            break;
        }

        jacobi_apply(0..n, &diag_inv, &r, &mut z);
        let rz_new = dot_value(&r, &z);
        let beta = rz_new / rz;
        axpy(0..n, &z, &p, &mut tmp, beta);
        std::mem::swap(&mut p, &mut tmp);
        rz = rz_new;
    }

    Ok(PcgSolution {
        solution: x,
        iterations,
        residual_norm,
        residual_history,
        converged,
    })
}
