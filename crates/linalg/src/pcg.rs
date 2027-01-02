//! Jacobi-preconditioned conjugate gradient solver.

use crate::iterative::{define_solution, dot_value, prepare_iterative_solve, DiagonalRequirement};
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

define_solution!(
    /// PCG solution and convergence diagnostics.
    PcgSolution
);

type PcgResult = Result<PcgSolution, LinAlgError>;

/// Solve A x = b with Jacobi-preconditioned conjugate gradients.
pub fn solve_pcg(
    matrix: &BlockCsrMatrix,
    rhs: &[f64],
    initial_guess: Option<&[f64]>,
    options: PcgOptions,
) -> PcgResult {
    let mut setup = prepare_iterative_solve(
        matrix,
        rhs,
        initial_guess,
        options.tolerance,
        options.max_iterations,
        "PCG",
        DiagonalRequirement::Positive,
    )?;
    let n = setup.x.len();
    let mut converged = setup.residual_norm <= setup.threshold;
    if converged {
        return Ok(PcgSolution::from_state(
            setup.x,
            0,
            setup.residual_norm,
            setup.residual_history,
            true,
        ));
    }

    let [mut z, mut p, mut ap, mut tmp]: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; n]);
    jacobi_apply(0..n, &setup.diag_inv, &setup.residual, &mut z);
    copy(0..n, &z, &mut p);
    let mut rz = dot_value(&setup.residual, &z);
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

        axpy(0..n, &setup.x, &p, &mut tmp, alpha);
        std::mem::swap(&mut setup.x, &mut tmp);

        scale(0..n, &ap, -alpha, &mut tmp);
        axpy(0..n, &setup.residual, &tmp, &mut ap, 1.0);
        std::mem::swap(&mut setup.residual, &mut ap);

        iterations += 1;
        let residual_norm = norm(&setup.residual);
        setup.residual_norm = residual_norm;
        setup.residual_history.push(residual_norm);
        if residual_norm <= setup.threshold {
            converged = true;
            break;
        }
        if iterations == options.max_iterations {
            break;
        }

        jacobi_apply(0..n, &setup.diag_inv, &setup.residual, &mut z);
        let rz_new = dot_value(&setup.residual, &z);
        let beta = rz_new / rz;
        axpy(0..n, &z, &p, &mut tmp, beta);
        std::mem::swap(&mut p, &mut tmp);
        rz = rz_new;
    }

    Ok(PcgSolution::from_state(
        setup.x,
        iterations,
        setup.residual_norm,
        setup.residual_history,
        converged,
    ))
}
