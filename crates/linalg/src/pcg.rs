//! Jacobi-preconditioned conjugate gradient solver.

use crate::{axpy, copy, dot, jacobi_apply, norm, scale, BlockCsrMatrix, LinAlgError};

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
    if !options.tolerance.is_finite() || options.tolerance <= 0.0 {
        return Err(LinAlgError::new(format!(
            "invalid PCG tolerance {}: must be finite and positive",
            options.tolerance
        )));
    }
    if options.max_iterations == 0 {
        return Err(LinAlgError::new(
            "invalid PCG max_iterations: must be greater than 0",
        ));
    }
    let n = matrix.pattern().n_rows();
    if rhs.len() != n {
        return Err(LinAlgError::new(format!(
            "PCG rhs length {} does not match n_rows {n}",
            rhs.len()
        )));
    }
    if let Some(guess) = initial_guess {
        if guess.len() != n {
            return Err(LinAlgError::new(format!(
                "PCG initial guess length {} does not match n_rows {n}",
                guess.len()
            )));
        }
    }

    let mut diag_inv = vec![0.0; n];
    for (row, diag_inv_slot) in diag_inv.iter_mut().enumerate() {
        let Some(slot) = matrix.pattern().slot(row, row) else {
            return Err(LinAlgError::new(format!(
                "PCG requires a diagonal entry for row {row}"
            )));
        };
        let diagonal = matrix.values()[slot];
        if !diagonal.is_finite() || diagonal <= 0.0 {
            return Err(LinAlgError::new(format!(
                "PCG requires positive diagonal entries: row {row} has {diagonal}"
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
    let mut z = vec![0.0; n];
    let mut p = vec![0.0; n];
    let mut ap = vec![0.0; n];
    let mut tmp = vec![0.0; n];

    matrix.spmv(&x, &mut ap)?;
    scale(0..n, &ap, -1.0, &mut tmp);
    axpy(0..n, rhs, &tmp, &mut r, 1.0);
    let mut residual_norm = norm(&r);
    let mut residual_history = Vec::with_capacity(options.max_iterations + 1);
    residual_history.push(residual_norm);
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

fn dot_value(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    dot(0..a.len(), a, b, &mut sum);
    sum
}
