//! Shared setup and helpers for Jacobi-preconditioned iterative solvers.

use crate::{axpy, dot, norm, scale, BlockCsrMatrix, LinAlgError};

macro_rules! define_solution {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq)]
        pub struct $name {
            pub solution: Vec<f64>,
            pub iterations: usize,
            pub residual_norm: f64,
            pub residual_history: Vec<f64>,
            pub converged: bool,
        }

        impl $name {
            pub(crate) fn from_state(
                solution: Vec<f64>,
                iterations: usize,
                residual_norm: f64,
                residual_history: Vec<f64>,
                converged: bool,
            ) -> Self {
                Self {
                    solution,
                    iterations,
                    residual_norm,
                    residual_history,
                    converged,
                }
            }

            /// Consume the solution into its public fields.
            pub fn into_parts(self) -> (Vec<f64>, usize, f64, Vec<f64>, bool) {
                (
                    self.solution,
                    self.iterations,
                    self.residual_norm,
                    self.residual_history,
                    self.converged,
                )
            }
        }
    };
}

pub(crate) use define_solution;

/// Diagonal entry acceptance rule for Jacobi preconditioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DiagonalRequirement {
    Positive,
    NonZero,
}

/// Common validated state produced before an iterative solver's main loop.
pub(crate) struct IterativeSetup {
    pub(crate) x: Vec<f64>,
    pub(crate) diag_inv: Vec<f64>,
    pub(crate) residual: Vec<f64>,
    pub(crate) residual_norm: f64,
    pub(crate) residual_history: Vec<f64>,
    pub(crate) threshold: f64,
}

/// Validate options and inputs, build the Jacobi preconditioner, and compute
/// the initial residual for `algorithm`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_iterative_solve(
    matrix: &BlockCsrMatrix,
    rhs: &[f64],
    initial_guess: Option<&[f64]>,
    tolerance: f64,
    max_iterations: usize,
    algorithm: &str,
    diagonal_requirement: DiagonalRequirement,
) -> Result<IterativeSetup, LinAlgError> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(LinAlgError::new(format!(
            "invalid {algorithm} tolerance {tolerance}: must be finite and positive"
        )));
    }
    if max_iterations == 0 {
        return Err(LinAlgError::new(format!(
            "invalid {algorithm} max_iterations: must be greater than 0"
        )));
    }
    let n = matrix.pattern().n_rows();
    if rhs.len() != n {
        return Err(LinAlgError::new(format!(
            "{algorithm} rhs length {} does not match n_rows {n}",
            rhs.len()
        )));
    }
    if let Some(guess) = initial_guess {
        if guess.len() != n {
            return Err(LinAlgError::new(format!(
                "{algorithm} initial guess length {} does not match n_rows {n}",
                guess.len()
            )));
        }
    }

    let mut diag_inv = vec![0.0; n];
    for (row, diag_inv_slot) in diag_inv.iter_mut().enumerate() {
        let Some(slot) = matrix.pattern().slot(row, row) else {
            return Err(LinAlgError::new(format!(
                "{algorithm} requires a diagonal entry for row {row}"
            )));
        };
        let diagonal = matrix.values()[slot];
        let valid = match diagonal_requirement {
            DiagonalRequirement::Positive => diagonal.is_finite() && diagonal > 0.0,
            DiagonalRequirement::NonZero => diagonal.is_finite() && diagonal != 0.0,
        };
        if !valid {
            let requirement = match diagonal_requirement {
                DiagonalRequirement::Positive => "positive",
                DiagonalRequirement::NonZero => "nonzero",
            };
            return Err(LinAlgError::new(format!(
                "{algorithm} requires {requirement} diagonal entries: row {row} has {diagonal}"
            )));
        }
        *diag_inv_slot = 1.0 / diagonal;
    }

    let x = match initial_guess {
        Some(guess) => guess.to_vec(),
        None => vec![0.0; n],
    };
    let rhs_norm = norm(rhs);
    let threshold = tolerance * rhs_norm;
    let mut residual = vec![0.0; n];
    let mut work = vec![0.0; n];
    let mut tmp = vec![0.0; n];
    matrix.spmv(&x, &mut work)?;
    scale(0..n, &work, -1.0, &mut tmp);
    axpy(0..n, rhs, &tmp, &mut residual, 1.0);
    let residual_norm = norm(&residual);
    if !rhs_norm.is_finite() || !residual_norm.is_finite() {
        return Err(LinAlgError::new(format!(
            "{algorithm} breakdown: rhs or residual norm is not finite"
        )));
    }
    let threshold = if threshold.is_infinite() {
        f64::MAX
    } else {
        threshold
    };
    let mut residual_history = Vec::with_capacity(max_iterations.min(1024) + 1);
    residual_history.push(residual_norm);

    Ok(IterativeSetup {
        x,
        diag_inv,
        residual,
        residual_norm,
        residual_history,
        threshold,
    })
}

pub(crate) fn dot_value(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    dot(0..a.len(), a, b, &mut sum);
    sum
}
