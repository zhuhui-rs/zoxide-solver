//! Steady linear solve strategy layered above DiscreteProblem-like inputs.

use linalg::{solve_bicgstab, solve_pcg, BicgstabOptions, BlockCsrMatrix, PcgOptions};

use crate::case_config::{SolverConfig, SolverMethod};

/// Minimal problem view required by the steady linear solver.
pub trait SteadyLinearProblem {
    fn matrix(&self) -> &BlockCsrMatrix;
    fn rhs(&self) -> &[f64];
    fn solver_config(&self) -> &SolverConfig;
}

/// Result of a steady linear solve.
#[derive(Debug, Clone, PartialEq)]
pub struct SteadySolution {
    pub values: Vec<f64>,
    pub iterations: usize,
    pub residual_norm: f64,
    pub residual_history: Vec<f64>,
    pub converged: bool,
}

/// Structured error returned by the steady linear solve stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolveError {
    message: String,
}

impl SolveError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Human-readable diagnostic message.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl std::fmt::Display for SolveError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for SolveError {}

/// Solution strategy contract accepting a minimal steady linear problem.
pub trait SolutionStrategy {
    /// Solve the steady linear problem.
    fn solve<P: SteadyLinearProblem>(&self, problem: &P) -> Result<SteadySolution, SolveError>;
}

/// Steady linear solution strategy.
#[derive(Debug, Default, Clone, Copy)]
pub struct SteadyLinearSolve;

impl SolutionStrategy for SteadyLinearSolve {
    fn solve<P: SteadyLinearProblem>(&self, problem: &P) -> Result<SteadySolution, SolveError> {
        SteadyLinearSolve::solve(self, problem)
    }
}

impl SteadyLinearSolve {
    /// Solve a steady linear problem through the strategy interface.
    pub fn solve<P: SteadyLinearProblem>(&self, problem: &P) -> Result<SteadySolution, SolveError> {
        self.solve_linear(problem.matrix(), problem.rhs(), problem.solver_config())
    }

    /// Solve A x = b using the configured linear solver options.
    pub fn solve_linear(
        &self,
        matrix: &BlockCsrMatrix,
        rhs: &[f64],
        solver_config: &SolverConfig,
    ) -> Result<SteadySolution, SolveError> {
        let solved = match solver_config.method {
            SolverMethod::Pcg => {
                let options =
                    PcgOptions::new(solver_config.tolerance, solver_config.max_iterations);
                let pcg = solve_pcg(matrix, rhs, None, options).map_err(|error| {
                    SolveError::new(format!("linear solve failed: {}", error.message()))
                })?;
                SteadySolution {
                    values: pcg.solution,
                    iterations: pcg.iterations,
                    residual_norm: pcg.residual_norm,
                    residual_history: pcg.residual_history,
                    converged: pcg.converged,
                }
            }
            SolverMethod::Bicgstab => {
                let options =
                    BicgstabOptions::new(solver_config.tolerance, solver_config.max_iterations);
                let bicgstab = solve_bicgstab(matrix, rhs, None, options).map_err(|error| {
                    SolveError::new(format!("linear solve failed: {}", error.message()))
                })?;
                SteadySolution {
                    values: bicgstab.solution,
                    iterations: bicgstab.iterations,
                    residual_norm: bicgstab.residual_norm,
                    residual_history: bicgstab.residual_history,
                    converged: bicgstab.converged,
                }
            }
        };
        Ok(solved)
    }
}
