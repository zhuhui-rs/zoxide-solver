//! Steady linear solve strategy layered above DiscreteProblem-like inputs.

use linalg::{solve_bicgstab, solve_pcg, BicgstabOptions, BlockCsrMatrix, LinAlgError, PcgOptions};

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

error_macros::define_message_error! {
    /// Structured error returned by the steady linear solve stage.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct SolveError;
    pub(crate) fn new;
}

fn map_solve_error(error: LinAlgError) -> SolveError {
    SolveError::new(format!("linear solve failed: {}", error.message()))
}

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
        let (values, iterations, residual_norm, residual_history, converged) =
            match solver_config.method {
                SolverMethod::Pcg => solve_pcg(
                    matrix,
                    rhs,
                    None,
                    PcgOptions::new(solver_config.tolerance, solver_config.max_iterations),
                )
                .map_err(map_solve_error)?
                .into_parts(),
                SolverMethod::Bicgstab => solve_bicgstab(
                    matrix,
                    rhs,
                    None,
                    BicgstabOptions::new(solver_config.tolerance, solver_config.max_iterations),
                )
                .map_err(map_solve_error)?
                .into_parts(),
            };
        Ok(SteadySolution {
            values,
            iterations,
            residual_norm,
            residual_history,
            converged,
        })
    }
}
