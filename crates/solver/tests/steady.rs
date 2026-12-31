use linalg::{BlockCsrMatrix, BlockCsrPattern};
use solver::case_config::{SolverConfig, SolverMethod};
use solver::steady::{SolveError, SteadyLinearProblem, SteadyLinearSolve};

struct MockProblem {
    matrix: BlockCsrMatrix,
    rhs: Vec<f64>,
    solver: SolverConfig,
}

impl SteadyLinearProblem for MockProblem {
    fn matrix(&self) -> &BlockCsrMatrix {
        &self.matrix
    }

    fn rhs(&self) -> &[f64] {
        &self.rhs
    }

    fn solver_config(&self) -> &SolverConfig {
        &self.solver
    }
}

fn spd_matrix() -> BlockCsrMatrix {
    let pattern = BlockCsrPattern::from_symmetric_edges(3, &[(0, 1), (1, 2)]).expect("pattern");
    BlockCsrMatrix::with_values(pattern, vec![4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0])
        .expect("matrix")
}

fn config(tolerance: f64, max_iterations: usize) -> SolverConfig {
    SolverConfig {
        method: SolverMethod::Pcg,
        tolerance,
        max_iterations,
    }
}

#[test]
fn steady_linear_solve_solves_via_problem_trait() {
    let problem = MockProblem {
        matrix: spd_matrix(),
        rhs: vec![2.0, 4.0, 10.0],
        solver: config(1e-12, 100),
    };
    let result = SteadyLinearSolve
        .solve(&problem)
        .expect("SPD problem must solve");
    assert!(result.converged);
    assert!(result.iterations > 0 && result.iterations <= 3);
    assert!(!result.residual_history.is_empty());
    for (index, expected) in [1.0, 2.0, 3.0].into_iter().enumerate() {
        assert!((result.values[index] - expected).abs() < 1e-10);
    }
}

#[test]
fn steady_linear_solve_forwards_solver_config_and_not_converged_flag() {
    let matrix = spd_matrix();
    let rhs = [2.0, 4.0, 10.0];
    let cfg = config(1e-30, 1);
    let result = SteadyLinearSolve
        .solve_linear(&matrix, &rhs, &cfg)
        .expect("iteration limit is not a hard error");
    assert!(!result.converged);
    assert_eq!(result.iterations, 1);
    assert!(result.residual_history.len() >= 2);
}

#[test]
fn steady_linear_solve_dispatches_to_bicgstab() {
    let problem = MockProblem {
        matrix: spd_matrix(),
        rhs: vec![2.0, 4.0, 10.0],
        solver: SolverConfig {
            method: SolverMethod::Bicgstab,
            tolerance: 1e-12,
            max_iterations: 100,
        },
    };
    let result = SteadyLinearSolve
        .solve(&problem)
        .expect("BiCGStab must solve SPD problem");
    assert!(result.converged);
    for (index, expected) in [1.0, 2.0, 3.0].into_iter().enumerate() {
        assert!((result.values[index] - expected).abs() < 1e-10);
    }
}

#[test]
fn steady_linear_solve_wraps_pcg_errors() {
    let problem = MockProblem {
        matrix: spd_matrix(),
        rhs: vec![2.0, 4.0, 10.0],
        solver: config(0.0, 100),
    };
    let err = SteadyLinearSolve
        .solve(&problem)
        .expect_err("invalid tolerance must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("tolerance"),
        "message: {}",
        err.message()
    );
    assert!(format!("{err}").contains(err.message()));

    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<SolveError>();
}
