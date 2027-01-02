use linalg::BlockCsrMatrix;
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
        self.rhs.as_slice()
    }

    fn solver_config(&self) -> &SolverConfig {
        &self.solver
    }
}

fn config(tolerance: f64, max_iterations: usize) -> SolverConfig {
    SolverConfig {
        method: SolverMethod::Pcg,
        tolerance,
        max_iterations,
    }
}

fn assert_linear_solution(values: &[f64]) {
    for (index, expected) in [1.0, 2.0, 3.0].into_iter().enumerate() {
        assert!((values[index] - expected).abs() < 1e-10);
    }
}

#[test]
fn steady_linear_solve_solves_via_problem_trait() {
    let problem = MockProblem {
        matrix: test_support::spd_matrix(),
        rhs: vec![2.0, 4.0, 10.0],
        solver: config(1e-12, 100),
    };
    let result = SteadyLinearSolve
        .solve(&problem)
        .expect("SPD problem must solve");
    assert!(result.converged);
    assert!(result.iterations > 0 && result.iterations <= 3);
    assert!(!result.residual_history.is_empty());
    assert_linear_solution(&result.values);
}

#[test]
fn steady_linear_solve_forwards_solver_config_and_not_converged_flag() {
    let matrix = test_support::spd_matrix();
    let rhs = [2.0, 4.0, 10.0];
    let cfg = config(1e-30, 1);
    let result = SteadyLinearSolve
        .solve_linear(&matrix, &rhs, &cfg)
        .expect("iteration limit is not a hard error");
    test_support::assert_iteration_limit(
        result.converged,
        result.iterations,
        result.residual_history.len(),
        1,
    );
}

#[test]
fn steady_linear_solve_dispatches_to_bicgstab() {
    let problem = MockProblem {
        matrix: test_support::spd_matrix(),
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
    assert_linear_solution(&result.values);
}

#[test]
fn steady_linear_solve_wraps_pcg_errors() {
    let problem = MockProblem {
        matrix: test_support::spd_matrix(),
        rhs: vec![2.0, 4.0, 10.0],
        solver: config(0.0, 100),
    };
    let err = SteadyLinearSolve
        .solve(&problem)
        .expect_err("invalid tolerance must fail");
    test_support::assert_error_contains!(err, "tolerance");

    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<SolveError>();
}
