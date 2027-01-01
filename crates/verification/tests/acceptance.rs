use std::fs;
use std::path::{Path, PathBuf};

use discretization_fvm::{
    DiscreteProblem, Discretization, DiscretizationCapabilities, DiscretizationError,
    FvmDiscretization,
};
use linalg::{norm, BlockCsrMatrix, BlockCsrPattern};
use mesh_gen::{generate_hex_box, HexParams};
use pde_model::{BinaryOp, Equation, FieldDecl, FieldId, FieldKind, OperatorId, PdeExpr, PdeModel};
use solver::binding::{resolve_problem, ResolvedProblem};
use solver::case_config::{parse_case_config_str, CaseConfig};
use solver::mesh::{MeshGeometryBuilder, MeshTopologyValidator, ValidatedGeometry};
use solver::steady::{
    SolutionStrategy, SolveError, SteadyLinearProblem, SteadyLinearSolve, SteadySolution,
};

fn laplace_model_with_field(field_name: &str) -> PdeModel {
    let residual = PdeExpr::Binary(
        BinaryOp::Sub,
        Box::new(PdeExpr::Call(
            OperatorId::Laplacian,
            vec![PdeExpr::FieldRef(FieldId::new(0))],
        )),
        Box::new(PdeExpr::Const(0.0)),
    );
    PdeModel::new(
        "laplace3d",
        3,
        vec![FieldDecl {
            id: FieldId::new(0),
            name: field_name.to_owned(),
            kind: FieldKind::Scalar,
        }],
        vec![],
        vec![],
        vec![Equation::new(residual)],
    )
}

fn case_config(boundaries: &str) -> CaseConfig {
    let text = format!(
        r#"
schema_version = 1

[mesh]
path = "cube.toml"

{boundaries}

[solver]
method = "pcg"
tolerance = 1e-12
max_iterations = 1000

[output]
vtk = "out.vtk"
"#
    );
    parse_case_config_str(&text, Path::new("case")).expect("case config must parse")
}

fn standard_case() -> CaseConfig {
    case_config(
        r#"
[boundaries.left]
field = "U"
kind = "dirichlet"
value = 1.0

[boundaries.right]
field = "U"
kind = "dirichlet"
value = 0.0

[boundaries.other]
field = "U"
kind = "neumann"
value = 0.0
"#,
    )
}

fn cube_geometry(n: u32) -> ValidatedGeometry {
    let mesh = generate_hex_box(&HexParams::cube(n)).expect("mesh generation");
    let topology = MeshTopologyValidator::validate(mesh).expect("valid topology");
    MeshGeometryBuilder::build(topology).expect("valid geometry")
}

fn resolve_cube(model: PdeModel, case: CaseConfig, n: u32) -> ResolvedProblem {
    resolve_problem(model, case, cube_geometry(n)).expect("binding must succeed")
}

fn max_linear_error(values: &[f64], centers: &[[f64; 3]], scale: f64) -> f64 {
    values
        .iter()
        .zip(centers.iter())
        .map(|(value, center)| (value - scale * (1.0 - center[0])).abs())
        .fold(0.0_f64, f64::max)
}

#[test]
fn linear_patch_solution_is_exact_to_1e_10_deterministic_and_finite() {
    for n in [2, 4] {
        let resolved = resolve_cube(laplace_model_with_field("U"), standard_case(), n);
        let problem = FvmDiscretization
            .discretize(&resolved)
            .expect("FVM discretization must succeed");

        let first = SteadyLinearSolve
            .solve(&problem)
            .expect("first solve must succeed");
        let second = SteadyLinearSolve
            .solve(&problem)
            .expect("second solve must succeed");

        assert!(first.converged, "n={n}");
        assert!(first.iterations > 0, "n={n}");
        assert_eq!(first, second, "solve must be deterministic for n={n}");
        assert!(
            first.values.iter().all(|value| value.is_finite()),
            "solution must not contain NaN/inf for n={n}"
        );
        assert!(
            first
                .residual_history
                .iter()
                .all(|residual| residual.is_finite()),
            "residual history must be finite for n={n}"
        );
        assert!(
            first.residual_norm <= 1e-12 * norm(&problem.rhs) + 1e-14,
            "residual too large for n={n}: {}",
            first.residual_norm
        );
        let max_error = max_linear_error(&first.values, &resolved.geometry.cell_centers, 1.0);
        assert!(
            max_error <= 1e-10,
            "n={n} max error {max_error} exceeds 1e-10"
        );
    }
}

#[test]
fn model_and_case_variants_run_without_changing_fvm_code() {
    let renamed_field_case = case_config(
        r#"
[boundaries.left]
field = "Phi"
kind = "dirichlet"
value = 2.5

[boundaries.right]
field = "Phi"
kind = "dirichlet"
value = 0.0

[boundaries.other]
field = "Phi"
kind = "neumann"
value = 0.0
"#,
    );
    let resolved = resolve_cube(laplace_model_with_field("Phi"), renamed_field_case, 2);
    let problem = FvmDiscretization
        .discretize(&resolved)
        .expect("renamed field model must discretize");
    assert_eq!(problem.field_name, "Phi");
    let solution = SteadyLinearSolve
        .solve(&problem)
        .expect("renamed field solve must succeed");
    let max_error = max_linear_error(&solution.values, &resolved.geometry.cell_centers, 2.5);
    assert!(max_error <= 1e-10, "max error {max_error}");

    let explicit_regions_case = case_config(
        r#"
[boundaries.left]
field = "U"
kind = "dirichlet"
value = 1.0

[boundaries.right]
field = "U"
kind = "dirichlet"
value = 0.0

[boundaries.bottom]
field = "U"
kind = "neumann"
value = 0.0

[boundaries.top]
field = "U"
kind = "neumann"
value = 0.0

[boundaries.back]
field = "U"
kind = "neumann"
value = 0.0

[boundaries.front]
field = "U"
kind = "neumann"
value = 0.0
"#,
    );
    let resolved = resolve_cube(laplace_model_with_field("U"), explicit_regions_case, 2);
    let problem = FvmDiscretization
        .discretize(&resolved)
        .expect("explicit regions must discretize");
    let solution = SteadyLinearSolve
        .solve(&problem)
        .expect("explicit region solve must succeed");
    let max_error = max_linear_error(&solution.values, &resolved.geometry.cell_centers, 1.0);
    assert!(max_error <= 1e-10, "max error {max_error}");
}

#[test]
fn unsupported_model_returns_structured_discretization_error() {
    let unsupported = PdeModel::new(
        "unsupported",
        3,
        vec![FieldDecl {
            id: FieldId::new(0),
            name: "U".to_owned(),
            kind: FieldKind::Scalar,
        }],
        vec![],
        vec![],
        vec![Equation::new(PdeExpr::Binary(
            BinaryOp::Add,
            Box::new(PdeExpr::Call(
                OperatorId::Laplacian,
                vec![PdeExpr::FieldRef(FieldId::new(0))],
            )),
            Box::new(PdeExpr::Const(1.0)),
        ))],
    );
    let resolved = resolve_cube(unsupported, standard_case(), 1);
    let err = FvmDiscretization
        .discretize(&resolved)
        .expect_err("unsupported model must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("unsupported"),
        "message: {}",
        err.message()
    );
}

struct IdentityDiscretization;

impl Discretization for IdentityDiscretization {
    fn capabilities(&self) -> DiscretizationCapabilities {
        DiscretizationCapabilities {
            scalar: true,
            laplacian: false,
            convection: false,
            dirichlet: false,
            neumann: false,
            steady: true,
        }
    }

    fn discretize(
        &self,
        resolved: &ResolvedProblem,
    ) -> Result<DiscreteProblem, DiscretizationError> {
        let n_cells = resolved.geometry.topology.n_cells;
        let pattern =
            BlockCsrPattern::from_symmetric_edges(n_cells, &[]).expect("diagonal pattern");
        let values = vec![1.0; n_cells];
        Ok(DiscreteProblem {
            n_cells,
            field_id: FieldId::new(0),
            field_name: "U".to_owned(),
            matrix: BlockCsrMatrix::with_values(pattern, values).expect("identity matrix"),
            rhs: vec![2.0; n_cells],
            boundary_groups: vec![],
            solver: resolved.config.solver.clone(),
        })
    }
}

fn run_discretization<D: Discretization>(
    discretization: &D,
    resolved: &ResolvedProblem,
) -> Result<DiscreteProblem, DiscretizationError> {
    discretization.discretize(resolved)
}

#[test]
fn discretization_interface_accepts_real_and_test_double_implementations() {
    let resolved = resolve_cube(laplace_model_with_field("U"), standard_case(), 2);
    let real_capabilities = Discretization::capabilities(&FvmDiscretization);
    let double_capabilities = IdentityDiscretization.capabilities();
    assert_ne!(real_capabilities, double_capabilities);

    let real_problem =
        run_discretization(&FvmDiscretization, &resolved).expect("real discretization");
    let double_problem =
        run_discretization(&IdentityDiscretization, &resolved).expect("double discretization");
    assert_eq!(double_problem.n_cells, 8);
    assert_eq!(double_problem.matrix.values(), &[1.0; 8]);
    assert_eq!(double_problem.rhs, vec![2.0; 8]);
    assert_ne!(real_problem.matrix, double_problem.matrix);
    let identity_solution = SteadyLinearSolve
        .solve(&double_problem)
        .expect("identity system solves");
    assert_eq!(identity_solution.values, vec![2.0; 8]);
    assert!(identity_solution.converged);
}

struct ConstantSolutionStrategy;

impl SolutionStrategy for ConstantSolutionStrategy {
    fn solve<P: SteadyLinearProblem>(&self, problem: &P) -> Result<SteadySolution, SolveError> {
        Ok(SteadySolution {
            values: vec![7.0; problem.rhs().len()],
            iterations: 0,
            residual_norm: 0.0,
            residual_history: vec![0.0],
            converged: true,
        })
    }
}

fn run_strategy<S: SolutionStrategy, P: SteadyLinearProblem>(
    strategy: &S,
    problem: &P,
) -> Result<SteadySolution, SolveError> {
    strategy.solve(problem)
}

#[test]
fn solution_strategy_interface_accepts_real_and_test_double_implementations() {
    let resolved = resolve_cube(laplace_model_with_field("U"), standard_case(), 2);
    let problem = FvmDiscretization
        .discretize(&resolved)
        .expect("discretization must succeed");

    let real = run_strategy(&SteadyLinearSolve, &problem).expect("real strategy");
    let fake = run_strategy(&ConstantSolutionStrategy, &problem).expect("fake strategy");
    assert!(real.converged);
    assert!(real.values.iter().all(|value| value.is_finite()));
    assert_eq!(fake.values, vec![7.0; 8]);
    assert_ne!(real.values, fake.values);
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn read_workspace_file(relative: &str) -> String {
    fs::read_to_string(workspace_root().join(relative))
        .unwrap_or_else(|error| panic!("failed to read {relative}: {error}"))
}

fn normal_dependencies(manifest: &str) -> String {
    let mut in_dependencies = false;
    let mut collected = String::new();
    for line in manifest.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_dependencies = trimmed == "[dependencies]";
            continue;
        }
        if in_dependencies {
            collected.push_str(trimmed);
            collected.push('\n');
        }
    }
    collected
}

#[test]
fn production_crates_never_depend_on_mesh_gen_in_normal_dependencies() {
    let production_crates = [
        "crates/pde-model",
        "crates/pde-macro",
        "crates/pde-front",
        "crates/pde-dsl",
        "crates/kernel-macros",
        "crates/kernel-front",
        "crates/backend",
        "crates/linalg",
        "crates/fvm-kernels",
        "crates/solver",
        "crates/discretization-fvm",
        "crates/walking-skeleton",
        "apps/zoxide-laplace",
        "apps/zoxide-advection",
    ];
    for crate_dir in production_crates {
        let manifest = read_workspace_file(&format!("{crate_dir}/Cargo.toml"));
        let deps = normal_dependencies(&manifest);
        assert!(
            !deps.contains("mesh-gen"),
            "{crate_dir} normal dependencies must not contain mesh-gen: {deps}"
        );
    }
}

#[test]
fn layer_dependency_directions_match_the_architecture() {
    let pde_model_deps = normal_dependencies(&read_workspace_file("crates/pde-model/Cargo.toml"));
    assert!(pde_model_deps.trim().is_empty());
    for forbidden in ["backend", "fvm", "discretization", "solver", "mesh"] {
        assert!(!pde_model_deps.contains(forbidden));
    }

    let backend_deps = normal_dependencies(&read_workspace_file("crates/backend/Cargo.toml"));
    assert!(backend_deps.trim().is_empty());

    let kernel_front_manifest =
        normal_dependencies(&read_workspace_file("crates/kernel-front/Cargo.toml"));
    for forbidden in ["fvm", "discretization", "solver", "pde-model", "backend"] {
        assert!(!kernel_front_manifest.contains(forbidden));
    }
    let kernel_front_source = read_workspace_file("crates/kernel-front/src/lib.rs");
    for forbidden in ["Laplacian", "fvm", "discretization", "DifferentialOperator"] {
        assert!(!kernel_front_source.contains(forbidden));
    }

    let discretization_deps =
        normal_dependencies(&read_workspace_file("crates/discretization-fvm/Cargo.toml"));
    for forbidden in ["backend", "kernel-front", "kernel-macros", "mesh-gen"] {
        assert!(
            !discretization_deps.contains(forbidden),
            "discretization-fvm normal deps must not contain {forbidden}: {discretization_deps}"
        );
    }

    let steady_source = read_workspace_file("crates/solver/src/steady.rs");
    for forbidden in ["pde_model", "PdeModel", "PdeExpr", "Laplacian"] {
        assert!(
            !steady_source.contains(forbidden),
            "steady.rs must not depend on {forbidden}"
        );
    }
}
