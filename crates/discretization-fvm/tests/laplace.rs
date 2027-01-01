use std::collections::HashSet;
use std::path::Path;

use discretization_fvm::{
    BoundaryGroup, ColoredBoundaryGroup, DiscreteProblem, DiscretizationCapabilities,
    DiscretizationError, FvmDiscretization,
};
use linalg::{norm, solve_pcg, PcgOptions};
use mesh_gen::{generate_hex_box, HexParams};
use pde_model::{BinaryOp, Equation, FieldDecl, FieldId, FieldKind, OperatorId, PdeExpr, PdeModel};
use solver::binding::{resolve_problem, ResolvedProblem};
use solver::case_config::{parse_case_config_str, BoundaryKind, CaseConfig};
use solver::mesh::{MeshGeometryBuilder, MeshTopologyValidator, ValidatedGeometry};

fn laplace_model() -> PdeModel {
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
            name: "U".to_owned(),
            kind: FieldKind::Scalar,
        }],
        vec![],
        vec![],
        vec![Equation::new(residual)],
    )
}

fn laplace_case() -> CaseConfig {
    let text = r#"
schema_version = 1

[mesh]
path = "cube.toml"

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

[solver]
method = "pcg"
tolerance = 1e-12
max_iterations = 1000

[output]
vtk = "out.vtk"
"#;
    parse_case_config_str(text, Path::new("case")).expect("valid case config")
}

fn cube_geometry(n: u32) -> ValidatedGeometry {
    let mesh = generate_hex_box(&HexParams::cube(n)).expect("cube mesh generation");
    let topology = MeshTopologyValidator::validate(mesh).expect("valid topology");
    MeshGeometryBuilder::build(topology).expect("valid geometry")
}

fn resolved_with(model: PdeModel, case: CaseConfig, n: u32) -> ResolvedProblem {
    resolve_problem(model, case, cube_geometry(n)).expect("binding must succeed")
}

fn resolved_laplace(n: u32) -> ResolvedProblem {
    resolved_with(laplace_model(), laplace_case(), n)
}

fn expect_discretization_error(resolved: &ResolvedProblem, needle: &str) -> DiscretizationError {
    let err = FvmDiscretization
        .discretize(resolved)
        .expect_err("discretization must fail");
    let message = err.message().to_ascii_lowercase();
    let needle = needle.to_ascii_lowercase();
    assert!(message.contains(&needle), "message: {}", err.message());
    assert!(format!("{err}").contains(err.message()));
    err
}

#[test]
fn capabilities_and_single_cell_laplacian_system_match_analytic_values() {
    let capabilities = FvmDiscretization.capabilities();
    assert_eq!(
        capabilities,
        DiscretizationCapabilities {
            scalar: true,
            laplacian: true,
            convection: true,
            dirichlet: true,
            neumann: true,
            steady: true,
        }
    );

    let resolved = resolved_laplace(1);
    let problem: DiscreteProblem = FvmDiscretization
        .discretize(&resolved)
        .expect("discretization must succeed");

    assert_eq!(problem.n_cells, 1);
    assert_eq!(problem.field_id, FieldId::new(0));
    assert_eq!(problem.field_name, "U");
    assert_eq!(problem.matrix.pattern().n_rows(), 1);
    assert_eq!(problem.matrix.values(), &[4.0]);
    assert_eq!(problem.rhs, vec![2.0]);
    assert_eq!(problem.boundary_groups.len(), 2);

    let dirichlet = &problem.boundary_groups[0];
    assert_eq!(dirichlet.group.kind, BoundaryKind::Dirichlet);
    assert_eq!(dirichlet.group.face_ids, vec![0, 1]);
    assert_eq!(dirichlet.group.owner_cells, vec![0, 0]);
    assert_eq!(dirichlet.group.values, vec![1.0, 0.0]);
    assert_eq!(dirichlet.group.coefficients, vec![2.0, 2.0]);
    assert_eq!(dirichlet.colors, vec![0, 1]);
    assert_eq!(dirichlet.color_count, 2);

    let neumann = &problem.boundary_groups[1];
    assert_eq!(neumann.group.kind, BoundaryKind::Neumann);
    assert_eq!(neumann.group.face_ids, vec![2, 3, 4, 5]);
    assert_eq!(neumann.group.owner_cells, vec![0, 0, 0, 0]);
    assert_eq!(neumann.group.values, vec![0.0, 0.0, 0.0, 0.0]);
    assert_eq!(neumann.group.coefficients, vec![1.0, 1.0, 1.0, 1.0]);
    assert_eq!(neumann.colors, vec![0, 1, 2, 3]);
    assert_eq!(neumann.color_count, 4);
}

#[test]
fn boundary_groups_merge_patches_and_color_with_unique_owner_per_color() {
    let resolved = resolved_laplace(2);
    let problem = FvmDiscretization
        .discretize(&resolved)
        .expect("discretization must succeed");

    let dirichlet = problem
        .boundary_groups
        .iter()
        .find(|group| group.group.kind == BoundaryKind::Dirichlet)
        .expect("dirichlet group");
    assert_eq!(dirichlet.group.face_ids.len(), 8);
    assert_eq!(
        dirichlet.group.values,
        vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(dirichlet.group.coefficients.len(), 8);
    assert_eq!(dirichlet.colors.len(), 8);

    let neumann = problem
        .boundary_groups
        .iter()
        .find(|group| group.group.kind == BoundaryKind::Neumann)
        .expect("neumann group");
    assert_eq!(neumann.group.face_ids.len(), 16);

    for colored in &problem.boundary_groups {
        assert_color_owner_uniqueness(colored);
    }
}

fn assert_color_owner_uniqueness(colored: &ColoredBoundaryGroup) {
    assert_eq!(colored.colors.len(), colored.group.owner_cells.len());
    let mut seen = HashSet::new();
    for (index, &color) in colored.colors.iter().enumerate() {
        assert!(color < colored.color_count);
        let key = (color, colored.group.owner_cells[index]);
        assert!(seen.insert(key), "duplicate owner in color {color}");
    }
}

#[test]
fn solves_linear_patch_laplacian_with_pcg_exact_on_orthogonal_hex() {
    let resolved = resolved_laplace(3);
    let expected: Vec<f64> = resolved
        .geometry
        .cell_centers
        .iter()
        .map(|center| 1.0 - center[0])
        .collect();
    let problem = FvmDiscretization
        .discretize(&resolved)
        .expect("discretization must succeed");

    let result = solve_pcg(
        &problem.matrix,
        &problem.rhs,
        None,
        PcgOptions::new(1e-12, 1000),
    )
    .expect("PCG must succeed");
    assert!(result.converged);
    assert!(result.iterations > 0 && result.iterations <= 1000);
    assert!(result.residual_norm <= 1e-12 * norm(&problem.rhs) + 1e-14);

    let max_error = result
        .solution
        .iter()
        .zip(expected.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_error <= 1e-10,
        "max error {max_error} exceeds linear-exact tolerance"
    );
}

#[test]
fn solves_patch_laplacian_through_steady_solve_and_solver_context() {
    let resolved = resolved_laplace(2);
    let expected: Vec<f64> = resolved
        .geometry
        .cell_centers
        .iter()
        .map(|center| 1.0 - center[0])
        .collect();
    let problem = FvmDiscretization
        .discretize(&resolved)
        .expect("discretization must succeed");
    let steady = solver::steady::SteadyLinearSolve
        .solve(&problem)
        .expect("steady linear solve must succeed");
    assert!(steady.converged);

    let geometry = resolved.geometry;
    let mut context = solver::context::SolverContext::new(geometry);
    context
        .set_field(solver::context::Field {
            id: FieldId::new(0),
            name: "U".to_owned(),
            values: vec![0.0; context.n_cells()],
        })
        .expect("field shape must be valid");
    context
        .set_linear_system(problem.matrix, problem.rhs, problem.solver)
        .expect("linear system shape must be valid");
    let via_context = context.solve_steady().expect("context solve must succeed");
    assert!(via_context.converged);
    assert_eq!(via_context.values.len(), expected.len());
    for (actual, expected_value) in via_context.values.iter().zip(expected.iter()) {
        assert!((actual - expected_value).abs() <= 1e-10);
    }
}

#[test]
fn rejects_unsupported_model_equations() {
    let unsupported = PdeModel::new(
        "bad",
        3,
        vec![FieldDecl {
            id: FieldId::new(0),
            name: "U".to_owned(),
            kind: FieldKind::Scalar,
        }],
        vec![],
        vec![],
        vec![Equation::new(PdeExpr::Const(0.0))],
    );
    let resolved = resolved_with(unsupported, laplace_case(), 1);
    expect_discretization_error(&resolved, "unsupported");

    let nonzero_source = PdeModel::new(
        "source",
        3,
        vec![FieldDecl {
            id: FieldId::new(0),
            name: "U".to_owned(),
            kind: FieldKind::Scalar,
        }],
        vec![],
        vec![],
        vec![Equation::new(PdeExpr::Binary(
            BinaryOp::Sub,
            Box::new(PdeExpr::Call(
                OperatorId::Laplacian,
                vec![PdeExpr::FieldRef(FieldId::new(0))],
            )),
            Box::new(PdeExpr::Const(1.0)),
        ))],
    );
    let resolved = resolved_with(nonzero_source, laplace_case(), 1);
    expect_discretization_error(&resolved, "unsupported");
}

#[test]
fn rejects_boundary_bindings_for_a_different_field() {
    let model = PdeModel::new(
        "two_fields",
        3,
        vec![
            FieldDecl {
                id: FieldId::new(0),
                name: "U".to_owned(),
                kind: FieldKind::Scalar,
            },
            FieldDecl {
                id: FieldId::new(1),
                name: "T".to_owned(),
                kind: FieldKind::Scalar,
            },
        ],
        vec![],
        vec![],
        vec![Equation::new(PdeExpr::Binary(
            BinaryOp::Sub,
            Box::new(PdeExpr::Call(
                OperatorId::Laplacian,
                vec![PdeExpr::FieldRef(FieldId::new(0))],
            )),
            Box::new(PdeExpr::Const(0.0)),
        ))],
    );
    let case_text = r#"
schema_version = 1

[mesh]
path = "cube.toml"

[boundaries.left]
field = "T"
kind = "dirichlet"
value = 1.0

[boundaries.other]
field = "T"
kind = "neumann"
value = 0.0

[solver]
method = "pcg"
tolerance = 1e-12
max_iterations = 1000

[output]
vtk = "out.vtk"
"#;
    let case = parse_case_config_str(case_text, Path::new("case")).expect("case config");
    let resolved = resolved_with(model, case, 1);
    let err = expect_discretization_error(&resolved, "field");
    assert!(err.message().contains('T'), "message: {}", err.message());

    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<DiscretizationError>();
    let _ = BoundaryGroup {
        kind: BoundaryKind::Dirichlet,
        face_ids: vec![],
        owner_cells: vec![],
        values: vec![],
        coefficients: vec![],
    };
}

#[test]
fn covers_model_lowering_variants_and_errors() {
    let fields = || {
        vec![FieldDecl {
            id: FieldId::new(0),
            name: "U".to_owned(),
            kind: FieldKind::Scalar,
        }]
    };
    let laplacian_call = || {
        PdeExpr::Call(
            OperatorId::Laplacian,
            vec![PdeExpr::FieldRef(FieldId::new(0))],
        )
    };

    let bare = PdeModel::new(
        "bare",
        3,
        fields(),
        vec![],
        vec![],
        vec![Equation::new(laplacian_call())],
    );
    let resolved = resolved_with(bare, laplace_case(), 1);
    let problem = FvmDiscretization
        .discretize(&resolved)
        .expect("bare laplacian call must lower");
    assert_eq!(problem.matrix.values(), &[4.0]);

    let dimension_2 = PdeModel::new(
        "dim2",
        2,
        fields(),
        vec![],
        vec![],
        vec![Equation::new(laplacian_call())],
    );
    let resolved = resolved_with(dimension_2, laplace_case(), 1);
    expect_discretization_error(&resolved, "dimension");

    let no_equations = PdeModel::new("empty", 3, fields(), vec![], vec![], vec![]);
    let resolved = resolved_with(no_equations, laplace_case(), 1);
    expect_discretization_error(&resolved, "equation");

    let wrong_arity = PdeModel::new(
        "arity",
        3,
        fields(),
        vec![],
        vec![],
        vec![Equation::new(PdeExpr::Call(OperatorId::Laplacian, vec![]))],
    );
    let resolved = resolved_with(wrong_arity, laplace_case(), 1);
    expect_discretization_error(&resolved, "laplacian");

    let non_field = PdeModel::new(
        "const_arg",
        3,
        fields(),
        vec![],
        vec![],
        vec![Equation::new(PdeExpr::Call(
            OperatorId::Laplacian,
            vec![PdeExpr::Const(1.0)],
        ))],
    );
    let resolved = resolved_with(non_field, laplace_case(), 1);
    expect_discretization_error(&resolved, "unsupported");

    let undeclared_field = PdeModel::new(
        "undeclared",
        3,
        fields(),
        vec![],
        vec![],
        vec![Equation::new(PdeExpr::Call(
            OperatorId::Laplacian,
            vec![PdeExpr::FieldRef(FieldId::new(9))],
        ))],
    );
    let resolved = resolved_with(undeclared_field, laplace_case(), 1);
    expect_discretization_error(&resolved, "undeclared");

    let sub_non_laplacian = PdeModel::new(
        "sub",
        3,
        fields(),
        vec![],
        vec![],
        vec![Equation::new(PdeExpr::Binary(
            BinaryOp::Sub,
            Box::new(PdeExpr::Const(1.0)),
            Box::new(PdeExpr::Const(0.0)),
        ))],
    );
    let resolved = resolved_with(sub_non_laplacian, laplace_case(), 1);
    expect_discretization_error(&resolved, "unsupported");
}
