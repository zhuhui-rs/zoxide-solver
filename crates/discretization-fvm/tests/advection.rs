use std::path::Path;

use discretization_fvm::{DiscretizationError, FvmDiscretization};
use mesh_gen::{generate_hex_box, HexParams};
use pde_model::{
    BinaryOp, Equation, FieldDecl, FieldId, FieldKind, OperatorId, PdeExpr, PdeModel, VectorDecl,
    VectorId,
};
use solver::binding::{resolve_problem, ResolvedProblem};
use solver::case_config::{parse_case_config_str, CaseConfig};
use solver::mesh::{MeshGeometryBuilder, MeshTopologyValidator, ValidatedGeometry};

fn advection_model() -> PdeModel {
    let field = |id: u32, name: &str| FieldDecl {
        id: FieldId::new(id),
        name: name.to_owned(),
        kind: FieldKind::Scalar,
    };
    let residual = PdeExpr::Binary(
        BinaryOp::Sub,
        Box::new(PdeExpr::Binary(
            BinaryOp::Sub,
            Box::new(PdeExpr::Call(
                OperatorId::Div,
                vec![
                    PdeExpr::FieldRef(FieldId::new(0)),
                    PdeExpr::VectorRef(VectorId::new(0)),
                ],
            )),
            Box::new(PdeExpr::Binary(
                BinaryOp::Mul,
                Box::new(PdeExpr::Const(0.1)),
                Box::new(PdeExpr::Call(
                    OperatorId::Laplacian,
                    vec![PdeExpr::FieldRef(FieldId::new(0))],
                )),
            )),
        )),
        Box::new(PdeExpr::Const(0.0)),
    );
    PdeModel::new(
        "advection_diffusion",
        3,
        vec![
            field(0, "T"),
            field(1, "Ux"),
            field(2, "Uy"),
            field(3, "Uz"),
        ],
        vec![VectorDecl {
            id: VectorId::new(0),
            name: "U".to_owned(),
            components: vec![FieldId::new(1), FieldId::new(2), FieldId::new(3)],
        }],
        vec![],
        vec![Equation::new(residual)],
    )
}

fn advection_case(with_flow: bool) -> CaseConfig {
    let flow = if with_flow {
        "[flow]\nvelocity = [1.0, 0.0, 0.0]\n\n"
    } else {
        ""
    };
    let text = format!(
        r#"
schema_version = 1

[mesh]
path = "cube.toml"

{flow}[boundaries.left]
field = "T"
kind = "dirichlet"
value = 0.0

[boundaries.right]
field = "T"
kind = "dirichlet"
value = 1.0

[boundaries.other]
field = "T"
kind = "neumann"
value = 0.0

[solver]
method = "bicgstab"
tolerance = 1e-12
max_iterations = 1000

[output]
vtk = "out.vtk"
"#
    );
    parse_case_config_str(&text, Path::new("case")).expect("valid case config")
}

fn box_geometry(cells: [u32; 3]) -> ValidatedGeometry {
    let params = HexParams {
        origin: [0.0; 3],
        lengths: [1.0; 3],
        cells,
    };
    let mesh = generate_hex_box(&params).expect("box mesh generation");
    let topology = MeshTopologyValidator::validate(mesh).expect("valid topology");
    MeshGeometryBuilder::build(topology).expect("valid geometry")
}

fn resolved_advection(cells: [u32; 3], with_flow: bool) -> ResolvedProblem {
    resolve_problem(
        advection_model(),
        advection_case(with_flow),
        box_geometry(cells),
    )
    .expect("binding must succeed")
}

fn expect_error(resolved: &ResolvedProblem, needle: &str) -> DiscretizationError {
    let err = FvmDiscretization
        .discretize(resolved)
        .expect_err("discretization must fail");
    let message = err.message().to_ascii_lowercase();
    assert!(
        message.contains(&needle.to_ascii_lowercase()),
        "message: {}",
        err.message()
    );
    err
}

#[test]
fn assembles_advection_diffusion_system_for_two_cell_box() {
    let resolved = resolved_advection([2, 1, 1], true);
    let problem = FvmDiscretization
        .discretize(&resolved)
        .expect("advection must discretize");

    assert_eq!(problem.n_cells, 2);
    let matrix = &problem.matrix;
    let slot = |row: usize, col: usize| matrix.pattern().slot(row, col).expect("slot");
    let value = |row: usize, col: usize| matrix.values()[slot(row, col)];

    // Diffusion: area/distance * gamma = 1/0.5 * 0.1 = 0.2 internal, 1/0.25 * 0.1 = 0.4 boundary.
    // Convection: phi = 1.0 on the internal face (upwind owner), +1 outflow at right boundary.
    let diag_0 = 1.0 + 0.2 + 0.4;
    let diag_1 = 1.0 + 0.2 + 0.4;
    let off_01 = -0.2;
    let off_10 = -1.0 - 0.2;
    assert!(
        (value(0, 0) - diag_0).abs() < 1e-15,
        "A[0][0] = {}",
        value(0, 0)
    );
    assert!(
        (value(1, 1) - diag_1).abs() < 1e-15,
        "A[1][1] = {}",
        value(1, 1)
    );
    assert!(
        (value(0, 1) - off_01).abs() < 1e-15,
        "A[0][1] = {}",
        value(0, 1)
    );
    assert!(
        (value(1, 0) - off_10).abs() < 1e-15,
        "A[1][0] = {}",
        value(1, 0)
    );
    // RHS: right Dirichlet (value 1) contributes g * value = 0.4; left inflow value is 0.
    assert!(
        (problem.rhs[0] - 0.0).abs() < 1e-15,
        "rhs[0] = {}",
        problem.rhs[0]
    );
    assert!(
        (problem.rhs[1] - 0.4).abs() < 1e-15,
        "rhs[1] = {}",
        problem.rhs[1]
    );
    assert_eq!(
        problem.solver.method,
        solver::case_config::SolverMethod::Bicgstab
    );
}

#[test]
fn convection_requires_flow_velocity() {
    let resolved = resolved_advection([2, 1, 1], false);
    expect_error(&resolved, "flow");
}

#[test]
fn convection_rejects_undeclared_vector_reference() {
    let mut model = advection_model();
    model.vectors.clear();
    let resolved = resolve_problem(model, advection_case(true), box_geometry([2, 1, 1]))
        .expect("binding must succeed");
    expect_error(&resolved, "vector");
}

#[test]
fn convection_and_diffusion_must_share_field() {
    let mut model = advection_model();
    // Swap the laplacian argument to a different declared field (Ux, id 1).
    model.equations[0].residual = PdeExpr::Binary(
        BinaryOp::Sub,
        Box::new(PdeExpr::Binary(
            BinaryOp::Sub,
            Box::new(PdeExpr::Call(
                OperatorId::Div,
                vec![
                    PdeExpr::FieldRef(FieldId::new(0)),
                    PdeExpr::VectorRef(VectorId::new(0)),
                ],
            )),
            Box::new(PdeExpr::Call(
                OperatorId::Laplacian,
                vec![PdeExpr::FieldRef(FieldId::new(1))],
            )),
        )),
        Box::new(PdeExpr::Const(0.0)),
    );
    let resolved = resolve_problem(model, advection_case(true), box_geometry([2, 1, 1]))
        .expect("binding must succeed");
    expect_error(&resolved, "same field");
}

#[test]
fn nested_constant_multiplication_scales_diffusion() {
    let mut model = advection_model();
    model.equations[0].residual = PdeExpr::Binary(
        BinaryOp::Sub,
        Box::new(PdeExpr::Binary(
            BinaryOp::Sub,
            Box::new(PdeExpr::Call(
                OperatorId::Div,
                vec![
                    PdeExpr::FieldRef(FieldId::new(0)),
                    PdeExpr::VectorRef(VectorId::new(0)),
                ],
            )),
            Box::new(PdeExpr::Binary(
                BinaryOp::Mul,
                Box::new(PdeExpr::Const(2.0)),
                Box::new(PdeExpr::Binary(
                    BinaryOp::Mul,
                    Box::new(PdeExpr::Const(3.0)),
                    Box::new(PdeExpr::Call(
                        OperatorId::Laplacian,
                        vec![PdeExpr::FieldRef(FieldId::new(0))],
                    )),
                )),
            )),
        )),
        Box::new(PdeExpr::Const(0.0)),
    );
    let resolved = resolve_problem(model, advection_case(true), box_geometry([2, 1, 1]))
        .expect("binding must succeed");
    let problem = FvmDiscretization
        .discretize(&resolved)
        .expect("nested multiplication must discretize");
    let slot = problem
        .matrix
        .pattern()
        .slot(0, 1)
        .expect("offdiagonal slot");
    // gamma_total = 2 * 3 = 6; offdiag = -gamma * area / distance = -6 * 2.
    assert!(
        (problem.matrix.values()[slot] + 12.0).abs() < 1e-15,
        "A[0][1] = {}",
        problem.matrix.values()[slot]
    );
}

#[test]
fn normal_flow_through_neumann_boundary_preserves_uniform_solution() {
    use linalg::{solve_bicgstab, BicgstabOptions};
    let text = r#"
schema_version = 1

[mesh]
path = "cube.toml"

[flow]
velocity = [1.0, 0.0, 0.0]

[boundaries.left]
field = "T"
kind = "dirichlet"
value = 1.0

[boundaries.right]
field = "T"
kind = "neumann"
value = 0.0

[boundaries.other]
field = "T"
kind = "neumann"
value = 0.0

[solver]
method = "bicgstab"
tolerance = 1e-12
max_iterations = 1000

[output]
vtk = "out.vtk"
"#;
    let case = parse_case_config_str(text, Path::new("case")).expect("valid case config");
    let resolved = resolve_problem(advection_model(), case, box_geometry([2, 1, 1]))
        .expect("binding must succeed");
    let problem = FvmDiscretization.discretize(&resolved).expect("discretize");
    let solution = solve_bicgstab(
        &problem.matrix,
        &problem.rhs,
        None,
        BicgstabOptions::new(1e-12, 100),
    )
    .expect("solve");
    assert!(solution.converged);
    for value in &solution.solution {
        assert!((value - 1.0).abs() < 1e-12, "value = {value}");
    }
}
