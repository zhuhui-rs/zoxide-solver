//! Shared fixtures and assertions for integration tests.

use std::path::Path;

use linalg::{BlockCsrMatrix, BlockCsrPattern};
use mesh_core::NodeCoords;
use mesh_gen::{generate_hex_box, HexParams};
use pde_model::{
    BinaryOp, Equation, FieldDecl, FieldId, FieldKind, OperatorId, ParamId, ParameterDecl, PdeExpr,
    PdeModel, ScalarType,
};
use solver::binding::{resolve_problem, ResolvedProblem};
use solver::case_config::{parse_case_config_str, CaseConfig};
use solver::mesh::{MeshGeometryBuilder, MeshTopologyValidator, ValidatedGeometry};

/// Standard Laplace residual expression: laplacian(U) - 0.0.
pub fn laplace_residual(field: FieldId) -> PdeExpr {
    PdeExpr::Binary(
        BinaryOp::Sub,
        Box::new(PdeExpr::Call(
            OperatorId::Laplacian,
            vec![PdeExpr::FieldRef(field)],
        )),
        Box::new(PdeExpr::Const(0.0)),
    )
}

/// Scalar FieldDecl fixture with the given id and name.
pub fn scalar_field(id: u32, name: &str) -> FieldDecl {
    FieldDecl {
        id: FieldId::new(id),
        name: name.to_owned(),
        kind: FieldKind::Scalar,
    }
}

/// Standard single-field Laplace model.
pub fn laplace_model() -> PdeModel {
    laplace_model_with_field("U")
}

/// Laplacian residual with a configurable binary operator and constant term.
pub fn laplacian_residual_with(operator: BinaryOp, constant: f64) -> PdeExpr {
    PdeExpr::Binary(
        operator,
        Box::new(PdeExpr::Call(
            OperatorId::Laplacian,
            vec![PdeExpr::FieldRef(FieldId::new(0))],
        )),
        Box::new(PdeExpr::Const(constant)),
    )
}

/// Scalar ParameterDecl fixture with the given id and name.
pub fn scalar_param(id: u32, name: &str) -> ParameterDecl {
    ParameterDecl {
        id: ParamId::new(id),
        name: name.to_owned(),
        ty: ScalarType::F64,
    }
}

/// Model with the standard U field, c parameter, and one equation.
pub fn model_with_parts(name: &str, equation: PdeExpr) -> PdeModel {
    PdeModel::new(
        name,
        3,
        vec![scalar_field(0, "U")],
        vec![],
        vec![scalar_param(0, "c")],
        vec![Equation::new(equation)],
    )
}

/// Laplace model whose scalar field carries the given name.
pub fn laplace_model_with_field(field_name: &str) -> PdeModel {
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
        vec![Equation::new(laplace_residual(FieldId::new(0)))],
    )
}

/// Sample model with one scalar parameter and the Laplace residual.
pub fn sample_model() -> PdeModel {
    model_with_parts("laplace3d", laplace_residual(FieldId::new(0)))
}

/// Standard left/right Dirichlet plus catch-all Neumann boundaries.
pub const STANDARD_BOUNDARIES: &str = r#"[boundaries.left]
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
value = 0.0"#;

/// Explicit boundary conditions for all six cube regions.
pub const SIX_REGIONS_BOUNDARIES: &str = r#"[boundaries.left]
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
value = 0.0"#;

/// Default PCG solver block with tolerance 1e-12 and 1000 iterations.
pub const DEFAULT_SOLVER_BLOCK: &str = r#"[solver]
method = "pcg"
tolerance = 1e-12
max_iterations = 1000"#;

/// Build a CaseConfig TOML document without duplicating section templates.
pub fn case_config_text(
    mesh_path: &str,
    boundaries: &str,
    solver_block: &str,
    output_vtk: &str,
) -> String {
    format!(
        r#"
schema_version = 1

[mesh]
path = "{mesh_path}"

{boundaries}

{solver_block}

[output]
vtk = "{output_vtk}"
"#
    )
}

/// Standard solver-test case config text.
pub fn laplace_case_text() -> String {
    case_config_text(
        "meshes/cube.toml",
        STANDARD_BOUNDARIES,
        DEFAULT_SOLVER_BLOCK,
        "out/laplace.vtk",
    )
}

/// Parse a case config relative to the conventional test base directory.
pub fn parse_case_config(text: &str) -> CaseConfig {
    parse_case_config_str(text, Path::new("case")).expect("case config must parse")
}

/// Standard pipeline Laplace case config with configurable solver block.
pub fn pipeline_case_text(solver_block: &str) -> String {
    case_config_text(
        "cube.toml",
        STANDARD_BOUNDARIES,
        solver_block,
        "out/laplace.vtk",
    )
}

/// Standard pipeline Laplace config used by discretization and verification tests.
pub fn laplace_case() -> CaseConfig {
    parse_case_config(&case_config_text(
        "cube.toml",
        STANDARD_BOUNDARIES,
        DEFAULT_SOLVER_BLOCK,
        "out.vtk",
    ))
}

/// Validated geometry for an n x n x n unit cube.
pub fn cube_geometry(n: u32) -> ValidatedGeometry {
    let mesh = generate_hex_box(&HexParams::cube(n)).expect("cube mesh generation");
    let topology = MeshTopologyValidator::validate(mesh).expect("valid topology");
    MeshGeometryBuilder::build(topology).expect("valid geometry")
}

/// Resolve a model and case against an n x n x n unit cube.
pub fn resolve_cube(model: PdeModel, case: CaseConfig, n: u32) -> ResolvedProblem {
    resolve_problem(model, case, cube_geometry(n)).expect("binding must succeed")
}

/// Standard Laplace problem resolved on an n x n x n cube.
pub fn resolved_laplace(n: u32) -> ResolvedProblem {
    resolve_cube(laplace_model(), laplace_case(), n)
}

/// Identity Block-CSR matrix with n scalar rows.
pub fn identity_matrix(n: usize) -> BlockCsrMatrix {
    let pattern = BlockCsrPattern::from_symmetric_edges(n, &[]).expect("identity pattern");
    let values = vec![1.0; n];
    BlockCsrMatrix::with_values(pattern, values).expect("identity matrix")
}

/// Standard 3x3 SPD tridiagonal matrix used by PCG and steady-solve tests.
pub fn spd_matrix() -> BlockCsrMatrix {
    let pattern = BlockCsrPattern::from_symmetric_edges(3, &[(0, 1), (1, 2)]).expect("pattern");
    BlockCsrMatrix::with_values(pattern, vec![4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0])
        .expect("matrix")
}

/// Unit tetrahedron node coordinates used by topology error fixtures.
pub fn tetra_nodes() -> NodeCoords {
    NodeCoords {
        x: vec![0.0, 1.0, 0.0, 0.0],
        y: vec![0.0, 0.0, 1.0, 0.0],
        z: vec![0.0, 0.0, 0.0, 1.0],
    }
}

/// Assert that a message-carrying error's lowercase message contains the
/// lowercase needle and that its Display output contains the raw message.
#[macro_export]
macro_rules! assert_error_contains {
    ($err:expr, $needle:expr) => {{
        let err = $err;
        let message = err.message();
        let needle = $needle.to_ascii_lowercase();
        assert!(
            message.to_ascii_lowercase().contains(&needle),
            "message: {}",
            message
        );
        assert!(format!("{err}").contains(message));
        err
    }};
}
