//! Shared fixtures and assertions for integration tests.

pub mod prop_support;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use discretization_fvm::{
    DiscretizationError, FlowPatchBoundary, FvmDiscretization, PressureReference, SimpleSettings,
};
use linalg::{BlockCsrMatrix, BlockCsrPattern};
use mesh_core::{MeshData, NodeCoords};
use mesh_gen::{generate_hex_box, HexParams};
use mesh_toml::write_mesh_toml_file;
use pde_model::{
    BinaryOp, Equation, FieldDecl, FieldId, FieldKind, OperatorId, ParamId, ParameterDecl, PdeExpr,
    PdeModel, ScalarType, UnaryOp, VectorDecl, VectorId,
};
use solver::binding::{resolve_problem, ResolvedProblem};
use solver::case_config::{parse_case_config_str, CaseConfig, SolverConfig, SolverMethod};
use solver::mesh::{
    norm3, subtract3, MeshGeometryBuilder, MeshTopologyValidator, ValidatedGeometry,
};

/// Negate an expression.
pub fn neg_expr(operand: PdeExpr) -> PdeExpr {
    PdeExpr::Unary(UnaryOp::Neg, Box::new(operand))
}

/// Combine two expressions with a binary operator.
pub fn binary_expr(operator: BinaryOp, lhs: PdeExpr, rhs: PdeExpr) -> PdeExpr {
    PdeExpr::Binary(operator, Box::new(lhs), Box::new(rhs))
}

/// Laplacian operator applied to a field.
pub fn laplacian_call(field: FieldId) -> PdeExpr {
    PdeExpr::Call(OperatorId::Laplacian, vec![PdeExpr::FieldRef(field)])
}

/// Single-field model whose only equation uses `residual`.
pub fn single_field_model(name: &str, field_name: &str, residual: PdeExpr) -> PdeModel {
    PdeModel::new(
        name,
        3,
        vec![scalar_field(0, field_name)],
        vec![],
        vec![],
        vec![Equation::new(residual)],
    )
}

/// Discretize and assert the error message contains `needle`.
pub fn expect_discretization_error(
    resolved: &ResolvedProblem,
    needle: &str,
) -> DiscretizationError {
    let err = FvmDiscretization
        .discretize(resolved)
        .expect_err("discretization must fail");
    let message = err.message().to_ascii_lowercase();
    assert!(
        message.contains(&needle.to_ascii_lowercase()),
        "message: {}",
        err.message()
    );
    assert!(format!("{err}").contains(err.message()));
    err
}

/// Assert an iterative solver stopped at its iteration limit.
pub fn assert_iteration_limit(
    converged: bool,
    iterations: usize,
    history_len: usize,
    expected_iterations: usize,
) {
    assert!(!converged);
    assert_eq!(iterations, expected_iterations);
    assert!(history_len > expected_iterations);
}

/// Assert two slices are component-wise close.
pub fn assert_values_close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "index {index}: {actual} vs {expected}"
        );
    }
}

/// Standard Laplace residual expression: laplacian(U) - 0.0.
pub fn laplace_residual(field: FieldId) -> PdeExpr {
    PdeExpr::Binary(
        BinaryOp::Sub,
        Box::new(laplacian_call(field)),
        Box::new(PdeExpr::Const(0.0)),
    )
}

/// Built-in advection-diffusion model fixture: div(T, U) - 0.1 * laplacian(T) = 0.
pub fn advection_model() -> PdeModel {
    PdeModel::new(
        "advection_diffusion",
        3,
        vec![
            scalar_field(0, "T"),
            scalar_field(1, "Ux"),
            scalar_field(2, "Uy"),
            scalar_field(3, "Uz"),
        ],
        vec![VectorDecl {
            id: VectorId::new(0),
            name: "U".to_owned(),
            components: vec![FieldId::new(1), FieldId::new(2), FieldId::new(3)],
        }],
        vec![],
        vec![Equation::new(PdeExpr::Binary(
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
                    Box::new(laplacian_call(FieldId::new(0))),
                )),
            )),
            Box::new(PdeExpr::Const(0.0)),
        ))],
    )
}

/// Built-in Navier-Stokes fixture: velocity-tuple continuity + momentum equations.
pub fn navier_stokes_model() -> PdeModel {
    fn velocity_tuple() -> PdeExpr {
        PdeExpr::FieldTuple(vec![FieldId::new(0), FieldId::new(1), FieldId::new(2)])
    }
    fn momentum_residual(field: u32, component: usize) -> PdeExpr {
        let divergence = PdeExpr::Call(
            OperatorId::Div,
            vec![PdeExpr::FieldRef(FieldId::new(field)), velocity_tuple()],
        );
        let diffusion = laplacian_call(FieldId::new(field));
        let pressure_gradient = PdeExpr::Call(
            OperatorId::Grad,
            vec![
                PdeExpr::FieldRef(FieldId::new(3)),
                PdeExpr::Index(component),
            ],
        );
        let pressure_term = PdeExpr::Binary(
            BinaryOp::Div,
            Box::new(pressure_gradient),
            Box::new(PdeExpr::ParamRef(ParamId::new(0))),
        );
        let convection_diffusion =
            PdeExpr::Binary(BinaryOp::Sub, Box::new(divergence), Box::new(diffusion));
        let lhs = PdeExpr::Binary(
            BinaryOp::Add,
            Box::new(convection_diffusion),
            Box::new(pressure_term),
        );
        PdeExpr::Binary(BinaryOp::Sub, Box::new(lhs), Box::new(PdeExpr::Const(0.0)))
    }
    let continuity = PdeExpr::Binary(
        BinaryOp::Sub,
        Box::new(PdeExpr::Call(OperatorId::Div, vec![velocity_tuple()])),
        Box::new(PdeExpr::Const(0.0)),
    );
    PdeModel::new(
        "navier_stokes",
        3,
        vec![
            scalar_field(0, "Ux"),
            scalar_field(1, "Uy"),
            scalar_field(2, "Uz"),
            scalar_field(3, "P"),
        ],
        vec![VectorDecl {
            id: VectorId::new(0),
            name: "U".to_owned(),
            components: vec![FieldId::new(0), FieldId::new(1), FieldId::new(2)],
        }],
        vec![scalar_param(0, "nu")],
        vec![
            Equation::new(continuity),
            Equation::new(momentum_residual(0, 0)),
            Equation::new(momentum_residual(1, 1)),
            Equation::new(momentum_residual(2, 2)),
        ],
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

macro_rules! boundary_block {
    ($region:literal, $kind:literal, $field:literal, $value:literal) => {
        concat!(
            "[boundaries.",
            $region,
            "]\nkind = \"",
            $kind,
            "\"\n\n[boundaries.",
            $region,
            ".values]\n",
            $field,
            " = ",
            $value,
            "\n\n"
        )
    };
}

/// Standard left/right Dirichlet plus catch-all Neumann boundaries.
pub const STANDARD_BOUNDARIES: &str = concat!(
    boundary_block!("left", "dirichlet", "U", "1.0"),
    boundary_block!("right", "dirichlet", "U", "0.0"),
    boundary_block!("other", "neumann", "U", "0.0"),
);

/// Explicit boundary conditions for all six cube regions.
pub const SIX_REGIONS_BOUNDARIES: &str = concat!(
    boundary_block!("left", "dirichlet", "U", "1.0"),
    boundary_block!("right", "dirichlet", "U", "0.0"),
    boundary_block!("bottom", "neumann", "U", "0.0"),
    boundary_block!("top", "neumann", "U", "0.0"),
    boundary_block!("back", "neumann", "U", "0.0"),
    boundary_block!("front", "neumann", "U", "0.0"),
);

/// Default PCG solver block with tolerance 1e-12 and 1000 iterations.
pub const DEFAULT_SOLVER_BLOCK: &str = r#"[solver.scalar]
method = "pcg"
tolerance = 1e-12
max_iterations = 1000
relaxation = 1.0"#;

/// Bicgstab solver block used by advection-diffusion cases.
pub const BICGSTAB_SOLVER_BLOCK: &str = r#"[solver.scalar]
method = "bicgstab"
tolerance = 1e-12
max_iterations = 1000
relaxation = 1.0"#;

/// Standard boundaries for the advection-diffusion duct case.
pub const ADVECTION_BOUNDARIES: &str = concat!(
    boundary_block!("left", "dirichlet", "T", "0.0"),
    boundary_block!("right", "dirichlet", "T", "1.0"),
    boundary_block!("other", "neumann", "T", "0.0"),
);

/// Advection boundaries with flow from left (value 1) to right.
pub const UNIFORM_FLOW_BOUNDARIES: &str = concat!(
    boundary_block!("left", "dirichlet", "T", "1.0"),
    boundary_block!("right", "neumann", "T", "0.0"),
    boundary_block!("other", "neumann", "T", "0.0"),
);

/// Advection boundaries with flow from right (value 1) to left.
pub const REVERSED_BOUNDARIES: &str = concat!(
    boundary_block!("right", "dirichlet", "T", "1.0"),
    boundary_block!("left", "neumann", "T", "0.0"),
    boundary_block!("other", "neumann", "T", "0.0"),
);

/// Build a CaseConfig TOML document without duplicating section templates.
pub fn case_config_text(
    mesh_path: &str,
    boundaries: &str,
    solver_block: &str,
    output_vtk: &str,
) -> String {
    format!(
        r#"
schema_version = 2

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

/// Build an advection-diffusion CaseConfig TOML document.
pub fn advection_case_text(
    velocity: Option<[f64; 3]>,
    boundaries: &str,
    output_vtk: &str,
) -> String {
    let flow = match velocity {
        Some(velocity) => format!("[flow]\nvelocity = {velocity:?}\n\n"),
        None => String::new(),
    };
    format!(
        r#"
schema_version = 2

[mesh]
path = "cube.toml"

{flow}{boundaries}

{BICGSTAB_SOLVER_BLOCK}

[output]
vtk = "{output_vtk}"
"#
    )
}

/// Standard advection-diffusion case config; optionally omit the flow section.
pub fn advection_case(with_flow: bool) -> CaseConfig {
    let velocity = if with_flow {
        Some([1.0, 0.0, 0.0])
    } else {
        None
    };
    parse_case_config(&advection_case_text(
        velocity,
        ADVECTION_BOUNDARIES,
        "out.vtk",
    ))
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

/// Unit-box mesh with the given cell counts.
pub fn hex_box_mesh(cells: [u32; 3]) -> MeshData {
    let params = HexParams {
        origin: [0.0; 3],
        lengths: [1.0; 3],
        cells,
    };
    generate_hex_box(&params).expect("box mesh generation")
}

/// Validate topology and build geometry for a mesh.
pub fn validated_geometry(mesh: MeshData) -> ValidatedGeometry {
    let topology = MeshTopologyValidator::validate(mesh).expect("valid topology");
    MeshGeometryBuilder::build(topology).expect("valid geometry")
}

/// Validated geometry for a unit box meshed with the given cell counts.
pub fn box_geometry(cells: [u32; 3]) -> ValidatedGeometry {
    validated_geometry(hex_box_mesh(cells))
}

/// Geometric data for one internal face.
pub struct InternalFaceGeometry {
    pub owner: usize,
    pub neighbour: usize,
    pub area_vector: [f64; 3],
    pub area: f64,
    pub distance: f64,
}

/// Compute reference geometric quantities for an internal face.
pub fn internal_face_geometry(geometry: &ValidatedGeometry, face: usize) -> InternalFaceGeometry {
    let mesh = &geometry.topology.mesh;
    let owner = mesh.owner[face] as usize;
    let neighbour = mesh.neighbour[face] as usize;
    let area_vector = geometry.face_area_vectors[face];
    let area = norm3(area_vector);
    let delta = subtract3(
        geometry.cell_centers[neighbour],
        geometry.cell_centers[owner],
    );
    InternalFaceGeometry {
        owner,
        neighbour,
        area_vector,
        area,
        distance: norm3(delta),
    }
}

/// Geometric data for one boundary face.
pub struct BoundaryFaceGeometry {
    pub owner: usize,
    pub area_vector: [f64; 3],
    pub area: f64,
    pub distance: f64,
}

/// Compute reference geometric quantities for a boundary face.
pub fn boundary_face_geometry(geometry: &ValidatedGeometry, face: usize) -> BoundaryFaceGeometry {
    let mesh = &geometry.topology.mesh;
    let owner = mesh.owner[face] as usize;
    let area_vector = geometry.face_area_vectors[face];
    let delta = subtract3(geometry.face_centers[face], geometry.cell_centers[owner]);
    BoundaryFaceGeometry {
        owner,
        area_vector,
        area: norm3(area_vector),
        distance: norm3(delta),
    }
}

/// Resolve a model and case against an n x n x n unit cube.
pub fn resolve_cube(model: PdeModel, case: CaseConfig, n: u32) -> ResolvedProblem {
    resolve_problem(model, case, cube_geometry(n)).expect("binding must succeed")
}

/// Standard Laplace problem resolved on an n x n x n cube.
pub fn resolved_laplace(n: u32) -> ResolvedProblem {
    resolve_cube(laplace_model(), laplace_case(), n)
}

/// 2x2 matrix pattern with both off-diagonal slots but no diagonal slots.
pub fn offdiag_only_matrix() -> BlockCsrMatrix {
    let pattern = BlockCsrPattern::new(2, vec![0, 1, 2], vec![1, 0]).expect("offdiag pattern");
    BlockCsrMatrix::with_values(pattern, vec![1.0, 1.0]).expect("matrix")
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

/// Create a unique temporary directory for integration tests.
pub fn unique_temp_dir(prefix: &str, tag: &str) -> PathBuf {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("{prefix}-{tag}-{}-{unique}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Write a unit-box mesh and case.toml into dir, returning the case path.
pub fn write_hex_case(dir: &Path, cells: [u32; 3], case_text: &str) -> PathBuf {
    let mesh = generate_hex_box(&HexParams {
        origin: [0.0; 3],
        lengths: [1.0; 3],
        cells,
    })
    .expect("mesh generation");
    write_mesh_toml_file(dir.join("cube.toml"), &mesh).expect("write mesh");
    let case_path = dir.join("case.toml");
    fs::write(&case_path, case_text).expect("write case");
    case_path
}

/// Run a CLI binary with a case path and return stdout after asserting success.
pub fn run_cli_with_case(bin: &str, case_path: &Path) -> String {
    let output = std::process::Command::new(bin)
        .arg(case_path)
        .output()
        .expect("run binary");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// Assert that a CLI binary rejects missing and extra arguments with usage.
pub fn assert_cli_usage_errors(bin: &str, case_path: &Path) {
    let missing = std::process::Command::new(bin)
        .output()
        .expect("run binary");
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr)
        .to_lowercase()
        .contains("usage"));

    let extra = std::process::Command::new(bin)
        .args([case_path, case_path])
        .output()
        .expect("run binary");
    assert!(!extra.status.success());
    assert!(String::from_utf8_lossy(&extra.stderr)
        .to_lowercase()
        .contains("usage"));
}

/// Default settings for S10 SIMPLE tests.
pub fn simple_settings() -> SimpleSettings {
    SimpleSettings {
        density: 1.0,
        viscosity: 0.1,
        velocity_relaxation: 0.7,
        pressure_relaxation: 0.3,
        momentum_tolerance: 1e-4,
        continuity_tolerance: 1e-6,
        continuity_absolute_tolerance: 1e-10,
        max_iterations: 200,
        pressure_reference: Some(PressureReference {
            cell: 0,
            value: 0.0,
        }),
        momentum_solver: SolverConfig {
            method: SolverMethod::Bicgstab,
            tolerance: 1e-12,
            max_iterations: 2000,
        },
        pressure_solver: SolverConfig {
            method: SolverMethod::Pcg,
            tolerance: 1e-12,
            max_iterations: 2000,
        },
    }
}

/// Uniform velocity Dirichlet boundaries for all six cube patches.
pub fn uniform_flow_boundaries(velocity: [f64; 3]) -> BTreeMap<String, FlowPatchBoundary> {
    ["left", "right", "bottom", "top", "back", "front"]
        .into_iter()
        .map(|name| {
            (
                name.to_owned(),
                FlowPatchBoundary::velocity_dirichlet(velocity),
            )
        })
        .collect()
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
