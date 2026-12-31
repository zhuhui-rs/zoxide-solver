use std::collections::BTreeMap;

use linalg::{BlockCsrMatrix, BlockCsrPattern};
use mesh_gen::{generate_hex_box, HexParams};
use pde_model::FieldId;
use solver::case_config::{SolverConfig, SolverMethod};
use solver::context::{ContextError, Field, SolverContext, Workspace};
use solver::mesh::{MeshGeometryBuilder, MeshTopologyValidator, ValidatedGeometry};

fn cube_geometry(n: u32) -> ValidatedGeometry {
    let mesh = generate_hex_box(&HexParams::cube(n)).expect("mesh generation");
    let topology = MeshTopologyValidator::validate(mesh).expect("valid topology");
    MeshGeometryBuilder::build(topology).expect("valid geometry")
}

fn config() -> SolverConfig {
    SolverConfig {
        method: SolverMethod::Pcg,
        tolerance: 1e-12,
        max_iterations: 100,
    }
}

fn single_cell_matrix() -> BlockCsrMatrix {
    let pattern = BlockCsrPattern::from_symmetric_edges(1, &[]).expect("pattern");
    BlockCsrMatrix::with_values(pattern, vec![4.0]).expect("matrix")
}

#[test]
fn context_owns_fields_matrix_workspace_and_solves_steady_system() {
    let geometry = cube_geometry(1);
    let mut context = SolverContext::new(geometry);
    assert_eq!(context.n_cells(), 1);
    assert_eq!(context.workspace.n_cells(), 1);
    assert_eq!(context.workspace.residual.len(), 1);
    assert_eq!(context.workspace.preconditioned.len(), 1);
    assert_eq!(context.workspace.direction.len(), 1);
    assert_eq!(context.workspace.matrix_vector.len(), 1);
    assert_eq!(context.workspace.scratch.len(), 1);
    assert!(context.field(FieldId::new(0)).is_none());

    let field = Field {
        id: FieldId::new(0),
        name: "U".to_owned(),
        values: vec![0.0],
    };
    context.set_field(field.clone()).expect("valid field");
    assert_eq!(context.field(FieldId::new(0)), Some(&field));
    context
        .field_mut(FieldId::new(0))
        .expect("field exists")
        .values[0] = 3.0;
    assert_eq!(context.field(FieldId::new(0)).unwrap().values[0], 3.0);

    context
        .set_linear_system(single_cell_matrix(), vec![2.0], config())
        .expect("valid linear system");
    let result = context.solve_steady().expect("solve must succeed");
    assert!(result.converged);
    assert!((result.values[0] - 0.5).abs() < 1e-12);
}

#[test]
fn context_rejects_invalid_field_and_linear_system_shapes() {
    let mut context = SolverContext::new(cube_geometry(1));
    let err = context
        .set_field(Field {
            id: FieldId::new(0),
            name: "U".to_owned(),
            values: vec![0.0, 1.0],
        })
        .expect_err("wrong field length must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("field"),
        "message: {}",
        err.message()
    );
    assert!(format!("{err}").contains(err.message()));

    let two_cell_pattern = BlockCsrPattern::from_symmetric_edges(2, &[]).expect("two-row pattern");
    let two_cell_matrix = BlockCsrMatrix::from_pattern(two_cell_pattern);
    let err = context
        .set_linear_system(two_cell_matrix, vec![2.0], config())
        .expect_err("wrong matrix rows must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("matrix"),
        "message: {}",
        err.message()
    );

    let err = context
        .set_linear_system(single_cell_matrix(), vec![1.0, 2.0], config())
        .expect_err("wrong rhs length must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("rhs"),
        "message: {}",
        err.message()
    );
}

#[test]
fn context_reports_missing_linear_system_or_solver_config() {
    let mut context = SolverContext::new(cube_geometry(1));
    let err = context
        .solve_steady()
        .expect_err("missing system must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("linear system"),
        "message: {}",
        err.message()
    );

    context.matrix = Some(single_cell_matrix());
    context.rhs = vec![2.0];
    let err = context
        .solve_steady()
        .expect_err("missing solver config must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("solver"),
        "message: {}",
        err.message()
    );
}

#[test]
fn context_types_expose_expected_traits_and_error_api() {
    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<ContextError>();

    let workspace = Workspace::for_cells(2);
    assert_eq!(workspace.n_cells(), 2);
    let cloned = workspace.clone();
    assert_eq!(cloned, workspace);

    let fields: BTreeMap<FieldId, Field> = BTreeMap::new();
    assert!(fields.is_empty());
}
