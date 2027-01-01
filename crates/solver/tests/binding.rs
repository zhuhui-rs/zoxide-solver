use std::path::Path;

use mesh_core::MeshData;
use mesh_gen::{generate_hex_box, HexParams};
use pde_model::{FieldDecl, FieldId, FieldKind, PdeModel};
use solver::binding::{resolve_problem, BindingError, RegionBinding, RegionMatch, ResolvedProblem};
use solver::case_config::{parse_case_config_str, BoundaryKind, CaseConfig};
use solver::mesh::{MeshGeometryBuilder, MeshTopologyValidator, ValidatedGeometry};

fn laplace_model() -> PdeModel {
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
        vec![],
    )
}

fn cube_geometry(n: u32) -> ValidatedGeometry {
    let mesh: MeshData =
        generate_hex_box(&HexParams::cube(n)).expect("cube mesh generation must succeed");
    let topology = MeshTopologyValidator::validate(mesh).expect("topology must be valid");
    MeshGeometryBuilder::build(topology).expect("geometry must be valid")
}

fn config_with(boundaries: &str) -> CaseConfig {
    let text = format!(
        r#"
schema_version = 1

[mesh]
path = "mesh.toml"

{boundaries}

[solver]
method = "pcg"
tolerance = 1e-12
max_iterations = 100

[output]
vtk = "out.vtk"
"#
    );
    parse_case_config_str(&text, Path::new("case")).expect("case config must parse")
}

const LEFT_AND_OTHER: &str = r#"
[boundaries.left]
field = "U"
kind = "dirichlet"
value = 1.0

[boundaries.other]
field = "U"
kind = "neumann"
value = 0.0
"#;

fn expect_binding_error(
    model: PdeModel,
    config: CaseConfig,
    geometry: ValidatedGeometry,
    needle: &str,
) -> BindingError {
    let err = resolve_problem(model, config, geometry).expect_err("binding must fail");
    let message = err.message().to_ascii_lowercase();
    let needle = needle.to_ascii_lowercase();
    assert!(message.contains(&needle), "message: {}", err.message());
    assert!(format!("{err}").contains(err.message()));
    err
}

#[test]
fn binds_named_region_and_matches_remaining_regions_with_other() {
    let model = laplace_model();
    let config = config_with(LEFT_AND_OTHER);
    let geometry = cube_geometry(1);
    let expected_volume = geometry.total_volume;

    let resolved: ResolvedProblem = resolve_problem(model.clone(), config, geometry)
        .expect("valid model and config must resolve");
    assert_eq!(resolved.model, model);
    assert_eq!(resolved.geometry.total_volume, expected_volume);
    assert_eq!(resolved.region_bindings.len(), 6);

    let regions: Vec<&str> = resolved
        .region_bindings
        .iter()
        .map(|binding| binding.region.as_str())
        .collect();
    assert_eq!(
        regions,
        vec!["left", "right", "bottom", "top", "back", "front"]
    );

    let left = &resolved.region_bindings[0];
    assert_eq!(
        left,
        &RegionBinding {
            region: "left".to_owned(),
            field: FieldId::new(0),
            field_name: "U".to_owned(),
            kind: BoundaryKind::Dirichlet,
            value: 1.0,
            matched_by: RegionMatch::Named,
        }
    );
    for binding in &resolved.region_bindings[1..] {
        assert_eq!(binding.field, FieldId::new(0));
        assert_eq!(binding.field_name, "U");
        assert_eq!(binding.kind, BoundaryKind::Neumann);
        assert_eq!(binding.value, 0.0);
        assert_eq!(binding.matched_by, RegionMatch::Other);
    }
}

#[test]
fn named_regions_override_other_catch_all() {
    let config = config_with(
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
    );
    let resolved = resolve_problem(laplace_model(), config, cube_geometry(1))
        .expect("valid config must resolve");
    assert_eq!(resolved.region_bindings[0].matched_by, RegionMatch::Named);
    assert_eq!(resolved.region_bindings[0].value, 1.0);
    assert_eq!(resolved.region_bindings[1].matched_by, RegionMatch::Named);
    assert_eq!(resolved.region_bindings[1].value, 0.0);
    for binding in &resolved.region_bindings[2..] {
        assert_eq!(binding.matched_by, RegionMatch::Other);
    }
}

#[test]
fn resolves_when_every_mesh_region_has_a_named_condition() {
    let config = config_with(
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
    let resolved = resolve_problem(laplace_model(), config, cube_geometry(1))
        .expect("all named regions must resolve");
    assert!(resolved
        .region_bindings
        .iter()
        .all(|binding| binding.matched_by == RegionMatch::Named));
}

#[test]
fn binds_other_catch_all_when_no_named_regions_are_given() {
    let config = config_with(
        r#"
[boundaries.other]
field = "U"
kind = "neumann"
value = 0.0
"#,
    );
    let resolved = resolve_problem(laplace_model(), config, cube_geometry(1))
        .expect("other catch-all must resolve all regions");
    assert_eq!(resolved.region_bindings.len(), 6);
    assert!(resolved
        .region_bindings
        .iter()
        .all(|binding| binding.matched_by == RegionMatch::Other));
}

#[test]
fn resolves_field_ids_by_name() {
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
        vec![],
    );
    let config = config_with(
        r#"
[boundaries.left]
field = "T"
kind = "dirichlet"
value = 2.5

[boundaries.other]
field = "U"
kind = "neumann"
value = 0.0
"#,
    );
    let resolved = resolve_problem(model, config, cube_geometry(1))
        .expect("boundary field lookup must resolve by name");
    assert_eq!(resolved.region_bindings[0].field, FieldId::new(1));
    assert_eq!(resolved.region_bindings[0].field_name, "T");
    assert_eq!(resolved.region_bindings[0].value, 2.5);
    assert_eq!(resolved.region_bindings[1].field, FieldId::new(0));
}

#[test]
fn rejects_missing_boundary_condition_for_mesh_region() {
    let config = config_with(
        r#"
[boundaries.left]
field = "U"
kind = "dirichlet"
value = 1.0
"#,
    );
    let err = expect_binding_error(laplace_model(), config, cube_geometry(1), "missing");
    assert!(
        err.message().contains("right"),
        "message: {}",
        err.message()
    );
}

#[test]
fn rejects_named_boundary_condition_for_unknown_mesh_region() {
    let config = config_with(
        r#"
[boundaries.left]
field = "U"
kind = "dirichlet"
value = 1.0

[boundaries.topp]
field = "U"
kind = "neumann"
value = 0.0
"#,
    );
    let err = expect_binding_error(laplace_model(), config, cube_geometry(1), "unknown");
    assert!(err.message().contains("topp"), "message: {}", err.message());
}

#[test]
fn rejects_boundary_condition_with_undeclared_field() {
    let config = config_with(
        r#"
[boundaries.left]
field = "V"
kind = "dirichlet"
value = 1.0

[boundaries.other]
field = "U"
kind = "neumann"
value = 0.0
"#,
    );
    let err = expect_binding_error(laplace_model(), config, cube_geometry(1), "undeclared");
    assert!(err.message().contains('V'), "message: {}", err.message());
}

#[test]
fn rejects_unused_other_condition_with_undeclared_field() {
    let config = config_with(
        r#"
[boundaries.left]
field = "U"
kind = "dirichlet"
value = 1.0

[boundaries.other]
field = "missing"
kind = "neumann"
value = 0.0
"#,
    );
    let err = expect_binding_error(laplace_model(), config, cube_geometry(1), "undeclared");
    assert!(
        err.message().contains("missing"),
        "message: {}",
        err.message()
    );
}

#[test]
fn binding_error_exposes_message_display_and_std_error() {
    let config = config_with(
        r#"
[boundaries.left]
field = "U"
kind = "dirichlet"
value = 1.0
"#,
    );
    let err = resolve_problem(laplace_model(), config, cube_geometry(1))
        .expect_err("binding error expected");
    assert!(!err.message().is_empty());

    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<BindingError>();
}
