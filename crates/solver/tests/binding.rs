use pde_model::{FieldDecl, FieldId, FieldKind, PdeModel};
use solver::binding::{resolve_problem, BindingError, RegionBinding, RegionMatch, ResolvedProblem};
use solver::case_config::{BoundaryKind, CaseConfig};
use solver::mesh::ValidatedGeometry;

const SCALAR_SOLVER: &str =
    "[solver.scalar]\nmethod = \"pcg\"\ntolerance = 1e-12\nmax_iterations = 100\nrelaxation = 1.0";

fn block(region: &str, kind: &str, field: &str, value: f64) -> String {
    format!(
        "[boundaries.{region}]\nkind = \"{kind}\"\n\n[boundaries.{region}.values]\n{field} = {value:?}\n\n"
    )
}

fn config_with(boundaries: &str) -> CaseConfig {
    test_support::parse_case_config(&test_support::case_config_text(
        "mesh.toml",
        boundaries,
        SCALAR_SOLVER,
        "out.vtk",
    ))
}

fn expect_binding_error(
    model: PdeModel,
    config: CaseConfig,
    geometry: ValidatedGeometry,
    needle: &str,
) -> BindingError {
    let err = resolve_problem(model, config, geometry).expect_err("binding must fail");
    test_support::assert_error_contains!(err, needle)
}

#[test]
fn binds_named_region_and_matches_remaining_regions_with_other() {
    let boundaries = format!(
        "{}{}",
        block("left", "dirichlet", "U", 1.0),
        block("other", "neumann", "U", 0.0)
    );
    let model = test_support::laplace_model();
    let config = config_with(&boundaries);
    let geometry = test_support::cube_geometry(1);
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
    let boundaries = format!(
        "{}{}{}",
        block("left", "dirichlet", "U", 1.0),
        block("right", "dirichlet", "U", 0.0),
        block("other", "neumann", "U", 0.0)
    );
    let config = config_with(&boundaries);
    let resolved = resolve_problem(
        test_support::laplace_model(),
        config,
        test_support::cube_geometry(1),
    )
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
    let config = config_with(test_support::SIX_REGIONS_BOUNDARIES);
    let resolved = resolve_problem(
        test_support::laplace_model(),
        config,
        test_support::cube_geometry(1),
    )
    .expect("all named regions must resolve");
    assert!(resolved
        .region_bindings
        .iter()
        .all(|binding| binding.matched_by == RegionMatch::Named));
}

#[test]
fn binds_other_catch_all_when_no_named_regions_are_given() {
    let config = config_with(&block("other", "neumann", "U", 0.0));
    let resolved = resolve_problem(
        test_support::laplace_model(),
        config,
        test_support::cube_geometry(1),
    )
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
    let boundaries = format!(
        "{}{}",
        block("left", "dirichlet", "T", 2.5),
        block("other", "neumann", "U", 0.0)
    );
    let config = config_with(&boundaries);
    let resolved = resolve_problem(model, config, test_support::cube_geometry(1))
        .expect("boundary field lookup must resolve by name");
    assert_eq!(resolved.region_bindings[0].field, FieldId::new(1));
    assert_eq!(resolved.region_bindings[0].field_name, "T");
    assert_eq!(resolved.region_bindings[0].value, 2.5);
    assert_eq!(resolved.region_bindings[1].field, FieldId::new(0));
}

#[test]
fn binds_multiple_field_values_on_one_region() {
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
    let boundaries = r#"[boundaries.left]
kind = "dirichlet"

[boundaries.left.values]
T = 2.0
U = 1.0

[boundaries.other]
kind = "neumann"

[boundaries.other.values]
U = 0.0
"#;
    let resolved = resolve_problem(
        model,
        config_with(boundaries),
        test_support::cube_geometry(1),
    )
    .expect("multi-value region must resolve");
    let left: Vec<&RegionBinding> = resolved
        .region_bindings
        .iter()
        .filter(|binding| binding.region == "left")
        .collect();
    assert_eq!(left.len(), 2);
    assert_eq!(left[0].field_name, "T");
    assert_eq!(left[0].value, 2.0);
    assert_eq!(left[1].field_name, "U");
    assert_eq!(left[1].value, 1.0);
}

#[test]
fn rejects_missing_boundary_condition_for_mesh_region() {
    let config = config_with(&block("left", "dirichlet", "U", 1.0));
    let err = expect_binding_error(
        test_support::laplace_model(),
        config,
        test_support::cube_geometry(1),
        "missing",
    );
    assert!(
        err.message().contains("right"),
        "message: {}",
        err.message()
    );
}

#[test]
fn rejects_named_boundary_condition_for_unknown_mesh_region() {
    let boundaries = format!(
        "{}{}",
        block("left", "dirichlet", "U", 1.0),
        block("topp", "neumann", "U", 0.0)
    );
    let err = expect_binding_error(
        test_support::laplace_model(),
        config_with(&boundaries),
        test_support::cube_geometry(1),
        "unknown",
    );
    assert!(err.message().contains("topp"), "message: {}", err.message());
}

#[test]
fn rejects_boundary_condition_with_undeclared_field() {
    let boundaries = format!(
        "{}{}",
        block("left", "dirichlet", "V", 1.0),
        block("other", "neumann", "U", 0.0)
    );
    let err = expect_binding_error(
        test_support::laplace_model(),
        config_with(&boundaries),
        test_support::cube_geometry(1),
        "undeclared",
    );
    assert!(err.message().contains('V'), "message: {}", err.message());
}

#[test]
fn rejects_unused_other_condition_with_undeclared_field() {
    let boundaries = format!(
        "{}{}",
        block("left", "dirichlet", "U", 1.0),
        block("other", "neumann", "missing", 0.0)
    );
    let err = expect_binding_error(
        test_support::laplace_model(),
        config_with(&boundaries),
        test_support::cube_geometry(1),
        "undeclared",
    );
    assert!(
        err.message().contains("missing"),
        "message: {}",
        err.message()
    );
}

#[test]
fn binding_error_exposes_message_display_and_std_error() {
    let config = config_with(&block("left", "dirichlet", "U", 1.0));
    let err = resolve_problem(
        test_support::laplace_model(),
        config,
        test_support::cube_geometry(1),
    )
    .expect_err("binding error expected");
    assert!(!err.message().is_empty());

    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<BindingError>();
}
