use pde_dsl::navier_stokes;
use pde_model::{FieldId, PDE_MODEL_SCHEMA_VERSION};

#[test]
fn navier_stokes_model_shape_and_equations() {
    let model = navier_stokes();
    assert_eq!(model, test_support::navier_stokes_model());
    assert_eq!(model.name, "navier_stokes");
    assert_eq!(model.dimension, 3);
    assert_eq!(model.schema_version, PDE_MODEL_SCHEMA_VERSION);
    assert_eq!(
        model
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        vec!["Ux", "Uy", "Uz", "P"]
    );
    assert_eq!(model.vectors.len(), 1);
    assert_eq!(model.vectors[0].name, "U");
    assert_eq!(
        model.vectors[0].components,
        vec![FieldId::new(0), FieldId::new(1), FieldId::new(2)]
    );
    assert_eq!(model.parameters.len(), 1);
    assert_eq!(model.parameters[0].name, "nu");
    assert_eq!(model.equations.len(), 4);

    let dump = model.dump();
    assert!(
        dump.contains("[0] residual = (div((Ux#0, Uy#1, Uz#2)) - 0.0)\n"),
        "dump: {dump}"
    );
    assert!(
        dump.contains(
            "[1] residual = (((div(Ux#0, (Ux#0, Uy#1, Uz#2)) - laplacian(Ux#0)) + (grad(P#3, 0) / nu#0)) - 0.0)\n"
        ),
        "dump: {dump}"
    );
    assert!(dump.contains("(grad(P#3, 1) / nu#0)"), "dump: {dump}");
    assert!(dump.contains("(grad(P#3, 2) / nu#0)"), "dump: {dump}");
}
