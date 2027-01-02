use pde_dsl::advection_diffusion;

#[test]
fn advection_diffusion_model_shape() {
    let model = advection_diffusion();
    assert_eq!(model, test_support::advection_model());
    assert_eq!(model.name, "advection_diffusion");
    assert_eq!(model.dimension, 3);
    assert_eq!(model.fields.len(), 4);
    assert_eq!(model.vectors.len(), 1);
    assert_eq!(model.vectors[0].name, "U");
    assert_eq!(model.vectors[0].components.len(), 3);
    assert_eq!(model.equations.len(), 1);
    assert!(model.dump().contains("div(T#0, U#0)"));
}
