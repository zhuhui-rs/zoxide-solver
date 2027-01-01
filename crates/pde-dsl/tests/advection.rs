use pde_dsl::advection_diffusion;
use pde_model::{BinaryOp, OperatorId, PdeExpr};

#[test]
fn advection_diffusion_model_shape() {
    let model = advection_diffusion();
    assert_eq!(model.name, "advection_diffusion");
    assert_eq!(model.dimension, 3);
    assert_eq!(model.fields.len(), 4);
    assert_eq!(model.vectors.len(), 1);
    assert_eq!(model.vectors[0].name, "U");
    assert_eq!(model.vectors[0].components.len(), 3);
    assert_eq!(model.equations.len(), 1);

    let expected = PdeExpr::Binary(
        BinaryOp::Sub,
        Box::new(PdeExpr::Binary(
            BinaryOp::Sub,
            Box::new(PdeExpr::Call(
                OperatorId::Div,
                vec![
                    PdeExpr::FieldRef(model.fields[0].id),
                    PdeExpr::VectorRef(model.vectors[0].id),
                ],
            )),
            Box::new(PdeExpr::Binary(
                BinaryOp::Mul,
                Box::new(PdeExpr::Const(0.1)),
                Box::new(PdeExpr::Call(
                    OperatorId::Laplacian,
                    vec![PdeExpr::FieldRef(model.fields[0].id)],
                )),
            )),
        )),
        Box::new(PdeExpr::Const(0.0)),
    );
    assert_eq!(model.equations[0].residual, expected);
    assert!(model.dump().contains("div(T#0, U#0)"));
}
