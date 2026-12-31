use pde_dsl::laplace3d;
use pde_model::{BinaryOp, Equation, FieldDecl, FieldId, FieldKind, OperatorId, PdeExpr, PdeModel};

fn expected_laplace3d() -> PdeModel {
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

#[test]
fn pde_macro_expands_laplace3d_to_expected_model() {
    assert_eq!(laplace3d(), expected_laplace3d());
}
