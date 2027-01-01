use pde_model::{
    BinaryOp, Equation, FieldDecl, FieldId, FieldKind, OperatorId, ParamId, ParameterDecl, PdeExpr,
    PdeModel, ScalarType, UnaryOp, PDE_MODEL_SCHEMA_VERSION,
};

fn sample_model() -> PdeModel {
    PdeModel::new(
        "laplace3d",
        3,
        vec![FieldDecl {
            id: FieldId::new(0),
            name: "U".to_owned(),
            kind: FieldKind::Scalar,
        }],
        vec![],
        vec![ParameterDecl {
            id: ParamId::new(0),
            name: "c".to_owned(),
            ty: ScalarType::F64,
        }],
        vec![Equation::new(PdeExpr::Binary(
            BinaryOp::Sub,
            Box::new(PdeExpr::Call(
                OperatorId::Laplacian,
                vec![PdeExpr::FieldRef(FieldId::new(0))],
            )),
            Box::new(PdeExpr::Const(0.0)),
        ))],
    )
}

#[test]
fn schema_version_constant_is_one() {
    assert_eq!(PDE_MODEL_SCHEMA_VERSION, 2);
}

#[test]
fn ids_expose_index_and_support_value_semantics() {
    let field = FieldId::new(7);
    let field_copy = field;
    assert_eq!(field, field_copy);
    assert_eq!(field.0, 7);
    assert_ne!(field, FieldId::new(8));

    let param = ParamId::new(3);
    assert_eq!(param.0, 3);
    assert_ne!(param, ParamId::new(4));
}

#[test]
fn pde_model_constructor_fills_schema_version_and_preserves_parts() {
    let model = sample_model();
    assert_eq!(model.name, "laplace3d");
    assert_eq!(model.dimension, 3);
    assert_eq!(model.schema_version, PDE_MODEL_SCHEMA_VERSION);
    assert_eq!(
        model.fields,
        vec![FieldDecl {
            id: FieldId::new(0),
            name: "U".to_owned(),
            kind: FieldKind::Scalar,
        }]
    );
    assert_eq!(
        model.parameters,
        vec![ParameterDecl {
            id: ParamId::new(0),
            name: "c".to_owned(),
            ty: ScalarType::F64,
        }]
    );
    assert_eq!(model.equations.len(), 1);
    assert_eq!(
        model.equations[0],
        Equation::new(PdeExpr::Binary(
            BinaryOp::Sub,
            Box::new(PdeExpr::Call(
                OperatorId::Laplacian,
                vec![PdeExpr::FieldRef(FieldId::new(0))],
            )),
            Box::new(PdeExpr::Const(0.0)),
        ))
    );
}

#[test]
fn constructors_accept_owned_and_borrowed_names() {
    let from_str = PdeModel::new("a", 3, vec![], vec![], vec![], vec![]);
    let from_string = PdeModel::new(String::from("a"), 3, vec![], vec![], vec![], vec![]);
    assert_eq!(from_str, from_string);
    assert_eq!(from_str.schema_version, 2);
}

#[test]
fn field_and_parameter_types_are_plain_data() {
    let kind = FieldKind::Scalar;
    assert_eq!(kind.clone(), FieldKind::Scalar);
    assert_eq!(format!("{kind:?}"), "Scalar");

    let ty = ScalarType::F64;
    assert_eq!(ty.clone(), ScalarType::F64);
    assert_eq!(format!("{ty:?}"), "F64");

    let field = FieldDecl {
        id: FieldId::new(0),
        name: "U".to_owned(),
        kind,
    };
    assert_eq!(field.clone(), field);
    let mut changed = field.clone();
    changed.name.push('2');
    assert_ne!(changed, field);

    let param = ParameterDecl {
        id: ParamId::new(1),
        name: "c".to_owned(),
        ty,
    };
    assert_eq!(param.clone(), param);
    let mut changed_param = param.clone();
    changed_param.id = ParamId::new(2);
    assert_ne!(changed_param, param);
}

#[test]
fn all_pde_expr_variants_are_constructible_and_comparable() {
    let leaf = PdeExpr::Const(1.5);
    let field = PdeExpr::FieldRef(FieldId::new(0));
    let param = PdeExpr::ParamRef(ParamId::new(0));
    let unary = PdeExpr::Unary(UnaryOp::Neg, Box::new(leaf.clone()));
    let add = PdeExpr::Binary(
        BinaryOp::Add,
        Box::new(field.clone()),
        Box::new(param.clone()),
    );
    let sub = PdeExpr::Binary(
        BinaryOp::Sub,
        Box::new(leaf.clone()),
        Box::new(field.clone()),
    );
    let mul = PdeExpr::Binary(
        BinaryOp::Mul,
        Box::new(field.clone()),
        Box::new(param.clone()),
    );
    let div = PdeExpr::Binary(
        BinaryOp::Div,
        Box::new(leaf.clone()),
        Box::new(field.clone()),
    );
    let call = PdeExpr::Call(OperatorId::Laplacian, vec![field.clone()]);
    let call_empty = PdeExpr::Call(OperatorId::Laplacian, vec![]);

    for expr in [
        &leaf,
        &field,
        &param,
        &unary,
        &add,
        &sub,
        &mul,
        &div,
        &call,
        &call_empty,
    ] {
        assert_eq!(expr.clone(), *expr);
        assert!(!format!("{expr:?}").is_empty());
    }
    assert_ne!(leaf, field);
    assert_ne!(add, sub);
    assert_ne!(unary, leaf);
    assert_eq!(OperatorId::Laplacian, OperatorId::Laplacian);
}

#[test]
fn equation_wraps_residual_and_derives_value_traits() {
    let residual = PdeExpr::Const(2.0);
    let equation = Equation::new(residual.clone());
    assert_eq!(equation.residual, residual);
    assert_eq!(equation.clone(), equation);
    assert_eq!(equation, Equation { residual });
    assert_ne!(equation, Equation::new(PdeExpr::Const(3.0)));
    assert!(format!("{equation:?}").contains("Equation"));
}

#[test]
fn model_is_unvalidated_plain_data() {
    // pde-model is a schema crate: arbitrary dimensions/empty collections are representable.
    let raw = PdeModel::new(
        "raw",
        2,
        vec![],
        vec![],
        vec![ParameterDecl {
            id: ParamId::new(99),
            name: "p".to_owned(),
            ty: ScalarType::F64,
        }],
        vec![],
    );
    assert_eq!(raw.dimension, 2);
    assert_eq!(raw.fields.len(), 0);
    assert_eq!(raw.equations.len(), 0);
    assert_eq!(raw.parameters.len(), 1);
    assert_eq!(raw.clone(), raw);
}
