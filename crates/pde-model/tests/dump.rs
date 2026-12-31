use pde_model::{
    BinaryOp, Equation, FieldDecl, FieldId, FieldKind, OperatorId, ParamId, ParameterDecl, PdeExpr,
    PdeModel, ScalarType, UnaryOp,
};

fn laplace_model() -> PdeModel {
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
fn dumps_laplace_model_in_stable_equation_view_format() {
    let expected = concat!(
        "name: laplace3d\n",
        "dimension: 3\n",
        "schema_version: 2\n",
        "fields:\n",
        "  #0 U: Scalar\n",
        "vectors:\n",
        "  (none)\n",
        "parameters:\n",
        "  (none)\n",
        "equations:\n",
        "  [0] residual = (laplacian(U#0) - 0.0)\n",
    );
    assert_eq!(laplace_model().dump(), expected);
}

#[test]
fn dumps_empty_model_sections() {
    let model = PdeModel::new("empty", 3, vec![], vec![], vec![], vec![]);
    let expected = concat!(
        "name: empty\n",
        "dimension: 3\n",
        "schema_version: 2\n",
        "fields:\n",
        "  (none)\n",
        "vectors:\n",
        "  (none)\n",
        "parameters:\n",
        "  (none)\n",
        "equations:\n",
        "  (none)\n",
    );
    assert_eq!(model.dump(), expected);
}

#[test]
fn dumps_parameters_and_every_expression_variant() {
    let residual = PdeExpr::Unary(
        UnaryOp::Neg,
        Box::new(PdeExpr::Binary(
            BinaryOp::Add,
            Box::new(PdeExpr::Binary(
                BinaryOp::Sub,
                Box::new(PdeExpr::Const(2.5)),
                Box::new(PdeExpr::ParamRef(ParamId::new(0))),
            )),
            Box::new(PdeExpr::Binary(
                BinaryOp::Mul,
                Box::new(PdeExpr::FieldRef(FieldId::new(0))),
                Box::new(PdeExpr::Binary(
                    BinaryOp::Div,
                    Box::new(PdeExpr::FieldRef(FieldId::new(99))),
                    Box::new(PdeExpr::ParamRef(ParamId::new(99))),
                )),
            )),
        )),
    );
    let model = PdeModel::new(
        "all_variants",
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
        vec![Equation::new(residual)],
    );

    let dump = model.dump();
    assert!(dump.contains("  #0 c: f64\n"), "dump: {dump}");
    assert!(
        dump.contains(
            "  [0] residual = -((2.5 - c#0) + (U#0 * (<undeclared>#99 / <undeclared>#99)))\n"
        ),
        "dump: {dump}"
    );
}

#[test]
fn dump_multiple_equations_and_call_arguments() {
    let model = PdeModel::new(
        "multi",
        3,
        vec![],
        vec![],
        vec![],
        vec![
            Equation::new(PdeExpr::Call(
                OperatorId::Laplacian,
                vec![PdeExpr::Const(1.0), PdeExpr::FieldRef(FieldId::new(3))],
            )),
            Equation::new(PdeExpr::Const(7.0)),
        ],
    );
    let dump = model.dump();
    assert!(
        dump.contains("laplacian(1.0, <undeclared>#3)"),
        "dump: {dump}"
    );
    assert!(dump.contains("  [1] residual = 7.0\n"), "dump: {dump}");
}
