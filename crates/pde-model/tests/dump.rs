use pde_model::{BinaryOp, Equation, FieldId, OperatorId, ParamId, PdeExpr, PdeModel};

#[test]
fn dumps_laplace_model_in_stable_equation_view_format() {
    let expected = concat!(
        "name: laplace3d\n",
        "dimension: 3\n",
        "schema_version: 3\n",
        "fields:\n",
        "  #0 U: Scalar\n",
        "vectors:\n",
        "  (none)\n",
        "parameters:\n",
        "  (none)\n",
        "equations:\n",
        "  [0] residual = (laplacian(U#0) - 0.0)\n",
    );
    assert_eq!(test_support::laplace_model().dump(), expected);
}

#[test]
fn dumps_empty_model_sections() {
    let model = PdeModel::new("empty", 3, vec![], vec![], vec![], vec![]);
    let expected = concat!(
        "name: empty\n",
        "dimension: 3\n",
        "schema_version: 3\n",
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
    let residual = test_support::neg_expr(test_support::binary_expr(
        BinaryOp::Add,
        test_support::binary_expr(
            BinaryOp::Sub,
            PdeExpr::Const(2.5),
            PdeExpr::ParamRef(ParamId::new(0)),
        ),
        test_support::binary_expr(
            BinaryOp::Mul,
            PdeExpr::FieldRef(FieldId::new(0)),
            test_support::binary_expr(
                BinaryOp::Div,
                PdeExpr::FieldRef(FieldId::new(99)),
                PdeExpr::ParamRef(ParamId::new(99)),
            ),
        ),
    ));
    let model = test_support::model_with_parts("all_variants", residual);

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

#[test]
fn dumps_field_tuple_and_grad_component_expressions() {
    let model = PdeModel::new(
        "ns_vocab",
        3,
        vec![
            test_support::scalar_field(0, "Ux"),
            test_support::scalar_field(1, "Uy"),
            test_support::scalar_field(2, "Uz"),
            test_support::scalar_field(3, "P"),
        ],
        vec![],
        vec![],
        vec![
            Equation::new(PdeExpr::Call(
                OperatorId::Div,
                vec![PdeExpr::FieldTuple(vec![
                    FieldId::new(0),
                    FieldId::new(1),
                    FieldId::new(2),
                ])],
            )),
            Equation::new(PdeExpr::Call(
                OperatorId::Grad,
                vec![PdeExpr::FieldRef(FieldId::new(3)), PdeExpr::Index(2)],
            )),
            Equation::new(PdeExpr::FieldTuple(vec![FieldId::new(0), FieldId::new(99)])),
        ],
    );
    let dump = model.dump();
    assert!(dump.contains("div((Ux#0, Uy#1, Uz#2))"), "dump: {dump}");
    assert!(dump.contains("grad(P#3, 2)"), "dump: {dump}");
    assert!(dump.contains("(Ux#0, <undeclared>#99)"), "dump: {dump}");
}
