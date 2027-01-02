use pde_front::{parse_pde_str, parse_pde_tokens, PdeError};
use pde_model::{BinaryOp, Equation, FieldId, OperatorId, ParamId, PdeExpr, VectorId};
use proc_macro2::TokenStream;

mod common;
use common::{expect_parse_error, model_text, named_model_text};

const LAPLACE: &str = r#"
name = "laplace3d";
dimension = 3;
fields {
    U: Scalar,
}
parameters {
}
equation {
    laplacian(U) = 0;
}
"#;

#[test]
fn parses_laplace3d_exact_model() {
    let model = parse_pde_str(LAPLACE).expect("valid laplace3d model");
    assert_eq!(model, test_support::laplace_model());
    assert_eq!(model.schema_version, 3);
}

#[test]
fn parse_pde_tokens_accepts_token_stream_and_matches_str_parser() {
    let tokens: TokenStream = LAPLACE.parse().expect("valid token stream");
    let from_tokens = parse_pde_tokens(tokens).expect("parse token stream");
    assert_eq!(from_tokens, test_support::laplace_model());
}

#[test]
fn parses_declared_parameters_with_sequential_ids() {
    let input = named_model_text(
        "param_model",
        "U: Scalar,",
        "c: f64, k: f64,",
        "laplacian(U) = 0;",
    );
    let model = parse_pde_str(&input).expect("valid model with parameters");
    assert_eq!(model.name, "param_model");
    assert_eq!(model.dimension, 3);
    assert_eq!(model.fields, vec![test_support::scalar_field(0, "U")]);
    assert_eq!(
        model.parameters,
        vec![
            test_support::scalar_param(0, "c"),
            test_support::scalar_param(1, "k"),
        ]
    );
    assert_eq!(
        model.equations,
        vec![Equation::new(test_support::laplace_residual(FieldId::new(
            0
        )))]
    );
}

#[test]
fn rejects_missing_required_sections() {
    expect_parse_error(
        "dimension = 3;\nfields { U: Scalar, }\nparameters { }\nequation { laplacian(U) = 0; }",
        "name",
    );
    expect_parse_error(
        "name = \"m\";\nfields { U: Scalar, }\nparameters { }\nequation { laplacian(U) = 0; }",
        "dimension",
    );
    expect_parse_error(
        "name = \"m\";\ndimension = 3;\nparameters { }\nequation { laplacian(U) = 0; }",
        "fields",
    );
    expect_parse_error(
        "name = \"m\";\ndimension = 3;\nfields { U: Scalar, }\nparameters { }",
        "equation",
    );
}

#[test]
fn rejects_unknown_top_level_item() {
    let input = format!(
        "{}bogus = 1;\n",
        model_text("U: Scalar,", "", "laplacian(U) = 0;")
    );
    let err = parse_pde_str(&input).expect_err("unknown item must fail");
    assert!(err.message().contains("bogus"));
    test_support::assert_error_contains!(err, "unknown");
}

#[test]
fn rejects_undeclared_field_in_equation() {
    let input = model_text("U: Scalar,", "", "laplacian(V) = 0;");
    let err = parse_pde_str(&input).expect_err("undeclared field must fail");
    assert!(err.message().contains('V'));
    test_support::assert_error_contains!(err, "undeclared");
}

#[test]
fn rejects_wrong_operator_arity() {
    for input in [
        model_text("U: Scalar,", "", "laplacian(U, U) = 0;"),
        model_text("U: Scalar,", "", "laplacian() = 0;"),
    ] {
        expect_parse_error(&input, "laplacian");
    }
}

#[test]
fn rejects_unsupported_field_and_parameter_types() {
    expect_parse_error(&model_text("U: Vector,", "", "laplacian(U) = 0;"), "scalar");
    expect_parse_error(
        &model_text("U: Scalar,", "c: i32,", "laplacian(U) = 0;"),
        "f64",
    );
}

#[test]
fn rejects_unsupported_operator_and_expression() {
    expect_parse_error(&model_text("U: Scalar,", "", "curl(U) = 0;"), "operator");
    expect_parse_error(
        &model_text("U: Scalar,", "", "laplacian(U) ^ 2 = 0;"),
        "unsupported",
    );
}

#[test]
fn rejects_invalid_syntax() {
    for input in [
        r#"name = ; dimension = 3; fields { U: Scalar, } parameters { } equation { laplacian(U) = 0; }"#,
        r#"name = "m"; dimension 3; fields { U: Scalar, } parameters { } equation { laplacian(U) = 0; }"#,
        r#"name = "m"; dimension = 3; fields { U: Scalar, } parameters { } equation { laplacian(U) 0; }"#,
    ] {
        let err = parse_pde_str(input).expect_err("invalid syntax must fail");
        assert!(!err.message().is_empty());
    }
}

#[test]
fn error_exposes_message_display_span_and_std_error() {
    let err = parse_pde_str("name = ;").expect_err("invalid syntax must fail");
    assert!(!err.message().is_empty());
    assert!(format!("{err}").contains(err.message()));
    let _span = err.span();

    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<PdeError>();
}

const ADVECTION: &str = include_str!("fixtures/advection.pde");

#[test]
fn parses_vectors_block_and_div_expression() {
    let model = parse_pde_str(ADVECTION).expect("valid advection model");
    assert_eq!(model, test_support::advection_model());
    assert_eq!(model.schema_version, 3);
}

#[test]
fn parses_precedence_parentheses_and_param_reference() {
    let model = parse_pde_str(
        r#"
name = "precedence";
dimension = 3;
fields {
    T: Scalar,
    Ux: Scalar,
}
vectors {
    U = (Ux, Ux, Ux),
}
parameters {
    gamma: f64,
}
equation {
    gamma * laplacian(T) - (T + Ux) / 2.0 = 0;
}
"#,
    )
    .expect("valid precedence model");
    let laplacian = PdeExpr::Call(
        OperatorId::Laplacian,
        vec![PdeExpr::FieldRef(FieldId::new(0))],
    );
    let scaled =
        test_support::binary_expr(BinaryOp::Mul, PdeExpr::ParamRef(ParamId::new(0)), laplacian);
    let sum = test_support::binary_expr(
        BinaryOp::Add,
        PdeExpr::FieldRef(FieldId::new(0)),
        PdeExpr::FieldRef(FieldId::new(1)),
    );
    let quotient = test_support::binary_expr(BinaryOp::Div, sum, PdeExpr::Const(2.0));
    let inner = test_support::binary_expr(BinaryOp::Sub, scaled, quotient);
    let expected = test_support::binary_expr(BinaryOp::Sub, inner, PdeExpr::Const(0.0));
    assert_eq!(model.equations, vec![Equation::new(expected)]);
}

#[test]
fn rejects_vector_with_undeclared_component() {
    expect_parse_error(
        &ADVECTION.replace("U = (Ux, Uy, Uz)", "U = (Ux, Uy, Uu)"),
        "undeclared",
    );
}

#[test]
fn rejects_vector_with_wrong_component_count() {
    expect_parse_error(&ADVECTION.replace("U = (Ux, Uy, Uz)", "U = (Ux, Uy)"), "3");
    expect_parse_error(
        &ADVECTION.replace("U = (Ux, Uy, Uz)", "U = (Ux, Uy, Uz, Ux)"),
        "3",
    );
}

#[test]
fn rejects_div_with_wrong_argument_kinds() {
    expect_parse_error(&ADVECTION.replace("div(T, U)", "div()"), "1 or 2");
    expect_parse_error(&ADVECTION.replace("div(T, U)", "div(T)"), "vector");
    expect_parse_error(&ADVECTION.replace("div(T, U)", "div(T, Ux)"), "vector");
    expect_parse_error(&ADVECTION.replace("div(T, U)", "div(T, V)"), "undeclared");
}

#[test]
fn rejects_trailing_tokens_inside_parentheses() {
    let input = model_text("U: Scalar,", "", "laplacian(U) = (0 1);");
    let err = parse_pde_str(&input).expect_err("trailing tokens inside parentheses must fail");
    test_support::assert_error_contains!(err, "trailing");
}

#[test]
fn parses_field_tuple_divergence_and_grad_component() {
    let input = r#"
name = "ns_like";
dimension = 3;
fields {
    Ux: Scalar,
    Uy: Scalar,
    Uz: Scalar,
    P: Scalar,
}
vectors {
    U = (Ux, Uy, Uz),
}
parameters {
    nu: f64,
}
equation {
    div((Ux, Uy, Uz)) = 0;
    div(U) = 0;
    div(Ux, (Ux, Uy, Uz)) = 0;
    grad(P, 1) = 0;
    (Ux, Uy, Uz) = 0;
}
"#;
    let model = parse_pde_str(input).expect("valid NS vocabulary model");
    assert_eq!(model.schema_version, 3);
    let tuple = PdeExpr::FieldTuple(vec![FieldId::new(0), FieldId::new(1), FieldId::new(2)]);
    let expected = vec![
        Equation::new(test_support::binary_expr(
            BinaryOp::Sub,
            PdeExpr::Call(OperatorId::Div, vec![tuple.clone()]),
            PdeExpr::Const(0.0),
        )),
        Equation::new(test_support::binary_expr(
            BinaryOp::Sub,
            PdeExpr::Call(OperatorId::Div, vec![PdeExpr::VectorRef(VectorId::new(0))]),
            PdeExpr::Const(0.0),
        )),
        Equation::new(test_support::binary_expr(
            BinaryOp::Sub,
            PdeExpr::Call(
                OperatorId::Div,
                vec![PdeExpr::FieldRef(FieldId::new(0)), tuple.clone()],
            ),
            PdeExpr::Const(0.0),
        )),
        Equation::new(test_support::binary_expr(
            BinaryOp::Sub,
            PdeExpr::Call(
                OperatorId::Grad,
                vec![PdeExpr::FieldRef(FieldId::new(3)), PdeExpr::Index(1)],
            ),
            PdeExpr::Const(0.0),
        )),
        Equation::new(test_support::binary_expr(
            BinaryOp::Sub,
            tuple,
            PdeExpr::Const(0.0),
        )),
    ];
    assert_eq!(model.equations, expected);
    let dump = model.dump();
    assert!(dump.contains("div((Ux#0, Uy#1, Uz#2))"), "dump: {dump}");
    assert!(dump.contains("div(U#0)"), "dump: {dump}");
    assert!(dump.contains("grad(P#3, 1)"), "dump: {dump}");
}

#[test]
fn rejects_invalid_field_tuple_and_grad_forms() {
    let model_with = |equation: &str| {
        format!(
            r#"
name = "modes";
dimension = 3;
fields {{
    Ux: Scalar,
    Uy: Scalar,
    Uz: Scalar,
    P: Scalar,
}}
parameters {{
    nu: f64,
}}
equation {{
    {equation}
}}
"#
        )
    };
    let cases = [
        ("div((Ux, Uy)) = 0;", "3"),
        ("div((Ux, Uy, Uw)) = 0;", "undeclared"),
        ("div() = 0;", "1 or 2"),
        ("div(Ux) = 0;", "vector"),
        ("div(Ux, Uy) = 0;", "vector"),
        ("div(Ux, V) = 0;", "undeclared"),
        ("div((Ux, Uy, Uz), U) = 0;", "field"),
        ("grad(P) = 0;", "grad"),
        ("grad(P, 0, 1) = 0;", "grad"),
        ("grad((P, P, P), 0) = 0;", "field"),
        ("grad(0, 0) = 0;", "field"),
        ("div(Ux, 0) = 0;", "vector"),
        ("grad(P, nu) = 0;", "integer"),
        ("grad(P, 3) = 0;", "out of range"),
        ("grad(P, 0.5) = 0;", "operator argument"),
        ("grad(P, -1) = 0;", "negative"),
        ("(Ux, Uy) = 0;", "3"),
    ];
    for (equation, needle) in cases {
        expect_parse_error(&model_with(equation), needle);
    }
}
