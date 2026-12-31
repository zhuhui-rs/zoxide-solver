use pde_front::{parse_pde_str, parse_pde_tokens, PdeError};
use pde_model::{
    BinaryOp, Equation, FieldDecl, FieldId, FieldKind, OperatorId, ParamId, ParameterDecl, PdeExpr,
    PdeModel, ScalarType,
};
use proc_macro2::TokenStream;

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

fn laplace_residual(field: FieldId) -> PdeExpr {
    PdeExpr::Binary(
        BinaryOp::Sub,
        Box::new(PdeExpr::Call(
            OperatorId::Laplacian,
            vec![PdeExpr::FieldRef(field)],
        )),
        Box::new(PdeExpr::Const(0.0)),
    )
}

fn expected_laplace() -> PdeModel {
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
        vec![Equation::new(laplace_residual(FieldId::new(0)))],
    )
}

#[test]
fn parses_laplace3d_exact_model() {
    let model = parse_pde_str(LAPLACE).expect("valid laplace3d model");
    assert_eq!(model, expected_laplace());
    assert_eq!(model.schema_version, 2);
}

#[test]
fn parse_pde_tokens_accepts_token_stream_and_matches_str_parser() {
    let tokens: TokenStream = LAPLACE.parse().expect("valid token stream");
    let from_tokens = parse_pde_tokens(tokens).expect("parse token stream");
    assert_eq!(from_tokens, expected_laplace());
}

#[test]
fn parses_declared_parameters_with_sequential_ids() {
    let input = r#"
name = "param_model";
dimension = 3;
fields {
    U: Scalar,
}
parameters {
    c: f64,
    k: f64,
}
equation {
    laplacian(U) = 0;
}
"#;
    let model = parse_pde_str(input).expect("valid model with parameters");
    assert_eq!(model.name, "param_model");
    assert_eq!(model.dimension, 3);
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
        vec![
            ParameterDecl {
                id: ParamId::new(0),
                name: "c".to_owned(),
                ty: ScalarType::F64,
            },
            ParameterDecl {
                id: ParamId::new(1),
                name: "k".to_owned(),
                ty: ScalarType::F64,
            },
        ]
    );
    assert_eq!(
        model.equations,
        vec![Equation::new(laplace_residual(FieldId::new(0)))]
    );
}

#[test]
fn rejects_missing_required_sections() {
    let missing_name = r#"
dimension = 3;
fields { U: Scalar, }
parameters { }
equation { laplacian(U) = 0; }
"#;
    let err = parse_pde_str(missing_name).expect_err("missing name must fail");
    assert!(err.message().contains("name"), "message: {}", err.message());

    let missing_dimension = r#"
name = "m";
fields { U: Scalar, }
parameters { }
equation { laplacian(U) = 0; }
"#;
    let err = parse_pde_str(missing_dimension).expect_err("missing dimension must fail");
    assert!(
        err.message().contains("dimension"),
        "message: {}",
        err.message()
    );

    let missing_fields = r#"
name = "m";
dimension = 3;
parameters { }
equation { laplacian(U) = 0; }
"#;
    let err = parse_pde_str(missing_fields).expect_err("missing fields must fail");
    assert!(
        err.message().contains("fields"),
        "message: {}",
        err.message()
    );

    let missing_equation = r#"
name = "m";
dimension = 3;
fields { U: Scalar, }
parameters { }
"#;
    let err = parse_pde_str(missing_equation).expect_err("missing equation must fail");
    assert!(
        err.message().contains("equation"),
        "message: {}",
        err.message()
    );
}

#[test]
fn rejects_unknown_top_level_item() {
    let input = r#"
name = "m";
dimension = 3;
fields { U: Scalar, }
parameters { }
equation { laplacian(U) = 0; }
bogus = 1;
"#;
    let err = parse_pde_str(input).expect_err("unknown item must fail");
    assert!(err.message().to_ascii_lowercase().contains("unknown"));
    assert!(err.message().contains("bogus"));
}

#[test]
fn rejects_undeclared_field_in_equation() {
    let input = r#"
name = "m";
dimension = 3;
fields { U: Scalar, }
parameters { }
equation { laplacian(V) = 0; }
"#;
    let err = parse_pde_str(input).expect_err("undeclared field must fail");
    assert!(err.message().contains("V"), "message: {}", err.message());
    assert!(err.message().to_ascii_lowercase().contains("undeclared"));
}

#[test]
fn rejects_wrong_operator_arity() {
    for input in [
        r#"
name = "m";
dimension = 3;
fields { U: Scalar, }
parameters { }
equation { laplacian(U, U) = 0; }
"#,
        r#"
name = "m";
dimension = 3;
fields { U: Scalar, }
parameters { }
equation { laplacian() = 0; }
"#,
    ] {
        let err = parse_pde_str(input).expect_err("wrong arity must fail");
        assert!(
            err.message().to_ascii_lowercase().contains("laplacian"),
            "message: {}",
            err.message()
        );
    }
}

#[test]
fn rejects_unsupported_field_and_parameter_types() {
    let bad_field = r#"
name = "m";
dimension = 3;
fields { U: Vector, }
parameters { }
equation { laplacian(U) = 0; }
"#;
    let err = parse_pde_str(bad_field).expect_err("Vector field unsupported");
    assert!(
        err.message().to_ascii_lowercase().contains("scalar"),
        "message: {}",
        err.message()
    );

    let bad_param = r#"
name = "m";
dimension = 3;
fields { U: Scalar, }
parameters { c: i32, }
equation { laplacian(U) = 0; }
"#;
    let err = parse_pde_str(bad_param).expect_err("i32 parameter unsupported");
    assert!(
        err.message().to_ascii_lowercase().contains("f64"),
        "message: {}",
        err.message()
    );
}

#[test]
fn rejects_unsupported_operator_and_expression() {
    let bad_operator = r#"
name = "m";
dimension = 3;
fields { U: Scalar, }
parameters { }
equation { curl(U) = 0; }
"#;
    let err = parse_pde_str(bad_operator).expect_err("unsupported operator must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("operator"),
        "message: {}",
        err.message()
    );

    let bad_expression = r#"
name = "m";
dimension = 3;
fields { U: Scalar, }
parameters { }
equation { laplacian(U) ^ 2 = 0; }
"#;
    let err = parse_pde_str(bad_expression).expect_err("unsupported equation must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("unsupported"),
        "message: {}",
        err.message()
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

const ADVECTION: &str = r#"
name = "advection_diffusion";
dimension = 3;
fields {
    T: Scalar,
    Ux: Scalar,
    Uy: Scalar,
    Uz: Scalar,
}
vectors {
    U = (Ux, Uy, Uz),
}
parameters {
}
equation {
    div(T, U) - 0.1 * laplacian(T) = 0;
}
"#;

fn expected_advection() -> PdeModel {
    let field = |id: u32, name: &str| FieldDecl {
        id: FieldId::new(id),
        name: name.to_owned(),
        kind: FieldKind::Scalar,
    };
    PdeModel::new(
        "advection_diffusion",
        3,
        vec![
            field(0, "T"),
            field(1, "Ux"),
            field(2, "Uy"),
            field(3, "Uz"),
        ],
        vec![pde_model::VectorDecl {
            id: pde_model::VectorId::new(0),
            name: "U".to_owned(),
            components: vec![FieldId::new(1), FieldId::new(2), FieldId::new(3)],
        }],
        vec![],
        vec![Equation::new(PdeExpr::Binary(
            BinaryOp::Sub,
            Box::new(PdeExpr::Binary(
                BinaryOp::Sub,
                Box::new(PdeExpr::Call(
                    OperatorId::Div,
                    vec![
                        PdeExpr::FieldRef(FieldId::new(0)),
                        PdeExpr::VectorRef(pde_model::VectorId::new(0)),
                    ],
                )),
                Box::new(PdeExpr::Binary(
                    BinaryOp::Mul,
                    Box::new(PdeExpr::Const(0.1)),
                    Box::new(PdeExpr::Call(
                        OperatorId::Laplacian,
                        vec![PdeExpr::FieldRef(FieldId::new(0))],
                    )),
                )),
            )),
            Box::new(PdeExpr::Const(0.0)),
        ))],
    )
}

#[test]
fn parses_vectors_block_and_div_expression() {
    let model = parse_pde_str(ADVECTION).expect("valid advection model");
    assert_eq!(model, expected_advection());
    assert_eq!(model.schema_version, 2);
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
    let expected = PdeExpr::Binary(
        BinaryOp::Sub,
        Box::new(PdeExpr::Binary(
            BinaryOp::Sub,
            Box::new(PdeExpr::Binary(
                BinaryOp::Mul,
                Box::new(PdeExpr::ParamRef(ParamId::new(0))),
                Box::new(PdeExpr::Call(
                    OperatorId::Laplacian,
                    vec![PdeExpr::FieldRef(FieldId::new(0))],
                )),
            )),
            Box::new(PdeExpr::Binary(
                BinaryOp::Div,
                Box::new(PdeExpr::Binary(
                    BinaryOp::Add,
                    Box::new(PdeExpr::FieldRef(FieldId::new(0))),
                    Box::new(PdeExpr::FieldRef(FieldId::new(1))),
                )),
                Box::new(PdeExpr::Const(2.0)),
            )),
        )),
        Box::new(PdeExpr::Const(0.0)),
    );
    assert_eq!(model.equations, vec![Equation::new(expected)]);
}

fn expect_parse_error(input: &str, needle: &str) {
    let err = parse_pde_str(input).expect_err("model must be rejected");
    let message = err.message().to_ascii_lowercase();
    assert!(
        message.contains(&needle.to_ascii_lowercase()),
        "message: {}",
        err.message()
    );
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
    expect_parse_error(&ADVECTION.replace("div(T, U)", "div(T)"), "2");
    expect_parse_error(&ADVECTION.replace("div(T, U)", "div(T, Ux)"), "vector");
    expect_parse_error(&ADVECTION.replace("div(T, U)", "div(T, V)"), "undeclared");
}

#[test]
fn rejects_trailing_tokens_inside_parentheses() {
    let err = parse_pde_str(
        r#"
name = "m";
dimension = 3;
fields { U: Scalar, }
parameters { }
equation { laplacian(U) = (0 1); }
"#,
    )
    .expect_err("trailing tokens inside parentheses must fail");
    assert!(
        err.message().to_ascii_lowercase().contains("trailing"),
        "message: {}",
        err.message()
    );
}
