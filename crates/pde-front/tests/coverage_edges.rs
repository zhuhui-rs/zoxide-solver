use pde_front::{expand_pde, parse_pde_str};
use proc_macro2::TokenStream;

fn header(body: &str) -> String {
    format!(
        r#"
name = "edge";
dimension = 3;
fields {{ U: Scalar }}
parameters {{ c: f64 }}
equation {{ {body} }}
"#
    )
}

#[test]
fn parses_float_literals_and_models_without_trailing_commas() {
    let model = parse_pde_str(&header("laplacian(U) = 0.5;")).expect("float literal allowed");
    assert_eq!(model.fields.len(), 1);
    assert_eq!(model.parameters.len(), 1);
    assert_eq!(
        model.equations[0].residual,
        pde_model::PdeExpr::Binary(
            pde_model::BinaryOp::Sub,
            Box::new(pde_model::PdeExpr::Call(
                pde_model::OperatorId::Laplacian,
                vec![pde_model::PdeExpr::FieldRef(pde_model::FieldId::new(0))],
            )),
            Box::new(pde_model::PdeExpr::Const(0.5)),
        )
    );
}

#[test]
fn rejects_non_numeric_literals_and_bare_terms() {
    let err = parse_pde_str(&header("laplacian(U) = true;")).expect_err("bool literal rejected");
    assert!(err.message().contains("unsupported constant"));

    // Since S8's expression parser, a bare field reference is a valid term:
    // `U = 0;` parses as the residual `U - 0`.
    let model = parse_pde_str(&header("U = 0;")).expect("bare field term is accepted");
    assert_eq!(model.equations.len(), 1);

    let err = parse_pde_str(&header("= 0;")).expect_err("missing lhs rejected");
    assert!(err
        .message()
        .contains("unsupported equation expression term"));

    let err = parse_pde_str(&header("unknown + 1 = 0;")).expect_err("undeclared rejected");
    assert!(err.message().contains("undeclared"));
}

#[test]
fn reports_lex_errors_from_string_input() {
    let err = parse_pde_str("name = \"unterminated").expect_err("lex error must fail");
    assert!(!err.message().is_empty());
}

#[test]
fn expands_valid_models_and_emits_compile_errors_for_invalid_ones() {
    let tokens: TokenStream = header("laplacian(U) = 0;").parse().expect("valid tokens");
    let expanded = expand_pde(tokens).to_string();
    assert!(expanded.contains("PdeModel"));

    let failed = expand_pde(TokenStream::new()).to_string();
    assert!(failed.contains("compile_error"));
    assert!(failed.contains("name"));
}
