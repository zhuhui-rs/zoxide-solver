use kernel_front::{expand_kernel, expand_kernel_str};
use proc_macro2::TokenStream;

fn expect_rejected(input: &str) -> String {
    let err = expand_kernel_str(input).expect_err("kernel must be rejected");
    let text = err.message().to_owned();
    assert!(!text.is_empty());
    assert!(format!("{err}").contains(&text));
    assert!(err.to_compile_error().to_string().contains("compile_error"));
    text.to_ascii_lowercase()
}

fn kernel_with_param(param: &str) -> String {
    format!(
        r#"
fn bad(x: {param}) {{
    for c in cells() {{
    }}
}}
"#
    )
}

#[test]
fn rejects_unsupported_signatures_and_return_types() {
    for input in [
        "fn bad<T>() {}",
        "fn bad() where i32: Copy {}",
        "async fn bad() {}",
        "const fn bad() {}",
        "unsafe fn bad() {}",
        "extern \"C\" fn bad() {}",
        "fn bad(x: f64, ...) {}",
    ] {
        let message = expect_rejected(input);
        assert!(
            message.contains("unsupported"),
            "input: {input}, message: {message}"
        );
    }

    let message = expect_rejected("fn bad() -> f64 { 0.0 }");
    assert!(message.contains("return"), "message: {message}");
}

#[test]
fn rejects_receiver_and_complex_parameter_patterns() {
    let message = expect_rejected("fn bad(self) {}");
    assert!(message.contains("self"), "message: {message}");

    let message = expect_rejected("fn bad((x, y): &CellField<f64>) { for c in cells() {} }");
    assert!(message.contains("pattern"), "message: {message}");
}

#[test]
fn rejects_invalid_parameter_types() {
    for param in [
        "u32",
        "&[f64]",
        "&std::vec::Vec<f64>",
        "&Vec<f64>",
        "&CellField",
        "&CellField<f64, f64>",
    ] {
        let input = kernel_with_param(param);
        let message = expect_rejected(&input);
        assert!(
            message.contains("unsupported") && message.contains("f64"),
            "param: {param}, message: {message}"
        );
    }
}

#[test]
fn rejects_loop_variable_patterns_and_non_cells_calls() {
    let input = "fn bad(x: &CellField<f64>) { for _ in cells() {} }";
    let message = expect_rejected(input);
    assert!(message.contains("loop variable"), "message: {message}");

    let input = "fn bad(x: &CellField<f64>) { for c in maker()() {} }";
    let message = expect_rejected(input);
    assert!(message.contains("cells"), "message: {message}");
}

#[test]
fn rejects_invalid_assignment_targets_and_indexes() {
    let base = "fn bad(alpha: f64, x: &CellField<f64>, out: &mut CellField<f64>) { for c in cells() { BODY } }";
    let cases = [
        ("out = x;", "assignment target"),
        ("alpha[c] = 1.0;", "scalar parameters"),
        ("out[0] = 1.0;", "simple identifier"),
        ("out[d] = x[c];", "loop variable"),
    ];
    for (body, needle) in cases {
        let input = base.replace("BODY", body);
        let message = expect_rejected(&input);
        assert!(message.contains(needle), "body: {body}, message: {message}");
    }
}

#[test]
fn rejects_invalid_expressions_but_accepts_parenthesized_axpy() {
    let base = "fn bad(alpha: f64, x: &CellField<f64>, out: &mut CellField<f64>) { for c in cells() { BODY } }";
    let cases = [
        ("out[c] = 1;", "f64 literals"),
        ("out[c] = x;", "must be indexed"),
        ("out[c] = alpha[c];", "scalar parameters"),
        ("out[c] = x[c] % alpha;", "+ - * /"),
        ("out[c] = helper(x[c]);", "unsupported kernel expression"),
    ];
    for (body, needle) in cases {
        let input = base.replace("BODY", body);
        let message = expect_rejected(&input);
        assert!(message.contains(needle), "body: {body}, message: {message}");
    }

    let valid = base.replace("BODY", "out[c] = (x[c] + alpha * x[c]);");
    let expanded = expand_kernel_str(&valid).expect("parenthesized expression must expand");
    assert!(expanded.to_string().contains("out [c]"));

    let valid = base.replace("BODY", "out[c] = x[c] * 1.0 + alpha;");
    let expanded = expand_kernel_str(&valid).expect("float literal expression must expand");
    assert!(expanded.to_string().contains("1.0"));
}

#[test]
fn reports_balanced_non_function_items_and_handles_macro_expansion_error() {
    let message = expect_rejected("struct S;");
    assert!(!message.is_empty());

    let attr = TokenStream::new();
    let item: TokenStream = "struct S;".parse().expect("valid token stream");
    let expanded = expand_kernel(attr, item).to_string();
    assert!(expanded.contains("compile_error"), "tokens: {expanded}");
}
