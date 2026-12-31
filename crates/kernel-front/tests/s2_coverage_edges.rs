use kernel_front::expand_kernel_str;
use proc_macro2::TokenStream;
use quote::quote;

fn expand_item(input: &str) -> syn::ItemFn {
    let tokens: TokenStream = expand_kernel_str(input).expect("kernel must expand");
    syn::parse2(tokens).expect("expanded tokens must parse as a function")
}

fn expect_rejected(input: &str, needle: &str) {
    let err = expand_kernel_str(input).expect_err("kernel must be rejected");
    let message = err.message().to_ascii_lowercase();
    let needle = needle.to_ascii_lowercase();
    assert!(message.contains(&needle), "message: {}", err.message());
}

#[test]
fn expands_mutable_local_assignment_and_parenthesized_index() {
    let item = expand_item(
        r#"
fn local_update(
    x: &CellField<f64>,
    out: &mut CellField<f64>,
) {
    for c in cells() {
        let mut v: f64 = 1.0;
        v = x[(c)] + v;
        v += x[c];
        out[c] = v;
    }
}
"#,
    );
    let text = quote!(#item).to_string();
    assert!(text.contains("let mut v"), "tokens: {text}");
    assert!(text.contains("out [c] = v"), "tokens: {text}");
}

#[test]
fn rejects_invalid_parameter_type_shapes() {
    let cases = [
        (
            "fn bad(x: &'a CellField<f64>) { for c in cells() {} }",
            "f64",
        ),
        ("fn bad(x: &Matrix<i32>) { for c in cells() {} }", "f64"),
        ("fn bad(x: &Matrix) { for c in cells() {} }", "f64"),
        ("fn bad(x: &Reduce<f64>) { for c in cells() {} }", "f64"),
        ("fn bad(x: &Reduce) { for c in cells() {} }", "f64"),
        ("fn bad(x: &mut Reduce) { for c in cells() {} }", "f64"),
        ("fn bad(x: &mut Reduce<f64>) { for c in cells() {} }", "f64"),
        (
            "fn bad(x: &mut Reduce<'a, Sum>) { for c in cells() {} }",
            "f64",
        ),
        ("fn bad(x: &FaceField<i32>) { for c in cells() {} }", "f64"),
        ("fn bad(x: &CellField<'a>) { for c in cells() {} }", "f64"),
        ("fn bad(x: &CellField<&f64>) { for c in cells() {} }", "f64"),
        ("fn bad(x: &mut IndexArray) { for c in cells() {} }", "f64"),
    ];
    for (input, needle) in cases {
        expect_rejected(input, needle);
    }
}

#[test]
fn rejects_invalid_domain_iterators() {
    let cases = [
        ("fn bad() { for c in cells { } }", "cells"),
        ("fn bad() { for c in cells(1) { } }", "cells"),
    ];
    for (input, needle) in cases {
        expect_rejected(input, needle);
    }
}

#[test]
fn rejects_local_edge_cases() {
    let cases = [
        (
            "fn bad(x: &CellField<f64>) { for c in cells() { let v: f64; } }",
            "initializer",
        ),
        (
            "fn bad(x: &CellField<f64>) { for c in cells() { let v: f64 = x[c] else { return; }; } }",
            "else",
        ),
        (
            r#"fn bad(x: &CellField<f64>) { for c in cells() { println!("x"); } }"#,
            "unsupported",
        ),
    ];
    for (input, needle) in cases {
        expect_rejected(input, needle);
    }
}

#[test]
fn rejects_invalid_plain_assignment_targets() {
    let cases = [
        (
            "fn bad(alpha: f64) { for c in cells() { alpha = 1.0; } }",
            "read-only",
        ),
        (
            "fn bad(x: &CellField<f64>, out: &mut CellField<f64>) { for c in cells() { x = out; } }",
            "read-only",
        ),
        (
            "fn bad() { for c in cells() { ghost = 1.0; } }",
            "undeclared",
        ),
        (
            "fn bad(out: &mut CellField<f64>) { for c in cells() { out.field = 1.0; } }",
            "assignment target",
        ),
        (
            "fn bad(x: &CellField<f64>, out: &mut CellField<f64>) { for c in cells() { let v: f64 = 0.0; v[c] = 1.0; } }",
            "local variable",
        ),
        (
            "fn bad(out: &mut CellField<f64>) { for c in cells() { ghost[c] = 1.0; } }",
            "undeclared",
        ),
        (
            "fn bad(sum: &mut Reduce<f64, Sum>) { for c in cells() { sum[c] = 1.0; } }",
            "reduction",
        ),
    ];
    for (input, needle) in cases {
        expect_rejected(input, needle);
    }
}

#[test]
fn rejects_invalid_compound_assignment_targets() {
    let cases = [
        (
            "fn bad(out: &mut CellField<f64>) { for c in cells() { out += 1.0; } }",
            "assignment target",
        ),
        (
            "fn bad() { for c in cells() { let v: f64 = 0.0; v += 1.0; } }",
            "immutable",
        ),
        (
            "fn bad() { for c in cells() { ghost += 1.0; } }",
            "undeclared",
        ),
        (
            "fn bad(out: &mut CellField<f64>) { for c in cells() { out.field += 1.0; } }",
            "assignment target",
        ),
    ];
    for (input, needle) in cases {
        expect_rejected(input, needle);
    }
}

#[test]
fn rejects_invalid_index_expression_shapes() {
    let cases = [
        (
            "fn bad(alpha: f64, x: &CellField<f64>, out: &mut CellField<f64>) { for c in cells() { out[c] = x[alpha]; } }",
            "indices",
        ),
        (
            "fn bad(x: &CellField<f64>, out: &mut CellField<f64>) { for c in cells() { out[c] = x[c % 2]; } }",
            "index",
        ),
        (
            "fn bad(x: &CellField<f64>, out: &mut CellField<f64>) { for c in cells() { out[c] = x[helper()]; } }",
            "index",
        ),
        (
            "fn bad(x: &CellField<f64>, out: &mut CellField<f64>) { for c in cells() { out[c] = ghost; } }",
            "undeclared",
        ),
        (
            "fn bad(x: &CellField<f64>, out: &mut CellField<f64>) { for c in cells() { let v: f64 = 0.0; out[c] = v[c]; } }",
            "local variable",
        ),
        (
            "fn bad(x: &CellField<f64>, out: &mut CellField<f64>) { for c in cells() { let v: f64 = 0.0; out[c] = x[v[0]]; } }",
            "local variable",
        ),
        (
            "fn bad(x: &CellField<f64>, out: &mut CellField<f64>) { for c in cells() { out[c] = x[ghost[0]]; } }",
            "undeclared",
        ),
        (
            "fn bad(alpha: f64, x: &CellField<f64>, out: &mut CellField<f64>) { for c in cells() { out[c] = x[alpha[0]]; } }",
            "scalar parameters",
        ),
        (
            "fn bad(sum: &mut Reduce<f64, Sum>, x: &CellField<f64>, out: &mut CellField<f64>) { for c in cells() { out[c] = x[sum[0]]; } }",
            "cannot be indexed",
        ),
    ];
    for (input, needle) in cases {
        expect_rejected(input, needle);
    }
}

#[test]
fn rejects_non_simple_index_target_identifier() {
    expect_rejected(
        "fn bad(out: &mut CellField<f64>) { for c in cells() { (out)[c] = 1.0; } }",
        "simple identifier",
    );
}
