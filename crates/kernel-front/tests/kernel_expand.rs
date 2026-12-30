use kernel_front::{expand_kernel, expand_kernel_str, expand_kernel_tokens, KernelError};
use proc_macro2::TokenStream;
use quote::quote;

const AXPY: &str = r#"
fn axpy(
    x: &CellField<f64>,
    y: &CellField<f64>,
    out: &mut CellField<f64>,
    alpha: f64,
) {
    for c in cells() {
        out[c] = x[c] + alpha * y[c];
    }
}
"#;

fn expand_axpy() -> syn::ItemFn {
    let tokens = expand_kernel_str(AXPY).expect("valid axpy kernel must expand");
    syn::parse2(tokens).expect("expanded tokens must form a Rust function")
}

#[test]
fn expands_axpy_to_expected_public_cpu_function() {
    let item = expand_axpy();
    assert!(matches!(&item.vis, syn::Visibility::Public(_)));
    assert_eq!(item.sig.ident, "axpy");

    let expected_sig: syn::Signature = syn::parse_quote!(
        fn axpy(
            cells: std::ops::Range<usize>,
            x: &[f64],
            y: &[f64],
            out: &mut [f64],
            alpha: f64
        )
    );
    let sig = &item.sig;
    assert_eq!(quote!(#sig).to_string(), quote!(#expected_sig).to_string());

    let expected_block: syn::Block = syn::parse_quote!({
        for c in cells {
            out[c] = x[c] + alpha * y[c];
        }
    });
    let block = &item.block;
    assert_eq!(
        quote!(#block).to_string(),
        quote!(#expected_block).to_string()
    );
    assert_eq!(item.sig.inputs.len(), 5);
}

#[test]
fn expand_kernel_tokens_matches_str_expansion() {
    let tokens: TokenStream = AXPY.parse().expect("valid token stream");
    let from_tokens = expand_kernel_tokens(tokens).expect("valid token expansion");
    let direct = expand_kernel_str(AXPY).expect("valid string expansion");
    assert_eq!(from_tokens.to_string(), direct.to_string());
}

#[test]
fn expand_kernel_entry_handles_empty_and_non_empty_attributes() {
    let empty = TokenStream::new();
    let item: TokenStream = AXPY.parse().expect("valid token stream");
    let ok = expand_kernel(empty, item).to_string();
    assert!(ok.contains("fn axpy"), "tokens: {ok}");

    let attr: TokenStream = "helper".parse().expect("valid attr tokens");
    let item: TokenStream = AXPY.parse().expect("valid token stream");
    let err = expand_kernel(attr, item).to_string();
    assert!(err.contains("compile_error"), "tokens: {err}");
    assert!(err.to_ascii_lowercase().contains("attribute"));
}

fn expect_error(body: &str) -> KernelError {
    let input = format!(
        r#"
fn bad(
    x: &CellField<f64>,
    out: &mut CellField<f64>,
) {{
{body}
}}
"#
    );
    expand_kernel_str(&input).expect_err("kernel must be rejected")
}

#[test]
fn rejects_missing_top_level_cells_loop() {
    let err = expect_error("");
    let message = err.message().to_ascii_lowercase();
    assert!(message.contains("loop"), "message: {}", err.message());
    assert!(
        err.message().contains("cells"),
        "message: {}",
        err.message()
    );
}

#[test]
fn rejects_multiple_top_level_loops() {
    let err =
        expect_error("for c in cells() { out[c] = x[c]; }\nfor c in cells() { out[c] = x[c]; }");
    let message = err.message().to_ascii_lowercase();
    assert!(
        message.contains("exactly one") && message.contains("loop"),
        "message: {}",
        err.message()
    );
}

#[test]
fn rejects_non_cells_domain_iterator() {
    let err = expect_error("for f in faces() { out[f] = x[f]; }");
    let message = err.message().to_ascii_lowercase();
    assert!(message.contains("cells"), "message: {}", err.message());
}

#[test]
fn rejects_undeclared_identifier() {
    let err = expect_error("for c in cells() { out[c] = missing[c]; }");
    let message = err.message().to_ascii_lowercase();
    assert!(message.contains("undeclared"), "message: {}", err.message());
    assert!(message.contains("missing"), "message: {}", err.message());
}

#[test]
fn rejects_write_to_read_only_field() {
    let err = expect_error("for c in cells() { x[c] = out[c]; }");
    let message = err.message().to_ascii_lowercase();
    assert!(message.contains("read-only"), "message: {}", err.message());
    assert!(message.contains('x'), "message: {}", err.message());
}

#[test]
fn rejects_non_whitelisted_statement() {
    let err = expect_error("for c in cells() { if x[c] > 0.0 { out[c] = x[c]; } }");
    let message = err.message().to_ascii_lowercase();
    assert!(
        message.contains("unsupported") && message.contains("statement"),
        "message: {}",
        err.message()
    );
}

#[test]
fn rejects_unsupported_expression() {
    let err = expect_error("for c in cells() { out[c] = helper(x[c]); }");
    let message = err.message().to_ascii_lowercase();
    assert!(
        message.contains("unsupported"),
        "message: {}",
        err.message()
    );
}

#[test]
fn rejects_unsupported_parameter_type() {
    let input = r#"
fn bad(
    x: &CellField<i32>,
    out: &mut CellField<f64>,
) {
    for c in cells() {
        out[c] = 0.0;
    }
}
"#;
    let err = expand_kernel_str(input).expect_err("unsupported parameter type must fail");
    let message = err.message().to_ascii_lowercase();
    assert!(
        message.contains("unsupported"),
        "message: {}",
        err.message()
    );
    assert!(message.contains("f64"), "message: {}", err.message());
}

#[test]
fn reports_syntax_errors_and_exposes_error_api() {
    for input in ["fn broken(", "\"unterminated"] {
        let err = expand_kernel_str(input).expect_err("malformed input must fail");
        assert!(!err.message().is_empty());
    }

    let err = expand_kernel_str("fn broken(").expect_err("malformed input must fail");
    assert!(format!("{err}").contains(err.message()));
    let _span = err.span();
    assert!(err.to_compile_error().to_string().contains("compile_error"));

    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<KernelError>();
}
