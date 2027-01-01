use kernel_front::expand_kernel_str;
use proc_macro2::TokenStream;

const KERNEL_TEMPLATE: &str = include_str!("fixtures/kernel_template.tmpl");

fn kernel_source(name: &str, signature: &str, body: &str) -> String {
    KERNEL_TEMPLATE
        .replace("NAME", name)
        .replace("<SIGNATURE>", signature)
        .replace("BODY", body)
}

const CONV_BODY: &str = "let o: usize = owner[f];\n        let n: usize = neighbour[f];\n        let v: f64 = S::face_value(phi[f], field[o], field[n]);\n        flux[f] = phi[f] * v;";

fn conv_source() -> String {
    kernel_source("conv_flux", "<S: Interp>", CONV_BODY)
}

fn expand_items(input: &str) -> Vec<syn::ItemFn> {
    let tokens: TokenStream = expand_kernel_str(input).expect("kernel must expand");
    let file: syn::File = syn::parse2(tokens).expect("expanded tokens must parse as a file");
    file.items
        .into_iter()
        .map(|item| match item {
            syn::Item::Fn(func) => func,
            _ => panic!("expected functions"),
        })
        .collect()
}

#[test]
fn expands_strategy_kernel_into_per_strategy_functions() {
    let items = expand_items(&conv_source());
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].sig.ident, "conv_flux__first_order_upwind");
    assert_eq!(items[1].sig.ident, "conv_flux__central");
    for item in &items {
        assert!(item.sig.generics.params.is_empty());
        let expected_sig: syn::Signature = syn::parse_quote!(
            fn conv_flux(
                internal_faces: std::ops::Range<usize>,
                phi: &[f64],
                owner: &[usize],
                neighbour: &[usize],
                field: &[f64],
                flux: &mut [f64]
            )
        );
        let actual = &item.sig;
        let mut expected = expected_sig.clone();
        expected.ident = actual.ident.clone();
        assert_eq!(
            quote::quote!(#actual).to_string(),
            quote::quote!(#expected).to_string()
        );
    }
}

#[test]
fn upwind_expansion_inlines_branch_on_flux_sign() {
    let items = expand_items(&conv_source());
    let body = &items[0].block;
    let body = quote::quote!(#body).to_string();
    assert!(body.contains("if"), "body: {body}");
    assert!(body.contains("> 0.0"), "body: {body}");
    assert!(body.contains("else"), "body: {body}");
    assert!(!body.contains("face_value"), "body: {body}");
}

#[test]
fn central_expansion_inlines_average_of_neighbours() {
    let items = expand_items(&conv_source());
    let body = &items[1].block;
    let body = quote::quote!(#body).to_string();
    assert!(body.contains("0.5"), "body: {body}");
    assert!(body.contains('+'), "body: {body}");
    assert!(!body.contains("face_value"), "body: {body}");
}

#[test]
fn unused_strategy_param_still_emits_both_specializations() {
    let items = expand_items(
        r#"
fn plain<S: Interp>(x: &CellField<f64>, out: &mut CellField<f64>) {
    for c in cells() {
        out[c] = x[c];
    }
}
"#,
    );
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].sig.ident, "plain__first_order_upwind");
    assert_eq!(items[1].sig.ident, "plain__central");
    let first = &items[0].block;
    let second = &items[1].block;
    assert_eq!(
        quote::quote!(#first).to_string(),
        quote::quote!(#second).to_string()
    );
}

fn expect_error(input: &str) -> String {
    expand_kernel_str(input)
        .expect_err("kernel must be rejected")
        .message()
        .to_string()
}

fn with_signature(signature: &str) -> String {
    kernel_source("k", signature, "flux[f] = phi[f];")
}

#[test]
fn rejects_unregistered_strategy_family() {
    let message = expect_error(&with_signature("<S: Foo>"));
    assert!(message.contains("Foo"), "message: {message}");
    assert!(message.contains("strategy"), "message: {message}");
}

#[test]
fn rejects_more_than_one_type_parameter() {
    let message = expect_error(&with_signature("<S: Interp, T: Interp>"));
    assert!(message.contains("strategy"), "message: {message}");
}

#[test]
fn rejects_lifetime_and_const_generics() {
    let message = expect_error(&with_signature("<'a, S: Interp>"));
    assert!(message.contains("signature"), "message: {message}");
    let message = expect_error(&with_signature("<const N: usize>"));
    assert!(message.contains("signature"), "message: {message}");
}

#[test]
fn rejects_where_clause() {
    let message = expect_error(
        r#"
fn k<S: Interp>(
    phi: &FaceField<f64>,
    flux: &mut FaceField<f64>,
) where
    S: Copy,
{
    for f in internal_faces() {
        flux[f] = phi[f];
    }
}
"#,
    );
    assert!(message.contains("where"), "message: {message}");
}

#[test]
fn rejects_missing_and_multiple_bounds() {
    let message = expect_error(&with_signature("<S>"));
    assert!(message.contains("bound"), "message: {message}");
    let message = expect_error(&with_signature("<S: Interp + Clone>"));
    assert!(message.contains("bound"), "message: {message}");
}

fn conv_body(call: &str) -> String {
    let body = format!(
        "let o: usize = owner[f];\n        let n: usize = neighbour[f];\n        let v: f64 = {call};\n        flux[f] = phi[f] * v;"
    );
    kernel_source("k", "<S: Interp>", &body)
}

#[test]
fn recursively_expands_nested_strategy_calls() {
    let source = kernel_source(
        "k",
        "<S: Interp>",
        "let o: usize = owner[f];\n        let n: usize = neighbour[f];\n        let v: f64 = S::face_value(phi[f], S::face_value(phi[f], field[o], field[n]), field[n]);\n        flux[f] = phi[f] * v;",
    );
    let items = expand_items(&source);
    assert_eq!(items.len(), 2);
    for item in &items {
        let text = quote::quote!(#item).to_string();
        assert!(!text.contains("face_value"), "tokens: {text}");
    }
}

#[test]
fn rejects_wrong_arity_strategy_call() {
    let message = expect_error(&conv_body("S::face_value(phi[f], field[o])"));
    assert!(message.contains("3"), "message: {message}");
    let message = expect_error(&conv_body("S::face_value(phi[f], field[o], field[n], 1.0)"));
    assert!(message.contains("3"), "message: {message}");
}

#[test]
fn rejects_unknown_strategy_method() {
    let message = expect_error(&conv_body("S::pick(phi[f], field[o], field[n])"));
    assert!(message.contains("pick"), "message: {message}");
}

#[test]
fn rejects_call_through_non_strategy_path() {
    let message = expect_error(&conv_body("Foo::face_value(phi[f], field[o], field[n])"));
    assert!(message.contains("Foo"), "message: {message}");
}

#[test]
fn rejects_lifetime_bound_on_strategy_param() {
    let message = expect_error(&with_signature("<S: 'static>"));
    assert!(message.contains("lifetime"), "message: {message}");
}

#[test]
fn rejects_qualified_strategy_bound_path() {
    let message = expect_error(&with_signature("<S: interp::Interp>"));
    assert!(message.contains("bound"), "message: {message}");
}

#[test]
fn rejects_turbofish_on_strategy_method() {
    let message = expect_error(&conv_body(
        "S::face_value::<f64>(phi[f], field[o], field[n])",
    ));
    assert!(message.contains("type arguments"), "message: {message}");
}

#[test]
fn rejects_invalid_argument_inside_strategy_call() {
    let message = expect_error(&conv_body("S::face_value(phi[f], unknown_ident, field[n])"));
    assert!(message.contains("undeclared"), "message: {message}");
}

#[test]
fn rejects_function_call_without_strategy_param() {
    let message = expect_error(
        r#"
fn k(x: &CellField<f64>, out: &mut CellField<f64>) {
    for c in cells() {
        let v: f64 = foo::bar(x[c], 1.0, 2.0);
        out[c] = v;
    }
}
"#,
    );
    assert!(message.contains("function calls"), "message: {message}");
}

#[test]
fn rejects_non_path_call_target() {
    let message = expect_error(&conv_body("foo()(phi[f], field[o], field[n])"));
    assert!(message.contains("strategy call"), "message: {message}");
}

#[test]
fn rejects_multi_segment_call_path() {
    let message = expect_error(&conv_body("S::foo::bar(phi[f], field[o], field[n])"));
    assert!(message.contains("strategy call"), "message: {message}");
}

#[test]
fn rejects_mutable_index_array_param() {
    let message = expect_error(
        r#"
fn k(a: &mut IndexArray, out: &mut CellField<f64>) {
    for c in cells() {
        out[c] = 1.0;
    }
}
"#,
    );
    assert!(message.contains("parameter type"), "message: {message}");
}

#[test]
fn rejects_strategy_call_in_index_position() {
    let message = expect_error(
        r#"
fn k<S: Interp>(
    phi: &FaceField<f64>,
    field: &CellField<f64>,
    out: &mut CellField<f64>,
) {
    for c in cells() {
        out[S::face_value(phi[c], 0.0, 1.0)] = field[c];
    }
}
"#,
    );
    assert!(message.contains("index"), "message: {message}");
}
