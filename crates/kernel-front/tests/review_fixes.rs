use kernel_front::expand_kernel_str;
use quote::quote;

fn expand(input: &str) -> syn::ItemFn {
    let tokens = expand_kernel_str(input).expect("kernel must expand");
    syn::parse2(tokens).expect("expanded tokens must parse as a function")
}

fn reject(input: &str) -> String {
    let err = expand_kernel_str(input).expect_err("kernel must be rejected");
    err.message().to_ascii_lowercase()
}

#[test]
fn local_shadowing_of_scalar_and_reduction_parameters() {
    for (param, local) in [
        ("alpha: f64", "alpha"),
        ("sum: &mut Reduce<f64, Sum>", "sum"),
    ] {
        let source = format!(
            "fn k({param}, x: &CellField<f64>, out: &mut CellField<f64>) {{ for c in cells() {{ let mut {local}: f64 = x[c]; {local} += 1.0; out[c] = {local}; }} }}"
        );
        let item = expand(&source);
        let expected = syn::parse_str::<syn::Block>(&format!(
            "{{ for c in cells {{ let mut {local}: f64 = x[c]; {local} += 1.0; out[c] = {local}; }} }}"
        ))
        .expect("expected block");
        let block = &item.block;
        assert_eq!(quote!(#block).to_string(), quote!(#expected).to_string());
    }
}

#[test]
fn shadowing_scope_ends_with_nested_loop() {
    let item = expand(
        r#"
fn k(sum: &mut Reduce<f64, Sum>, x: &CellField<f64>) {
    for c in cells() {
        for k in 0..1 {
            let mut sum: f64 = x[c];
            sum += 1.0;
        }
        sum += x[c];
    }
}
"#,
    );
    let expected: syn::Block = syn::parse_quote!({
        for c in cells {
            for k in 0..1 {
                let mut sum: f64 = x[c];
                sum += 1.0;
            }
            *sum += x[c];
        }
    });
    let block = &item.block;
    assert_eq!(quote!(#block).to_string(), quote!(#expected).to_string());
}

#[test]
fn rejects_reserved_domain_parameter_names() {
    for name in ["cells", "internal_faces", "boundary_faces"] {
        let input = format!(
            "fn k({name}: f64, out: &mut CellField<f64>) {{ for c in cells() {{ out[c] = 1.0; }} }}"
        );
        let message = reject(&input);
        assert!(message.contains("reserved"), "{name}: {message}");
    }
}

#[test]
fn rejects_duplicate_parameter_names() {
    let message = reject(
        "fn k(alpha: f64, alpha: f64, out: &mut CellField<f64>) { for c in cells() { out[c] = alpha; } }",
    );
    assert!(message.contains("duplicate"), "{message}");
}
