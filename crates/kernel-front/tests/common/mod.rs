#![allow(dead_code)]

use kernel_front::expand_kernel_str;
use proc_macro2::TokenStream;
use quote::quote;

pub fn expand_item(input: &str) -> syn::ItemFn {
    let tokens: TokenStream = expand_kernel_str(input).expect("kernel must expand");
    syn::parse2(tokens).expect("expanded tokens must parse as a function")
}

pub fn expect_rejected(input: &str, needle: &str) {
    let err = expand_kernel_str(input).expect_err("kernel must be rejected");
    let message = err.message().to_ascii_lowercase();
    let needle = needle.to_ascii_lowercase();
    assert!(message.contains(&needle), "message: {}", err.message());
}

fn assert_tokens_match(actual: &impl quote::ToTokens, expected: &impl quote::ToTokens) {
    assert_eq!(quote!(#actual).to_string(), quote!(#expected).to_string());
}

pub fn assert_signature(item: &syn::ItemFn, expected: &syn::Signature) {
    assert_tokens_match(&item.sig, expected);
}

pub fn signature(source: &str) -> syn::Signature {
    syn::parse_str(source).expect("expected signature must parse")
}

pub fn block(source: &str) -> syn::Block {
    syn::parse_str(source).expect("expected block must parse")
}

pub fn assert_block(item: &syn::ItemFn, expected: &syn::Block) {
    let actual = &item.block;
    assert_tokens_match(actual, expected);
}
