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

pub fn assert_signature(item: &syn::ItemFn, expected: &syn::Signature) {
    let sig = &item.sig;
    assert_eq!(quote!(#sig).to_string(), quote!(#expected).to_string());
}

pub fn assert_block(item: &syn::ItemFn, expected: &syn::Block) {
    let block = &item.block;
    assert_eq!(quote!(#block).to_string(), quote!(#expected).to_string());
}
