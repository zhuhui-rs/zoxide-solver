//! Thin proc-macro wrapper for the #[kernel] attribute macro.

use proc_macro::TokenStream;

/// Parse and validate a kernel definition at compile time, emitting CPU Rust code.
#[proc_macro_attribute]
pub fn kernel(attr: TokenStream, item: TokenStream) -> TokenStream {
    kernel_front::expand_kernel(attr.into(), item.into()).into()
}
