//! Thin proc-macro wrapper for the pde! macro.

use proc_macro::TokenStream;

/// Parse and validate an inline PDE model definition at compile time.
#[proc_macro]
pub fn pde(input: TokenStream) -> TokenStream {
    pde_front::expand_pde(input.into()).into()
}
