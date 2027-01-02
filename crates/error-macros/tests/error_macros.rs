use error_macros::{define_message_error, define_span_error};
use proc_macro2::Span;

define_message_error! {
    /// Sample message-only error.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct SampleError;
    fn new;
}

define_message_error! {
    #[derive(Debug)]
    pub struct CrateVisibleNewError;
    pub(crate) fn new;
}

define_span_error! {
    /// Sample span-aware error.
    #[derive(Debug)]
    pub struct SampleSpanError;
}

#[test]
fn message_error_generates_message_display_and_error_impls() {
    let err = SampleError::new("boom");
    assert_eq!(err.message(), "boom");
    assert_eq!(err.to_string(), "boom");
    assert_eq!(err.clone(), err);

    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<SampleError>();
}

#[test]
fn message_error_accepts_crate_visible_constructor() {
    let err = CrateVisibleNewError::new(String::from("crate-only"));
    assert_eq!(err.message(), "crate-only");
    assert_eq!(format!("{err}"), "crate-only");
}

#[test]
fn span_error_generates_span_compile_error_display_and_from_syn() {
    let err = SampleSpanError::new(Span::call_site(), "bad kernel");
    assert_eq!(err.message(), "bad kernel");
    let _span = err.span();
    assert_eq!(err.to_string(), "bad kernel");
    let tokens = err.to_compile_error();
    assert!(
        tokens.to_string().contains("compile_error"),
        "tokens: {tokens}"
    );

    let converted = SampleSpanError::from(syn::Error::new(Span::call_site(), "from syn"));
    assert!(converted.message().contains("from syn"));

    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<SampleSpanError>();
}

#[test]
fn parse_token_stream_returns_tokens_or_lex_error_text() {
    let tokens = error_macros::parse_token_stream("let x = 1;").expect("valid tokens");
    assert!(tokens.to_string().contains("let"));
    let error = error_macros::parse_token_stream("\"unterminated").expect_err("lex error");
    assert!(!error.is_empty());
}
