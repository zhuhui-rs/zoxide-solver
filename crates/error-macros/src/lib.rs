//! Declarative macros for shared error boilerplate.

/// Parse source text into a token stream, reporting lex errors as plain text.
pub fn parse_token_stream(input: &str) -> Result<proc_macro2::TokenStream, String> {
    input
        .parse()
        .map_err(|error: proc_macro2::LexError| error.to_string())
}

/// Shared Display and std::error::Error implementations for message errors.
#[doc(hidden)]
#[macro_export]
macro_rules! __impl_display_error {
    ($name:ident) => {
        impl ::std::fmt::Display for $name {
            fn fmt(&self, formatter: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                formatter.write_str(&self.message)
            }
        }

        impl ::std::error::Error for $name {}
    };
}

/// Defines a message-carrying error type with `new`, `message`, `Display`,
/// and `std::error::Error` implementations.
///
/// The constructor visibility is caller-controlled so internal errors can
/// keep a crate-private constructor while public errors expose a private one
/// inside their module.
#[macro_export]
macro_rules! define_message_error {
    (
        $(#[$attr:meta])*
        $vis:vis struct $name:ident;
        $new_vis:vis fn new;
    ) => {
        $(#[$attr])*
        $vis struct $name {
            message: String,
        }

        impl $name {
            $new_vis fn new(message: impl Into<String>) -> Self {
                Self {
                    message: message.into(),
                }
            }

            /// Human-readable diagnostic message.
            pub fn message(&self) -> &str {
                &self.message
            }
        }

        $crate::__impl_display_error!($name);
    };
}

/// Defines a span-carrying front-end error type with parsing diagnostics,
/// `compile_error!` rendering, and conversion from [`syn::Error`].
///
/// Callers must depend on `proc-macro2` and `syn`.
#[macro_export]
macro_rules! define_span_error {
    (
        $(#[$attr:meta])*
        $vis:vis struct $name:ident;
    ) => {
        $(#[$attr])*
        $vis struct $name {
            message: String,
            span: ::proc_macro2::Span,
        }

        impl $name {
            fn new(span: ::proc_macro2::Span, message: impl Into<String>) -> Self {
                Self {
                    message: message.into(),
                    span,
                }
            }

            /// Human-readable diagnostic without location decoration.
            pub fn message(&self) -> &str {
                &self.message
            }

            /// Source span associated with this error.
            pub fn span(&self) -> ::proc_macro2::Span {
                self.span
            }

            /// Render the error as a Rust `compile_error!` token stream.
            pub fn to_compile_error(&self) -> ::proc_macro2::TokenStream {
                ::syn::Error::new(self.span, self.message.clone()).to_compile_error()
            }
        }

        $crate::__impl_display_error!($name);

        impl ::core::convert::From<::syn::Error> for $name {
            fn from(error: ::syn::Error) -> Self {
                Self {
                    message: error.to_string(),
                    span: error.span(),
                }
            }
        }
    };
}
