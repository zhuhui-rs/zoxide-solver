//! Error types for execution backend operations.

use std::fmt;

/// Errors returned by backend buffer operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    /// Source and destination buffer lengths differ.
    LengthMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
}

impl fmt::Display for BackendError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { expected, actual } => {
                write!(
                    formatter,
                    "buffer length mismatch: expected {expected}, got {actual}"
                )
            }
        }
    }
}

impl std::error::Error for BackendError {}
