//! Stable semantic schema for zoxide PDE models.
//!
//! This crate is a plain data layer: it defines the minimal `PdeModel` schema
//! and expression types. It does not parse textual DSLs, perform validation,
//! lower to discretizations, or execute kernels.

pub mod expr;
pub mod ids;
pub mod model;

mod dump;

pub use expr::{BinaryOp, Equation, OperatorId, PdeExpr, UnaryOp};
pub use ids::{FieldId, ParamId, VectorId};
pub use model::{
    FieldDecl, FieldKind, ParameterDecl, PdeModel, ScalarType, VectorDecl, PDE_MODEL_SCHEMA_VERSION,
};
