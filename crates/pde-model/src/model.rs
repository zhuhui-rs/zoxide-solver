//! Top-level PDE model schema.

use crate::expr::Equation;
use crate::ids::{FieldId, ParamId};

/// Current schema version for `PdeModel`.
pub const PDE_MODEL_SCHEMA_VERSION: u32 = 1;

/// Kind of a declared field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldKind {
    Scalar,
}

/// Scalar parameter type supported by the minimal schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarType {
    F64,
}

/// Declaration of a field in a PDE model.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldDecl {
    pub id: FieldId,
    pub name: String,
    pub kind: FieldKind,
}

/// Declaration of a parameter in a PDE model.
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterDecl {
    pub id: ParamId,
    pub name: String,
    pub ty: ScalarType,
}

/// Minimal, backend-neutral PDE model description.
#[derive(Debug, Clone, PartialEq)]
pub struct PdeModel {
    pub name: String,
    pub dimension: usize,
    pub fields: Vec<FieldDecl>,
    pub parameters: Vec<ParameterDecl>,
    pub equations: Vec<Equation>,
    pub schema_version: u32,
}

impl PdeModel {
    pub fn new(
        name: impl Into<String>,
        dimension: usize,
        fields: Vec<FieldDecl>,
        parameters: Vec<ParameterDecl>,
        equations: Vec<Equation>,
    ) -> Self {
        Self {
            name: name.into(),
            dimension,
            fields,
            parameters,
            equations,
            schema_version: PDE_MODEL_SCHEMA_VERSION,
        }
    }
}
