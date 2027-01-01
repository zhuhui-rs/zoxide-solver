//! Top-level PDE model schema.

use crate::expr::Equation;
use crate::ids::{FieldId, ParamId, VectorId};

/// Current schema version for `PdeModel`.
pub const PDE_MODEL_SCHEMA_VERSION: u32 = 2;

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

/// Declaration of a vector group: a named tuple of scalar fields.
///
/// Vector groups are pure metadata (no storage); each component refers to a
/// declared scalar field. The component count must equal the model dimension.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorDecl {
    pub id: VectorId,
    pub name: String,
    pub components: Vec<FieldId>,
}

/// Minimal, backend-neutral PDE model description.
#[derive(Debug, Clone, PartialEq)]
pub struct PdeModel {
    pub name: String,
    pub dimension: usize,
    pub fields: Vec<FieldDecl>,
    pub vectors: Vec<VectorDecl>,
    pub parameters: Vec<ParameterDecl>,
    pub equations: Vec<Equation>,
    pub schema_version: u32,
}

impl PdeModel {
    pub fn new(
        name: impl Into<String>,
        dimension: usize,
        fields: Vec<FieldDecl>,
        vectors: Vec<VectorDecl>,
        parameters: Vec<ParameterDecl>,
        equations: Vec<Equation>,
    ) -> Self {
        Self {
            name: name.into(),
            dimension,
            fields,
            vectors,
            parameters,
            equations,
            schema_version: PDE_MODEL_SCHEMA_VERSION,
        }
    }
}
