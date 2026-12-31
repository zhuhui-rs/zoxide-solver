//! Strongly typed IDs used inside the PDE schema.

/// Identifier of a declared field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FieldId(pub u32);

impl FieldId {
    pub const fn new(index: u32) -> Self {
        Self(index)
    }
}

/// Identifier of a declared parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ParamId(pub u32);

impl ParamId {
    pub const fn new(index: u32) -> Self {
        Self(index)
    }
}
