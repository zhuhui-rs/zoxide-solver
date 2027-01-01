//! Typed residual expression schema for PDE equations.

use crate::ids::{FieldId, ParamId, VectorId};

/// Unary operators representable in the minimal PDE expression schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
}

/// Binary arithmetic operators representable in the minimal PDE expression schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}

/// PDE operators callable from an equation expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperatorId {
    Laplacian,
    /// Convective transport `div(field, vector)` of a scalar field by a
    /// declared vector group.
    Div,
}

/// Residual expression tree of a PDE equation.
#[derive(Debug, Clone, PartialEq)]
pub enum PdeExpr {
    Const(f64),
    FieldRef(FieldId),
    ParamRef(ParamId),
    VectorRef(VectorId),
    Unary(UnaryOp, Box<PdeExpr>),
    Binary(BinaryOp, Box<PdeExpr>, Box<PdeExpr>),
    Call(OperatorId, Vec<PdeExpr>),
}

/// One equation represented by its residual expression.
#[derive(Debug, Clone, PartialEq)]
pub struct Equation {
    pub residual: PdeExpr,
}

impl Equation {
    pub fn new(residual: PdeExpr) -> Self {
        Self { residual }
    }
}
