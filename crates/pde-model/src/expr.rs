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
    /// Divergence: one argument is vector divergence `div(vector)`
    /// (continuity); two arguments are convective transport
    /// `div(field, vector)`.
    Div,
    /// Component of the gradient: `grad(field, component)`, where the
    /// component index is dimension-neutral and stored as [`PdeExpr::Index`].
    Grad,
}

/// Residual expression tree of a PDE equation.
#[derive(Debug, Clone, PartialEq)]
pub enum PdeExpr {
    Const(f64),
    FieldRef(FieldId),
    /// Inline referenced tuple of declared scalar fields, e.g. `(Ux, Uy, Uz)`.
    FieldTuple(Vec<FieldId>),
    ParamRef(ParamId),
    VectorRef(VectorId),
    /// Dimension-neutral component/index argument for indexed operators such as
    /// `grad(P, 0)`.
    Index(usize),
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
