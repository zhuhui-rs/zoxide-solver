//! Flat solver context owning validated geometry, fields, matrix and workspace.

use std::collections::BTreeMap;
use std::fmt;

use linalg::BlockCsrMatrix;
use pde_model::FieldId;

use crate::case_config::SolverConfig;
use crate::mesh::ValidatedGeometry;
use crate::steady::{SolveError, SteadyLinearSolve, SteadySolution};

/// Cell-centered scalar field stored in the solver context.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    pub id: FieldId,
    pub name: String,
    pub values: Vec<f64>,
}

/// Explicit reusable solver scratch buffers.
#[derive(Debug, Clone, PartialEq)]
pub struct Workspace {
    pub residual: Vec<f64>,
    pub preconditioned: Vec<f64>,
    pub direction: Vec<f64>,
    pub matrix_vector: Vec<f64>,
    pub scratch: Vec<f64>,
}

impl Workspace {
    /// Allocate zeroed workspace buffers sized for a cell count.
    pub fn for_cells(n_cells: usize) -> Self {
        Self {
            residual: vec![0.0; n_cells],
            preconditioned: vec![0.0; n_cells],
            direction: vec![0.0; n_cells],
            matrix_vector: vec![0.0; n_cells],
            scratch: vec![0.0; n_cells],
        }
    }

    /// Number of cells covered by the workspace buffers.
    pub fn n_cells(&self) -> usize {
        self.residual.len()
    }
}

/// Structured error for SolverContext state installation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextError {
    message: String,
}

impl ContextError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Human-readable diagnostic message.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for ContextError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ContextError {}

/// Flat owner of validated geometry, fields, linear system and workspace.
#[derive(Debug)]
pub struct SolverContext {
    pub geometry: ValidatedGeometry,
    pub fields: BTreeMap<FieldId, Field>,
    pub matrix: Option<BlockCsrMatrix>,
    pub rhs: Vec<f64>,
    pub solver_config: Option<SolverConfig>,
    pub workspace: Workspace,
}

impl SolverContext {
    /// Create an empty context for a validated geometry.
    pub fn new(geometry: ValidatedGeometry) -> Self {
        let n_cells = geometry.topology.n_cells;
        Self {
            geometry,
            fields: BTreeMap::new(),
            matrix: None,
            rhs: vec![0.0; n_cells],
            solver_config: None,
            workspace: Workspace::for_cells(n_cells),
        }
    }

    /// Number of cells in the context geometry.
    pub fn n_cells(&self) -> usize {
        self.geometry.topology.n_cells
    }

    /// Install a cell field after checking its length.
    pub fn set_field(&mut self, field: Field) -> Result<(), ContextError> {
        if field.values.len() != self.n_cells() {
            return Err(ContextError::new(format!(
                "field '{}' length {} does not match n_cells {}",
                field.name,
                field.values.len(),
                self.n_cells()
            )));
        }
        self.fields.insert(field.id, field);
        Ok(())
    }

    /// Borrow a field by id.
    pub fn field(&self, id: FieldId) -> Option<&Field> {
        self.fields.get(&id)
    }

    /// Mutably borrow a field by id.
    pub fn field_mut(&mut self, id: FieldId) -> Option<&mut Field> {
        self.fields.get_mut(&id)
    }

    /// Install the linear system and solver configuration after shape checks.
    pub fn set_linear_system(
        &mut self,
        matrix: BlockCsrMatrix,
        rhs: Vec<f64>,
        solver_config: SolverConfig,
    ) -> Result<(), ContextError> {
        if matrix.pattern.n_rows != self.n_cells() {
            return Err(ContextError::new(format!(
                "matrix rows {} do not match n_cells {}",
                matrix.pattern.n_rows,
                self.n_cells()
            )));
        }
        if rhs.len() != self.n_cells() {
            return Err(ContextError::new(format!(
                "rhs length {} does not match n_cells {}",
                rhs.len(),
                self.n_cells()
            )));
        }
        self.matrix = Some(matrix);
        self.rhs = rhs;
        self.solver_config = Some(solver_config);
        Ok(())
    }

    /// Solve the installed steady linear system with SteadyLinearSolve.
    pub fn solve_steady(&mut self) -> Result<SteadySolution, SolveError> {
        let matrix = self
            .matrix
            .as_ref()
            .ok_or_else(|| SolveError::new("SolverContext has no linear system installed"))?;
        let solver_config = self.solver_config.as_ref().ok_or_else(|| {
            SolveError::new("SolverContext has no solver configuration installed")
        })?;
        SteadyLinearSolve.solve_linear(matrix, &self.rhs, solver_config)
    }
}
