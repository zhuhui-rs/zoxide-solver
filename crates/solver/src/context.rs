//! Flat solver context owning validated geometry, fields and the linear system.

use std::collections::BTreeMap;

use linalg::BlockCsrMatrix;
use pde_model::FieldId;

use crate::case_config::SolverConfig;
use crate::mesh::ValidatedGeometry;
use crate::steady::SteadyLinearProblem;

/// Cell-centered scalar field stored in the solver context.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    pub id: FieldId,
    pub name: String,
    pub values: Vec<f64>,
}

error_macros::define_message_error! {
    /// Structured error for SolverContext state installation.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ContextError;
    fn new;
}

/// Flat owner of validated geometry, fields and the linear system.
#[derive(Debug)]
pub struct SolverContext {
    pub geometry: ValidatedGeometry,
    pub fields: BTreeMap<FieldId, Field>,
    pub matrix: Option<BlockCsrMatrix>,
    pub rhs: Vec<f64>,
    pub solver_config: Option<SolverConfig>,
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
        if matrix.pattern().n_rows() != self.n_cells() {
            return Err(ContextError::new(format!(
                "matrix rows {} do not match n_cells {}",
                matrix.pattern().n_rows(),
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

    /// Borrow the installed linear system as a read-only problem view for
    /// a solution strategy (the context owns data, not the solve orchestration).
    pub fn linear_problem(&self) -> Result<ContextLinearProblem<'_>, ContextError> {
        let matrix = self
            .matrix
            .as_ref()
            .ok_or_else(|| ContextError::new("SolverContext has no linear system installed"))?;
        let solver_config = self.solver_config.as_ref().ok_or_else(|| {
            ContextError::new("SolverContext has no solver configuration installed")
        })?;
        Ok(ContextLinearProblem {
            matrix,
            rhs: &self.rhs,
            solver_config,
        })
    }
}

/// Borrowed steady linear problem view over a SolverContext.
///
/// The strategy borrows this view; SolverContext does not own solve
/// orchestration.
#[derive(Debug, Clone, Copy)]
pub struct ContextLinearProblem<'a> {
    matrix: &'a BlockCsrMatrix,
    rhs: &'a [f64],
    solver_config: &'a SolverConfig,
}

impl<'a> SteadyLinearProblem for ContextLinearProblem<'a> {
    fn matrix(&self) -> &BlockCsrMatrix {
        self.matrix
    }

    fn rhs(&self) -> &[f64] {
        self.rhs
    }

    fn solver_config(&self) -> &SolverConfig {
        self.solver_config
    }
}
