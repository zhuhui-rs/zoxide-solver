//! FVM discretization of the steady scalar Laplacian equation.

use std::collections::HashMap;
use std::fmt;

use fvm_kernels::{
    assemble_dirichlet_boundary, assemble_internal_faces, assemble_neumann_boundary,
};
use linalg::{BlockCsrMatrix, BlockCsrPattern};
use pde_model::{BinaryOp, FieldId, OperatorId, PdeExpr, PdeModel};
use solver::binding::ResolvedProblem;
use solver::case_config::{BoundaryKind, SolverConfig};

use crate::boundary::{BoundaryGroup, ColoredBoundaryGroup};

/// Discretization features supported by an implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiscretizationCapabilities {
    pub scalar: bool,
    pub laplacian: bool,
    pub dirichlet: bool,
    pub neumann: bool,
    pub steady: bool,
}

/// Discretized steady linear problem ready for a linear solver.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscreteProblem {
    pub n_cells: usize,
    pub field_id: FieldId,
    pub field_name: String,
    pub matrix: BlockCsrMatrix,
    pub rhs: Vec<f64>,
    pub boundary_groups: Vec<ColoredBoundaryGroup>,
    pub solver: SolverConfig,
}

/// Structured discretization error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscretizationError {
    message: String,
}

impl DiscretizationError {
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

impl fmt::Display for DiscretizationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for DiscretizationError {}

/// Common discretization contract for real implementations and test doubles.
pub trait Discretization {
    /// Discretization capabilities.
    fn capabilities(&self) -> DiscretizationCapabilities;
    /// Discretize a resolved problem into a steady linear system.
    fn discretize(
        &self,
        resolved: &ResolvedProblem,
    ) -> Result<DiscreteProblem, DiscretizationError>;
}

/// Finite-volume discretization for scalar steady Laplace problems.
#[derive(Debug, Default, Clone, Copy)]
pub struct FvmDiscretization;

impl Discretization for FvmDiscretization {
    fn capabilities(&self) -> DiscretizationCapabilities {
        FvmDiscretization::capabilities(self)
    }

    fn discretize(
        &self,
        resolved: &ResolvedProblem,
    ) -> Result<DiscreteProblem, DiscretizationError> {
        FvmDiscretization::discretize(self, resolved)
    }
}

impl FvmDiscretization {
    /// Capabilities of the MVP FVM discretization.
    pub fn capabilities(&self) -> DiscretizationCapabilities {
        DiscretizationCapabilities {
            scalar: true,
            laplacian: true,
            dirichlet: true,
            neumann: true,
            steady: true,
        }
    }

    /// Lower the PDE model, assemble the fixed sparse matrix and RHS, and build boundary groups.
    pub fn discretize(
        &self,
        resolved: &ResolvedProblem,
    ) -> Result<DiscreteProblem, DiscretizationError> {
        let (field_id, field_name) = lower_laplacian_field(&resolved.model)?;
        for binding in &resolved.region_bindings {
            if binding.field != field_id {
                return Err(DiscretizationError::new(format!(
                    "boundary region '{}' references field '{}' which does not match PDE field '{}'",
                    binding.region, binding.field_name, field_name
                )));
            }
        }

        let topology = &resolved.geometry.topology;
        let mesh = &topology.mesh;
        let geometry = &resolved.geometry;
        let n_cells = topology.n_cells;
        let n_internal = topology.n_internal_faces;

        let edges: Vec<(usize, usize)> = (0..n_internal)
            .map(|face| (mesh.owner[face] as usize, mesh.neighbour[face] as usize))
            .collect();
        let pattern = BlockCsrPattern::from_symmetric_edges(n_cells, &edges)
            .expect("validated mesh adjacency forms a valid matrix pattern");
        let diag_slot: Vec<usize> = (0..n_cells)
            .map(|cell| {
                pattern
                    .slot(cell, cell)
                    .expect("pattern always contains diagonal entries")
            })
            .collect();

        let mut owner_internal = Vec::with_capacity(n_internal);
        let mut neighbour_internal = Vec::with_capacity(n_internal);
        let mut conductance_internal = Vec::with_capacity(n_internal);
        let mut owner_offdiag_slot = Vec::with_capacity(n_internal);
        let mut neighbour_offdiag_slot = Vec::with_capacity(n_internal);
        for face in 0..n_internal {
            let owner = mesh.owner[face] as usize;
            let neighbour = mesh.neighbour[face] as usize;
            let area = norm3(geometry.face_area_vectors[face]);
            let distance = norm3(sub3(
                geometry.cell_centers[neighbour],
                geometry.cell_centers[owner],
            ));
            owner_internal.push(owner);
            neighbour_internal.push(neighbour);
            conductance_internal.push(area / distance);
            owner_offdiag_slot.push(
                pattern
                    .slot(owner, neighbour)
                    .expect("symmetric pattern contains owner-neighbour slot"),
            );
            neighbour_offdiag_slot.push(
                pattern
                    .slot(neighbour, owner)
                    .expect("symmetric pattern contains neighbour-owner slot"),
            );
        }

        let bindings_by_name: HashMap<&str, _> = resolved
            .region_bindings
            .iter()
            .map(|binding| (binding.region.as_str(), binding))
            .collect();
        let mut dirichlet = GroupBuilder::new();
        let mut neumann = GroupBuilder::new();
        for patch in &mesh.boundaries {
            let binding = bindings_by_name
                .get(patch.name.as_str())
                .expect("resolved problem binds every mesh boundary region");
            let start = patch.start_face as usize;
            let end = start + patch.n_faces as usize;
            for face in start..end {
                let owner = mesh.owner[face] as usize;
                let area = norm3(geometry.face_area_vectors[face]);
                match binding.kind {
                    BoundaryKind::Dirichlet => {
                        let distance = norm3(sub3(
                            geometry.face_centers[face],
                            geometry.cell_centers[owner],
                        ));
                        dirichlet.push(face, owner, binding.value, area / distance);
                    }
                    BoundaryKind::Neumann => {
                        neumann.push(face, owner, binding.value, area);
                    }
                }
            }
        }

        let mut boundary_groups = Vec::new();
        if !dirichlet.face_ids.is_empty() {
            boundary_groups.push(dirichlet.finish(BoundaryKind::Dirichlet).into_colored());
        }
        if !neumann.face_ids.is_empty() {
            boundary_groups.push(neumann.finish(BoundaryKind::Neumann).into_colored());
        }

        let mut values = vec![0.0; pattern.nnz()];
        let mut rhs = vec![0.0; n_cells];
        assemble_internal_faces(
            0..n_internal,
            &owner_internal,
            &neighbour_internal,
            &conductance_internal,
            &diag_slot,
            &owner_offdiag_slot,
            &neighbour_offdiag_slot,
            &mut values,
        );
        for colored in &boundary_groups {
            let group = &colored.group;
            let range = 0..group.face_ids.len();
            match group.kind {
                BoundaryKind::Dirichlet => assemble_dirichlet_boundary(
                    range,
                    &group.owner_cells,
                    &group.coefficients,
                    &group.values,
                    &diag_slot,
                    &mut values,
                    &mut rhs,
                ),
                BoundaryKind::Neumann => assemble_neumann_boundary(
                    range,
                    &group.owner_cells,
                    &group.coefficients,
                    &group.values,
                    &mut rhs,
                ),
            }
        }

        let matrix = BlockCsrMatrix::with_values(pattern, values)
            .expect("assembled values length matches pattern");
        Ok(DiscreteProblem {
            n_cells,
            field_id,
            field_name,
            matrix,
            rhs,
            boundary_groups,
            solver: resolved.config.solver.clone(),
        })
    }
}

impl solver::steady::SteadyLinearProblem for DiscreteProblem {
    fn matrix(&self) -> &BlockCsrMatrix {
        &self.matrix
    }

    fn rhs(&self) -> &[f64] {
        &self.rhs
    }

    fn solver_config(&self) -> &SolverConfig {
        &self.solver
    }
}

fn lower_laplacian_field(model: &PdeModel) -> Result<(FieldId, String), DiscretizationError> {
    if model.dimension != 3 {
        return Err(unsupported_model(format!(
            "unsupported PDE dimension {}: only 3D is supported",
            model.dimension
        )));
    }
    if model.equations.len() != 1 {
        return Err(unsupported_model(format!(
            "unsupported equation count {}: exactly one equation is required",
            model.equations.len()
        )));
    }
    let residual = &model.equations[0].residual;
    let arguments = match residual {
        PdeExpr::Call(OperatorId::Laplacian, arguments) => arguments.as_slice(),
        PdeExpr::Binary(BinaryOp::Sub, left, right) if is_zero_const(right) => match &**left {
            PdeExpr::Call(OperatorId::Laplacian, arguments) => arguments.as_slice(),
            _ => return Err(unsupported_model("unsupported PDE equation")),
        },
        _ => return Err(unsupported_model("unsupported PDE equation")),
    };
    if arguments.len() != 1 {
        return Err(unsupported_model(
            "unsupported PDE equation: laplacian expects one field argument",
        ));
    }
    let PdeExpr::FieldRef(field_id) = &arguments[0] else {
        return Err(unsupported_model("unsupported PDE equation"));
    };
    let Some(field) = model.fields.iter().find(|field| field.id == *field_id) else {
        return Err(unsupported_model(format!(
            "PDE equation references undeclared field id {}",
            field_id.0
        )));
    };
    Ok((field.id, field.name.clone()))
}

fn unsupported_model(message: impl Into<String>) -> DiscretizationError {
    DiscretizationError::new(message)
}

fn is_zero_const(expr: &PdeExpr) -> bool {
    matches!(expr, PdeExpr::Const(value) if *value == 0.0)
}

struct GroupBuilder {
    face_ids: Vec<usize>,
    owner_cells: Vec<usize>,
    values: Vec<f64>,
    coefficients: Vec<f64>,
}

impl GroupBuilder {
    fn new() -> Self {
        Self {
            face_ids: Vec::new(),
            owner_cells: Vec::new(),
            values: Vec::new(),
            coefficients: Vec::new(),
        }
    }

    fn push(&mut self, face: usize, owner: usize, value: f64, coefficient: f64) {
        self.face_ids.push(face);
        self.owner_cells.push(owner);
        self.values.push(value);
        self.coefficients.push(coefficient);
    }

    fn finish(self, kind: BoundaryKind) -> BoundaryGroup {
        BoundaryGroup {
            kind,
            face_ids: self.face_ids,
            owner_cells: self.owner_cells,
            values: self.values,
            coefficients: self.coefficients,
        }
    }
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm3(vector: [f64; 3]) -> f64 {
    (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt()
}
