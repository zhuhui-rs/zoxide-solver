//! FVM discretization of the steady scalar Laplacian equation.

use std::collections::HashMap;

use fvm_kernels::{
    assemble_convection_boundary_faces__first_order_upwind,
    assemble_convection_internal_faces__first_order_upwind,
    assemble_convection_neumann_boundary_faces__first_order_upwind, assemble_dirichlet_boundary,
    assemble_internal_faces, assemble_neumann_boundary, mass_flux_boundary_faces,
    mass_flux_internal_faces,
};
use linalg::{BlockCsrMatrix, BlockCsrPattern};
use pde_model::{BinaryOp, FieldId, OperatorId, PdeExpr, PdeModel, VectorId};
use solver::binding::ResolvedProblem;
use solver::case_config::{BoundaryKind, SolverConfig};
use solver::mesh::subtract3;

use crate::boundary::{BoundaryGroup, ColoredBoundaryGroup};

/// Discretization features supported by an implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiscretizationCapabilities {
    pub scalar: bool,
    pub laplacian: bool,
    pub convection: bool,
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

error_macros::define_message_error! {
    /// Structured discretization error.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct DiscretizationError;
    pub(crate) fn new;
}

/// Common discretization contract for real implementations and test doubles.
pub trait Discretization {
    /// Discretization output for this physics package (Q13 D1).
    type Output;
    /// Discretization capabilities.
    fn capabilities(&self) -> DiscretizationCapabilities;
    /// Discretize a resolved problem into this package's discrete problem.
    fn discretize(&self, resolved: &ResolvedProblem) -> Result<Self::Output, DiscretizationError>;
}

/// Finite-volume discretization for scalar steady Laplace problems.
#[derive(Debug, Default, Clone, Copy)]
pub struct FvmDiscretization;

impl Discretization for FvmDiscretization {
    type Output = DiscreteProblem;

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
            convection: true,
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
        let lowered = lower_model(&resolved.model)?;
        let (field_id, field_name) = (lowered.field_id, lowered.field_name.clone());
        for binding in &resolved.region_bindings {
            if binding.field != field_id {
                return Err(DiscretizationError::new(format!(
                    "boundary region '{}' references field '{}' which does not match PDE field '{}'",
                    binding.region, binding.field_name, field_name
                )));
            }
            if !matches!(
                binding.kind,
                BoundaryKind::Dirichlet | BoundaryKind::Neumann
            ) {
                return Err(DiscretizationError::new(format!(
                    "boundary kind `{}` is not supported by scalar FVM discretization",
                    binding.kind.as_str()
                )));
            }
        }
        let scalar_solver = resolved
            .config
            .role_solver(solver::case_config::SCALAR_SOLVER_ROLE)
            .ok_or_else(|| {
                DiscretizationError::new(
                    "case config must define [solver.scalar] for scalar discretization",
                )
            })?
            .linear_config();
        let velocity = if lowered.convection.is_some() {
            let flow = resolved.config.flow.ok_or_else(|| {
                DiscretizationError::new("model requires [flow] velocity for the convection term")
            })?;
            Some(flow.velocity)
        } else {
            None
        };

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
            let distance = norm3(subtract3(
                geometry.cell_centers[neighbour],
                geometry.cell_centers[owner],
            ));
            owner_internal.push(owner);
            neighbour_internal.push(neighbour);
            conductance_internal.push(area / distance * lowered.diffusion_gamma);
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
                if binding.kind == BoundaryKind::Dirichlet {
                    let distance = norm3(subtract3(
                        geometry.face_centers[face],
                        geometry.cell_centers[owner],
                    ));
                    dirichlet.push(
                        face,
                        owner,
                        binding.value,
                        area / distance * lowered.diffusion_gamma,
                    );
                } else {
                    neumann.push(face, owner, binding.value, area);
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
            if group.kind == BoundaryKind::Dirichlet {
                assemble_dirichlet_boundary(
                    range,
                    &group.owner_cells,
                    &group.coefficients,
                    &group.values,
                    &diag_slot,
                    &mut values,
                    &mut rhs,
                );
            } else {
                assemble_neumann_boundary(
                    range,
                    &group.owner_cells,
                    &group.coefficients,
                    &group.values,
                    &mut rhs,
                );
            }
        }

        if let Some(velocity) = velocity {
            let [ux, uy, uz] = velocity;
            let mut area_x = Vec::with_capacity(n_internal);
            let mut area_y = Vec::with_capacity(n_internal);
            let mut area_z = Vec::with_capacity(n_internal);
            for face in 0..n_internal {
                let area = geometry.face_area_vectors[face];
                area_x.push(area[0]);
                area_y.push(area[1]);
                area_z.push(area[2]);
            }
            let mut phi_internal = vec![0.0; n_internal];
            mass_flux_internal_faces(
                0..n_internal,
                &area_x,
                &area_y,
                &area_z,
                &mut phi_internal,
                ux,
                uy,
                uz,
            );
            assemble_convection_internal_faces__first_order_upwind(
                0..n_internal,
                &owner_internal,
                &neighbour_internal,
                &phi_internal,
                &diag_slot,
                &owner_offdiag_slot,
                &neighbour_offdiag_slot,
                &mut values,
            );

            let n_boundary = mesh.owner.len() - n_internal;
            let mut area_x = Vec::with_capacity(n_boundary);
            let mut area_y = Vec::with_capacity(n_boundary);
            let mut area_z = Vec::with_capacity(n_boundary);
            for face in n_internal..mesh.owner.len() {
                let area = geometry.face_area_vectors[face];
                area_x.push(area[0]);
                area_y.push(area[1]);
                area_z.push(area[2]);
            }
            let mut phi_boundary = vec![0.0; n_boundary];
            mass_flux_boundary_faces(
                0..n_boundary,
                &area_x,
                &area_y,
                &area_z,
                &mut phi_boundary,
                ux,
                uy,
                uz,
            );
            for colored in &boundary_groups {
                let group = &colored.group;
                let phi_group: Vec<f64> = group
                    .face_ids
                    .iter()
                    .map(|face| phi_boundary[face - n_internal])
                    .collect();
                if group.kind == BoundaryKind::Dirichlet {
                    assemble_convection_boundary_faces__first_order_upwind(
                        0..group.face_ids.len(),
                        &group.owner_cells,
                        &phi_group,
                        &group.values,
                        &diag_slot,
                        &mut values,
                        &mut rhs,
                    );
                } else {
                    assemble_convection_neumann_boundary_faces__first_order_upwind(
                        0..group.face_ids.len(),
                        &group.owner_cells,
                        &phi_group,
                        &diag_slot,
                        &mut values,
                    );
                }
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
            solver: scalar_solver,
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

/// Result of lowering a PDE model into FVM-executable form.
struct LoweredModel {
    field_id: FieldId,
    field_name: String,
    diffusion_gamma: f64,
    convection: Option<VectorId>,
}

fn lower_model(model: &PdeModel) -> Result<LoweredModel, DiscretizationError> {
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
    let body = match residual {
        PdeExpr::Binary(BinaryOp::Sub, left, right) if is_zero_const(right) => &**left,
        other => other,
    };
    // Pure diffusion: laplacian(field) = 0.
    if let PdeExpr::Call(OperatorId::Laplacian, arguments) = body {
        let field_id = single_field_argument(arguments)?;
        return finish_lowered(model, field_id, 1.0, None);
    }
    // Convection-diffusion: div(field, vector) - [gamma *] laplacian(field) = 0.
    if let PdeExpr::Binary(BinaryOp::Sub, left, right) = body {
        if let PdeExpr::Call(OperatorId::Div, arguments) = &**left {
            let (field_id, vector_id) = div_arguments(model, arguments)?;
            let (diffusion_field, gamma) = diffusion_term(right)?;
            if diffusion_field != field_id {
                return Err(unsupported_model(
                    "unsupported PDE equation: convection and diffusion must use the same field",
                ));
            }
            return finish_lowered(model, field_id, gamma, Some(vector_id));
        }
    }
    Err(unsupported_model("unsupported PDE equation"))
}

fn finish_lowered(
    model: &PdeModel,
    field_id: FieldId,
    gamma: f64,
    convection: Option<VectorId>,
) -> Result<LoweredModel, DiscretizationError> {
    let Some(field) = model.fields.iter().find(|field| field.id == field_id) else {
        return Err(unsupported_model(format!(
            "PDE equation references undeclared field id {}",
            field_id.0
        )));
    };
    Ok(LoweredModel {
        field_id: field.id,
        field_name: field.name.clone(),
        diffusion_gamma: gamma,
        convection,
    })
}

fn single_field_argument(arguments: &[PdeExpr]) -> Result<FieldId, DiscretizationError> {
    if arguments.len() != 1 {
        return Err(unsupported_model(
            "unsupported PDE equation: laplacian expects one field argument",
        ));
    }
    match &arguments[0] {
        PdeExpr::FieldRef(field_id) => Ok(*field_id),
        _ => Err(unsupported_model("unsupported PDE equation")),
    }
}

fn div_arguments(
    model: &PdeModel,
    arguments: &[PdeExpr],
) -> Result<(FieldId, VectorId), DiscretizationError> {
    if arguments.len() != 2 {
        return Err(unsupported_model(
            "unsupported PDE equation: div expects field and vector arguments",
        ));
    }
    match (&arguments[0], &arguments[1]) {
        (PdeExpr::FieldRef(field_id), PdeExpr::VectorRef(vector_id)) => {
            if !model.vectors.iter().any(|vector| vector.id == *vector_id) {
                return Err(unsupported_model(format!(
                    "PDE equation references undeclared vector id {}",
                    vector_id.0
                )));
            }
            Ok((*field_id, *vector_id))
        }
        _ => Err(unsupported_model("unsupported PDE equation")),
    }
}

fn diffusion_term(expr: &PdeExpr) -> Result<(FieldId, f64), DiscretizationError> {
    match expr {
        PdeExpr::Call(OperatorId::Laplacian, arguments) => {
            let field_id = single_field_argument(arguments)?;
            Ok((field_id, 1.0))
        }
        PdeExpr::Binary(BinaryOp::Mul, coefficient, call) => {
            let PdeExpr::Const(gamma) = **coefficient else {
                return Err(unsupported_model(
                    "unsupported PDE equation: diffusion coefficient must be a constant",
                ));
            };
            if !gamma.is_finite() {
                return Err(unsupported_model(
                    "unsupported PDE equation: diffusion coefficient must be finite",
                ));
            }
            let (field_id, inner) = diffusion_term(call)?;
            let combined = gamma * inner;
            if !combined.is_finite() {
                return Err(unsupported_model(
                    "unsupported PDE equation: diffusion coefficient must be finite",
                ));
            }
            Ok((field_id, combined))
        }
        _ => Err(unsupported_model("unsupported PDE equation")),
    }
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

fn norm3(vector: [f64; 3]) -> f64 {
    (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt()
}
