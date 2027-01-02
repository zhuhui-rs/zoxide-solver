//! Steady incompressible SIMPLE core for orthogonal FVM grids (S10).
//!
//! This module owns the NS discrete operators (shared momentum matrix,
//! Rhie-Chow face fluxes, pressure-correction operator) and the segregated
//! SIMPLE outer loop. CaseConfig v2 / NS physics-package mapping lands in S11;
//! here the inputs are explicit per-patch primitive conditions.

use std::collections::BTreeMap;

use fvm_kernels::{
    assemble_boundary_diagonal, assemble_convection_internal_faces__first_order_upwind,
    assemble_internal_faces, assemble_momentum_dirichlet_boundary__first_order_upwind,
    assemble_momentum_neumann_boundary, correct_cell_velocity, correct_mass_flux_internal_faces,
    correct_pressure_boundary_flux, relax_momentum, rhie_chow_flux_internal_faces,
    rhie_chow_pressure_boundary_flux,
};
use linalg::{norm, BlockCsrMatrix, BlockCsrPattern};
use solver::binding::ResolvedProblem;
use solver::case_config::{BoundaryKind, SolverConfig, SolverMethod};
use solver::mesh::{subtract3, ValidatedGeometry};
use solver::steady::SteadyLinearSolve;

use crate::discretization::{
    adjacency_pattern, Discretization, DiscretizationCapabilities, DiscretizationError,
};
use crate::gradient::{CellGradient, WlsGradientGeometry};

error_macros::define_message_error! {
    /// Structured error returned by the SIMPLE core.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct SimpleError;
    fn new;
}

fn empty_vecs<T, const N: usize>(capacity: usize) -> [Vec<T>; N] {
    std::array::from_fn(|_| Vec::with_capacity(capacity))
}

fn build_matrix(pattern: BlockCsrPattern, values: Vec<f64>) -> Result<BlockCsrMatrix, SimpleError> {
    BlockCsrMatrix::with_values(pattern, values).map_err(|error| SimpleError::new(error.message()))
}

/// Boundary condition for one scalar field/component on a mesh patch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FieldBoundary {
    pub kind: BoundaryKind,
    pub value: f64,
}

impl FieldBoundary {
    /// Dirichlet boundary with the given value.
    pub fn dirichlet(value: f64) -> Self {
        Self {
            kind: BoundaryKind::Dirichlet,
            value,
        }
    }

    /// Neumann boundary with the given value.
    pub fn neumann(value: f64) -> Self {
        Self {
            kind: BoundaryKind::Neumann,
            value,
        }
    }
}

/// Primitive boundary specification for one mesh patch in the S10 SIMPLE core.
///
/// S11 maps composite physical kinds (wall/velocity-inlet/pressure-outlet) onto
/// these per-component primitive conditions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowPatchBoundary {
    pub velocity: [FieldBoundary; 3],
    pub pressure: FieldBoundary,
}

impl FlowPatchBoundary {
    /// All three velocity components share one Dirichlet value (for example a
    /// no-slip wall or a uniform velocity patch).
    pub fn velocity_dirichlet(velocity: [f64; 3]) -> Self {
        Self {
            velocity: [
                FieldBoundary::dirichlet(velocity[0]),
                FieldBoundary::dirichlet(velocity[1]),
                FieldBoundary::dirichlet(velocity[2]),
            ],
            pressure: FieldBoundary::neumann(0.0),
        }
    }

    /// Fixed-pressure boundary with zero-gradient (Neumann) velocity, used by
    /// pressure inlets/outlets.
    pub fn pressure_dirichlet(pressure: f64) -> Self {
        Self {
            velocity: [
                FieldBoundary::neumann(0.0),
                FieldBoundary::neumann(0.0),
                FieldBoundary::neumann(0.0),
            ],
            pressure: FieldBoundary::dirichlet(pressure),
        }
    }
}

/// Explicit pressure reference cell and value for closed domains (Q7).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PressureReference {
    pub cell: usize,
    pub value: f64,
}

/// Settings for the SIMPLE core (S10).
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleSettings {
    pub density: f64,
    pub viscosity: f64,
    pub velocity_relaxation: f64,
    pub pressure_relaxation: f64,
    pub momentum_tolerance: f64,
    pub continuity_tolerance: f64,
    pub continuity_absolute_tolerance: f64,
    pub max_iterations: usize,
    pub pressure_reference: Option<PressureReference>,
    pub momentum_solver: SolverConfig,
    pub pressure_solver: SolverConfig,
}

/// Cell-centered SIMPLE state: three velocity components (SoA) and pressure.
#[derive(Debug, Clone, PartialEq)]
pub struct FlowFields {
    pub velocity: [Vec<f64>; 3],
    pub pressure: Vec<f64>,
}

impl FlowFields {
    /// Zero-initialized fields for `n_cells` cells.
    pub fn zeros(n_cells: usize) -> Self {
        Self {
            velocity: [vec![0.0; n_cells], vec![0.0; n_cells], vec![0.0; n_cells]],
            pressure: vec![0.0; n_cells],
        }
    }
}

/// Precomputed shared momentum matrix and RHS arrays.
#[derive(Debug, Clone, PartialEq)]
pub struct MomentumSystem {
    pub matrix: BlockCsrMatrix,
    pub rhs_x: Vec<f64>,
    pub rhs_y: Vec<f64>,
    pub rhs_z: Vec<f64>,
    /// Relaxed momentum diagonal coefficient per cell (used for pressure-velocity coupling).
    pub diagonal: Vec<f64>,
}

/// Rhie-Chow face-flux result for internal faces.
#[derive(Debug, Clone, PartialEq)]
pub struct RhieChowFlux {
    /// Mass flux for each internal face (positive owner -> neighbour).
    pub internal_flux: Vec<f64>,
    /// Interpolated momentum inverse diagonal `D_f`.
    pub face_d: Vec<f64>,
    /// Pressure-correction face coefficient `rho * D_f * A_f / d_f`.
    pub face_g: Vec<f64>,
}

/// Pressure-correction system with the reference cell pinned.
#[derive(Debug, Clone, PartialEq)]
pub struct PressureCorrectionSystem {
    pub matrix: BlockCsrMatrix,
    pub rhs: Vec<f64>,
    /// Cell net outflow (positive = mass leaving the cell) before correction.
    pub continuity: Vec<f64>,
    pub face_g: Vec<f64>,
}

/// Result of a SIMPLE solve.
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleSolution {
    pub fields: FlowFields,
    pub iterations: usize,
    pub momentum_residual_history: Vec<f64>,
    pub continuity_residual_history: Vec<f64>,
    pub converged: bool,
}

/// FVM discrete operators for the steady incompressible SIMPLE core.
#[derive(Debug, Clone, PartialEq)]
pub struct NsDiscreteProblem {
    pub n_cells: usize,
    pub n_internal_faces: usize,
    settings: SimpleSettings,
    pressure_reference: Option<PressureReference>,
    wls: WlsGradientGeometry,
    momentum_pattern: BlockCsrPattern,
    pressure_pattern: BlockCsrPattern,
    diag_slot: Vec<usize>,
    owner_offdiag_slot: Vec<usize>,
    neighbour_offdiag_slot: Vec<usize>,
    cell_volumes: Vec<f64>,
    internal_owner: Vec<usize>,
    internal_neighbour: Vec<usize>,
    internal_area: Vec<f64>,
    internal_area_x: Vec<f64>,
    internal_area_y: Vec<f64>,
    internal_area_z: Vec<f64>,
    internal_distance: Vec<f64>,
    internal_face_weight: Vec<f64>,
    internal_diffusion: Vec<f64>,
    boundary_owner: Vec<usize>,
    boundary_diffusion: Vec<f64>,
    boundary_velocity_x: Vec<f64>,
    boundary_velocity_y: Vec<f64>,
    boundary_velocity_z: Vec<f64>,
    boundary_mass_flux: Vec<f64>,
    pressure_boundary_owner: Vec<usize>,
    pressure_boundary_area: Vec<f64>,
    pressure_boundary_area_x: Vec<f64>,
    pressure_boundary_area_y: Vec<f64>,
    pressure_boundary_area_z: Vec<f64>,
    pressure_boundary_distance: Vec<f64>,
    pressure_boundary_value: Vec<f64>,
}

/// Primitive patch role accepted by the SIMPLE core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PatchKind {
    /// Velocity Dirichlet with zero-gradient (Neumann) pressure.
    VelocityDirichlet,
    /// Zero-gradient (Neumann) velocity with fixed Dirichlet pressure.
    PressureDirichlet,
}

impl NsDiscreteProblem {
    /// Validate geometry, boundary data and settings; precompute static FVM operators.
    pub fn build(
        geometry: &ValidatedGeometry,
        boundaries: &BTreeMap<String, FlowPatchBoundary>,
        settings: SimpleSettings,
    ) -> Result<Self, SimpleError> {
        let topology = &geometry.topology;
        let mesh = &topology.mesh;
        let n_cells = topology.n_cells;
        let n_internal = topology.n_internal_faces;

        validate_patch_names(mesh, boundaries)?;
        let patch_kinds: Vec<PatchKind> = mesh
            .boundaries
            .iter()
            .map(|patch| {
                let boundary = boundaries
                    .get(&patch.name)
                    .expect("validated boundary map covers every patch");
                validate_patch_boundary(&patch.name, boundary)
            })
            .collect::<Result<_, _>>()?;
        let has_pressure_boundaries = patch_kinds.contains(&PatchKind::PressureDirichlet);
        let pressure_reference = validate_settings(&settings, n_cells, has_pressure_boundaries)?;

        let wls = WlsGradientGeometry::build(geometry)
            .map_err(|error| SimpleError::new(error.message()))?;

        let momentum_pattern = adjacency_pattern(mesh, n_cells, n_internal)
            .map_err(|error| SimpleError::new(error.message()))?;
        let pressure_pattern = momentum_pattern.clone();
        let diag_slot: Vec<usize> = (0..n_cells)
            .map(|cell| {
                momentum_pattern
                    .slot(cell, cell)
                    .expect("symmetric pattern always contains diagonal entries")
            })
            .collect();

        let [mut internal_area_x, mut internal_area_y, mut internal_area_z, mut internal_distance, mut internal_face_weight, mut internal_diffusion] =
            empty_vecs::<f64, 6>(n_internal);
        let [mut internal_owner, mut internal_neighbour, mut owner_offdiag_slot, mut neighbour_offdiag_slot] =
            empty_vecs::<usize, 4>(n_internal);
        let mut internal_area = Vec::with_capacity(n_internal);

        for face in 0..n_internal {
            let owner = mesh.owner[face] as usize;
            let neighbour = mesh.neighbour[face] as usize;
            let area_vector = geometry.face_area_vectors[face];
            let area = vector_length(area_vector);
            let distance = vector_length(subtract3(
                geometry.cell_centers[neighbour],
                geometry.cell_centers[owner],
            ));
            internal_owner.push(owner);
            internal_neighbour.push(neighbour);
            internal_area.push(area);
            internal_area_x.push(area_vector[0]);
            internal_area_y.push(area_vector[1]);
            internal_area_z.push(area_vector[2]);
            internal_distance.push(distance);
            let face_center = geometry.face_centers[face];
            let owner_to_face = vector_length(subtract3(face_center, geometry.cell_centers[owner]));
            let face_to_neighbour =
                vector_length(subtract3(geometry.cell_centers[neighbour], face_center));
            let total = owner_to_face + face_to_neighbour;
            let weight = if total > 0.0 {
                face_to_neighbour / total
            } else {
                0.5
            };
            internal_face_weight.push(weight);
            internal_diffusion.push(settings.viscosity * area / distance);
            owner_offdiag_slot.push(
                momentum_pattern
                    .slot(owner, neighbour)
                    .expect("symmetric pattern contains owner-neighbour slot"),
            );
            neighbour_offdiag_slot.push(
                momentum_pattern
                    .slot(neighbour, owner)
                    .expect("symmetric pattern contains neighbour-owner slot"),
            );
        }
        let mut boundary_owner = Vec::new();
        let [mut boundary_diffusion, mut boundary_velocity_x, mut boundary_velocity_y, mut boundary_velocity_z, mut boundary_mass_flux] =
            empty_vecs::<f64, 5>(0);
        let mut pressure_boundary_owner = Vec::new();
        let [mut pressure_boundary_area, mut pressure_boundary_area_x, mut pressure_boundary_area_y, mut pressure_boundary_area_z, mut pressure_boundary_distance, mut pressure_boundary_value] =
            empty_vecs::<f64, 6>(0);

        for (patch, patch_kind) in mesh.boundaries.iter().zip(patch_kinds.iter()) {
            let boundary = boundaries
                .get(&patch.name)
                .expect("validated boundary map covers every patch");
            let start = patch.start_face as usize;
            let end = start + patch.n_faces as usize;
            match patch_kind {
                PatchKind::VelocityDirichlet => {
                    let vx = boundary.velocity[0].value;
                    let vy = boundary.velocity[1].value;
                    let vz = boundary.velocity[2].value;
                    for face in start..end {
                        let owner = mesh.owner[face] as usize;
                        let area_vector = geometry.face_area_vectors[face];
                        let area = vector_length(area_vector);
                        let distance = vector_length(subtract3(
                            geometry.face_centers[face],
                            geometry.cell_centers[owner],
                        ));
                        boundary_owner.push(owner);
                        boundary_diffusion.push(settings.viscosity * area / distance);
                        boundary_velocity_x.push(vx);
                        boundary_velocity_y.push(vy);
                        boundary_velocity_z.push(vz);
                        boundary_mass_flux.push(
                            settings.density
                                * (vx * area_vector[0] + vy * area_vector[1] + vz * area_vector[2]),
                        );
                    }
                }
                PatchKind::PressureDirichlet => {
                    for face in start..end {
                        let owner = mesh.owner[face] as usize;
                        let area_vector = geometry.face_area_vectors[face];
                        let area = vector_length(area_vector);
                        let distance = vector_length(subtract3(
                            geometry.face_centers[face],
                            geometry.cell_centers[owner],
                        ));
                        pressure_boundary_owner.push(owner);
                        pressure_boundary_area.push(area);
                        pressure_boundary_area_x.push(area_vector[0]);
                        pressure_boundary_area_y.push(area_vector[1]);
                        pressure_boundary_area_z.push(area_vector[2]);
                        pressure_boundary_distance.push(distance);
                        pressure_boundary_value.push(boundary.pressure.value);
                    }
                }
            }
        }

        Ok(Self {
            n_cells,
            n_internal_faces: n_internal,
            settings,
            pressure_reference,
            wls,
            momentum_pattern,
            pressure_pattern,
            diag_slot,
            owner_offdiag_slot,
            neighbour_offdiag_slot,
            cell_volumes: geometry.cell_volumes.clone(),
            internal_owner,
            internal_neighbour,
            internal_area,
            internal_area_x,
            internal_area_y,
            internal_area_z,
            internal_distance,
            internal_face_weight,
            internal_diffusion,
            boundary_owner,
            boundary_diffusion,
            boundary_velocity_x,
            boundary_velocity_y,
            boundary_velocity_z,
            boundary_mass_flux,
            pressure_boundary_owner,
            pressure_boundary_area,
            pressure_boundary_area_x,
            pressure_boundary_area_y,
            pressure_boundary_area_z,
            pressure_boundary_distance,
            pressure_boundary_value,
        })
    }

    /// Read-only SIMPLE settings captured at build time.
    pub fn settings(&self) -> &SimpleSettings {
        &self.settings
    }

    /// Compute the WLS cell gradient of a cell-centered field.
    pub fn compute_gradient(&self, field: &[f64]) -> Result<CellGradient, SimpleError> {
        self.wls
            .compute_gradient(field)
            .map_err(|error| SimpleError::new(error.message()))
    }

    /// Pressure-boundary conductances `rho * D_P * |A| / d_b` at the current
    /// momentum inverse diagonal `d_momentum`.
    pub fn pressure_boundary_conductance(
        &self,
        d_momentum: &[f64],
    ) -> Result<Vec<f64>, SimpleError> {
        if d_momentum.len() != self.n_cells {
            return Err(SimpleError::new(format!(
                "d_momentum length {} does not match n_cells {}",
                d_momentum.len(),
                self.n_cells
            )));
        }
        let mut conductance = Vec::with_capacity(self.pressure_boundary_owner.len());
        for index in 0..self.pressure_boundary_owner.len() {
            let owner = self.pressure_boundary_owner[index];
            conductance.push(
                self.settings.density * d_momentum[owner] * self.pressure_boundary_area[index]
                    / self.pressure_boundary_distance[index],
            );
        }
        Ok(conductance)
    }

    /// Rhie-Chow base mass flux on pressure-Dirichlet boundary faces.
    pub fn compute_pressure_boundary_flux(
        &self,
        fields: &FlowFields,
        gradient: &CellGradient,
        d_momentum: &[f64],
    ) -> Result<Vec<f64>, SimpleError> {
        validate_fields(fields, self.n_cells)?;
        if gradient.x.len() != self.n_cells
            || gradient.y.len() != self.n_cells
            || gradient.z.len() != self.n_cells
        {
            return Err(SimpleError::new(
                "pressure gradient length does not match n_cells",
            ));
        }
        let conductance = self.pressure_boundary_conductance(d_momentum)?;
        let mut flux = vec![0.0; self.pressure_boundary_owner.len()];
        rhie_chow_pressure_boundary_flux(
            0..self.pressure_boundary_owner.len(),
            &self.pressure_boundary_owner,
            &self.pressure_boundary_area_x,
            &self.pressure_boundary_area_y,
            &self.pressure_boundary_area_z,
            &conductance,
            d_momentum,
            &self.pressure_boundary_value,
            self.settings.density,
            &fields.pressure,
            &gradient.x,
            &gradient.y,
            &gradient.z,
            &fields.velocity[0],
            &fields.velocity[1],
            &fields.velocity[2],
            &mut flux,
        );
        Ok(flux)
    }

    /// Assemble the shared momentum matrix and three RHS arrays for one outer iteration.
    ///
    /// Closed-domain problems (velocity-Dirichlet boundaries only) can use
    /// this shorthand; pressure-boundary problems must call
    /// [`Self::assemble_momentum_with_boundaries`] with explicit boundary flux.
    pub fn assemble_momentum(
        &self,
        fields: &FlowFields,
        mass_flux: &[f64],
    ) -> Result<MomentumSystem, SimpleError> {
        if !self.pressure_boundary_owner.is_empty() {
            return Err(SimpleError::new(
                "pressure-boundary SIMPLE problems require pressure boundary flux; use assemble_momentum_with_boundaries",
            ));
        }
        self.assemble_momentum_with_boundaries(fields, mass_flux, &[])
    }

    /// Assemble momentum using explicit pressure-Dirichlet boundary mass fluxes.
    pub fn assemble_momentum_with_boundaries(
        &self,
        fields: &FlowFields,
        mass_flux: &[f64],
        pressure_boundary_flux: &[f64],
    ) -> Result<MomentumSystem, SimpleError> {
        validate_fields(fields, self.n_cells)?;
        let gradient = self.compute_gradient(&fields.pressure)?;
        self.assemble_momentum_with_gradient(fields, mass_flux, pressure_boundary_flux, &gradient)
    }

    fn assemble_momentum_with_gradient(
        &self,
        fields: &FlowFields,
        mass_flux: &[f64],
        pressure_boundary_flux: &[f64],
        gradient: &CellGradient,
    ) -> Result<MomentumSystem, SimpleError> {
        if mass_flux.len() != self.n_internal_faces {
            return Err(SimpleError::new(format!(
                "internal mass flux length {} does not match n_internal_faces {}",
                mass_flux.len(),
                self.n_internal_faces
            )));
        }
        if pressure_boundary_flux.len() != self.pressure_boundary_owner.len() {
            return Err(SimpleError::new(format!(
                "pressure boundary flux length {} does not match pressure boundary faces {}",
                pressure_boundary_flux.len(),
                self.pressure_boundary_owner.len()
            )));
        }
        let n_cells = self.n_cells;
        let mut values = vec![0.0; self.momentum_pattern.nnz()];
        let mut rhs_x = vec![0.0; n_cells];
        let mut rhs_y = vec![0.0; n_cells];
        let mut rhs_z = vec![0.0; n_cells];

        assemble_internal_faces(
            0..self.n_internal_faces,
            &self.internal_owner,
            &self.internal_neighbour,
            &self.internal_diffusion,
            &self.diag_slot,
            &self.owner_offdiag_slot,
            &self.neighbour_offdiag_slot,
            &mut values,
        );
        assemble_convection_internal_faces__first_order_upwind(
            0..self.n_internal_faces,
            &self.internal_owner,
            &self.internal_neighbour,
            mass_flux,
            &self.diag_slot,
            &self.owner_offdiag_slot,
            &self.neighbour_offdiag_slot,
            &mut values,
        );
        let n_boundary = self.boundary_owner.len();
        assemble_momentum_dirichlet_boundary__first_order_upwind(
            0..n_boundary,
            &self.boundary_owner,
            &self.boundary_diffusion,
            &self.boundary_mass_flux,
            &self.boundary_velocity_x,
            &self.boundary_velocity_y,
            &self.boundary_velocity_z,
            &self.diag_slot,
            &mut values,
            &mut rhs_x,
            &mut rhs_y,
            &mut rhs_z,
        );
        assemble_momentum_neumann_boundary(
            0..self.pressure_boundary_owner.len(),
            &self.pressure_boundary_owner,
            pressure_boundary_flux,
            &self.diag_slot,
            &mut values,
        );
        relax_momentum(
            0..n_cells,
            &self.diag_slot,
            &self.cell_volumes,
            &gradient.x,
            &gradient.y,
            &gradient.z,
            &fields.velocity[0],
            &fields.velocity[1],
            &fields.velocity[2],
            self.settings.velocity_relaxation,
            &mut values,
            &mut rhs_x,
            &mut rhs_y,
            &mut rhs_z,
        );

        let diagonal: Vec<f64> = self.diag_slot.iter().map(|&slot| values[slot]).collect();
        let matrix = build_matrix(self.momentum_pattern.clone(), values)?;
        Ok(MomentumSystem {
            matrix,
            rhs_x,
            rhs_y,
            rhs_z,
            diagonal,
        })
    }

    /// Compute Rhie-Chow internal-face mass fluxes from current fields and momentum `D_P`.
    pub fn compute_rhie_chow_flux(
        &self,
        fields: &FlowFields,
        gradient: &CellGradient,
        d_momentum: &[f64],
    ) -> Result<RhieChowFlux, SimpleError> {
        validate_fields(fields, self.n_cells)?;
        if gradient.x.len() != self.n_cells
            || gradient.y.len() != self.n_cells
            || gradient.z.len() != self.n_cells
        {
            return Err(SimpleError::new(
                "pressure gradient length does not match n_cells",
            ));
        }
        if d_momentum.len() != self.n_cells {
            return Err(SimpleError::new(format!(
                "d_momentum length {} does not match n_cells {}",
                d_momentum.len(),
                self.n_cells
            )));
        }
        let n_internal = self.n_internal_faces;
        let mut face_d = vec![0.0; n_internal];
        let mut face_g = vec![0.0; n_internal];
        for face in 0..n_internal {
            let owner = self.internal_owner[face];
            let neighbour = self.internal_neighbour[face];
            let weight = self.internal_face_weight[face];
            let d_face = weight * d_momentum[owner] + (1.0 - weight) * d_momentum[neighbour];
            face_d[face] = d_face;
            face_g[face] = self.settings.density * d_face * self.internal_area[face]
                / self.internal_distance[face];
        }
        let mut internal_flux = vec![0.0; n_internal];
        rhie_chow_flux_internal_faces(
            0..n_internal,
            &self.internal_owner,
            &self.internal_neighbour,
            &self.internal_face_weight,
            &self.internal_area_x,
            &self.internal_area_y,
            &self.internal_area_z,
            &face_d,
            &face_g,
            self.settings.density,
            &fields.pressure,
            &gradient.x,
            &gradient.y,
            &gradient.z,
            &fields.velocity[0],
            &fields.velocity[1],
            &fields.velocity[2],
            &mut internal_flux,
        );
        Ok(RhieChowFlux {
            internal_flux,
            face_d,
            face_g,
        })
    }

    /// Assemble the pinned-SPD pressure-correction system for one outer iteration.
    pub fn assemble_pressure_correction(
        &self,
        face_g: &[f64],
        pressure_boundary_g: &[f64],
        internal_flux: &[f64],
        pressure_boundary_flux: &[f64],
    ) -> Result<PressureCorrectionSystem, SimpleError> {
        if face_g.len() != self.n_internal_faces {
            return Err(SimpleError::new(format!(
                "face_g length {} does not match n_internal_faces {}",
                face_g.len(),
                self.n_internal_faces
            )));
        }
        if pressure_boundary_g.len() != self.pressure_boundary_owner.len() {
            return Err(SimpleError::new(format!(
                "pressure boundary conductance length {} does not match pressure boundary faces {}",
                pressure_boundary_g.len(),
                self.pressure_boundary_owner.len()
            )));
        }
        if internal_flux.len() != self.n_internal_faces {
            return Err(SimpleError::new(format!(
                "internal flux length {} does not match n_internal_faces {}",
                internal_flux.len(),
                self.n_internal_faces
            )));
        }
        if pressure_boundary_flux.len() != self.pressure_boundary_owner.len() {
            return Err(SimpleError::new(format!(
                "pressure boundary flux length {} does not match pressure boundary faces {}",
                pressure_boundary_flux.len(),
                self.pressure_boundary_owner.len()
            )));
        }
        let n_cells = self.n_cells;
        let mut values = vec![0.0; self.pressure_pattern.nnz()];
        assemble_internal_faces(
            0..self.n_internal_faces,
            &self.internal_owner,
            &self.internal_neighbour,
            face_g,
            &self.diag_slot,
            &self.owner_offdiag_slot,
            &self.neighbour_offdiag_slot,
            &mut values,
        );
        assemble_boundary_diagonal(
            0..self.pressure_boundary_owner.len(),
            &self.pressure_boundary_owner,
            pressure_boundary_g,
            &self.diag_slot,
            &mut values,
        );

        let mut continuity = vec![0.0; n_cells];
        for ((&owner, &neighbour), &flux) in self
            .internal_owner
            .iter()
            .zip(self.internal_neighbour.iter())
            .zip(internal_flux.iter())
        {
            continuity[owner] += flux;
            continuity[neighbour] -= flux;
        }
        for (index, &owner) in self.boundary_owner.iter().enumerate() {
            continuity[owner] += self.boundary_mass_flux[index];
        }
        for (index, &owner) in self.pressure_boundary_owner.iter().enumerate() {
            continuity[owner] += pressure_boundary_flux[index];
        }
        let mut rhs: Vec<f64> = continuity.iter().map(|value| -value).collect();

        // Closed domains pin p' = 0 at the reference cell (symmetric
        // row/column elimination). Open domains with pressure-Dirichlet
        // boundaries are already nonsingular.
        if let Some(reference) = self.pressure_reference {
            let reference = reference.cell;
            let row_offsets = self.pressure_pattern.row_offsets();
            let col_indices = self.pressure_pattern.col_indices();
            let mut diagonal_slot = None;
            for slot in row_offsets[reference]..row_offsets[reference + 1] {
                if col_indices[slot] == reference {
                    diagonal_slot = Some(slot);
                } else {
                    values[slot] = 0.0;
                }
            }
            for row in 0..n_cells {
                if row == reference {
                    continue;
                }
                for slot in row_offsets[row]..row_offsets[row + 1] {
                    if col_indices[slot] == reference {
                        values[slot] = 0.0;
                    }
                }
            }
            values[diagonal_slot.expect("pattern contains reference diagonal")] = 1.0;
            rhs[reference] = 0.0;
        }

        let matrix = build_matrix(self.pressure_pattern.clone(), values)?;
        Ok(PressureCorrectionSystem {
            matrix,
            rhs,
            continuity,
            face_g: face_g.to_vec(),
        })
    }
}

/// Finite-volume discretization producing the S10 orthogonal NS problem.
///
/// CaseConfig v2 and the NS physics package land in S11; until then the
/// per-patch primitive boundaries and SIMPLE settings are supplied explicitly.
#[derive(Debug, Clone, PartialEq)]
pub struct NsDiscretization {
    pub boundaries: BTreeMap<String, FlowPatchBoundary>,
    pub settings: SimpleSettings,
}

impl Discretization for NsDiscretization {
    type Output = NsDiscreteProblem;

    fn capabilities(&self) -> DiscretizationCapabilities {
        DiscretizationCapabilities {
            scalar: false,
            laplacian: true,
            convection: true,
            dirichlet: true,
            neumann: true,
            steady: true,
        }
    }

    fn discretize(
        &self,
        resolved: &ResolvedProblem,
    ) -> Result<NsDiscreteProblem, DiscretizationError> {
        NsDiscreteProblem::build(&resolved.geometry, &self.boundaries, self.settings.clone())
            .map_err(|error| DiscretizationError::new(error.message()))
    }
}

/// Reusable scratch buffers owned by a SIMPLE flow view.
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleWorkspace {
    /// Internal-face mass flux carried between outer iterations.
    pub internal_flux: Vec<f64>,
}

impl SimpleWorkspace {
    /// Allocate a workspace for a problem with `n_internal_faces` internal faces.
    pub fn new(n_internal_faces: usize) -> Self {
        Self {
            internal_flux: vec![0.0; n_internal_faces],
        }
    }
}

/// Disjoint borrows exposed by a SIMPLE flow view (Q9 C2).
pub struct SimpleViewParts<'a> {
    /// Read-only geometry, settings and discretization operators.
    pub problem: &'a NsDiscreteProblem,
    /// Read/write flow fields.
    pub fields: &'a mut FlowFields,
    /// Mutable scratch workspace.
    pub workspace: &'a mut SimpleWorkspace,
}

/// Wide view required by the segregated SIMPLE strategy (Q9 C2).
///
/// Implementors expose read-only geometry/configuration through the problem,
/// mutable fields and a mutable workspace. The runner can adapt a
/// `SolverContext` to this view once CaseConfig v2 binds NS field ids (S11).
pub trait SimpleView {
    /// Split the view into disjoint borrows for one solve.
    fn split(&mut self) -> SimpleViewParts<'_>;
}

/// Standalone SIMPLE state implementing [`SimpleView`].
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleState<'a> {
    pub problem: &'a NsDiscreteProblem,
    pub fields: FlowFields,
    pub workspace: SimpleWorkspace,
}

impl SimpleView for SimpleState<'_> {
    fn split(&mut self) -> SimpleViewParts<'_> {
        SimpleViewParts {
            problem: self.problem,
            fields: &mut self.fields,
            workspace: &mut self.workspace,
        }
    }
}

/// Solution-strategy contract for the segregated SIMPLE outer loop (S10).
pub trait SimpleStrategy {
    /// Solve the steady flow problem starting from `initial`.
    fn solve(
        &self,
        problem: &NsDiscreteProblem,
        initial: &FlowFields,
    ) -> Result<SimpleSolution, SimpleError>;
}

/// SIMPLE outer-loop strategy.
#[derive(Debug, Default, Clone, Copy)]
pub struct SimpleSolve;

impl SimpleSolve {
    /// Run the segregated SIMPLE outer loop starting from `initial`.
    pub fn solve(
        &self,
        problem: &NsDiscreteProblem,
        initial: &FlowFields,
    ) -> Result<SimpleSolution, SimpleError> {
        let mut state = SimpleState {
            problem,
            fields: initial.clone(),
            workspace: SimpleWorkspace::new(problem.n_internal_faces),
        };
        self.solve_view(&mut state)
    }

    /// Run the SIMPLE outer loop through a generic flow view (Q9 C2).
    pub fn solve_view<V: SimpleView>(&self, view: &mut V) -> Result<SimpleSolution, SimpleError> {
        let SimpleViewParts {
            problem,
            fields,
            workspace,
        } = view.split();
        validate_fields(fields, problem.n_cells)?;
        if let Some(reference) = problem.pressure_reference {
            shift_pressure_reference(&mut fields.pressure, reference.cell, reference.value);
        }
        let n_cells = problem.n_cells;
        let n_internal = problem.n_internal_faces;
        let settings = &problem.settings;

        let grad_p_initial = problem.compute_gradient(&fields.pressure)?;
        let zero_d = vec![0.0; n_cells];
        workspace.internal_flux = problem
            .compute_rhie_chow_flux(fields, &grad_p_initial, &zero_d)?
            .internal_flux;
        let mut pressure_boundary_flux =
            problem.compute_pressure_boundary_flux(fields, &grad_p_initial, &zero_d)?;

        let mut momentum_residual_history = Vec::new();
        let mut continuity_residual_history = Vec::new();
        let mut first_momentum: Option<f64> = None;
        let mut first_continuity: Option<f64> = None;
        let mut converged = false;
        let mut iterations = 0;

        for outer in 0..settings.max_iterations {
            iterations = outer + 1;
            let gradient = problem.compute_gradient(&fields.pressure)?;
            let momentum = problem.assemble_momentum_with_gradient(
                fields,
                &workspace.internal_flux,
                &pressure_boundary_flux,
                &gradient,
            )?;

            let rhs_refs: [&[f64]; 3] = [&momentum.rhs_x, &momentum.rhs_y, &momentum.rhs_z];
            let rhs_scale = norm(rhs_refs[0])
                .max(norm(rhs_refs[1]))
                .max(norm(rhs_refs[2]));
            let mut momentum_residual = 0.0_f64;
            for (component, rhs) in rhs_refs.iter().enumerate() {
                let residual =
                    linear_residual_norm(&momentum.matrix, &fields.velocity[component], rhs);
                momentum_residual = momentum_residual.max(residual);
                let solved = SteadyLinearSolve
                    .solve_linear(&momentum.matrix, rhs, &settings.momentum_solver)
                    .map_err(|error| {
                        SimpleError::new(format!(
                            "momentum component {component} solve failed: {}",
                            error.message()
                        ))
                    })?;
                if !solved.converged {
                    return Err(SimpleError::new(format!(
                        "momentum component {component} solve did not converge after {} iterations",
                        solved.iterations
                    )));
                }
                fields.velocity[component] = solved.values;
            }

            let mut d_momentum = vec![0.0; n_cells];
            for (cell, (&volume, &diagonal)) in problem
                .cell_volumes
                .iter()
                .zip(momentum.diagonal.iter())
                .enumerate()
            {
                if !diagonal.is_finite() || diagonal <= 0.0 {
                    return Err(SimpleError::new(format!(
                        "cell {cell} has invalid relaxed momentum diagonal {diagonal}"
                    )));
                }
                d_momentum[cell] = volume / diagonal;
            }

            let rhie = problem.compute_rhie_chow_flux(fields, &gradient, &d_momentum)?;
            workspace.internal_flux = rhie.internal_flux.clone();
            let pressure_boundary_g = problem.pressure_boundary_conductance(&d_momentum)?;
            pressure_boundary_flux =
                problem.compute_pressure_boundary_flux(fields, &gradient, &d_momentum)?;
            let pressure_system = problem.assemble_pressure_correction(
                &rhie.face_g,
                &pressure_boundary_g,
                &workspace.internal_flux,
                &pressure_boundary_flux,
            )?;
            let continuity_residual = norm(&pressure_system.continuity);

            momentum_residual_history.push(momentum_residual);
            continuity_residual_history.push(continuity_residual);

            let momentum_initial = *first_momentum.get_or_insert(momentum_residual);
            let continuity_initial = *first_continuity.get_or_insert(continuity_residual);
            let momentum_relative = relative_residual(momentum_residual, momentum_initial);
            let continuity_relative = relative_residual(continuity_residual, continuity_initial);
            let momentum_converged = momentum_residual == 0.0
                || momentum_relative <= settings.momentum_tolerance
                || momentum_residual <= 1e-12 * rhs_scale;
            let continuity_converged = continuity_residual
                <= settings.continuity_absolute_tolerance
                || continuity_relative <= settings.continuity_tolerance;
            if momentum_converged && continuity_converged {
                converged = true;
                break;
            }

            let pressure_solved = SteadyLinearSolve
                .solve_linear(
                    &pressure_system.matrix,
                    &pressure_system.rhs,
                    &settings.pressure_solver,
                )
                .map_err(|error| {
                    SimpleError::new(format!(
                        "pressure correction solve failed: {}",
                        error.message()
                    ))
                })?;
            if !pressure_solved.converged {
                return Err(SimpleError::new(format!(
                    "pressure correction solve did not converge after {} iterations",
                    pressure_solved.iterations
                )));
            }
            let p_correction = pressure_solved.values;
            for (pressure, &correction) in fields.pressure.iter_mut().zip(&p_correction) {
                *pressure += settings.pressure_relaxation * correction;
            }
            if let Some(reference) = problem.pressure_reference {
                shift_pressure_reference(&mut fields.pressure, reference.cell, reference.value);
            }

            let grad_p_correction = problem.compute_gradient(&p_correction)?;
            let [ux, uy, uz] = &mut fields.velocity;
            correct_cell_velocity(
                0..n_cells,
                &d_momentum,
                &grad_p_correction.x,
                &grad_p_correction.y,
                &grad_p_correction.z,
                ux,
                uy,
                uz,
            );
            correct_mass_flux_internal_faces(
                0..n_internal,
                &problem.internal_owner,
                &rhie.face_g,
                &p_correction,
                &mut workspace.internal_flux,
                &problem.internal_neighbour,
            );
            correct_pressure_boundary_flux(
                0..problem.pressure_boundary_owner.len(),
                &problem.pressure_boundary_owner,
                &pressure_boundary_g,
                &p_correction,
                &mut pressure_boundary_flux,
            );
        }

        Ok(SimpleSolution {
            fields: fields.clone(),
            iterations,
            momentum_residual_history,
            continuity_residual_history,
            converged,
        })
    }
}

impl SimpleStrategy for SimpleSolve {
    fn solve(
        &self,
        problem: &NsDiscreteProblem,
        initial: &FlowFields,
    ) -> Result<SimpleSolution, SimpleError> {
        SimpleSolve::solve(self, problem, initial)
    }
}

fn shift_pressure_reference(pressure: &mut [f64], reference_cell: usize, reference_value: f64) {
    let delta = reference_value - pressure[reference_cell];
    if delta != 0.0 {
        for value in pressure.iter_mut() {
            *value += delta;
        }
    }
}

fn relative_residual(current: f64, initial: f64) -> f64 {
    if initial > 0.0 {
        current / initial
    } else if current == 0.0 {
        0.0
    } else {
        f64::INFINITY
    }
}

fn linear_residual_norm(matrix: &BlockCsrMatrix, values: &[f64], rhs: &[f64]) -> f64 {
    let mut product = vec![0.0; rhs.len()];
    matrix
        .spmv(values, &mut product)
        .expect("matrix and velocity field shapes are validated by the SIMPLE core");
    for (entry, &target) in product.iter_mut().zip(rhs) {
        *entry = target - *entry;
    }
    norm(&product)
}

fn vector_length(vector: [f64; 3]) -> f64 {
    (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt()
}

fn validate_fields(fields: &FlowFields, n_cells: usize) -> Result<(), SimpleError> {
    for (component, values) in fields.velocity.iter().enumerate() {
        if values.len() != n_cells {
            return Err(SimpleError::new(format!(
                "velocity component {component} length {} does not match n_cells {n_cells}",
                values.len()
            )));
        }
    }
    if fields.pressure.len() != n_cells {
        return Err(SimpleError::new(format!(
            "pressure length {} does not match n_cells {n_cells}",
            fields.pressure.len()
        )));
    }
    Ok(())
}

fn validate_settings(
    settings: &SimpleSettings,
    n_cells: usize,
    has_pressure_boundaries: bool,
) -> Result<Option<PressureReference>, SimpleError> {
    if !settings.density.is_finite() || settings.density <= 0.0 {
        return Err(SimpleError::new(format!(
            "invalid density {}: must be finite and positive",
            settings.density
        )));
    }
    if !settings.viscosity.is_finite() || settings.viscosity <= 0.0 {
        return Err(SimpleError::new(format!(
            "invalid viscosity {}: must be finite and positive",
            settings.viscosity
        )));
    }
    for (name, value) in [
        ("velocity_relaxation", settings.velocity_relaxation),
        ("pressure_relaxation", settings.pressure_relaxation),
    ] {
        if !value.is_finite() || value <= 0.0 || value > 1.0 {
            return Err(SimpleError::new(format!(
                "invalid {name} {value}: must be finite in (0, 1]"
            )));
        }
    }
    for (name, value) in [
        ("momentum_tolerance", settings.momentum_tolerance),
        ("continuity_tolerance", settings.continuity_tolerance),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(SimpleError::new(format!(
                "invalid {name} {value}: must be finite and positive"
            )));
        }
    }
    if !settings.continuity_absolute_tolerance.is_finite()
        || settings.continuity_absolute_tolerance < 0.0
    {
        return Err(SimpleError::new(format!(
            "invalid continuity_absolute_tolerance {}: must be finite and non-negative",
            settings.continuity_absolute_tolerance
        )));
    }
    if settings.max_iterations == 0 {
        return Err(SimpleError::new(
            "invalid max_iterations 0: must be greater than 0",
        ));
    }
    for (name, config) in [
        ("momentum_solver", &settings.momentum_solver),
        ("pressure_solver", &settings.pressure_solver),
    ] {
        if !config.tolerance.is_finite() || config.tolerance <= 0.0 {
            return Err(SimpleError::new(format!(
                "invalid {name} tolerance {}: must be finite and positive",
                config.tolerance
            )));
        }
        if config.max_iterations == 0 {
            return Err(SimpleError::new(format!(
                "invalid {name} max_iterations 0: must be greater than 0"
            )));
        }
    }
    if settings.momentum_solver.method != SolverMethod::Bicgstab {
        return Err(SimpleError::new(
            "invalid momentum_solver method: non-symmetric momentum matrix requires bicgstab",
        ));
    }
    if settings.pressure_solver.method != SolverMethod::Pcg {
        return Err(SimpleError::new(
            "invalid pressure_solver method: SPD pressure correction matrix requires pcg",
        ));
    }
    if let Some(reference) = settings.pressure_reference {
        if reference.cell >= n_cells {
            return Err(SimpleError::new(format!(
                "pressure reference cell {} out of range for {n_cells} cells",
                reference.cell
            )));
        }
        if !reference.value.is_finite() {
            return Err(SimpleError::new(format!(
                "pressure reference value {} must be finite",
                reference.value
            )));
        }
    }
    match (has_pressure_boundaries, settings.pressure_reference) {
        (true, Some(_)) => Err(SimpleError::new(
            "pressure reference must not be set when pressure Dirichlet boundaries are present",
        )),
        (false, None) => Err(SimpleError::new(
            "pressure reference is required for the closed-domain SIMPLE core",
        )),
        (_, reference) => Ok(reference),
    }
}

fn validate_patch_names(
    mesh: &mesh_core::MeshData,
    boundaries: &BTreeMap<String, FlowPatchBoundary>,
) -> Result<(), SimpleError> {
    let patch_names: std::collections::HashSet<&str> = mesh
        .boundaries
        .iter()
        .map(|patch| patch.name.as_str())
        .collect();
    for name in boundaries.keys() {
        if !patch_names.contains(name.as_str()) {
            return Err(SimpleError::new(format!(
                "unknown boundary patch `{name}` in SIMPLE boundary conditions"
            )));
        }
    }
    for patch in &mesh.boundaries {
        if !boundaries.contains_key(&patch.name) {
            return Err(SimpleError::new(format!(
                "missing boundary conditions for patch `{}`",
                patch.name
            )));
        }
    }
    Ok(())
}

fn validate_patch_boundary(
    patch_name: &str,
    boundary: &FlowPatchBoundary,
) -> Result<PatchKind, SimpleError> {
    let first_kind = boundary.velocity[0].kind;
    if boundary
        .velocity
        .iter()
        .any(|component| component.kind != first_kind)
    {
        return Err(SimpleError::new(format!(
            "boundary patch `{patch_name}` must use the same velocity boundary type for all components (shared momentum matrix)"
        )));
    }
    for (component, condition) in boundary.velocity.iter().enumerate() {
        if !condition.value.is_finite() {
            return Err(SimpleError::new(format!(
                "boundary patch `{patch_name}` velocity component {component} value {} must be finite",
                condition.value
            )));
        }
    }
    if !boundary.pressure.value.is_finite() {
        return Err(SimpleError::new(format!(
            "boundary patch `{patch_name}` pressure value {} must be finite",
            boundary.pressure.value
        )));
    }
    match first_kind {
        BoundaryKind::Dirichlet => {
            if boundary.pressure.kind != BoundaryKind::Neumann || boundary.pressure.value != 0.0 {
                return Err(SimpleError::new(format!(
                    "boundary patch `{patch_name}`: velocity Dirichlet boundary requires a zero-gradient Neumann pressure boundary condition"
                )));
            }
            Ok(PatchKind::VelocityDirichlet)
        }
        BoundaryKind::Neumann => {
            if boundary
                .velocity
                .iter()
                .any(|component| component.value != 0.0)
            {
                return Err(SimpleError::new(format!(
                    "boundary patch `{patch_name}`: velocity Neumann boundary supports zero gradient only"
                )));
            }
            if boundary.pressure.kind != BoundaryKind::Dirichlet {
                return Err(SimpleError::new(format!(
                    "boundary patch `{patch_name}`: velocity Neumann boundary requires a Dirichlet pressure condition"
                )));
            }
            Ok(PatchKind::PressureDirichlet)
        }
        other => Err(SimpleError::new(format!(
            "boundary patch `{patch_name}`: unsupported velocity boundary kind `{}` in SIMPLE core (expected dirichlet or neumann)",
            other.as_str()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use mesh_gen::{generate_hex_box, HexParams};
    use solver::case_config::SolverMethod;
    use solver::mesh::{MeshGeometryBuilder, MeshTopologyValidator};

    use super::*;

    fn test_geometry() -> ValidatedGeometry {
        let mesh = generate_hex_box(&HexParams {
            origin: [0.0; 3],
            lengths: [1.0; 3],
            cells: [4, 4, 1],
        })
        .expect("mesh generation");
        let topology = MeshTopologyValidator::validate(mesh).expect("valid topology");
        MeshGeometryBuilder::build(topology).expect("valid geometry")
    }

    fn test_boundaries() -> BTreeMap<String, FlowPatchBoundary> {
        ["left", "right", "bottom", "top", "back", "front"]
            .into_iter()
            .map(|name| {
                (
                    name.to_owned(),
                    FlowPatchBoundary::velocity_dirichlet([0.0; 3]),
                )
            })
            .collect()
    }

    fn solver_config(method: SolverMethod, tolerance: f64, max_iterations: usize) -> SolverConfig {
        SolverConfig {
            method,
            tolerance,
            max_iterations,
        }
    }

    fn test_settings() -> SimpleSettings {
        let mut settings = SimpleSettings {
            density: 1.0,
            viscosity: 0.1,
            velocity_relaxation: 0.7,
            pressure_relaxation: 0.3,
            momentum_tolerance: 1e-4,
            continuity_tolerance: 1e-6,
            continuity_absolute_tolerance: 1e-10,
            max_iterations: 200,
            pressure_reference: None,
            momentum_solver: solver_config(SolverMethod::Bicgstab, 1e-12, 2000),
            pressure_solver: solver_config(SolverMethod::Pcg, 1e-12, 2000),
        };
        settings.pressure_reference = Some(PressureReference {
            cell: 0,
            value: 0.0,
        });
        settings
    }

    #[test]
    fn relative_residual_handles_zero_initial_residual() {
        assert_eq!(relative_residual(0.0, 0.0), 0.0);
        assert!(relative_residual(1.0, 0.0).is_infinite());
        assert_eq!(relative_residual(2.0, 4.0), 0.5);
    }

    #[test]
    fn runtime_guards_report_solver_and_diagonal_errors() {
        let geometry = test_geometry();
        let mut boundaries = test_boundaries();
        boundaries.insert(
            "top".to_owned(),
            FlowPatchBoundary::velocity_dirichlet([1.0, 0.0, 0.0]),
        );
        let initial = FlowFields::zeros(16);

        let mut problem = NsDiscreteProblem::build(&geometry, &boundaries, test_settings())
            .expect("valid problem");
        problem.settings.momentum_solver.tolerance = 0.0;
        let err = SimpleSolve
            .solve(&problem, &initial)
            .expect_err("invalid momentum solver config must fail");
        assert!(err.message().contains("momentum component"));

        let mut settings = test_settings();
        settings.viscosity = 0.05;
        let mut problem =
            NsDiscreteProblem::build(&geometry, &boundaries, settings).expect("valid problem");
        problem.settings.pressure_solver.tolerance = 0.0;
        let err = SimpleSolve
            .solve(&problem, &initial)
            .expect_err("invalid pressure solver config must fail");
        assert!(err.message().contains("pressure correction solve failed"));

        let mut problem = NsDiscreteProblem::build(&geometry, &boundaries, test_settings())
            .expect("valid problem");
        problem.settings.velocity_relaxation = -1.0;
        let err = SimpleSolve
            .solve(&problem, &initial)
            .expect_err("non-positive momentum diagonal must fail");
        assert!(err.message().contains("momentum diagonal"));
    }
}
