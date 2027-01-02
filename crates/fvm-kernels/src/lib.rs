//! Single-source DSL FVM numerical kernels for the orthogonal Laplace MVP.

mod kernels;

pub use kernels::{
    assemble_boundary_diagonal, assemble_convection_boundary_faces__central,
    assemble_convection_boundary_faces__first_order_upwind,
    assemble_convection_internal_faces__central,
    assemble_convection_internal_faces__first_order_upwind,
    assemble_convection_neumann_boundary_faces__central,
    assemble_convection_neumann_boundary_faces__first_order_upwind, assemble_dirichlet_boundary,
    assemble_internal_faces, assemble_momentum_dirichlet_boundary__first_order_upwind,
    assemble_momentum_neumann_boundary, assemble_neumann_boundary, correct_cell_velocity,
    correct_mass_flux_internal_faces, correct_pressure_boundary_flux, dirichlet_boundary_flux,
    internal_face_flux, mass_flux_boundary_faces, mass_flux_internal_faces, relax_field,
    relax_momentum, rhie_chow_flux_internal_faces, rhie_chow_pressure_boundary_flux, wls_gradient,
};
