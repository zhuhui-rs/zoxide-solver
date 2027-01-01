//! Single-source DSL FVM numerical kernels for the orthogonal Laplace MVP.

mod kernels;

pub use kernels::{
    assemble_convection_boundary_faces__central,
    assemble_convection_boundary_faces__first_order_upwind,
    assemble_convection_internal_faces__central,
    assemble_convection_internal_faces__first_order_upwind,
    assemble_convection_neumann_boundary_faces__central,
    assemble_convection_neumann_boundary_faces__first_order_upwind, assemble_dirichlet_boundary,
    assemble_internal_faces, assemble_neumann_boundary, dirichlet_boundary_flux,
    internal_face_flux, mass_flux_boundary_faces, mass_flux_internal_faces, relax_field,
    wls_gradient,
};
