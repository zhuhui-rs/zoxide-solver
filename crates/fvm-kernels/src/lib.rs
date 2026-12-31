//! Single-source DSL FVM numerical kernels for the orthogonal Laplace MVP.

mod kernels;

pub use kernels::{
    assemble_dirichlet_boundary, assemble_internal_faces, assemble_neumann_boundary,
    dirichlet_boundary_flux, internal_face_flux, relax_field,
};
