//! Single-source DSL FVM kernels for the orthogonal Laplace MVP.

use kernel_macros::kernel;

#[kernel]
fn internal_face_flux(
    owner: &FaceField<usize>,
    neighbour: &FaceField<usize>,
    conductance: &FaceField<f64>,
    phi: &CellField<f64>,
    flux: &mut FaceField<f64>,
) {
    for f in internal_faces() {
        let o: usize = owner[f];
        let n: usize = neighbour[f];
        flux[f] = conductance[f] * (phi[n] - phi[o]);
    }
}

#[kernel]
fn dirichlet_boundary_flux(
    owner: &FaceField<usize>,
    conductance: &FaceField<f64>,
    boundary_value: &FaceField<f64>,
    phi: &CellField<f64>,
    flux: &mut FaceField<f64>,
) {
    for f in boundary_faces() {
        let o: usize = owner[f];
        flux[f] = conductance[f] * (boundary_value[f] - phi[o]);
    }
}

#[kernel]
fn assemble_internal_faces(
    owner: &FaceField<usize>,
    neighbour: &FaceField<usize>,
    conductance: &FaceField<f64>,
    diag_slot: &CellField<usize>,
    owner_offdiag_slot: &FaceField<usize>,
    neighbour_offdiag_slot: &FaceField<usize>,
    values: &mut Matrix<f64>,
) {
    for f in internal_faces() {
        let o: usize = owner[f];
        let n: usize = neighbour[f];
        let g: f64 = conductance[f];
        values[diag_slot[o]] += g;
        values[diag_slot[n]] += g;
        values[owner_offdiag_slot[f]] -= g;
        values[neighbour_offdiag_slot[f]] -= g;
    }
}

#[kernel]
fn assemble_dirichlet_boundary(
    owner: &FaceField<usize>,
    conductance: &FaceField<f64>,
    boundary_value: &FaceField<f64>,
    diag_slot: &CellField<usize>,
    values: &mut Matrix<f64>,
    rhs: &mut CellField<f64>,
) {
    for f in boundary_faces() {
        let o: usize = owner[f];
        let g: f64 = conductance[f];
        values[diag_slot[o]] += g;
        rhs[o] += g * boundary_value[f];
    }
}

#[kernel]
fn assemble_neumann_boundary(
    owner: &FaceField<usize>,
    area: &FaceField<f64>,
    gradient: &FaceField<f64>,
    rhs: &mut CellField<f64>,
) {
    for f in boundary_faces() {
        let o: usize = owner[f];
        rhs[o] -= area[f] * gradient[f];
    }
}

#[kernel]
fn relax_field(phi: &mut CellField<f64>, target: &CellField<f64>, omega: f64) {
    for c in cells() {
        phi[c] = phi[c] + omega * (target[c] - phi[c]);
    }
}
