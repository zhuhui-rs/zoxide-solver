//! Single-source DSL FVM kernels for the orthogonal Laplace and advection MVP.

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

macro_rules! mass_flux_kernel {
    ($name:ident, $domain:ident) => {
        #[kernel]
        fn $name(
            area_x: &FaceField<f64>,
            area_y: &FaceField<f64>,
            area_z: &FaceField<f64>,
            phi: &mut FaceField<f64>,
            ux: f64,
            uy: f64,
            uz: f64,
        ) {
            for f in $domain() {
                phi[f] = ux * area_x[f] + uy * area_y[f] + uz * area_z[f];
            }
        }
    };
}

mass_flux_kernel!(mass_flux_internal_faces, internal_faces);
mass_flux_kernel!(mass_flux_boundary_faces, boundary_faces);

macro_rules! convection_kernel {
    (
        $name:ident<$strategy:ident: $bound:ident>,
        ($($params:tt)*),
        $domain:ident,
        ($f:ident, $owner:ident, $phi:ident, $o:ident, $p:ident, $fp:ident, $fn_:ident),
        { $($tail:tt)* }
    ) => {
        #[kernel]
        fn $name<$strategy: $bound>($($params)*) {
            for $f in $domain() {
                let $o: usize = $owner[$f];
                let $p: f64 = $phi[$f];
                let $fp: f64 = $strategy::face_value($p, $p, 0.0);
                let $fn_: f64 = $strategy::face_value($p, 0.0, $p);
                $($tail)*
            }
        }
    };
}

convection_kernel!(
    assemble_convection_internal_faces<S: Interp>,
    (
        owner: &FaceField<usize>,
        neighbour: &FaceField<usize>,
        phi: &FaceField<f64>,
        diag_slot: &CellField<usize>,
        owner_offdiag_slot: &FaceField<usize>,
        neighbour_offdiag_slot: &FaceField<usize>,
        values: &mut Matrix<f64>,
    ),
    internal_faces,
    (f, owner, phi, o, p, fp, fn_),
    {
        let n: usize = neighbour[f];
        values[diag_slot[o]] += fp;
        values[owner_offdiag_slot[f]] += fn_;
        values[neighbour_offdiag_slot[f]] -= fp;
        values[diag_slot[n]] -= fn_;
    }
);

convection_kernel!(
    assemble_convection_boundary_faces<S: Interp>,
    (
        owner: &FaceField<usize>,
        phi: &FaceField<f64>,
        boundary_value: &FaceField<f64>,
        diag_slot: &CellField<usize>,
        values: &mut Matrix<f64>,
        rhs: &mut CellField<f64>,
    ),
    boundary_faces,
    (f, owner, phi, o, p, fp, fn_),
    {
        values[diag_slot[o]] += fp;
        rhs[o] -= fn_ * boundary_value[f];
    }
);

convection_kernel!(
    assemble_convection_neumann_boundary_faces<S: Interp>,
    (
        owner: &FaceField<usize>,
        phi: &FaceField<f64>,
        diag_slot: &CellField<usize>,
        values: &mut Matrix<f64>,
    ),
    boundary_faces,
    (f, owner, phi, o, p, fp, fn_),
    {
        let total: f64 = fp + fn_;
        values[diag_slot[o]] += total;
    }
);

#[kernel]
fn wls_gradient(
    row_offsets: &IndexArray,
    col_indices: &IndexArray,
    coeff_x: &Matrix<f64>,
    coeff_y: &Matrix<f64>,
    coeff_z: &Matrix<f64>,
    phi: &CellField<f64>,
    grad_x: &mut CellField<f64>,
    grad_y: &mut CellField<f64>,
    grad_z: &mut CellField<f64>,
) {
    for c in cells() {
        let mut gx: f64 = 0.0;
        let mut gy: f64 = 0.0;
        let mut gz: f64 = 0.0;
        for k in row_offsets[c]..row_offsets[c + 1] {
            let d: f64 = phi[col_indices[k]] - phi[c];
            gx += coeff_x[k] * d;
            gy += coeff_y[k] * d;
            gz += coeff_z[k] * d;
        }
        grad_x[c] = gx;
        grad_y[c] = gy;
        grad_z[c] = gz;
    }
}
