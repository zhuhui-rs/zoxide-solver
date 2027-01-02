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

#[rustfmt::skip]
#[kernel]
fn assemble_internal_faces(owner: &FaceField<usize>, neighbour: &FaceField<usize>, conductance: &FaceField<f64>, diag_slot: &CellField<usize>, owner_offdiag_slot: &FaceField<usize>, neighbour_offdiag_slot: &FaceField<usize>, values: &mut Matrix<f64>) {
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

#[rustfmt::skip]
#[kernel]
fn assemble_dirichlet_boundary(owner: &FaceField<usize>, conductance: &FaceField<f64>, boundary_value: &FaceField<f64>, diag_slot: &CellField<usize>, values: &mut Matrix<f64>, rhs: &mut CellField<f64>) {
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
    (owner: &FaceField<usize>, neighbour: &FaceField<usize>, phi: &FaceField<f64>,
     diag_slot: &CellField<usize>, owner_offdiag_slot: &FaceField<usize>,
     neighbour_offdiag_slot: &FaceField<usize>, values: &mut Matrix<f64>),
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
    (owner: &FaceField<usize>, phi: &FaceField<f64>, boundary_value: &FaceField<f64>,
     diag_slot: &CellField<usize>, values: &mut Matrix<f64>, rhs: &mut CellField<f64>),
    boundary_faces,
    (f, owner, phi, o, p, fp, fn_),
    {
        values[diag_slot[o]] += fp;
        rhs[o] -= fn_ * boundary_value[f];
    }
);

convection_kernel!(
    assemble_convection_neumann_boundary_faces<S: Interp>,
    (owner: &FaceField<usize>, phi: &FaceField<f64>, diag_slot: &CellField<usize>,
     values: &mut Matrix<f64>),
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

#[rustfmt::skip]
#[kernel]
fn assemble_momentum_dirichlet_boundary<S: Interp>(owner: &FaceField<usize>, conductance: &FaceField<f64>, phi: &FaceField<f64>, boundary_x: &FaceField<f64>, boundary_y: &FaceField<f64>, boundary_z: &FaceField<f64>, diag_slot: &CellField<usize>, values: &mut Matrix<f64>, rhs_x: &mut CellField<f64>, rhs_y: &mut CellField<f64>, rhs_z: &mut CellField<f64>) {
    for f in boundary_faces() {
        let o: usize = owner[f];
        let g: f64 = conductance[f];
        let p: f64 = phi[f];
        let fp: f64 = S::face_value(p, p, 0.0);
        let fn_: f64 = S::face_value(p, 0.0, p);
        values[diag_slot[o]] += g + fp;
        rhs_x[o] += (g - fn_) * boundary_x[f];
        rhs_y[o] += (g - fn_) * boundary_y[f];
        rhs_z[o] += (g - fn_) * boundary_z[f];
    }
}

#[rustfmt::skip]
#[kernel]
fn relax_momentum(diag_slot: &CellField<usize>, volume: &CellField<f64>, grad_p_x: &CellField<f64>, grad_p_y: &CellField<f64>, grad_p_z: &CellField<f64>, ux: &CellField<f64>, uy: &CellField<f64>, uz: &CellField<f64>, alpha: f64, values: &mut Matrix<f64>, rhs_x: &mut CellField<f64>, rhs_y: &mut CellField<f64>, rhs_z: &mut CellField<f64>) {
    for c in cells() {
        let slot: usize = diag_slot[c];
        let diag: f64 = values[slot];
        let factor: f64 = (1.0 - alpha) / alpha;
        values[slot] = diag / alpha;
        rhs_x[c] = rhs_x[c] - volume[c] * grad_p_x[c] + factor * diag * ux[c];
        rhs_y[c] = rhs_y[c] - volume[c] * grad_p_y[c] + factor * diag * uy[c];
        rhs_z[c] = rhs_z[c] - volume[c] * grad_p_z[c] + factor * diag * uz[c];
    }
}

#[rustfmt::skip]
#[kernel]
fn rhie_chow_flux_internal_faces(owner: &FaceField<usize>, neighbour: &FaceField<usize>, face_weight: &FaceField<f64>, area_x: &FaceField<f64>, area_y: &FaceField<f64>, area_z: &FaceField<f64>, d_face: &FaceField<f64>, g_pressure: &FaceField<f64>, density: f64, pressure: &CellField<f64>, grad_p_x: &CellField<f64>, grad_p_y: &CellField<f64>, grad_p_z: &CellField<f64>, ux: &CellField<f64>, uy: &CellField<f64>, uz: &CellField<f64>, flux: &mut FaceField<f64>) {
    for f in internal_faces() {
        let o: usize = owner[f];
        let n: usize = neighbour[f];
        let w: f64 = face_weight[f];
        let other: f64 = 1.0 - w;
        flux[f] = density * ((w * ux[o] + other * ux[n]) * area_x[f]
            + (w * uy[o] + other * uy[n]) * area_y[f]
            + (w * uz[o] + other * uz[n]) * area_z[f]);
        flux[f] -= g_pressure[f] * (pressure[n] - pressure[o]);
        flux[f] += density * d_face[f]
            * ((w * grad_p_x[o] + other * grad_p_x[n]) * area_x[f]
                + (w * grad_p_y[o] + other * grad_p_y[n]) * area_y[f]
                + (w * grad_p_z[o] + other * grad_p_z[n]) * area_z[f]);
    }
}

#[rustfmt::skip]
#[kernel]
fn correct_mass_flux_internal_faces(owner: &FaceField<usize>, g_pressure: &FaceField<f64>, pressure_correction: &CellField<f64>, flux: &mut FaceField<f64>, neighbour: &FaceField<usize>) {
    for f in internal_faces() {
        let o: usize = owner[f];
        let n: usize = neighbour[f];
        flux[f] -= g_pressure[f] * (pressure_correction[n] - pressure_correction[o]);
    }
}

#[rustfmt::skip]
#[kernel]
fn correct_cell_velocity(d_momentum: &CellField<f64>, grad_p_x: &CellField<f64>, grad_p_y: &CellField<f64>, grad_p_z: &CellField<f64>, ux: &mut CellField<f64>, uy: &mut CellField<f64>, uz: &mut CellField<f64>) {
    for c in cells() {
        let d: f64 = d_momentum[c];
        ux[c] -= d * grad_p_x[c];
        uy[c] -= d * grad_p_y[c];
        uz[c] -= d * grad_p_z[c];
    }
}

#[kernel]
fn assemble_momentum_neumann_boundary(
    owner: &FaceField<usize>,
    mass_flux: &FaceField<f64>,
    diag_slot: &CellField<usize>,
    values: &mut Matrix<f64>,
) {
    for f in boundary_faces() {
        let o: usize = owner[f];
        values[diag_slot[o]] += mass_flux[f];
    }
}

#[kernel]
fn assemble_boundary_diagonal(
    owner: &FaceField<usize>,
    conductance: &FaceField<f64>,
    diag_slot: &CellField<usize>,
    values: &mut Matrix<f64>,
) {
    for f in boundary_faces() {
        let o: usize = owner[f];
        values[diag_slot[o]] += conductance[f];
    }
}

#[rustfmt::skip]
#[kernel]
fn rhie_chow_pressure_boundary_flux(owner: &FaceField<usize>, area_x: &FaceField<f64>, area_y: &FaceField<f64>, area_z: &FaceField<f64>, g_pressure: &FaceField<f64>, d_momentum: &CellField<f64>, boundary_pressure: &FaceField<f64>, density: f64, pressure: &CellField<f64>, grad_p_x: &CellField<f64>, grad_p_y: &CellField<f64>, grad_p_z: &CellField<f64>, ux: &CellField<f64>, uy: &CellField<f64>, uz: &CellField<f64>, flux: &mut FaceField<f64>) {
    for f in boundary_faces() {
        let o: usize = owner[f];
        let d: f64 = d_momentum[o];
        flux[f] = density * (ux[o] * area_x[f] + uy[o] * area_y[f] + uz[o] * area_z[f]);
        flux[f] -= g_pressure[f] * (boundary_pressure[f] - pressure[o]);
        flux[f] += density * d * (grad_p_x[o] * area_x[f] + grad_p_y[o] * area_y[f] + grad_p_z[o] * area_z[f]);
    }
}

#[kernel]
fn correct_pressure_boundary_flux(
    owner: &FaceField<usize>,
    g_pressure: &FaceField<f64>,
    pressure_correction: &CellField<f64>,
    flux: &mut FaceField<f64>,
) {
    for f in boundary_faces() {
        let o: usize = owner[f];
        flux[f] += g_pressure[f] * pressure_correction[o];
    }
}
