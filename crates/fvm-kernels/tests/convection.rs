use std::ops::Range;

use fvm_kernels::{
    assemble_convection_boundary_faces__central,
    assemble_convection_boundary_faces__first_order_upwind,
    assemble_convection_internal_faces__central,
    assemble_convection_internal_faces__first_order_upwind,
    assemble_convection_neumann_boundary_faces__central,
    assemble_convection_neumann_boundary_faces__first_order_upwind, mass_flux_boundary_faces,
    mass_flux_internal_faces,
};

const OWNER: [usize; 2] = [0, 1];
const NEIGHBOUR: [usize; 2] = [1, 2];
const PHI: [f64; 2] = [2.0, -3.0];
const DIAG_SLOT: [usize; 3] = [0, 3, 6];
const OWNER_OFFDIAG_SLOT: [usize; 2] = [1, 4];
const NEIGHBOUR_OFFDIAG_SLOT: [usize; 2] = [2, 5];

const BOUNDARY_OWNER: [usize; 2] = [0, 1];
const BOUNDARY_PHI: [f64; 2] = [2.0, -3.0];
const BOUNDARY_VALUE: [f64; 2] = [5.0, 7.0];
const BOUNDARY_DIAG_SLOT: [usize; 2] = [0, 3];

type InternalKernel =
    fn(Range<usize>, &[usize], &[usize], &[f64], &[usize], &[usize], &[usize], &mut [f64]);
type BoundaryKernel = fn(Range<usize>, &[usize], &[f64], &[f64], &[usize], &mut [f64], &mut [f64]);
type NeumannKernel = fn(Range<usize>, &[usize], &[f64], &[usize], &mut [f64]);

fn run_internal(kernel: InternalKernel) -> [f64; 7] {
    let mut values = [0.0; 7];
    kernel(
        0..2,
        &OWNER,
        &NEIGHBOUR,
        &PHI,
        &DIAG_SLOT,
        &OWNER_OFFDIAG_SLOT,
        &NEIGHBOUR_OFFDIAG_SLOT,
        &mut values,
    );
    values
}

fn run_boundary(kernel: BoundaryKernel) -> ([f64; 4], [f64; 2]) {
    let mut values = [0.0; 4];
    let mut rhs = [0.0; 2];
    kernel(
        0..2,
        &BOUNDARY_OWNER,
        &BOUNDARY_PHI,
        &BOUNDARY_VALUE,
        &BOUNDARY_DIAG_SLOT,
        &mut values,
        &mut rhs,
    );
    (values, rhs)
}

#[test]
fn mass_flux_is_velocity_dot_area_vector() {
    let area_x = [1.0, 2.0];
    let area_y = [0.0, 1.0];
    let area_z = [0.0, 0.0];
    let mut phi = [0.0; 2];
    mass_flux_internal_faces(0..2, &area_x, &area_y, &area_z, &mut phi, 1.0, 0.5, 3.0);
    assert_eq!(phi, [1.0, 2.5]);

    let mut phi_b = [0.0; 2];
    mass_flux_boundary_faces(0..2, &area_x, &area_y, &area_z, &mut phi_b, 1.0, 0.5, 3.0);
    assert_eq!(phi_b, [1.0, 2.5]);
}

#[test]
fn upwind_convection_scatters_by_flux_sign() {
    let values = run_internal(assemble_convection_internal_faces__first_order_upwind);
    // face0 (phi=2): A[0][0] += 2, A[1][0] -= 2.
    // face1 (phi=-3): A[1][2] += -3, A[2][2] += 3.
    assert_eq!(values, [2.0, 0.0, -2.0, 0.0, -3.0, 0.0, 3.0]);
}

#[test]
fn central_convection_splits_flux_symmetrically() {
    let values = run_internal(assemble_convection_internal_faces__central);
    // Each coefficient is 0.5*phi with sign mirrored per row.
    assert_eq!(values, [1.0, 1.0, -1.0, -2.5, -1.5, 1.5, 1.5]);
}

#[test]
fn upwind_boundary_convection_outflows_implicitly_and_inflows_to_rhs() {
    let (values, rhs) = run_boundary(assemble_convection_boundary_faces__first_order_upwind);
    // face0 (phi=2): outflow -> A[0][0] += 2. face1 (phi=-3): inflow -> rhs[1] += 3*7.
    assert_eq!(values, [2.0, 0.0, 0.0, 0.0]);
    assert_eq!(rhs, [0.0, 21.0]);
}

#[test]
fn central_boundary_convention_uses_half_flux_both_sides() {
    let (values, rhs) = run_boundary(assemble_convection_boundary_faces__central);
    assert_eq!(values, [1.0, 0.0, 0.0, -1.5]);
    assert_eq!(rhs, [-5.0, 10.5]);
}

fn run_neumann(kernel: NeumannKernel) -> [f64; 4] {
    let owner = [0usize, 1, 0];
    let phi = [2.0, -3.0, 0.5];
    let diag_slot = [0usize, 3];
    let mut values = [0.0; 4];
    kernel(0..3, &owner, &phi, &diag_slot, &mut values);
    values
}

#[test]
fn neumann_boundary_convection_adds_full_flux_to_diagonal() {
    // Zero-gradient face value: coefficient equals phi for either sign.
    assert_eq!(
        run_neumann(assemble_convection_neumann_boundary_faces__first_order_upwind),
        [2.5, 0.0, 0.0, -3.0]
    );
    assert_eq!(
        run_neumann(assemble_convection_neumann_boundary_faces__central),
        [2.5, 0.0, 0.0, -3.0]
    );
}
