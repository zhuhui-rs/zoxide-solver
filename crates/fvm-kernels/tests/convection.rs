use fvm_kernels::{
    assemble_convection_boundary_faces__central,
    assemble_convection_boundary_faces__first_order_upwind,
    assemble_convection_internal_faces__central,
    assemble_convection_internal_faces__first_order_upwind, mass_flux_boundary_faces,
    mass_flux_internal_faces,
};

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
    let owner = [0usize, 1];
    let neighbour = [1usize, 2];
    let phi = [2.0, -3.0];
    let diag_slot = [0usize, 3, 6];
    let owner_offdiag_slot = [1usize, 4];
    let neighbour_offdiag_slot = [2usize, 5];
    let mut values = [0.0; 7];

    assemble_convection_internal_faces__first_order_upwind(
        0..2,
        &owner,
        &neighbour,
        &phi,
        &diag_slot,
        &owner_offdiag_slot,
        &neighbour_offdiag_slot,
        &mut values,
    );
    // face0 (phi=2): A[0][0] += 2, A[1][0] -= 2.
    // face1 (phi=-3): A[1][2] += -3, A[2][2] += 3.
    assert_eq!(values, [2.0, 0.0, -2.0, 0.0, -3.0, 0.0, 3.0]);
}

#[test]
fn central_convection_splits_flux_symmetrically() {
    let owner = [0usize, 1];
    let neighbour = [1usize, 2];
    let phi = [2.0, -3.0];
    let diag_slot = [0usize, 3, 6];
    let owner_offdiag_slot = [1usize, 4];
    let neighbour_offdiag_slot = [2usize, 5];
    let mut values = [0.0; 7];

    assemble_convection_internal_faces__central(
        0..2,
        &owner,
        &neighbour,
        &phi,
        &diag_slot,
        &owner_offdiag_slot,
        &neighbour_offdiag_slot,
        &mut values,
    );
    // Each coefficient is 0.5*phi with sign mirrored per row.
    assert_eq!(values, [1.0, 1.0, -1.0, -2.5, -1.5, 1.5, 1.5]);
}

#[test]
fn upwind_boundary_convection_outflows_implicitly_and_inflows_to_rhs() {
    let owner = [0usize, 1];
    let phi = [2.0, -3.0];
    let boundary_value = [5.0, 7.0];
    let diag_slot = [0usize, 3];
    let mut values = [0.0; 4];
    let mut rhs = [0.0; 2];

    assemble_convection_boundary_faces__first_order_upwind(
        0..2,
        &owner,
        &phi,
        &boundary_value,
        &diag_slot,
        &mut values,
        &mut rhs,
    );
    // face0 (phi=2): outflow -> A[0][0] += 2. face1 (phi=-3): inflow -> rhs[1] += 3*7.
    assert_eq!(values, [2.0, 0.0, 0.0, 0.0]);
    assert_eq!(rhs, [0.0, 21.0]);
}

#[test]
fn central_boundary_convention_uses_half_flux_both_sides() {
    let owner = [0usize, 1];
    let phi = [2.0, -3.0];
    let boundary_value = [5.0, 7.0];
    let diag_slot = [0usize, 3];
    let mut values = [0.0; 4];
    let mut rhs = [0.0; 2];

    assemble_convection_boundary_faces__central(
        0..2,
        &owner,
        &phi,
        &boundary_value,
        &diag_slot,
        &mut values,
        &mut rhs,
    );
    assert_eq!(values, [1.0, 0.0, 0.0, -1.5]);
    assert_eq!(rhs, [-5.0, 10.5]);
}

#[test]
fn neumann_boundary_convection_adds_full_flux_to_diagonal() {
    use fvm_kernels::{
        assemble_convection_neumann_boundary_faces__central,
        assemble_convection_neumann_boundary_faces__first_order_upwind,
    };
    let owner = [0usize, 1, 0];
    let phi = [2.0, -3.0, 0.5];
    let diag_slot = [0usize, 3];
    let mut values = [0.0; 4];
    assemble_convection_neumann_boundary_faces__first_order_upwind(
        0..3,
        &owner,
        &phi,
        &diag_slot,
        &mut values,
    );
    // Zero-gradient face value: coefficient equals phi for either sign.
    assert_eq!(values, [2.5, 0.0, 0.0, -3.0]);

    let mut central = [0.0; 4];
    assemble_convection_neumann_boundary_faces__central(
        0..3,
        &owner,
        &phi,
        &diag_slot,
        &mut central,
    );
    assert_eq!(central, [2.5, 0.0, 0.0, -3.0]);
}
