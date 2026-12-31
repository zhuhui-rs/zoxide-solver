use fvm_kernels::{
    assemble_dirichlet_boundary, assemble_internal_faces, assemble_neumann_boundary,
    dirichlet_boundary_flux, internal_face_flux, relax_field,
};

#[test]
fn internal_face_flux_uses_two_point_orthogonal_formula() {
    let owner = [0usize, 1];
    let neighbour = [1usize, 2];
    let conductance = [2.0, 3.0];
    let phi = [1.0, 4.0, 10.0];
    let mut flux = [0.0; 2];

    internal_face_flux(0..2, &owner, &neighbour, &conductance, &phi, &mut flux);
    assert_eq!(flux, [6.0, 18.0]);
}

#[test]
fn dirichlet_boundary_flux_uses_boundary_and_owner_values() {
    let owner = [0usize, 1];
    let conductance = [4.0, 5.0];
    let boundary_value = [2.0, 0.0];
    let phi = [1.0, 3.0];
    let mut flux = [0.0; 2];

    dirichlet_boundary_flux(0..2, &owner, &conductance, &boundary_value, &phi, &mut flux);
    assert_eq!(flux, [4.0, -15.0]);
}

#[test]
fn assembles_internal_face_contributions_into_csr_values() {
    let owner = [0usize, 1];
    let neighbour = [1usize, 2];
    let conductance = [2.0, 3.0];
    let diag_slot = [0usize, 3, 6];
    let owner_offdiag_slot = [1usize, 4];
    let neighbour_offdiag_slot = [2usize, 5];
    let mut values = [0.0; 7];

    assemble_internal_faces(
        0..2,
        &owner,
        &neighbour,
        &conductance,
        &diag_slot,
        &owner_offdiag_slot,
        &neighbour_offdiag_slot,
        &mut values,
    );
    assert_eq!(values, [2.0, -2.0, -2.0, 5.0, -3.0, -3.0, 3.0]);
}

#[test]
fn assembles_dirichlet_boundary_into_matrix_and_rhs() {
    let owner = [0usize, 1];
    let conductance = [2.0, 3.0];
    let boundary_value = [5.0, 0.0];
    let diag_slot = [0usize, 3, 6];
    let mut values = [0.0; 7];
    let mut rhs = [0.0; 3];

    assemble_dirichlet_boundary(
        0..2,
        &owner,
        &conductance,
        &boundary_value,
        &diag_slot,
        &mut values,
        &mut rhs,
    );
    assert_eq!(values, [2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0]);
    assert_eq!(rhs, [10.0, 0.0, 0.0]);
}

#[test]
fn assembles_neumann_boundary_into_rhs_with_minus_sign() {
    let owner = [0usize, 1];
    let area = [2.0, 4.0];
    let gradient = [0.5, -1.0];
    let mut rhs = [10.0, 20.0, 0.0];

    assemble_neumann_boundary(0..2, &owner, &area, &gradient, &mut rhs);
    assert_eq!(rhs, [9.0, 24.0, 0.0]);
}

#[test]
fn relax_field_updates_cells_in_place() {
    let target = [5.0, 10.0];
    let mut phi = [1.0, 2.0];

    relax_field(0..2, &mut phi, &target, 0.5);
    assert_eq!(phi, [3.0, 6.0]);
}
