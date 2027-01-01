use fvm_kernels::wls_gradient;

#[test]
fn wls_kernel_accumulates_coefficient_times_neighbor_difference() {
    let row_offsets = [0usize, 2, 3];
    let col_indices = [1usize, 2, 0];
    let coeff_x = [2.0, -0.5, 3.0];
    let coeff_y = [0.25, 4.0, -1.0];
    let coeff_z = [-3.0, 1.5, 2.0];
    let phi = [1.0, 4.0, -2.0];

    let mut gx = [0.0; 2];
    let mut gy = [0.0; 2];
    let mut gz = [0.0; 2];
    wls_gradient(
        0..2,
        &row_offsets,
        &col_indices,
        &coeff_x,
        &coeff_y,
        &coeff_z,
        &phi,
        &mut gx,
        &mut gy,
        &mut gz,
    );

    // cell 0 neighbours: phi[1]-phi[0] = 3, phi[2]-phi[0] = -3
    assert!((gx[0] - 7.5).abs() < 1e-15, "gx[0] = {}", gx[0]);
    assert!((gy[0] + 11.25).abs() < 1e-15, "gy[0] = {}", gy[0]);
    assert!((gz[0] + 13.5).abs() < 1e-15, "gz[0] = {}", gz[0]);
    // cell 1 neighbour: phi[0]-phi[1] = -3
    assert!((gx[1] + 9.0).abs() < 1e-15, "gx[1] = {}", gx[1]);
    assert!((gy[1] - 3.0).abs() < 1e-15, "gy[1] = {}", gy[1]);
    assert!((gz[1] + 6.0).abs() < 1e-15, "gz[1] = {}", gz[1]);
}

#[test]
fn wls_kernel_leaves_cells_without_neighbors_at_zero() {
    let row_offsets = [0usize, 0];
    let col_indices: [usize; 0] = [];
    let coeff_x: [f64; 0] = [];
    let coeff_y: [f64; 0] = [];
    let coeff_z: [f64; 0] = [];
    let phi = [2.0];
    let mut gx = [9.0];
    let mut gy = [9.0];
    let mut gz = [9.0];
    wls_gradient(
        0..1,
        &row_offsets,
        &col_indices,
        &coeff_x,
        &coeff_y,
        &coeff_z,
        &phi,
        &mut gx,
        &mut gy,
        &mut gz,
    );
    assert_eq!(gx, [0.0]);
    assert_eq!(gy, [0.0]);
    assert_eq!(gz, [0.0]);
}
