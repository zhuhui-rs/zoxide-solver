use kernel_macros::kernel;

#[kernel]
fn conv_flux<S: Interp>(
    phi: &FaceField<f64>,
    owner: &FaceField<usize>,
    neighbour: &FaceField<usize>,
    field: &CellField<f64>,
    flux: &mut FaceField<f64>,
) {
    for f in internal_faces() {
        let o: usize = owner[f];
        let n: usize = neighbour[f];
        let v: f64 = S::face_value(phi[f], field[o], field[n]);
        flux[f] = phi[f] * v;
    }
}

#[test]
fn upwind_specialization_selects_upwind_cell_by_flux_sign() {
    let phi = [2.0, -3.0, 0.0];
    let owner = [0usize, 1, 1];
    let neighbour = [1usize, 2, 2];
    let field = [10.0, 20.0, 30.0];
    let mut flux = [0.0; 3];
    conv_flux__first_order_upwind(0..3, &phi, &owner, &neighbour, &field, &mut flux);
    assert_eq!(flux, [20.0, -90.0, 0.0]);
}

#[test]
fn central_specialization_averages_owner_and_neighbour() {
    let phi = [2.0, -3.0];
    let owner = [0usize, 1];
    let neighbour = [1usize, 2];
    let field = [10.0, 20.0, 30.0];
    let mut flux = [0.0; 2];
    conv_flux__central(0..2, &phi, &owner, &neighbour, &field, &mut flux);
    assert_eq!(flux, [30.0, -75.0]);
}
