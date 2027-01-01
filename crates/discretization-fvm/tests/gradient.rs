use discretization_fvm::{GradientError, WlsGradientGeometry};
use mesh_core::MeshData;
use mesh_gen::{generate_hex_box, HexParams};
use solver::mesh::{MeshGeometryBuilder, MeshTopologyValidator, ValidatedGeometry};

fn box_geometry(cells: [u32; 3]) -> ValidatedGeometry {
    let params = HexParams {
        origin: [0.0; 3],
        lengths: [1.0; 3],
        cells,
    };
    let mesh = generate_hex_box(&params).expect("mesh generation");
    let topology = MeshTopologyValidator::validate(mesh).expect("valid topology");
    MeshGeometryBuilder::build(topology).expect("valid geometry")
}

/// Apply an orientation-preserving affine shear to all nodes.
fn sheared_box_geometry(cells: [u32; 3]) -> ValidatedGeometry {
    let params = HexParams {
        origin: [0.0; 3],
        lengths: [1.0; 3],
        cells,
    };
    let mut mesh: MeshData = generate_hex_box(&params).expect("mesh generation");
    for index in 0..mesh.nodes.x.len() {
        let x = mesh.nodes.x[index];
        let y = mesh.nodes.y[index];
        let z = mesh.nodes.z[index];
        mesh.nodes.x[index] = x + 0.4 * y + 0.2 * z;
        mesh.nodes.y[index] = y + 0.25 * z;
    }
    let topology = MeshTopologyValidator::validate(mesh).expect("valid topology");
    MeshGeometryBuilder::build(topology).expect("valid geometry")
}

fn linear_field(geometry: &ValidatedGeometry, gradient: [f64; 3], offset: f64) -> Vec<f64> {
    geometry
        .cell_centers
        .iter()
        .map(|center| {
            offset + gradient[0] * center[0] + gradient[1] * center[1] + gradient[2] * center[2]
        })
        .collect()
}

fn assert_gradient_matches(
    geometry: &ValidatedGeometry,
    wls: &WlsGradientGeometry,
    expected: [f64; 3],
) {
    let phi = linear_field(geometry, expected, 3.5);
    let computed = wls.compute_gradient(&phi).expect("gradient computation");
    let n = geometry.topology.n_cells;
    assert_eq!(computed.x.len(), n);
    assert_eq!(computed.y.len(), n);
    assert_eq!(computed.z.len(), n);
    for cell in 0..n {
        assert!(
            (computed.x[cell] - expected[0]).abs() <= 1e-12,
            "cell {cell} gx={} expected={}",
            computed.x[cell],
            expected[0]
        );
        assert!(
            (computed.y[cell] - expected[1]).abs() <= 1e-12,
            "cell {cell} gy={} expected={}",
            computed.y[cell],
            expected[1]
        );
        assert!(
            (computed.z[cell] - expected[2]).abs() <= 1e-12,
            "cell {cell} gz={} expected={}",
            computed.z[cell],
            expected[2]
        );
    }
}

#[test]
fn wls_geometry_structure_matches_internal_face_adjacency() {
    let geometry = box_geometry([3, 2, 2]);
    let wls = WlsGradientGeometry::build(&geometry).expect("WLS geometry");
    let n_cells = geometry.topology.n_cells;
    let n_internal = geometry.topology.n_internal_faces;
    assert_eq!(wls.n_cells, n_cells);
    assert_eq!(wls.row_offsets.len(), n_cells + 1);
    assert_eq!(wls.row_offsets[0], 0);
    assert_eq!(*wls.row_offsets.last().unwrap(), 2 * n_internal);
    assert_eq!(wls.col_indices.len(), 2 * n_internal);
    assert_eq!(wls.coeff_x.len(), 2 * n_internal);
    assert_eq!(wls.coeff_y.len(), 2 * n_internal);
    assert_eq!(wls.coeff_z.len(), 2 * n_internal);
    for cell in 0..n_cells {
        let degree = wls.row_offsets[cell + 1] - wls.row_offsets[cell];
        assert!(degree >= 3, "cell {cell} degree {degree}");
    }
}

#[test]
fn wls_gradient_reproduces_linear_field_on_orthogonal_meshes() {
    let expected = [2.0, -0.5, 1.25];
    for cells in [[3, 3, 3], [4, 2, 3]] {
        let geometry = box_geometry(cells);
        let wls = WlsGradientGeometry::build(&geometry).expect("WLS geometry");
        assert_gradient_matches(&geometry, &wls, expected);
    }
}

#[test]
fn wls_gradient_reproduces_linear_field_on_sheared_mesh() {
    let geometry = sheared_box_geometry([4, 3, 2]);
    let wls = WlsGradientGeometry::build(&geometry).expect("WLS geometry");
    assert_gradient_matches(&geometry, &wls, [1.5, -2.0, 0.75]);
}

#[test]
fn wls_gradient_rejects_field_length_mismatch() {
    let geometry = box_geometry([2, 2, 2]);
    let wls = WlsGradientGeometry::build(&geometry).expect("WLS geometry");
    let short = vec![0.0; wls.n_cells - 1];
    let err: GradientError = wls
        .compute_gradient(&short)
        .expect_err("length mismatch must fail");
    test_support::assert_error_contains!(err, "length");
}

#[test]
fn wls_geometry_rejects_singular_stencils() {
    for cells in [[1, 1, 1], [3, 1, 1]] {
        let geometry = box_geometry(cells);
        let err = WlsGradientGeometry::build(&geometry).expect_err("singular stencils must fail");
        test_support::assert_error_contains!(err, "singular");
    }
}

fn quadratic_field(geometry: &ValidatedGeometry) -> Vec<f64> {
    geometry
        .cell_centers
        .iter()
        .map(|center| {
            center[0] * center[0] + 2.0 * center[1] * center[1] + 3.0 * center[2] * center[2]
        })
        .collect()
}

fn quadratic_gradient_error(geometry: &ValidatedGeometry, wls: &WlsGradientGeometry) -> f64 {
    let phi = quadratic_field(geometry);
    let computed = wls.compute_gradient(&phi).expect("gradient computation");
    let mut max_error = 0.0f64;
    for (cell, center) in geometry.cell_centers.iter().enumerate() {
        let expected = [2.0 * center[0], 4.0 * center[1], 6.0 * center[2]];
        max_error = max_error
            .max((computed.x[cell] - expected[0]).abs())
            .max((computed.y[cell] - expected[1]).abs())
            .max((computed.z[cell] - expected[2]).abs());
    }
    max_error
}

#[test]
fn wls_gradient_quadratic_error_converges_first_order_on_orthogonal_and_sheared_mesh() {
    // WLS is exact for linear fields on any valid stencil (tested above), but
    // for quadratic fields one-sided boundary stencils leave an O(h) error.
    let cells_list = [[4, 4, 4], [8, 8, 8], [16, 16, 16]];
    let mut orth_errors = Vec::new();
    let mut sheared_errors = Vec::new();
    for cells in cells_list {
        let orth = box_geometry(cells);
        let orth_wls = WlsGradientGeometry::build(&orth).expect("WLS geometry");
        let sheared = sheared_box_geometry(cells);
        let sheared_wls = WlsGradientGeometry::build(&sheared).expect("WLS geometry");
        orth_errors.push(quadratic_gradient_error(&orth, &orth_wls));
        sheared_errors.push(quadratic_gradient_error(&sheared, &sheared_wls));
    }
    for errors in [&orth_errors, &sheared_errors] {
        assert!(errors.iter().all(|error| error.is_finite() && *error > 0.0));
        assert!(
            errors[1] <= 0.55 * errors[0],
            "first-order refinement 4->8: {errors:?}"
        );
        assert!(
            errors[2] <= 0.55 * errors[1],
            "first-order refinement 8->16: {errors:?}"
        );
    }
    assert!(
        sheared_errors[2] >= 0.9 * orth_errors[2],
        "sheared error must be recorded truthfully: orth={orth_errors:?} sheared={sheared_errors:?}"
    );
}

#[test]
fn wls_gradient_supports_rank_two_single_layer_meshes() {
    // One-cell-thick extruded 2D meshes have coplanar neighbour vectors; the
    // in-plane gradient is well defined and the out-of-plane component is 0.
    let geometry = box_geometry([4, 4, 1]);
    let wls = WlsGradientGeometry::build(&geometry).expect("rank-2 WLS geometry");
    assert_gradient_matches(&geometry, &wls, [2.0, -0.5, 0.0]);

    let sheared = sheared_box_geometry([4, 3, 1]);
    let sheared_wls = WlsGradientGeometry::build(&sheared).expect("rank-2 sheared WLS geometry");
    assert_gradient_matches(&sheared, &sheared_wls, [1.5, -2.0, 0.0]);
}
