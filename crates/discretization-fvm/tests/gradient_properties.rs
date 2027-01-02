//! Property-based tests for the WLS cell gradient.

use discretization_fvm::WlsGradientGeometry;
use mesh_core::MeshData;
use mesh_gen::{generate_hex_box, HexParams};
use proptest::prelude::*;
use solver::mesh::{MeshGeometryBuilder, MeshTopologyValidator, ValidatedGeometry};

type Matrix3 = [[f64; 3]; 3];

const IDENTITY: Matrix3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn mat_mul(a: &Matrix3, b: &Matrix3) -> Matrix3 {
    let mut out = [[0.0; 3]; 3];
    for (row, out_row) in out.iter_mut().enumerate() {
        for (col, out_value) in out_row.iter_mut().enumerate() {
            *out_value = (0..3).map(|k| a[row][k] * b[k][col]).sum();
        }
    }
    out
}

fn mat_vec(m: &Matrix3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn angle_degrees() -> impl Strategy<Value = f64> {
    (-180i64..=180).prop_map(|degrees| (degrees as f64).to_radians())
}

fn rotation_matrix() -> impl Strategy<Value = Matrix3> {
    (angle_degrees(), angle_degrees(), angle_degrees()).prop_map(|(a, b, c)| {
        let (sa, ca) = a.sin_cos();
        let (sb, cb) = b.sin_cos();
        let (sc, cc) = c.sin_cos();
        let rx = [[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]];
        let ry = [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]];
        let rz = [[cc, -sc, 0.0], [sc, cc, 0.0], [0.0, 0.0, 1.0]];
        mat_mul(&rz, &mat_mul(&ry, &rx))
    })
}

fn translation() -> impl Strategy<Value = [f64; 3]> {
    (-16i64..=16, -16i64..=16, -16i64..=16)
        .prop_map(|(x, y, z)| [x as f64 / 4.0, y as f64 / 4.0, z as f64 / 4.0])
}

fn small_f64() -> impl Strategy<Value = f64> {
    (-100i64..=100).prop_map(|value| value as f64 / 4.0)
}

fn vector3() -> impl Strategy<Value = [f64; 3]> {
    (small_f64(), small_f64(), small_f64()).prop_map(|(x, y, z)| [x, y, z])
}

fn cells_2_to_3() -> impl Strategy<Value = [u32; 3]> {
    (2u32..=3, 2u32..=3, 2u32..=3).prop_map(|(x, y, z)| [x, y, z])
}

/// Invertible affine map: rotation times a well-conditioned upper triangular
/// map with positive diagonal (scale + moderate shear).
fn affine_matrix() -> impl Strategy<Value = Matrix3> {
    (
        rotation_matrix(),
        (2i64..=16, 2i64..=16, 2i64..=16),
        (-4i64..=4, -4i64..=4, -4i64..=4),
    )
        .prop_map(|(rotation, (sx, sy, sz), (xy, xz, yz))| {
            let upper = [
                [sx as f64 / 8.0, xy as f64 / 16.0, xz as f64 / 16.0],
                [0.0, sy as f64 / 8.0, yz as f64 / 16.0],
                [0.0, 0.0, sz as f64 / 8.0],
            ];
            mat_mul(&rotation, &upper)
        })
}

/// Similarity transform (rotation and positive uniform scale) plus its scale.
fn similarity() -> impl Strategy<Value = (Matrix3, f64)> {
    (
        rotation_matrix(),
        (2i64..=16).prop_map(|value| value as f64 / 8.0),
    )
        .prop_map(|(rotation, scale)| {
            let mut matrix = rotation;
            for row in &mut matrix {
                for value in row {
                    *value *= scale;
                }
            }
            (matrix, scale)
        })
}

fn transformed_box(cells: [u32; 3], linear: &Matrix3, translation: [f64; 3]) -> ValidatedGeometry {
    let params = HexParams {
        origin: [0.0; 3],
        lengths: [1.0; 3],
        cells,
    };
    let mut mesh: MeshData = generate_hex_box(&params).expect("mesh generation");
    for index in 0..mesh.nodes.x.len() {
        let point = mat_vec(
            linear,
            [
                mesh.nodes.x[index],
                mesh.nodes.y[index],
                mesh.nodes.z[index],
            ],
        );
        mesh.nodes.x[index] = point[0] + translation[0];
        mesh.nodes.y[index] = point[1] + translation[1];
        mesh.nodes.z[index] = point[2] + translation[2];
    }
    let topology = MeshTopologyValidator::validate(mesh).expect("valid topology");
    MeshGeometryBuilder::build(topology).expect("valid geometry")
}

fn check_component(
    label: &str,
    cell: usize,
    actual: f64,
    expected: f64,
    tolerance: f64,
) -> Result<(), TestCaseError> {
    let error = (actual - expected).abs();
    let bound = tolerance * (1.0 + expected.abs());
    prop_assert!(
        error <= bound,
        "cell {} component {}: got {}, expected {}, error {} > {}",
        cell,
        label,
        actual,
        expected,
        error,
        bound
    );
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn wls_gradient_reproduces_linear_fields_on_random_affine_boxes(
        cells in cells_2_to_3(),
        affine in affine_matrix(),
        translation in translation(),
        expected in vector3(),
        offset in small_f64(),
    ) {
        let geometry = transformed_box(cells, &affine, translation);
        let wls = WlsGradientGeometry::build(&geometry)
            .expect("full-rank affine box must have WLS geometry");
        let n = geometry.topology.n_cells;
        prop_assert_eq!(wls.n_cells, n);
        let phi: Vec<f64> = geometry
            .cell_centers
            .iter()
            .map(|center| offset + dot(expected, *center))
            .collect();
        let computed = wls.compute_gradient(&phi).expect("matching field length");
        prop_assert_eq!(computed.x.len(), n);
        prop_assert_eq!(computed.y.len(), n);
        prop_assert_eq!(computed.z.len(), n);
        for (cell, ((&gx, &gy), &gz)) in computed
            .x
            .iter()
            .zip(&computed.y)
            .zip(&computed.z)
            .enumerate()
        {
            check_component("x", cell, gx, expected[0], 1e-9)?;
            check_component("y", cell, gy, expected[1], 1e-9)?;
            check_component("z", cell, gz, expected[2], 1e-9)?;
        }
    }

    #[test]
    fn wls_gradient_is_equivariant_under_similarity_transforms(
        cells in cells_2_to_3(),
        (linear, scale) in similarity(),
        translation in translation(),
        raw_phi in prop::collection::vec(small_f64(), 27),
    ) {
        let base_geometry = transformed_box(cells, &IDENTITY, [0.0; 3]);
        let geometry = transformed_box(cells, &linear, translation);
        let n = base_geometry.topology.n_cells;
        let phi = raw_phi[..n].to_vec();

        let base_wls = WlsGradientGeometry::build(&base_geometry)
            .expect("base box must have full-rank WLS geometry");
        let wls = WlsGradientGeometry::build(&geometry)
            .expect("similarity-transformed box must have full-rank WLS geometry");
        let base_gradient = base_wls
            .compute_gradient(&phi)
            .expect("matching base field length");
        let gradient = wls
            .compute_gradient(&phi)
            .expect("matching transformed field length");

        for (cell, ((&gx, &gy), &gz)) in gradient
            .x
            .iter()
            .zip(&gradient.y)
            .zip(&gradient.z)
            .enumerate()
        {
            // x' = scale * R x + t, so grad' = R grad / scale; `linear` is scale * R.
            let base = mat_vec(
                &linear,
                [base_gradient.x[cell], base_gradient.y[cell], base_gradient.z[cell]],
            );
            let inverse_scale_sq = 1.0 / (scale * scale);
            let expected = [
                base[0] * inverse_scale_sq,
                base[1] * inverse_scale_sq,
                base[2] * inverse_scale_sq,
            ];
            check_component("x", cell, gx, expected[0], 1e-8)?;
            check_component("y", cell, gy, expected[1], 1e-8)?;
            check_component("z", cell, gz, expected[2], 1e-8)?;
        }
    }

    #[test]
    fn wls_gradient_on_rotated_planar_slabs_recovers_in_plane_projection(
        cells in (2u32..=3, 2u32..=3).prop_map(|(nx, ny)| [nx, ny, 1]),
        (linear, _scale) in similarity(),
        translation in translation(),
        field_gradient in vector3(),
        offset in small_f64(),
    ) {
        let geometry = transformed_box(cells, &linear, translation);
        let wls = WlsGradientGeometry::build(&geometry)
            .expect("planar slab must have rank-2 WLS geometry");
        let normal_raw = mat_vec(&linear, [0.0, 0.0, 1.0]);
        let normal_norm = dot(normal_raw, normal_raw).sqrt();
        let normal = [
            normal_raw[0] / normal_norm,
            normal_raw[1] / normal_norm,
            normal_raw[2] / normal_norm,
        ];
        let out_of_plane = dot(field_gradient, normal);
        let expected = [
            field_gradient[0] - out_of_plane * normal[0],
            field_gradient[1] - out_of_plane * normal[1],
            field_gradient[2] - out_of_plane * normal[2],
        ];
        let phi: Vec<f64> = geometry
            .cell_centers
            .iter()
            .map(|center| offset + dot(field_gradient, *center))
            .collect();
        let computed = wls.compute_gradient(&phi).expect("matching field length");
        for (cell, ((&gx, &gy), &gz)) in computed
            .x
            .iter()
            .zip(&computed.y)
            .zip(&computed.z)
            .enumerate()
        {
            check_component("x", cell, gx, expected[0], 1e-9)?;
            check_component("y", cell, gy, expected[1], 1e-9)?;
            check_component("z", cell, gz, expected[2], 1e-9)?;
            let normal_component = dot([gx, gy, gz], normal);
            let gradient_norm = dot([gx, gy, gz], [gx, gy, gz]).sqrt();
            prop_assert!(
                normal_component.abs() <= 1e-9 * (1.0 + gradient_norm),
                "cell {}: normal component {} is not minimal-norm",
                cell,
                normal_component
            );
        }
    }

    #[test]
    fn wls_build_accepts_exactly_geometries_with_at_least_two_extents(
        cells in (1u32..=3, 1u32..=3, 1u32..=3).prop_map(|(x, y, z)| [x, y, z]),
    ) {
        let geometry = transformed_box(cells, &IDENTITY, [0.0; 3]);
        let varying_extents = cells.iter().filter(|&&extent| extent > 1).count();
        let result = WlsGradientGeometry::build(&geometry);
        if varying_extents >= 2 {
            let wls = result.expect("rank-2/3 box must produce WLS geometry");
            prop_assert_eq!(wls.n_cells, geometry.topology.n_cells);
        } else {
            let err = result.expect_err("rank-0/1 stencil must be rejected");
            prop_assert!(
                err.message().to_ascii_lowercase().contains("singular"),
                "unexpected error: {}",
                err.message()
            );
        }
    }

    #[test]
    fn wls_geometry_structure_and_kernel_formula_match_random_affine_boxes(
        cells in cells_2_to_3(),
        affine in affine_matrix(),
        translation in translation(),
        raw_phi in prop::collection::vec(small_f64(), 27),
    ) {
        let geometry = transformed_box(cells, &affine, translation);
        let wls = WlsGradientGeometry::build(&geometry)
            .expect("full-rank affine box must have WLS geometry");
        let n = geometry.topology.n_cells;
        let n_internal = geometry.topology.n_internal_faces;
        prop_assert_eq!(wls.n_cells, n);
        prop_assert_eq!(wls.row_offsets.len(), n + 1);
        prop_assert_eq!(wls.row_offsets[0], 0);
        prop_assert_eq!(*wls.row_offsets.last().unwrap(), 2 * n_internal);
        prop_assert_eq!(wls.col_indices.len(), 2 * n_internal);
        prop_assert_eq!(wls.coeff_x.len(), 2 * n_internal);
        prop_assert_eq!(wls.coeff_y.len(), 2 * n_internal);
        prop_assert_eq!(wls.coeff_z.len(), 2 * n_internal);
        for (cell, offsets) in wls.row_offsets.windows(2).enumerate() {
            let start = offsets[0];
            let end = offsets[1];
            prop_assert!(start <= end && end <= wls.col_indices.len());
            let expected_degree = geometry.topology.cell_faces[cell]
                .iter()
                .filter(|&&face| face < n_internal)
                .count();
            prop_assert_eq!(end - start, expected_degree);
            for k in start..end {
                prop_assert!(wls.col_indices[k] < n);
                prop_assert!(wls.coeff_x[k].is_finite());
                prop_assert!(wls.coeff_y[k].is_finite());
                prop_assert!(wls.coeff_z[k].is_finite());
            }
        }
        let phi = raw_phi[..n].to_vec();
        let computed = wls.compute_gradient(&phi).expect("matching field length");
        for (cell, offsets) in wls.row_offsets.windows(2).enumerate() {
            let start = offsets[0];
            let end = offsets[1];
            let (mut expected_x, mut expected_y, mut expected_z) = (0.0, 0.0, 0.0);
            for k in start..end {
                let delta = phi[wls.col_indices[k]] - phi[cell];
                expected_x += wls.coeff_x[k] * delta;
                expected_y += wls.coeff_y[k] * delta;
                expected_z += wls.coeff_z[k] * delta;
            }
            let tolerance = 1e-12;
            prop_assert!((computed.x[cell] - expected_x).abs() <= tolerance * (1.0 + expected_x.abs()));
            prop_assert!((computed.y[cell] - expected_y).abs() <= tolerance * (1.0 + expected_y.abs()));
            prop_assert!((computed.z[cell] - expected_z).abs() <= tolerance * (1.0 + expected_z.abs()));
        }

        let short = wls
            .compute_gradient(&phi[..n - 1])
            .expect_err("short field must fail");
        prop_assert!(short.message().to_ascii_lowercase().contains("length"));
        let mut long_phi = phi.clone();
        long_phi.push(0.0);
        let long = wls
            .compute_gradient(&long_phi)
            .expect_err("long field must fail");
        prop_assert!(long.message().to_ascii_lowercase().contains("length"));
    }

    #[test]
    fn wls_constant_field_has_zero_gradient(
        cells in cells_2_to_3(),
        affine in affine_matrix(),
        translation in translation(),
        offset in small_f64(),
    ) {
        let geometry = transformed_box(cells, &affine, translation);
        let wls = WlsGradientGeometry::build(&geometry)
            .expect("full-rank affine box must have WLS geometry");
        let phi = vec![offset; geometry.topology.n_cells];
        let computed = wls.compute_gradient(&phi).expect("matching field length");
        prop_assert!(computed.x.iter().all(|&value| value.abs() <= 1e-12));
        prop_assert!(computed.y.iter().all(|&value| value.abs() <= 1e-12));
        prop_assert!(computed.z.iter().all(|&value| value.abs() <= 1e-12));
    }
}
