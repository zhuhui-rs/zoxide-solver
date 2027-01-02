//! Property-based tests for mesh topology validation and geometry construction.

use mesh_core::MeshData;
use mesh_gen::{generate_hex_box, HexParams};
use proptest::prelude::*;
use solver::mesh::{
    dot3, subtract3, MeshGeometryBuilder, MeshTopologyValidator, ValidatedGeometry,
};

type Matrix3 = [[f64; 3]; 3];

fn small_f64() -> impl Strategy<Value = f64> {
    (-16i64..=16).prop_map(|value| value as f64 / 4.0)
}

fn positive_length() -> impl Strategy<Value = f64> {
    (1i64..=8).prop_map(|value| value as f64 / 4.0)
}

fn cells_1_to_2() -> impl Strategy<Value = [u32; 3]> {
    (1u32..=2, 1u32..=2, 1u32..=2).prop_map(|(x, y, z)| [x, y, z])
}

fn cells_with_internal_faces() -> impl Strategy<Value = [u32; 3]> {
    prop_oneof![
        Just([2u32, 1, 1]),
        Just([1, 2, 1]),
        Just([1, 1, 2]),
        Just([2, 2, 1]),
        Just([2, 1, 2]),
        Just([1, 2, 2]),
        Just([2, 2, 2]),
    ]
}

fn origin() -> impl Strategy<Value = [f64; 3]> {
    (small_f64(), small_f64(), small_f64()).prop_map(|(x, y, z)| [x, y, z])
}

fn lengths() -> impl Strategy<Value = [f64; 3]> {
    (positive_length(), positive_length(), positive_length()).prop_map(|(x, y, z)| [x, y, z])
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

fn translation() -> impl Strategy<Value = [f64; 3]> {
    origin()
}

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

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale_vec(a: [f64; 3], factor: f64) -> [f64; 3] {
    [a[0] * factor, a[1] * factor, a[2] * factor]
}

fn close(actual: f64, expected: f64, tol: f64, label: &str) -> Result<(), TestCaseError> {
    let error = (actual - expected).abs();
    let bound = tol * (1.0 + expected.abs());
    prop_assert!(
        error <= bound,
        "{}: got {}, expected {}, error {} > {}",
        label,
        actual,
        expected,
        error,
        bound
    );
    Ok(())
}

fn close_vec(
    actual: [f64; 3],
    expected: [f64; 3],
    tol: f64,
    label: &str,
) -> Result<(), TestCaseError> {
    for axis in 0..3 {
        close(actual[axis], expected[axis], tol, label)?;
    }
    Ok(())
}

fn box_mesh(cells: [u32; 3], origin: [f64; 3], lengths: [f64; 3]) -> MeshData {
    generate_hex_box(&HexParams {
        origin,
        lengths,
        cells,
    })
    .expect("box mesh generation must succeed")
}

fn build_geometry(mesh: MeshData) -> ValidatedGeometry {
    let topology = MeshTopologyValidator::validate(mesh).expect("valid hex box topology");
    MeshGeometryBuilder::build(topology).expect("valid hex box geometry")
}

fn transform_mesh(mesh: &MeshData, linear: &Matrix3, translation: [f64; 3]) -> MeshData {
    let mut transformed = mesh.clone();
    for index in 0..mesh.nodes.x.len() {
        let point = mat_vec(
            linear,
            [
                mesh.nodes.x[index],
                mesh.nodes.y[index],
                mesh.nodes.z[index],
            ],
        );
        transformed.nodes.x[index] = point[0] + translation[0];
        transformed.nodes.y[index] = point[1] + translation[1];
        transformed.nodes.z[index] = point[2] + translation[2];
    }
    transformed
}

fn expected_internal_faces(cells: [u32; 3]) -> usize {
    let [nx, ny, nz] = cells.map(|n| n as usize);
    (nx - 1) * ny * nz + nx * (ny - 1) * nz + nx * ny * (nz - 1)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn topology_structure_matches_box_generator(
        cells in cells_1_to_2(),
        lengths in lengths(),
    ) {
        let mesh = box_mesh(cells, [0.0; 3], lengths);
        let topology = MeshTopologyValidator::validate(mesh).expect("valid box topology");
        let expected_cells = (cells[0] * cells[1] * cells[2]) as usize;
        let expected_internal = expected_internal_faces(cells);
        prop_assert_eq!(topology.n_cells, expected_cells);
        prop_assert_eq!(topology.n_internal_faces, expected_internal);
        prop_assert_eq!(topology.cell_faces.len(), expected_cells);
        let n_faces = topology.mesh.face_offsets.len() - 1;
        prop_assert_eq!(topology.mesh.owner.len(), n_faces);
        prop_assert_eq!(topology.mesh.neighbour.len(), expected_internal);
        prop_assert!(topology.n_cells <= n_faces + topology.n_internal_faces);
        let mut face_incidence = vec![0usize; n_faces];
        for faces in &topology.cell_faces {
            prop_assert!(faces.len() >= 4);
            for &face in faces {
                prop_assert!(face < n_faces);
                face_incidence[face] += 1;
            }
        }
        for (face, &incidence) in face_incidence.iter().enumerate() {
            let expected = if face < expected_internal { 2 } else { 1 };
            prop_assert_eq!(incidence, expected);
        }
        for face in 0..expected_internal {
            let owner = topology.mesh.owner[face] as usize;
            let neighbour = topology.mesh.neighbour[face] as usize;
            prop_assert!(topology.cell_faces[owner].contains(&face));
            prop_assert!(topology.cell_faces[neighbour].contains(&face));
        }
    }

    #[test]
    fn geometry_box_volumes_centers_and_orientations_match(
        cells in cells_1_to_2(),
        origin in origin(),
        lengths in lengths(),
    ) {
        let geometry = build_geometry(box_mesh(cells, origin, lengths));
        let n_cells = geometry.topology.n_cells;
        let expected_volume = lengths[0] * lengths[1] * lengths[2];
        close(geometry.total_volume, expected_volume, 1e-9, "total volume")?;
        let volume_sum: f64 = geometry.cell_volumes.iter().sum();
        close(volume_sum, expected_volume, 1e-9, "cell volume sum")?;
        for (cell, &volume) in geometry.cell_volumes.iter().enumerate() {
            prop_assert!(volume > 0.0);
            close(
                volume,
                expected_volume / n_cells as f64,
                1e-9,
                "uniform cell volume",
            )?;
            prop_assert!(geometry.cell_centers[cell].iter().all(|value| value.is_finite()));
        }
        for (axis, &extent) in lengths.iter().enumerate() {
            let lower = origin[axis] - 1e-9;
            let upper = origin[axis] + extent + 1e-9;
            for center in &geometry.cell_centers {
                prop_assert!(center[axis] >= lower && center[axis] <= upper);
            }
            for center in &geometry.face_centers {
                prop_assert!(center[axis] >= lower && center[axis] <= upper);
            }
        }
        for (face, area_vector) in geometry.face_area_vectors.iter().enumerate() {
            prop_assert!(area_vector.iter().all(|value| value.is_finite()));
            let area = dot3(*area_vector, *area_vector).sqrt();
            prop_assert!(area > 0.0);
            let direction = if face < geometry.topology.n_internal_faces {
                let owner = geometry.topology.mesh.owner[face] as usize;
                let neighbour = geometry.topology.mesh.neighbour[face] as usize;
                subtract3(geometry.cell_centers[neighbour], geometry.cell_centers[owner])
            } else {
                let owner = geometry.topology.mesh.owner[face] as usize;
                subtract3(geometry.face_centers[face], geometry.cell_centers[owner])
            };
            prop_assert!(dot3(*area_vector, direction) > 0.0);
        }
        for (cell, faces) in geometry.topology.cell_faces.iter().enumerate() {
            let mut area_sum = [0.0; 3];
            for &face in faces {
                let sign = if geometry.topology.mesh.owner[face] as usize == cell {
                    1.0
                } else {
                    -1.0
                };
                area_sum = add(area_sum, scale_vec(geometry.face_area_vectors[face], sign));
            }
            close_vec(area_sum, [0.0; 3], 1e-9, "closed cell area vector sum")?;
        }
    }

    #[test]
    fn geometry_is_equivariant_under_similarity_transforms(
        cells in cells_1_to_2(),
        lengths in lengths(),
        (linear, scale) in similarity(),
        translation in translation(),
    ) {
        let base_mesh = box_mesh(cells, [0.0; 3], lengths);
        let base = build_geometry(base_mesh.clone());
        let transformed_mesh = transform_mesh(&base_mesh, &linear, translation);
        let transformed = build_geometry(transformed_mesh);
        prop_assert_eq!(transformed.topology.n_cells, base.topology.n_cells);
        prop_assert_eq!(
            transformed.topology.n_internal_faces,
            base.topology.n_internal_faces
        );
        let volume_scale = scale * scale * scale;
        close(
            transformed.total_volume,
            base.total_volume * volume_scale,
            1e-8,
            "transformed total volume",
        )?;
        for (cell, &base_volume) in base.cell_volumes.iter().enumerate() {
            close(
                transformed.cell_volumes[cell],
                base_volume * volume_scale,
                1e-8,
                "transformed cell volume",
            )?;
            let expected_center = add(mat_vec(&linear, base.cell_centers[cell]), translation);
            close_vec(
                transformed.cell_centers[cell],
                expected_center,
                1e-9,
                "transformed cell center",
            )?;
        }
        for (face, &base_area) in base.face_area_vectors.iter().enumerate() {
            let expected_center = add(mat_vec(&linear, base.face_centers[face]), translation);
            close_vec(
                transformed.face_centers[face],
                expected_center,
                1e-9,
                "transformed face center",
            )?;
            let expected_area = scale_vec(mat_vec(&linear, base_area), scale);
            close_vec(
                transformed.face_area_vectors[face],
                expected_area,
                1e-9,
                "transformed face area vector",
            )?;
        }
    }

    #[test]
    fn malformed_topology_mutations_are_rejected(
        cells in cells_with_internal_faces(),
        mutation in 0usize..6,
    ) {
        let mut mesh = box_mesh(cells, [0.0; 3], [1.0; 3]);
        let needle = match mutation {
            0 => {
                mesh.owner[0] = cells[0] * cells[1] * cells[2] + 1;
                "cell id"
            }
            1 => {
                mesh.face_nodes[0] = mesh.nodes.x.len() as u32;
                "out of range"
            }
            2 => {
                mesh.boundaries[1].name = mesh.boundaries[0].name.clone();
                "duplicate"
            }
            3 => {
                mesh.boundaries[0].n_faces = 0;
                "at least one"
            }
            4 => {
                mesh.neighbour[0] = mesh.owner[0];
                "self"
            }
            _ => {
                mesh.face_offsets[1] = 1;
                "offsets"
            }
        };
        let err = MeshTopologyValidator::validate(mesh)
            .expect_err("malformed topology must be rejected");
        prop_assert!(
            err.message().to_ascii_lowercase().contains(needle),
            "expected {:?} in error: {}",
            needle,
            err.message()
        );
    }

    #[test]
    fn oversized_cell_ids_are_rejected_without_large_allocation(
        cells in cells_1_to_2(),
        huge in prop_oneof![
            Just(u32::MAX),
            Just(u32::MAX - 1),
            Just(1_000_000u32),
            Just(100_000u32),
        ],
        target in 0usize..2,
    ) {
        let mut mesh = box_mesh(cells, [0.0; 3], [1.0; 3]);
        if target == 0 {
            mesh.owner[0] = huge;
        } else {
            mesh.neighbour = vec![huge];
        }
        let err = MeshTopologyValidator::validate(mesh)
            .expect_err("oversized cell id must be rejected");
        prop_assert!(
            err.message().to_ascii_lowercase().contains("out of range"),
            "unexpected error: {}",
            err.message()
        );
    }

    #[test]
    fn non_finite_coordinates_pass_topology_but_fail_geometry(
        cells in cells_1_to_2(),
        node_raw in any::<usize>(),
        axis in 0usize..3,
        bad_value in prop_oneof![
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
        ],
    ) {
        let mut mesh = box_mesh(cells, [0.0; 3], [1.0; 3]);
        let node = node_raw % mesh.nodes.x.len();
        let coordinates = match axis {
            0 => &mut mesh.nodes.x,
            1 => &mut mesh.nodes.y,
            _ => &mut mesh.nodes.z,
        };
        coordinates[node] = bad_value;
        let topology = MeshTopologyValidator::validate(mesh)
            .expect("topology validation does not inspect coordinate finiteness");
        let err = MeshGeometryBuilder::build(topology)
            .expect_err("non-finite coordinates must fail geometry");
        prop_assert!(
            err.message().to_ascii_lowercase().contains("finite"),
            "unexpected error: {}",
            err.message()
        );
    }

    #[test]
    fn collapsed_coordinates_pass_topology_but_fail_geometry(
        cells in cells_1_to_2(),
        axis in 0usize..3,
        value in small_f64(),
    ) {
        let mut mesh = box_mesh(cells, [0.0; 3], [1.0; 3]);
        match axis {
            0 => mesh.nodes.x.fill(value),
            1 => mesh.nodes.y.fill(value),
            _ => mesh.nodes.z.fill(value),
        };
        let topology = MeshTopologyValidator::validate(mesh)
            .expect("collapsed geometry is still topologically valid");
        let err = MeshGeometryBuilder::build(topology)
            .expect_err("collapsed geometry must fail geometry");
        prop_assert!(
            err.message().to_ascii_lowercase().contains("area")
                || err.message().to_ascii_lowercase().contains("volume"),
            "unexpected error: {}",
            err.message()
        );
    }
}
