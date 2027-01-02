use mesh_core::{BoundaryPatch, MeshData, NodeCoords};
use mesh_gen::{generate_hex_box, HexParams};
use solver::mesh::{
    GeometryError, MeshGeometryBuilder, MeshTopologyValidator, MeshValidationError,
    TopologyValidatedMesh, ValidatedGeometry,
};

fn cube(n: u32) -> MeshData {
    generate_hex_box(&HexParams::cube(n)).expect("cube mesh generation must succeed")
}

fn box_mesh(cells: [u32; 3], lengths: [f64; 3]) -> MeshData {
    generate_hex_box(&HexParams {
        origin: [0.0; 3],
        lengths,
        cells,
    })
    .expect("box mesh generation must succeed")
}

fn validate(mesh: MeshData) -> TopologyValidatedMesh {
    MeshTopologyValidator::validate(mesh).expect("topology must be valid")
}

fn build(mesh: MeshData) -> ValidatedGeometry {
    let topology = validate(mesh);
    MeshGeometryBuilder::build(topology).expect("geometry must be valid")
}

fn expect_topology_error(mesh: MeshData, needle: &str) -> MeshValidationError {
    let err = MeshTopologyValidator::validate(mesh).expect_err("topology must be rejected");
    test_support::assert_error_contains!(err, needle)
}

fn expect_geometry_error(mesh: MeshData, needle: &str) -> GeometryError {
    let topology = validate(mesh);
    let err = MeshGeometryBuilder::build(topology).expect_err("geometry must be rejected");
    test_support::assert_error_contains!(err, needle)
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-12,
        "actual {actual} != expected {expected}"
    );
}

fn assert_vec3_close(actual: [f64; 3], expected: [f64; 3]) {
    for axis in 0..3 {
        assert_close(actual[axis], expected[axis]);
    }
}

fn flip_face(mesh: &mut MeshData, face: usize) {
    let start = mesh.face_offsets[face] as usize;
    let end = mesh.face_offsets[face + 1] as usize;
    mesh.face_nodes[start + 1..end].reverse();
}

fn flip_all_faces(mesh: &mut MeshData) {
    let n_faces = mesh.face_offsets.len() - 1;
    for face in 0..n_faces {
        flip_face(mesh, face);
    }
}

#[test]
fn validates_single_and_two_cell_hex_topology() {
    let single = validate(cube(1));
    assert_eq!(single.n_cells, 1);
    assert_eq!(single.n_internal_faces, 0);
    assert_eq!(single.mesh.face_offsets.len(), 7);
    assert_eq!(single.cell_faces.len(), 1);
    assert_eq!(single.cell_faces[0].len(), 6);

    let two = validate(box_mesh([2, 1, 1], [2.0, 1.0, 1.0]));
    assert_eq!(two.n_cells, 2);
    assert_eq!(two.n_internal_faces, 1);
    assert_eq!(two.cell_faces.len(), 2);
    assert!(two.cell_faces[0].contains(&0));
    assert!(two.cell_faces[1].contains(&0));
    assert_eq!(two.cell_faces[0].len(), 6);
    assert_eq!(two.cell_faces[1].len(), 6);
}

#[test]
fn rejects_malformed_face_storage() {
    let mut mesh = cube(1);
    mesh.nodes.y.pop();
    expect_topology_error(mesh, "coordinate");

    let mut mesh = cube(1);
    mesh.face_offsets.clear();
    expect_topology_error(mesh, "offsets");

    let mut mesh = cube(1);
    mesh.face_offsets[0] = 1;
    expect_topology_error(mesh, "offsets");

    let mut mesh = cube(1);
    mesh.face_offsets[2] = mesh.face_offsets[1];
    expect_topology_error(mesh, "offsets");

    let mut mesh = cube(1);
    mesh.face_nodes.pop();
    expect_topology_error(mesh, "face_nodes");

    let mut mesh = cube(1);
    mesh.face_nodes[0] = 999;
    expect_topology_error(mesh, "out of range");

    let short_face = MeshData {
        nodes: NodeCoords {
            x: vec![0.0, 1.0, 0.0],
            y: vec![0.0, 0.0, 1.0],
            z: vec![0.0; 3],
        },
        face_offsets: vec![0, 2],
        face_nodes: vec![0, 1],
        owner: vec![0],
        neighbour: vec![],
        boundaries: vec![],
    };
    expect_topology_error(short_face, "3");
}

#[test]
fn rejects_bad_owner_neighbour_and_cell_incidence() {
    let mut mesh = cube(1);
    mesh.owner.pop();
    expect_topology_error(mesh, "owner");

    let mut mesh = cube(1);
    mesh.neighbour = vec![0; 7];
    expect_topology_error(mesh, "neighbour");

    let mut mesh = cube(1);
    mesh.neighbour = vec![0];
    expect_topology_error(mesh, "self");

    let mut mesh = cube(1);
    mesh.owner[0] = 5;
    expect_topology_error(mesh, "unreferenced");

    let three_face_cell = MeshData {
        nodes: test_support::tetra_nodes(),
        face_offsets: vec![0, 3, 6, 9],
        face_nodes: vec![0, 1, 2, 0, 2, 3, 0, 3, 1],
        owner: vec![0; 3],
        neighbour: vec![],
        boundaries: vec![BoundaryPatch {
            name: "all".to_owned(),
            start_face: 0,
            n_faces: 3,
        }],
    };
    expect_topology_error(three_face_cell, "faces");
}

#[test]
fn rejects_face_offsets_that_exceed_face_nodes_length() {
    let mesh = MeshData {
        nodes: test_support::tetra_nodes(),
        face_offsets: vec![0, 10, 5],
        face_nodes: vec![0, 1, 2, 0, 3],
        owner: vec![0, 0],
        neighbour: vec![],
        boundaries: vec![],
    };
    expect_topology_error(mesh, "face_offsets");
}

#[test]
fn rejects_non_manifold_open_mesh() {
    let mut mesh = cube(1);
    mesh.face_offsets.pop();
    let last_offset = *mesh.face_offsets.last().expect("last remaining offset");
    mesh.face_nodes.truncate(last_offset as usize);
    mesh.owner.pop();
    mesh.boundaries.pop();
    expect_topology_error(mesh, "edge");
}

#[test]
fn rejects_invalid_boundary_patches() {
    let mut mesh = cube(1);
    mesh.boundaries[0].name = "other".to_owned();
    expect_topology_error(mesh, "other");

    let mut mesh = cube(1);
    mesh.boundaries[1].name = mesh.boundaries[0].name.clone();
    expect_topology_error(mesh, "duplicate");

    let mut mesh = cube(1);
    mesh.boundaries[1].start_face = 0;
    expect_topology_error(mesh, "contiguous");

    let mut mesh = cube(1);
    mesh.boundaries[1].start_face = 2;
    expect_topology_error(mesh, "contiguous");

    let mut mesh = cube(1);
    mesh.boundaries.pop();
    expect_topology_error(mesh, "uncovered");

    let mut mesh = cube(1);
    mesh.boundaries[0].n_faces = 0;
    expect_topology_error(mesh, "at least one");

    let mut mesh = cube(1);
    mesh.boundaries[0].n_faces = 7;
    expect_topology_error(mesh, "extends past");
}

#[test]
fn builds_geometry_for_unit_hex_cube() {
    let geometry = build(cube(1));
    assert_eq!(geometry.topology.n_cells, 1);
    assert_eq!(geometry.face_centers.len(), 6);
    assert_eq!(geometry.face_area_vectors.len(), 6);
    assert_eq!(geometry.cell_centers.len(), 1);
    assert_eq!(geometry.cell_volumes.len(), 1);

    assert_vec3_close(geometry.cell_centers[0], [0.5, 0.5, 0.5]);
    assert_close(geometry.cell_volumes[0], 1.0);
    assert_close(geometry.total_volume, 1.0);

    let expected_centers = [
        [0.0, 0.5, 0.5],
        [1.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 1.0, 0.5],
        [0.5, 0.5, 0.0],
        [0.5, 0.5, 1.0],
    ];
    let expected_areas = [
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0],
    ];
    for face in 0..6 {
        assert_vec3_close(geometry.face_centers[face], expected_centers[face]);
        assert_vec3_close(geometry.face_area_vectors[face], expected_areas[face]);
    }
}

#[test]
fn builds_geometry_for_two_cell_hex_box() {
    let geometry = build(box_mesh([2, 1, 1], [2.0, 1.0, 1.0]));
    assert_eq!(geometry.topology.n_cells, 2);
    assert_eq!(geometry.topology.n_internal_faces, 1);

    assert_vec3_close(geometry.cell_centers[0], [0.5, 0.5, 0.5]);
    assert_vec3_close(geometry.cell_centers[1], [1.5, 0.5, 0.5]);
    assert_close(geometry.cell_volumes[0], 1.0);
    assert_close(geometry.cell_volumes[1], 1.0);
    assert_close(geometry.total_volume, 2.0);

    assert_vec3_close(geometry.face_centers[0], [1.0, 0.5, 0.5]);
    assert_vec3_close(geometry.face_area_vectors[0], [1.0, 0.0, 0.0]);
}

#[test]
fn geometry_rejects_non_finite_coordinates() {
    let mut mesh = cube(1);
    mesh.nodes.x[0] = f64::NAN;
    expect_geometry_error(mesh, "finite");
}

#[test]
fn geometry_rejects_zero_area_faces() {
    let mut mesh = cube(1);
    mesh.nodes.z.fill(0.0);
    expect_geometry_error(mesh, "area");
}

#[test]
fn geometry_rejects_wrong_boundary_face_orientation() {
    let mut mesh = cube(1);
    flip_face(&mut mesh, 0);
    expect_geometry_error(mesh, "orientation");
}

#[test]
fn geometry_rejects_wrong_internal_face_orientation() {
    let mut mesh = box_mesh([2, 1, 1], [2.0, 1.0, 1.0]);
    flip_face(&mut mesh, 0);
    expect_geometry_error(mesh, "orientation");
}

#[test]
fn geometry_rejects_negative_cell_volume() {
    let mut mesh = cube(1);
    flip_all_faces(&mut mesh);
    expect_geometry_error(mesh, "volume");
}

#[test]
fn rejects_cell_ids_that_cannot_be_contiguous_without_large_allocation() {
    let mut mesh = cube(1);
    mesh.owner[0] = 1_000_000;
    let err = MeshTopologyValidator::validate(mesh)
        .expect_err("oversized cell id must be rejected before allocation");
    test_support::assert_error_contains!(err, "out of range");
}

#[test]
fn error_types_expose_message_display_and_std_error() {
    let topology_err = MeshTopologyValidator::validate(cube(1))
        .and_then(|mut topology| {
            topology.mesh.face_offsets.clear();
            MeshTopologyValidator::validate(topology.mesh)
        })
        .expect_err("empty offsets must fail");
    assert!(!topology_err.message().is_empty());
    assert!(format!("{topology_err}").contains(topology_err.message()));

    let geometry_err = {
        let mut mesh = cube(1);
        mesh.nodes.x[0] = f64::INFINITY;
        let topology = validate(mesh);
        MeshGeometryBuilder::build(topology).expect_err("infinite coordinate must fail")
    };
    assert!(!geometry_err.message().is_empty());
    assert!(format!("{geometry_err}").contains(geometry_err.message()));

    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<MeshValidationError>();
    assert_std_error::<GeometryError>();
}
