use mesh_core::{MeshData, NodeCoords};
use solver::mesh::MeshTopologyValidator;

#[test]
fn rejects_mesh_without_boundary_faces() {
    let tetra_faces = [[0u32, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
    let mut face_offsets = vec![0u32];
    let mut face_nodes = Vec::new();
    for face in tetra_faces {
        face_nodes.extend_from_slice(&face);
        face_offsets.push(face_nodes.len() as u32);
    }
    let mesh = MeshData {
        nodes: NodeCoords {
            x: vec![0.0, 1.0, 0.0, 0.0],
            y: vec![0.0, 0.0, 1.0, 0.0],
            z: vec![0.0, 0.0, 0.0, 1.0],
        },
        face_offsets,
        face_nodes,
        owner: vec![0; 4],
        neighbour: vec![1; 4],
        boundaries: vec![],
    };
    let err = MeshTopologyValidator::validate(mesh)
        .expect_err("mesh without boundary faces must be rejected");
    assert!(
        err.message().to_ascii_lowercase().contains("boundary"),
        "message: {}",
        err.message()
    );
}
