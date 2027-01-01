use mesh_core::MeshData;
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
        nodes: test_support::tetra_nodes(),
        face_offsets,
        face_nodes,
        owner: vec![0; 4],
        neighbour: vec![1; 4],
        boundaries: vec![],
    };
    let err = MeshTopologyValidator::validate(mesh)
        .expect_err("mesh without boundary faces must be rejected");
    test_support::assert_error_contains!(err, "boundary");
}
