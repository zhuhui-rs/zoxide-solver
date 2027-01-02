//! Solver-side mesh topology validation and geometry construction.

use std::collections::{HashMap, HashSet};

use mesh_core::{MeshData, NodeCoords};

error_macros::define_message_error! {
    /// Topology validation error.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct MeshValidationError;
    fn new;
}

error_macros::define_message_error! {
    /// Geometry construction/validation error.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct GeometryError;
    fn new;
}

/// Topology that passed solver-side structural validation.
#[derive(Debug)]
pub struct TopologyValidatedMesh {
    pub mesh: MeshData,
    pub n_cells: usize,
    pub n_internal_faces: usize,
    /// Faces incident to each cell, in face-index order.
    pub cell_faces: Vec<Vec<usize>>,
}

/// Validator for raw Face-Cell mesh topology.
#[derive(Debug, Default, Clone, Copy)]
pub struct MeshTopologyValidator;

impl MeshTopologyValidator {
    /// Validate topology invariants and return a topology-only mesh handle.
    pub fn validate(mesh: MeshData) -> Result<TopologyValidatedMesh, MeshValidationError> {
        validate_topology(mesh)
    }
}

/// Geometry for a validated mesh.
#[derive(Debug)]
pub struct ValidatedGeometry {
    pub topology: TopologyValidatedMesh,
    pub face_centers: Vec<[f64; 3]>,
    pub face_area_vectors: Vec<[f64; 3]>,
    pub cell_centers: Vec<[f64; 3]>,
    pub cell_volumes: Vec<f64>,
    pub total_volume: f64,
}

/// Builder for validated mesh geometry.
#[derive(Debug, Default, Clone, Copy)]
pub struct MeshGeometryBuilder;

impl MeshGeometryBuilder {
    /// Build and validate geometry from topology-validated mesh data.
    pub fn build(topology: TopologyValidatedMesh) -> Result<ValidatedGeometry, GeometryError> {
        build_geometry(topology)
    }
}

fn validate_topology(mesh: MeshData) -> Result<TopologyValidatedMesh, MeshValidationError> {
    if mesh.nodes.x.len() != mesh.nodes.y.len() || mesh.nodes.x.len() != mesh.nodes.z.len() {
        return Err(MeshValidationError::new(
            "node coordinate arrays must have equal length",
        ));
    }
    let n_nodes = mesh.nodes.x.len();

    let offsets = &mesh.face_offsets;
    if offsets.len() < 2 {
        return Err(MeshValidationError::new(
            "face_offsets must contain at least one face",
        ));
    }
    if offsets[0] != 0 {
        return Err(MeshValidationError::new("face_offsets must start at 0"));
    }
    if offsets.last().copied() != Some(mesh.face_nodes.len() as u32) {
        return Err(MeshValidationError::new(
            "face_offsets last entry must equal face_nodes length",
        ));
    }

    let n_faces = offsets.len() - 1;
    for face in 0..n_faces {
        let start = offsets[face] as usize;
        let end = offsets[face + 1] as usize;
        if end <= start || end - start < 3 {
            return Err(MeshValidationError::new(format!(
                "face_offsets must be strictly increasing and each face must have at least 3 nodes (face {face})"
            )));
        }
        if end > mesh.face_nodes.len() {
            return Err(MeshValidationError::new(format!(
                "face_offsets entry {end} exceeds face_nodes length {} (face {face})",
                mesh.face_nodes.len()
            )));
        }
        for &node in &mesh.face_nodes[start..end] {
            if node as usize >= n_nodes {
                return Err(MeshValidationError::new(format!(
                    "face {face} node index {node} out of range for {n_nodes} nodes"
                )));
            }
        }
    }

    if mesh.owner.len() != n_faces {
        return Err(MeshValidationError::new(format!(
            "owner length {} does not match face count {n_faces}",
            mesh.owner.len()
        )));
    }
    let n_internal = mesh.neighbour.len();
    if n_internal > n_faces {
        return Err(MeshValidationError::new(format!(
            "neighbour length {n_internal} exceeds face count {n_faces}"
        )));
    }

    let max_cell_id = mesh
        .owner
        .iter()
        .chain(mesh.neighbour.iter())
        .copied()
        .max();
    let n_cells = match max_cell_id {
        Some(max) => {
            let required = (max as usize)
                .checked_add(1)
                .ok_or_else(|| MeshValidationError::new(format!("cell id {max} out of range")))?;
            let reference_count = mesh.owner.len() + n_internal;
            if required > reference_count {
                return Err(MeshValidationError::new(format!(
                    "cell id {max} out of range: {required} contiguous cells required but only {reference_count} face-cell references exist"
                )));
            }
            required
        }
        None => 0,
    };
    let mut seen_cells = vec![false; n_cells];
    for &cell in mesh.owner.iter().chain(mesh.neighbour.iter()) {
        seen_cells[cell as usize] = true;
    }
    if let Some(missing) = seen_cells.iter().position(|&seen| !seen) {
        return Err(MeshValidationError::new(format!(
            "unreferenced cell id {missing}: cell ids must be contiguous from 0"
        )));
    }

    for face in 0..n_internal {
        let owner = mesh.owner[face] as usize;
        let neighbour = mesh.neighbour[face] as usize;
        if owner == neighbour {
            return Err(MeshValidationError::new(format!(
                "internal face {face} is a self-neighbour of cell {owner}"
            )));
        }
    }

    let mut cell_faces = vec![Vec::new(); n_cells];
    for face in 0..n_faces {
        cell_faces[mesh.owner[face] as usize].push(face);
        if face < n_internal {
            cell_faces[mesh.neighbour[face] as usize].push(face);
        }
    }
    for (cell, faces) in cell_faces.iter().enumerate() {
        if faces.len() < 4 {
            return Err(MeshValidationError::new(format!(
                "cell {cell} has only {} faces: at least 4 are required",
                faces.len()
            )));
        }
    }

    validate_cell_manifold_edges(&mesh, &cell_faces)?;
    validate_boundary_patches(&mesh, n_internal, n_faces)?;

    Ok(TopologyValidatedMesh {
        mesh,
        n_cells,
        n_internal_faces: n_internal,
        cell_faces,
    })
}

fn validate_cell_manifold_edges(
    mesh: &MeshData,
    cell_faces: &[Vec<usize>],
) -> Result<(), MeshValidationError> {
    for (cell, faces) in cell_faces.iter().enumerate() {
        let mut edge_counts: HashMap<(u32, u32), usize> = HashMap::new();
        for &face in faces {
            let start = mesh.face_offsets[face] as usize;
            let end = mesh.face_offsets[face + 1] as usize;
            let nodes = &mesh.face_nodes[start..end];
            for index in 0..nodes.len() {
                let a = nodes[index];
                let b = nodes[(index + 1) % nodes.len()];
                let edge = if a < b { (a, b) } else { (b, a) };
                *edge_counts.entry(edge).or_insert(0) += 1;
            }
        }
        if let Some((edge, count)) = edge_counts.iter().find(|(_, count)| **count != 2) {
            return Err(MeshValidationError::new(format!(
                "mesh is not a closed manifold: cell {cell} edge ({}, {}) appears {count} time(s), expected 2",
                edge.0, edge.1
            )));
        }
    }
    Ok(())
}

fn validate_boundary_patches(
    mesh: &MeshData,
    n_internal: usize,
    n_faces: usize,
) -> Result<(), MeshValidationError> {
    if n_internal == n_faces {
        return Err(MeshValidationError::new(
            "mesh has no boundary faces: at least one boundary patch is required",
        ));
    }
    let mut cursor = n_internal;
    let mut names: HashSet<&str> = HashSet::new();
    for patch in &mesh.boundaries {
        if patch.name == "other" {
            return Err(MeshValidationError::new(
                "boundary patch name `other` is reserved for the catch-all condition",
            ));
        }
        if !names.insert(patch.name.as_str()) {
            return Err(MeshValidationError::new(format!(
                "duplicate boundary patch name `{}`",
                patch.name
            )));
        }
        if patch.start_face as usize != cursor {
            return Err(MeshValidationError::new(format!(
                "boundary patches must be contiguous: patch `{}` starts at {}, expected {cursor}",
                patch.name, patch.start_face
            )));
        }
        if patch.n_faces == 0 {
            return Err(MeshValidationError::new(format!(
                "boundary patch `{}` must contain at least one face",
                patch.name
            )));
        }
        cursor += patch.n_faces as usize;
        if cursor > n_faces {
            return Err(MeshValidationError::new(format!(
                "boundary patch `{}` extends past boundary faces",
                patch.name
            )));
        }
    }
    if cursor != n_faces {
        return Err(MeshValidationError::new(format!(
            "boundary patches leave boundary faces uncovered: covered up to {cursor}, expected {n_faces}"
        )));
    }
    Ok(())
}

fn build_geometry(topology: TopologyValidatedMesh) -> Result<ValidatedGeometry, GeometryError> {
    validate_coordinates(&topology.mesh.nodes)?;
    let n_faces = topology.mesh.face_offsets.len() - 1;
    let n_cells = topology.n_cells;
    let n_internal = topology.n_internal_faces;

    let mut face_centers = Vec::with_capacity(n_faces);
    let mut face_area_vectors = Vec::with_capacity(n_faces);
    for face in 0..n_faces {
        let start = topology.mesh.face_offsets[face] as usize;
        let end = topology.mesh.face_offsets[face + 1] as usize;
        let nodes = &topology.mesh.face_nodes[start..end];
        let center = average_node_position(&topology.mesh.nodes, nodes);
        let area_vector = polygon_area_vector(&topology.mesh.nodes, nodes);
        let area_squared = dot3(area_vector, area_vector);
        if !area_squared.is_finite() || area_squared <= 0.0 {
            return Err(GeometryError::new(format!(
                "face {face} has zero or non-finite area"
            )));
        }
        face_centers.push(center);
        face_area_vectors.push(area_vector);
    }

    let mut cell_centers = vec![[0.0; 3]; n_cells];
    for (cell, faces) in topology.cell_faces.iter().enumerate() {
        let mut sum = [0.0; 3];
        for &face in faces {
            sum = add(sum, face_centers[face]);
        }
        cell_centers[cell] = scale3(sum, 1.0 / faces.len() as f64);
    }

    let mut cell_volumes = Vec::with_capacity(n_cells);
    for (cell, center) in cell_centers.iter().enumerate() {
        let mut divergence = 0.0;
        for &face in &topology.cell_faces[cell] {
            let sign = if topology.mesh.owner[face] as usize == cell {
                1.0
            } else {
                -1.0
            };
            let offset = subtract3(face_centers[face], *center);
            divergence += sign * dot3(offset, face_area_vectors[face]);
        }
        let volume = divergence / 3.0;
        if !volume.is_finite() || volume <= 0.0 {
            return Err(GeometryError::new(format!(
                "cell {cell} has non-positive volume {volume}"
            )));
        }
        cell_volumes.push(volume);
    }

    for face in 0..n_faces {
        if face < n_internal {
            let owner = topology.mesh.owner[face] as usize;
            let neighbour = topology.mesh.neighbour[face] as usize;
            let direction = subtract3(cell_centers[neighbour], cell_centers[owner]);
            if dot3(face_area_vectors[face], direction) <= 0.0 {
                return Err(GeometryError::new(format!(
                    "internal face {face} has invalid orientation: area vector must point from owner to neighbour"
                )));
            }
        } else {
            let owner = topology.mesh.owner[face] as usize;
            let direction = subtract3(face_centers[face], cell_centers[owner]);
            if dot3(face_area_vectors[face], direction) <= 0.0 {
                return Err(GeometryError::new(format!(
                    "boundary face {face} has invalid orientation: area vector must point out of owner cell"
                )));
            }
        }
    }

    let total_volume = cell_volumes.iter().sum();
    Ok(ValidatedGeometry {
        topology,
        face_centers,
        face_area_vectors,
        cell_centers,
        cell_volumes,
        total_volume,
    })
}

fn validate_coordinates(nodes: &NodeCoords) -> Result<(), GeometryError> {
    for (index, ((&x, &y), &z)) in nodes
        .x
        .iter()
        .zip(nodes.y.iter())
        .zip(nodes.z.iter())
        .enumerate()
    {
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(GeometryError::new(format!(
                "non-finite node coordinate at node {index}"
            )));
        }
    }
    Ok(())
}

fn node_position(nodes: &NodeCoords, node: u32) -> [f64; 3] {
    let index = node as usize;
    [nodes.x[index], nodes.y[index], nodes.z[index]]
}

fn average_node_position(nodes: &NodeCoords, face_nodes: &[u32]) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for &node in face_nodes {
        sum = add(sum, node_position(nodes, node));
    }
    scale3(sum, 1.0 / face_nodes.len() as f64)
}

fn polygon_area_vector(nodes: &NodeCoords, face_nodes: &[u32]) -> [f64; 3] {
    let origin = node_position(nodes, face_nodes[0]);
    let mut area = [0.0; 3];
    for index in 1..face_nodes.len() - 1 {
        let a = subtract3(node_position(nodes, face_nodes[index]), origin);
        let b = subtract3(node_position(nodes, face_nodes[index + 1]), origin);
        area = add(area, cross3(a, b));
    }
    scale3(area, 0.5)
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Subtract two 3D vectors component-wise.
pub fn subtract3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Scale a 3D vector by a factor.
pub fn scale3(a: [f64; 3], factor: f64) -> [f64; 3] {
    [a[0] * factor, a[1] * factor, a[2] * factor]
}

/// Euclidean norm of a 3D vector.
pub fn norm3(vector: [f64; 3]) -> f64 {
    dot3(vector, vector).sqrt()
}

/// Dot product of two 3D vectors.
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cross product of two 3D vectors.
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
