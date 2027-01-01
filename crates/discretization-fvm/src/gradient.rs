//! Weighted least-squares (WLS) cell gradient for FVM.

use fvm_kernels::wls_gradient;
use solver::mesh::{subtract3, ValidatedGeometry};

error_macros::define_message_error! {
    /// Structured error returned by WLS gradient geometry construction or evaluation.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct GradientError;
    fn new;
}

/// Per-cell weighted least-squares gradient geometry.
///
/// For each cell c, neighbours are gathered from internal faces. With
/// `d_i = x_i - x_c` and inverse-squared-distance weights
/// `w_i = 1 / |d_i|^2`, the normal matrix is
/// `M = sum_i w_i d_i d_i^T`. The stored per-neighbour coefficients are
/// `M^{-1} (w_i d_i)`, so the gradient is
/// `sum_i coeff_i (phi_i - phi_c)`.
///
/// A stencil whose neighbour displacements span only a plane (for example a
/// one-cell-thick extruded 2D mesh) is rank-2: the in-plane gradient is solved
/// in an orthonormal basis of the span, and the undetermined out-of-plane
/// component is set to zero (minimum-norm solution). Near-planar stencils with
/// out-of-plane displacement ratios up to 1e-6 are projected the same way;
/// stencils with larger out-of-plane deviation, or rank-0/rank-1 stencils, are
/// rejected as singular.
#[derive(Debug, Clone, PartialEq)]
pub struct WlsGradientGeometry {
    /// Number of cells in the mesh.
    pub n_cells: usize,
    /// CSR row offsets for the per-cell neighbour list (length n_cells + 1).
    pub row_offsets: Vec<usize>,
    /// Neighbour cell id for each adjacency entry.
    pub col_indices: Vec<usize>,
    /// X component of the precomputed WLS coefficient for each adjacency entry.
    pub coeff_x: Vec<f64>,
    /// Y component of the precomputed WLS coefficient for each adjacency entry.
    pub coeff_y: Vec<f64>,
    /// Z component of the precomputed WLS coefficient for each adjacency entry.
    pub coeff_z: Vec<f64>,
}

/// Cell-centered gradient with one component array per spatial axis.
#[derive(Debug, Clone, PartialEq)]
pub struct CellGradient {
    /// Gradient x component per cell.
    pub x: Vec<f64>,
    /// Gradient y component per cell.
    pub y: Vec<f64>,
    /// Gradient z component per cell.
    pub z: Vec<f64>,
}

impl WlsGradientGeometry {
    /// Build WLS weights from validated mesh geometry.
    pub fn build(geometry: &ValidatedGeometry) -> Result<Self, GradientError> {
        let topology = &geometry.topology;
        let mesh = &topology.mesh;
        let n_cells = topology.n_cells;
        let n_internal = topology.n_internal_faces;
        let centers = &geometry.cell_centers;

        let mut row_offsets = Vec::with_capacity(n_cells + 1);
        let mut col_indices = Vec::new();
        let mut coeff_x = Vec::new();
        let mut coeff_y = Vec::new();
        let mut coeff_z = Vec::new();

        for cell in 0..n_cells {
            row_offsets.push(col_indices.len());
            let mut neighbors: Vec<(usize, [f64; 3], f64)> = Vec::new();
            for &face in &topology.cell_faces[cell] {
                if face >= n_internal {
                    continue;
                }
                let owner = mesh.owner[face] as usize;
                let neighbour = mesh.neighbour[face] as usize;
                let other = if owner == cell { neighbour } else { owner };
                let d = subtract3(centers[other], centers[cell]);
                let dist_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let weight = 1.0 / dist_sq;
                neighbors.push((other, d, weight));
            }

            let mut m00 = 0.0;
            let mut m01 = 0.0;
            let mut m02 = 0.0;
            let mut m11 = 0.0;
            let mut m12 = 0.0;
            let mut m22 = 0.0;
            for &(_, d, weight) in &neighbors {
                m00 += weight * d[0] * d[0];
                m01 += weight * d[0] * d[1];
                m02 += weight * d[0] * d[2];
                m11 += weight * d[1] * d[1];
                m12 += weight * d[1] * d[2];
                m22 += weight * d[2] * d[2];
            }

            let det = m00 * (m11 * m22 - m12 * m12) - m01 * (m01 * m22 - m12 * m02)
                + m02 * (m01 * m12 - m11 * m02);
            let trace = m00 + m11 + m22;
            if det.is_finite() && det.abs() > 1e-12 * trace.powi(3) {
                let inv_det = 1.0 / det;
                let c00 = (m11 * m22 - m12 * m12) * inv_det;
                let c01 = (m02 * m12 - m01 * m22) * inv_det;
                let c02 = (m01 * m12 - m02 * m11) * inv_det;
                let c11 = (m00 * m22 - m02 * m02) * inv_det;
                let c12 = (m01 * m02 - m00 * m12) * inv_det;
                let c22 = (m00 * m11 - m01 * m01) * inv_det;

                for (other, d, weight) in neighbors {
                    col_indices.push(other);
                    coeff_x.push((c00 * d[0] + c01 * d[1] + c02 * d[2]) * weight);
                    coeff_y.push((c01 * d[0] + c11 * d[1] + c12 * d[2]) * weight);
                    coeff_z.push((c02 * d[0] + c12 * d[1] + c22 * d[2]) * weight);
                }
            } else {
                let Some(planar) = planar_coefficients(&neighbors) else {
                    return Err(singular_error(cell));
                };
                for (other, coeff) in planar {
                    col_indices.push(other);
                    coeff_x.push(coeff[0]);
                    coeff_y.push(coeff[1]);
                    coeff_z.push(coeff[2]);
                }
            }
        }
        row_offsets.push(col_indices.len());

        Ok(Self {
            n_cells,
            row_offsets,
            col_indices,
            coeff_x,
            coeff_y,
            coeff_z,
        })
    }

    /// Compute the cell-centered gradient of `phi` using the precomputed WLS weights.
    pub fn compute_gradient(&self, phi: &[f64]) -> Result<CellGradient, GradientError> {
        if phi.len() != self.n_cells {
            return Err(GradientError::new(format!(
                "field length {} does not match n_cells {}",
                phi.len(),
                self.n_cells
            )));
        }
        let mut x = vec![0.0; self.n_cells];
        let mut y = vec![0.0; self.n_cells];
        let mut z = vec![0.0; self.n_cells];
        wls_gradient(
            0..self.n_cells,
            &self.row_offsets,
            &self.col_indices,
            &self.coeff_x,
            &self.coeff_y,
            &self.coeff_z,
            phi,
            &mut x,
            &mut y,
            &mut z,
        );
        Ok(CellGradient { x, y, z })
    }
}

type NeighborEntry = (usize, [f64; 3], f64);

fn singular_error(cell: usize) -> GradientError {
    GradientError::new(format!(
        "cell {cell} has a singular weighted least-squares neighbour stencil"
    ))
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit_vector(d: [f64; 3]) -> Option<[f64; 3]> {
    let norm_sq = dot3(d, d);
    if norm_sq > 0.0 && norm_sq.is_finite() {
        let inv = 1.0 / norm_sq.sqrt();
        Some([d[0] * inv, d[1] * inv, d[2] * inv])
    } else {
        None
    }
}

fn planar_basis(neighbors: &[NeighborEntry]) -> Option<([f64; 3], [f64; 3])> {
    let u = neighbors.iter().find_map(|&(_, d, _)| unit_vector(d))?;
    let v = neighbors.iter().find_map(|&(_, d, _)| {
        let projection = dot3(d, u);
        let residual = [
            d[0] - projection * u[0],
            d[1] - projection * u[1],
            d[2] - projection * u[2],
        ];
        let residual_sq = dot3(residual, residual);
        let d_sq = dot3(d, d);
        if d_sq > 0.0 && residual_sq > 1e-24 * d_sq {
            unit_vector(residual)
        } else {
            None
        }
    })?;
    Some((u, v))
}

fn planar_coefficients(neighbors: &[NeighborEntry]) -> Option<Vec<(usize, [f64; 3])>> {
    let (u, v) = planar_basis(neighbors)?;
    let normal = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    for &(_, d, _) in neighbors {
        let d_sq = dot3(d, d);
        if d_sq > 0.0 && dot3(d, normal).abs() > 1e-6 * d_sq.sqrt() {
            return None;
        }
    }
    let mut coords: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(neighbors.len());
    let mut m00 = 0.0;
    let mut m01 = 0.0;
    let mut m11 = 0.0;
    for &(other, d, weight) in neighbors {
        let a = dot3(d, u);
        let b = dot3(d, v);
        m00 += weight * a * a;
        m01 += weight * a * b;
        m11 += weight * b * b;
        coords.push((other, weight, a, b));
    }
    let det = m00 * m11 - m01 * m01;
    let trace = m00 + m11;
    if !det.is_finite() || det.abs() <= 1e-12 * trace.powi(2) {
        return None;
    }
    let inv_det = 1.0 / det;
    let i00 = m11 * inv_det;
    let i01 = -m01 * inv_det;
    let i11 = m00 * inv_det;
    Some(
        coords
            .into_iter()
            .map(|(other, weight, a, b)| {
                let ca = (i00 * a + i01 * b) * weight;
                let cb = (i01 * a + i11 * b) * weight;
                (
                    other,
                    [
                        u[0] * ca + v[0] * cb,
                        u[1] * ca + v[1] * cb,
                        u[2] * ca + v[2] * cb,
                    ],
                )
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planar_coefficients_rejects_ill_conditioned_plane() {
        let neighbors = vec![
            (1usize, [1.0, 0.0, 0.0], 1.0),
            (2usize, [1.0, 1.0e-11, 0.0], 1.0),
        ];
        assert!(planar_coefficients(&neighbors).is_none());
        let collinear = vec![
            (1usize, [1.0, 0.0, 0.0], 1.0),
            (2usize, [2.0, 0.0, 0.0], 1.0),
        ];
        assert!(planar_coefficients(&collinear).is_none());
        let zero_and_single = vec![
            (1usize, [0.0, 0.0, 0.0], 1.0),
            (2usize, [0.0, 1.0, 0.0], 1.0),
        ];
        assert!(planar_coefficients(&zero_and_single).is_none());
    }

    #[test]
    fn planar_coefficients_projects_near_planar_and_rejects_non_planar_stencils() {
        let near_planar = vec![
            (1usize, [1.0, 0.0, 0.0], 1.0),
            (2usize, [0.0, 1.0, 0.0], 1.0),
            (3usize, [1.0, 0.0, 1.0e-9], 1.0),
        ];
        let coeffs = planar_coefficients(&near_planar).expect("near-planar stencil projects");
        for (_, coeff) in coeffs {
            assert_eq!(
                coeff[2], 0.0,
                "out-of-plane component must be projected to zero"
            );
        }

        let non_planar = vec![
            (1usize, [1.0, 0.0, 0.0], 1.0),
            (2usize, [0.0, 1.0, 0.0], 1.0),
            (3usize, [1.0, 0.0, 1.0e-3], 1.0),
        ];
        assert!(planar_coefficients(&non_planar).is_none());
    }
}
