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
            if !det.is_finite() || det.abs() <= 1e-12 * trace.powi(3) {
                return Err(GradientError::new(format!(
                    "cell {cell} has a singular weighted least-squares neighbour stencil"
                )));
            }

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
