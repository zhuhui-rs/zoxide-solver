//! Block-CSR (BS=1) matrix storage and LinAlg kernels for zoxide.

mod bicgstab;
mod block_csr;
mod iterative;
mod kernels;
mod pcg;

pub use bicgstab::{solve_bicgstab, BicgstabOptions, BicgstabSolution};
pub use block_csr::{BlockCsrMatrix, BlockCsrPattern, LinAlgError};
pub use kernels::{axpy, copy, csr_spmv, dot, jacobi_apply, norm_sq, scale};
pub use pcg::{solve_pcg, PcgOptions, PcgSolution};

/// Euclidean norm of a vector, using the single-source `norm_sq` kernel when
/// its intermediate sum of squares is finite and rescaling for large or tiny
/// magnitudes to avoid overflow and underflow.
pub fn norm(x: &[f64]) -> f64 {
    let mut sum_sq = 0.0;
    norm_sq(0..x.len(), x, &mut sum_sq);
    if sum_sq.is_nan() {
        return f64::NAN;
    }
    if sum_sq.is_finite() && sum_sq > 0.0 {
        return sum_sq.sqrt();
    }
    let max = x.iter().fold(0.0_f64, |acc, &value| acc.max(value.abs()));
    if max == 0.0 {
        return 0.0;
    }
    if !max.is_finite() {
        return max;
    }
    let scaled_sum_sq: f64 = x
        .iter()
        .map(|&value| {
            let scaled = value / max;
            scaled * scaled
        })
        .sum();
    max * scaled_sum_sq.sqrt()
}
