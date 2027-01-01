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

/// Euclidean norm of a vector computed through the single-source norm_sq kernel.
pub fn norm(x: &[f64]) -> f64 {
    let mut sum_sq = 0.0;
    norm_sq(0..x.len(), x, &mut sum_sq);
    sum_sq.sqrt()
}
