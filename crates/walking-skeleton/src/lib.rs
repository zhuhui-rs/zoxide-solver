//! S0 walking-skeleton tests and examples combining PDE DSL, kernel DSL and CpuBackend.

use kernel_macros::kernel;

#[kernel]
fn axpy(x: &CellField<f64>, y: &CellField<f64>, out: &mut CellField<f64>, alpha: f64) {
    for c in cells() {
        out[c] = x[c] + alpha * y[c];
    }
}
