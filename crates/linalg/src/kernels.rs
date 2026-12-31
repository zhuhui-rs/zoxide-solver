//! Single-source DSL LinAlg kernels.

use kernel_macros::kernel;

#[kernel]
fn axpy(x: &CellField<f64>, y: &CellField<f64>, out: &mut CellField<f64>, alpha: f64) {
    for c in cells() {
        out[c] = x[c] + alpha * y[c];
    }
}

#[kernel]
fn copy(x: &CellField<f64>, out: &mut CellField<f64>) {
    for c in cells() {
        out[c] = x[c];
    }
}

#[kernel]
fn scale(x: &CellField<f64>, alpha: f64, out: &mut CellField<f64>) {
    for c in cells() {
        out[c] = alpha * x[c];
    }
}

#[kernel]
fn dot(a: &CellField<f64>, b: &CellField<f64>, sum: &mut Reduce<f64, Sum>) {
    for c in cells() {
        sum += a[c] * b[c];
    }
}

#[kernel]
fn norm_sq(x: &CellField<f64>, sum: &mut Reduce<f64, Sum>) {
    for c in cells() {
        sum += x[c] * x[c];
    }
}

#[kernel]
fn jacobi_apply(diag_inv: &CellField<f64>, rhs: &CellField<f64>, out: &mut CellField<f64>) {
    for c in cells() {
        out[c] = diag_inv[c] * rhs[c];
    }
}

#[kernel]
fn csr_spmv(
    row_offsets: &IndexArray,
    col_indices: &IndexArray,
    values: &Matrix<f64>,
    x: &CellField<f64>,
    y: &mut CellField<f64>,
) {
    for c in cells() {
        let mut sum: f64 = 0.0;
        for k in row_offsets[c]..row_offsets[c + 1] {
            sum += values[k] * x[col_indices[k]];
        }
        y[c] = sum;
    }
}
