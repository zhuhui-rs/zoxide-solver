use kernel_macros::kernel;

#[kernel]
fn axpy(x: &CellField<f64>, y: &CellField<f64>, out: &mut CellField<f64>, alpha: f64) {
    for c in cells() {
        out[c] = x[c] + alpha * y[c];
    }
}

#[test]
fn kernel_attribute_generates_callable_cpu_kernel() {
    let mut out = [0.0; 3];
    axpy(0..3, &[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0], &mut out, 0.5);
    assert_eq!(out, [6.0, 12.0, 18.0]);
}
