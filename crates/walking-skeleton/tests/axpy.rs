use backend::{Backend, CpuBackend};
use walking_skeleton::axpy;

fn handwritten_axpy(x: &[f64], y: &[f64], out: &mut [f64], alpha: f64) {
    for c in 0..x.len() {
        out[c] = x[c] + alpha * y[c];
    }
}

#[test]
fn axpy_kernel_matches_handwritten_result_through_cpu_backend() {
    let backend = CpuBackend::new();
    let n_cells = 4;
    let x_host = [1.0, 2.0, 3.0, 4.0];
    let y_host = [10.0, 20.0, 30.0, 40.0];
    let alpha = 0.5;

    let x = backend.upload(&x_host).expect("upload x must succeed");
    let y = backend.upload(&y_host).expect("upload y must succeed");
    let mut out = backend
        .alloc::<f64>(n_cells)
        .expect("alloc out must succeed");

    {
        let x_view = backend.view(&x).expect("view x must succeed");
        let y_view = backend.view(&y).expect("view y must succeed");
        let mut out_view = backend
            .view_mut(&mut out)
            .expect("view_mut out must succeed");
        axpy(
            0..n_cells,
            x_view.as_slice(),
            y_view.as_slice(),
            out_view.as_mut_slice(),
            alpha,
        );
    }

    let mut host_out = [0.0; 4];
    backend
        .download(&out, &mut host_out)
        .expect("download out must succeed");
    let mut expected = [0.0; 4];
    handwritten_axpy(&x_host, &y_host, &mut expected, alpha);

    assert_eq!(host_out, expected);
    assert_eq!(host_out, [6.0, 12.0, 18.0, 24.0]);
}
