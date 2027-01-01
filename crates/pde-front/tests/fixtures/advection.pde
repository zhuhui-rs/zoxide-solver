name = "advection_diffusion";
dimension = 3;
fields {
    T: Scalar,
    Ux: Scalar,
    Uy: Scalar,
    Uz: Scalar,
}
vectors {
    U = (Ux, Uy, Uz),
}
parameters {
}
equation {
    div(T, U) - 0.1 * laplacian(T) = 0;
}
