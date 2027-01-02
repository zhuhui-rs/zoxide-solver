//! Leaf crate containing the current PDE model definitions (physics packages).

use pde_macro::pde;
use pde_model::PdeModel;

/// Built-in 3D Laplace model: `laplacian(U) = 0`.
pub fn laplace3d() -> PdeModel {
    pde! {
        name = "laplace3d";
        dimension = 3;
        fields {
            U: Scalar,
        }
        parameters {
        }
        equation {
            laplacian(U) = 0;
        }
    }
}

/// Built-in 3D advection-diffusion model: `div(T, U) - 0.1 * laplacian(T) = 0`.
pub fn advection_diffusion() -> PdeModel {
    pde! {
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
    }
}

/// Built-in 3D incompressible Navier-Stokes model (velocity-tuple form).
///
/// Continuity: `div((Ux, Uy, Uz)) = 0`.
/// Momentum: `div(Ui, (Ux, Uy, Uz)) - laplacian(Ui) = -grad_i(P) / nu`,
/// written as the equivalent residual form with all terms on the left.
pub fn navier_stokes() -> PdeModel {
    pde! {
        name = "navier_stokes";
        dimension = 3;
        fields {
            Ux: Scalar,
            Uy: Scalar,
            Uz: Scalar,
            P: Scalar,
        }
        vectors {
            U = (Ux, Uy, Uz),
        }
        parameters {
            nu: f64,
        }
        equation {
            div((Ux, Uy, Uz)) = 0;
            div(Ux, (Ux, Uy, Uz)) - laplacian(Ux) + grad(P, 0) / nu = 0;
            div(Uy, (Ux, Uy, Uz)) - laplacian(Uy) + grad(P, 1) / nu = 0;
            div(Uz, (Ux, Uy, Uz)) - laplacian(Uz) + grad(P, 2) / nu = 0;
        }
    }
}
