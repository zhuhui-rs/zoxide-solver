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
