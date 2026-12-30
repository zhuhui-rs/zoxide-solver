//! Leaf crate containing the current PDE model definition (laplace3d).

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
