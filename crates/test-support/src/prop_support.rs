//! Shared proptest strategies and assertion helpers for integration tests.

use proptest::prelude::*;

use solver::mesh::ValidatedGeometry;

/// Mesh patch names used by box fixtures and CaseConfig tests.
pub const PATCH_NAMES: [&str; 6] = ["left", "right", "bottom", "top", "back", "front"];

/// Small signed scalar strategy used across property tests.
pub fn small_f64() -> impl Strategy<Value = f64> {
    (-100i64..=100).prop_map(|value| value as f64 / 4.0)
}

/// Random 3D vector built from `small_f64`.
pub fn vector3() -> impl Strategy<Value = [f64; 3]> {
    (small_f64(), small_f64(), small_f64()).prop_map(|(x, y, z)| [x, y, z])
}

/// Positive scalar factor in `[0.25, 2.0]`.
pub fn positive_factor() -> impl Strategy<Value = f64> {
    (1i64..=8).prop_map(|value| value as f64 / 4.0)
}

/// Assert two scalar values are close within a relative tolerance.
pub fn close(actual: f64, expected: f64, tol: f64, label: &str) -> Result<(), TestCaseError> {
    let error = (actual - expected).abs();
    let bound = tol * (1.0 + expected.abs());
    prop_assert!(
        error <= bound,
        "{}: got {}, expected {}, error {} > {}",
        label,
        actual,
        expected,
        error,
        bound
    );
    Ok(())
}

/// Split a signed face flux into upwind owner/neighbour contributions.
pub fn split_upwind(flux: f64) -> (f64, f64) {
    if flux > 0.0 {
        (flux, 0.0)
    } else {
        (0.0, flux)
    }
}

/// Compute upwind (owner, neighbour) flux parts from velocity and face area.
pub fn upwind_flux(velocity: [f64; 3], area: [f64; 3]) -> (f64, f64) {
    let flux = velocity[0] * area[0] + velocity[1] * area[1] + velocity[2] * area[2];
    split_upwind(flux)
}

/// Add symmetric diffusion stencil entries into a dense reference matrix.
pub fn scatter_diffusion(dense: &mut [Vec<f64>], owner: usize, neighbour: usize, conductance: f64) {
    dense[owner][owner] += conductance;
    dense[neighbour][neighbour] += conductance;
    dense[owner][neighbour] -= conductance;
    dense[neighbour][owner] -= conductance;
}

/// Add upwind convection stencil entries into a dense reference matrix.
pub fn scatter_upwind(
    dense: &mut [Vec<f64>],
    owner: usize,
    neighbour: usize,
    positive: f64,
    negative: f64,
) {
    dense[owner][owner] += positive;
    dense[owner][neighbour] += negative;
    dense[neighbour][owner] -= positive;
    dense[neighbour][neighbour] -= negative;
}

/// Evaluate `offset + gradient · center` on every cell center.
pub fn linear_field_values(
    geometry: &ValidatedGeometry,
    gradient: [f64; 3],
    offset: f64,
) -> Vec<f64> {
    geometry
        .cell_centers
        .iter()
        .map(|center| {
            offset + gradient[0] * center[0] + gradient[1] * center[1] + gradient[2] * center[2]
        })
        .collect()
}
