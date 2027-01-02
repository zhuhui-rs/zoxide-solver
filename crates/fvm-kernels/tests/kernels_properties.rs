//! Property-based tests for FVM kernels.

use std::ops::Range;

use fvm_kernels::{
    assemble_convection_boundary_faces__central,
    assemble_convection_boundary_faces__first_order_upwind,
    assemble_convection_internal_faces__central,
    assemble_convection_internal_faces__first_order_upwind,
    assemble_convection_neumann_boundary_faces__central,
    assemble_convection_neumann_boundary_faces__first_order_upwind, assemble_dirichlet_boundary,
    assemble_internal_faces, assemble_momentum_dirichlet_boundary__first_order_upwind,
    assemble_neumann_boundary, correct_cell_velocity, correct_mass_flux_internal_faces,
    dirichlet_boundary_flux, internal_face_flux, mass_flux_boundary_faces,
    mass_flux_internal_faces, relax_field, relax_momentum, rhie_chow_flux_internal_faces,
    wls_gradient,
};
use proptest::prelude::*;

const N_CELLS: usize = 4;

type InternalKernel =
    fn(Range<usize>, &[usize], &[usize], &[f64], &[usize], &[usize], &[usize], &mut [f64]);
type BoundaryKernel = fn(Range<usize>, &[usize], &[f64], &[f64], &[usize], &mut [f64], &mut [f64]);
type NeumannKernel = fn(Range<usize>, &[usize], &[f64], &[usize], &mut [f64]);
type BoundaryAssemblyCase = (
    Vec<(usize, usize)>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    f64,
);
type WlsCase = (
    Vec<usize>,
    Vec<usize>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
);

fn small_f64() -> impl Strategy<Value = f64> {
    (-100i64..=100).prop_map(|value| value as f64 / 4.0)
}

fn nonneg_f64() -> impl Strategy<Value = f64> {
    (0i64..=100).prop_map(|value| value as f64 / 4.0)
}

fn unit_f64() -> impl Strategy<Value = f64> {
    (0i64..=100).prop_map(|value| value as f64 / 100.0)
}

fn close(actual: f64, expected: f64, tol: f64, label: &str) -> Result<(), TestCaseError> {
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

fn face_pairs_and_conductance() -> impl Strategy<Value = (Vec<(usize, usize)>, Vec<f64>)> {
    (1usize..=8).prop_flat_map(|m| {
        (
            prop::collection::vec((0usize..N_CELLS, 0usize..N_CELLS), m),
            prop::collection::vec(nonneg_f64(), m),
        )
    })
}

fn face_pairs_and_flux() -> impl Strategy<Value = (Vec<(usize, usize)>, Vec<f64>)> {
    (1usize..=8).prop_flat_map(|m| {
        (
            prop::collection::vec((0usize..N_CELLS, 0usize..N_CELLS), m),
            prop::collection::vec(small_f64(), m),
        )
    })
}

fn boundary_assembly_case() -> impl Strategy<Value = BoundaryAssemblyCase> {
    (1usize..=8).prop_flat_map(|m| {
        (
            prop::collection::vec((0usize..N_CELLS, 0usize..N_CELLS), m),
            prop::collection::vec(nonneg_f64(), m),
            prop::collection::vec(small_f64(), m),
            prop::collection::vec(small_f64(), m),
            prop::collection::vec(small_f64(), m),
            small_f64(),
        )
    })
}

fn internal_convection_case() -> impl Strategy<Value = (Vec<(usize, usize)>, Vec<f64>)> {
    face_pairs_and_flux()
}

fn boundary_convection_case() -> impl Strategy<Value = (Vec<(usize, usize)>, Vec<f64>, Vec<f64>)> {
    (1usize..=8).prop_flat_map(|m| {
        (
            prop::collection::vec((0usize..N_CELLS, 0usize..N_CELLS), m),
            prop::collection::vec(small_f64(), m),
            prop::collection::vec(small_f64(), m),
        )
    })
}

fn owners_and_neighbours(pairs: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
    (
        pairs.iter().map(|&(owner, _)| owner).collect(),
        pairs.iter().map(|&(_, neighbour)| neighbour).collect(),
    )
}

fn upwind_split(flux: f64) -> (f64, f64) {
    if flux > 0.0 {
        (flux, 0.0)
    } else {
        (0.0, flux)
    }
}

fn check_internal_convection(
    kernel: InternalKernel,
    pairs: &[(usize, usize)],
    flux: &[f64],
    upwind: bool,
) -> Result<(), TestCaseError> {
    let m = pairs.len();
    let (owners, neighbours) = owners_and_neighbours(pairs);
    let diag_slot: Vec<usize> = (0..N_CELLS).collect();
    let owner_off: Vec<usize> = (0..m).map(|face| N_CELLS + 2 * face).collect();
    let neighbour_off: Vec<usize> = (0..m).map(|face| N_CELLS + 2 * face + 1).collect();
    let total = N_CELLS + 2 * m;
    let mut values = vec![0.0; total];
    kernel(
        0..m,
        &owners,
        &neighbours,
        flux,
        &diag_slot,
        &owner_off,
        &neighbour_off,
        &mut values,
    );
    let mut expected = vec![0.0; total];
    for (face, &(owner, neighbour)) in pairs.iter().enumerate() {
        let (positive, negative) = if upwind {
            upwind_split(flux[face])
        } else {
            let half = 0.5 * flux[face];
            (half, half)
        };
        expected[diag_slot[owner]] += positive;
        expected[owner_off[face]] += negative;
        expected[neighbour_off[face]] -= positive;
        expected[diag_slot[neighbour]] -= negative;
    }
    for (actual, expected_value) in values.iter().zip(&expected) {
        close(*actual, *expected_value, 1e-12, "internal convection")?;
    }
    let total_sum: f64 = values.iter().sum();
    close(total_sum, 0.0, 1e-12, "internal convection total")?;
    if upwind {
        for cell in 0..N_CELLS {
            prop_assert!(values[diag_slot[cell]] >= -1e-12);
        }
        for face in 0..m {
            prop_assert!(values[owner_off[face]] <= 1e-12);
            prop_assert!(values[neighbour_off[face]] <= 1e-12);
        }
    }
    Ok(())
}

fn check_boundary_convection(
    kernel: BoundaryKernel,
    pairs: &[(usize, usize)],
    flux: &[f64],
    boundary: &[f64],
    upwind: bool,
) -> Result<(), TestCaseError> {
    let m = pairs.len();
    let owners: Vec<usize> = pairs.iter().map(|&(owner, _)| owner).collect();
    let diag_slot: Vec<usize> = (0..N_CELLS).collect();
    let mut values = vec![0.0; N_CELLS];
    let mut rhs = vec![0.0; N_CELLS];
    kernel(
        0..m,
        &owners,
        flux,
        boundary,
        &diag_slot,
        &mut values,
        &mut rhs,
    );
    let mut expected_values = vec![0.0; N_CELLS];
    let mut expected_rhs = vec![0.0; N_CELLS];
    for (face, &owner) in owners.iter().enumerate() {
        let (positive, negative) = if upwind {
            upwind_split(flux[face])
        } else {
            let half = 0.5 * flux[face];
            (half, half)
        };
        expected_values[owner] += positive;
        expected_rhs[owner] -= negative * boundary[face];
    }
    for (actual, expected) in values.iter().zip(&expected_values) {
        close(*actual, *expected, 1e-12, "boundary convection values")?;
    }
    for (actual, expected) in rhs.iter().zip(&expected_rhs) {
        close(*actual, *expected, 1e-12, "boundary convection rhs")?;
    }
    Ok(())
}

fn check_neumann_convection(
    kernel: NeumannKernel,
    pairs: &[(usize, usize)],
    flux: &[f64],
) -> Result<(), TestCaseError> {
    let m = pairs.len();
    let owners: Vec<usize> = pairs.iter().map(|&(owner, _)| owner).collect();
    let diag_slot: Vec<usize> = (0..N_CELLS).collect();
    let mut values = vec![0.0; N_CELLS];
    kernel(0..m, &owners, flux, &diag_slot, &mut values);
    let mut expected = vec![0.0; N_CELLS];
    for (face, &owner) in owners.iter().enumerate() {
        expected[owner] += flux[face];
    }
    for (actual, expected_value) in values.iter().zip(&expected) {
        close(*actual, *expected_value, 1e-12, "neumann convection")?;
    }
    Ok(())
}

fn wls_case() -> impl Strategy<Value = WlsCase> {
    prop::collection::vec(0usize..=3, N_CELLS).prop_flat_map(|counts| {
        let mut row_offsets = Vec::with_capacity(N_CELLS + 1);
        row_offsets.push(0);
        for count in counts {
            row_offsets.push(row_offsets.last().expect("offset") + count);
        }
        let entries = *row_offsets.last().expect("last offset");
        (
            Just(row_offsets),
            prop::collection::vec(0usize..N_CELLS, entries),
            prop::collection::vec(small_f64(), entries),
            prop::collection::vec(small_f64(), entries),
            prop::collection::vec(small_f64(), entries),
            prop::collection::vec(small_f64(), N_CELLS),
        )
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn face_flux_kernels_match_two_point_formulas(
        ((pairs, conductance, boundary_values), phi) in (
            (1usize..=8).prop_flat_map(|m| (
                prop::collection::vec((0usize..N_CELLS, 0usize..N_CELLS), m),
                prop::collection::vec(small_f64(), m),
                prop::collection::vec(small_f64(), m),
            )),
            prop::collection::vec(small_f64(), N_CELLS),
        ),
    ) {
        let m = pairs.len();
        let (owners, neighbours) = owners_and_neighbours(&pairs);
        let mut internal = vec![0.0; m];
        internal_face_flux(0..m, &owners, &neighbours, &conductance, &phi, &mut internal);
        for (face, &(owner, neighbour)) in pairs.iter().enumerate() {
            let expected = conductance[face] * (phi[neighbour] - phi[owner]);
            close(internal[face], expected, 1e-12, "internal_face_flux")?;
        }
        let mut swapped = vec![0.0; m];
        internal_face_flux(0..m, &neighbours, &owners, &conductance, &phi, &mut swapped);
        for face in 0..m {
            close(swapped[face], -internal[face], 1e-12, "flux antisymmetry")?;
        }
        let mut boundary_flux = vec![0.0; m];
        dirichlet_boundary_flux(
            0..m,
            &owners,
            &conductance,
            &boundary_values,
            &phi,
            &mut boundary_flux,
        );
        for (face, &owner) in owners.iter().enumerate() {
            let expected = conductance[face] * (boundary_values[face] - phi[owner]);
            close(boundary_flux[face], expected, 1e-12, "dirichlet_boundary_flux")?;
        }
    }

    #[test]
    fn mass_flux_kernels_match_velocity_dot_area(
        case in (1usize..=8).prop_flat_map(|m| (
            prop::collection::vec(small_f64(), m),
            prop::collection::vec(small_f64(), m),
            prop::collection::vec(small_f64(), m),
            small_f64(),
            small_f64(),
            small_f64(),
        )),
    ) {
        let (area_x, area_y, area_z, ux, uy, uz) = case;
        let m = area_x.len();
        let mut internal = vec![0.0; m];
        let mut boundary = vec![0.0; m];
        mass_flux_internal_faces(
            0..m,
            &area_x,
            &area_y,
            &area_z,
            &mut internal,
            ux,
            uy,
            uz,
        );
        mass_flux_boundary_faces(
            0..m,
            &area_x,
            &area_y,
            &area_z,
            &mut boundary,
            ux,
            uy,
            uz,
        );
        for face in 0..m {
            let expected = ux * area_x[face] + uy * area_y[face] + uz * area_z[face];
            close(internal[face], expected, 1e-12, "mass_flux_internal_faces")?;
            close(boundary[face], expected, 1e-12, "mass_flux_boundary_faces")?;
        }
    }

    #[test]
    fn diffusion_assembly_scatters_conductances_and_conserves_total(
        (pairs, conductance) in face_pairs_and_conductance(),
    ) {
        let m = pairs.len();
        let (owners, neighbours) = owners_and_neighbours(&pairs);
        let diag_slot: Vec<usize> = (0..N_CELLS).collect();
        let owner_off: Vec<usize> = (0..m).map(|face| N_CELLS + 2 * face).collect();
        let neighbour_off: Vec<usize> = (0..m).map(|face| N_CELLS + 2 * face + 1).collect();
        let mut values = vec![0.0; N_CELLS + 2 * m];
        assemble_internal_faces(
            0..m,
            &owners,
            &neighbours,
            &conductance,
            &diag_slot,
            &owner_off,
            &neighbour_off,
            &mut values,
        );
        let mut expected = vec![0.0; N_CELLS + 2 * m];
        for (face, &(owner, neighbour)) in pairs.iter().enumerate() {
            let g = conductance[face];
            expected[diag_slot[owner]] += g;
            expected[diag_slot[neighbour]] += g;
            expected[owner_off[face]] -= g;
            expected[neighbour_off[face]] -= g;
        }
        for (actual, expected_value) in values.iter().zip(&expected) {
            close(*actual, *expected_value, 1e-12, "assemble_internal_faces")?;
        }
        let total: f64 = values.iter().sum();
        close(total, 0.0, 1e-12, "diffusion total conservation")?;
        for cell in 0..N_CELLS {
            prop_assert!(values[diag_slot[cell]] >= -1e-12);
        }
        for face in 0..m {
            prop_assert!(values[owner_off[face]] <= 1e-12);
            prop_assert!(values[neighbour_off[face]] <= 1e-12);
        }
    }

    #[test]
    fn boundary_assembly_matches_reference_and_constant_dirichlet_balance(
        (pairs, conductance, boundary_values, area, gradient, constant) in boundary_assembly_case(),
    ) {
        let m = pairs.len();
        let owners: Vec<usize> = pairs.iter().map(|&(owner, _)| owner).collect();
        let diag_slot: Vec<usize> = (0..N_CELLS).collect();
        let mut values = vec![0.0; N_CELLS];
        let mut rhs = vec![0.0; N_CELLS];
        assemble_dirichlet_boundary(
            0..m,
            &owners,
            &conductance,
            &boundary_values,
            &diag_slot,
            &mut values,
            &mut rhs,
        );
        let mut expected_values = vec![0.0; N_CELLS];
        let mut expected_rhs = vec![0.0; N_CELLS];
        for (face, &owner) in owners.iter().enumerate() {
            expected_values[owner] += conductance[face];
            expected_rhs[owner] += conductance[face] * boundary_values[face];
        }
        for (actual, expected) in values.iter().zip(&expected_values) {
            close(*actual, *expected, 1e-12, "dirichlet values")?;
        }
        for (actual, expected) in rhs.iter().zip(&expected_rhs) {
            close(*actual, *expected, 1e-12, "dirichlet rhs")?;
        }
        assemble_neumann_boundary(0..m, &owners, &area, &gradient, &mut rhs);
        for (face, &owner) in owners.iter().enumerate() {
            expected_rhs[owner] -= area[face] * gradient[face];
        }
        for (actual, expected) in rhs.iter().zip(&expected_rhs) {
            close(*actual, *expected, 1e-12, "neumann rhs")?;
        }
        let constant_boundary = vec![constant; m];
        let mut const_values = vec![0.0; N_CELLS];
        let mut const_rhs = vec![0.0; N_CELLS];
        assemble_dirichlet_boundary(
            0..m,
            &owners,
            &conductance,
            &constant_boundary,
            &diag_slot,
            &mut const_values,
            &mut const_rhs,
        );
        for cell in 0..N_CELLS {
            close(
                const_rhs[cell],
                constant * const_values[cell],
                1e-12,
                "constant dirichlet balance",
            )?;
        }
    }

    #[test]
    fn relax_field_matches_convex_combination_and_semigroup(
        (phi_raw, target, omega1, omega2) in
            prop::collection::vec(small_f64(), 0..=8).prop_flat_map(|phi_raw| (
                Just(phi_raw.clone()),
                prop::collection::vec(small_f64(), phi_raw.len()),
                unit_f64(),
                unit_f64(),
            )),
    ) {
        let n = phi_raw.len();
        let mut phi = phi_raw.clone();
        relax_field(0..n, &mut phi, &target, omega1);
        for (actual, (initial, target_value)) in
            phi.iter().zip(phi_raw.iter().zip(&target))
        {
            let expected = initial + omega1 * (target_value - initial);
            close(*actual, expected, 1e-12, "relax_field")?;
        }
        let mut composed = phi.clone();
        relax_field(0..n, &mut composed, &target, omega2);
        let combined = omega1 + omega2 - omega1 * omega2;
        for (actual, (initial, target_value)) in
            composed.iter().zip(phi_raw.iter().zip(&target))
        {
            let expected = initial + combined * (target_value - initial);
            close(*actual, expected, 1e-10, "relax_field semigroup")?;
        }
        let mut fixed = target.clone();
        relax_field(0..n, &mut fixed, &target, omega1);
        for (actual, expected) in fixed.iter().zip(&target) {
            close(*actual, *expected, 1e-12, "relax_field fixed point")?;
        }
    }

    #[test]
    fn internal_convection_kernels_match_reference_and_conserve_total(
        (pairs, flux) in internal_convection_case(),
    ) {
        check_internal_convection(
            assemble_convection_internal_faces__first_order_upwind,
            &pairs,
            &flux,
            true,
        )?;
        check_internal_convection(
            assemble_convection_internal_faces__central,
            &pairs,
            &flux,
            false,
        )?;
    }

    #[test]
    fn boundary_and_neumann_convection_kernels_match_reference(
        (pairs, flux, boundary_values) in boundary_convection_case(),
    ) {
        check_boundary_convection(
            assemble_convection_boundary_faces__first_order_upwind,
            &pairs,
            &flux,
            &boundary_values,
            true,
        )?;
        check_boundary_convection(
            assemble_convection_boundary_faces__central,
            &pairs,
            &flux,
            &boundary_values,
            false,
        )?;
        check_neumann_convection(
            assemble_convection_neumann_boundary_faces__first_order_upwind,
            &pairs,
            &flux,
        )?;
        check_neumann_convection(
            assemble_convection_neumann_boundary_faces__central,
            &pairs,
            &flux,
        )?;
    }

    #[test]
    fn momentum_dirichlet_boundary_matches_reference(
        case in (1usize..=8).prop_flat_map(|m| (
            prop::collection::vec((0usize..N_CELLS, 0usize..N_CELLS), m),
            prop::collection::vec(small_f64(), m),
            prop::collection::vec(small_f64(), m),
            prop::collection::vec(small_f64(), m),
            prop::collection::vec(small_f64(), m),
            prop::collection::vec(small_f64(), m),
        )),
    ) {
        let (pairs, conductance, flux, boundary_x, boundary_y, boundary_z) = case;
        let m = pairs.len();
        let owners: Vec<usize> = pairs.iter().map(|&(owner, _)| owner).collect();
        let diag_slot: Vec<usize> = (0..N_CELLS).collect();
        let mut values = vec![0.0; N_CELLS];
        let mut rhs_x = vec![0.0; N_CELLS];
        let mut rhs_y = vec![0.0; N_CELLS];
        let mut rhs_z = vec![0.0; N_CELLS];
        assemble_momentum_dirichlet_boundary__first_order_upwind(
            0..m,
            &owners,
            &conductance,
            &flux,
            &boundary_x,
            &boundary_y,
            &boundary_z,
            &diag_slot,
            &mut values,
            &mut rhs_x,
            &mut rhs_y,
            &mut rhs_z,
        );
        let mut expected_values = vec![0.0; N_CELLS];
        let mut expected_x = vec![0.0; N_CELLS];
        let mut expected_y = vec![0.0; N_CELLS];
        let mut expected_z = vec![0.0; N_CELLS];
        for (face, &owner) in owners.iter().enumerate() {
            let (positive, negative) = upwind_split(flux[face]);
            let g = conductance[face];
            expected_values[owner] += g + positive;
            expected_x[owner] += (g - negative) * boundary_x[face];
            expected_y[owner] += (g - negative) * boundary_y[face];
            expected_z[owner] += (g - negative) * boundary_z[face];
        }
        for (actual, expected) in values.iter().zip(&expected_values) {
            close(*actual, *expected, 1e-12, "momentum dirichlet values")?;
        }
        for (actual, expected) in rhs_x.iter().zip(&expected_x) {
            close(*actual, *expected, 1e-12, "momentum dirichlet rhs_x")?;
        }
        for (actual, expected) in rhs_y.iter().zip(&expected_y) {
            close(*actual, *expected, 1e-12, "momentum dirichlet rhs_y")?;
        }
        for (actual, expected) in rhs_z.iter().zip(&expected_z) {
            close(*actual, *expected, 1e-12, "momentum dirichlet rhs_z")?;
        }
    }

    #[test]
    fn relax_momentum_matches_under_relaxation_formula(
        case in (1usize..=6).prop_flat_map(|n| (
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(nonneg_f64(), n),
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(small_f64(), n),
            (25i64..=100).prop_map(|value| value as f64 / 100.0),
        )),
    ) {
        let (diag, volume, grad_x, grad_y, grad_z, ux, uy, uz, alpha) = case;
        let n = diag.len();
        let diag_slot: Vec<usize> = (0..n).collect();
        let mut values = diag.clone();
        let mut rhs_x = ux.clone();
        let mut rhs_y = uy.clone();
        let mut rhs_z = uz.clone();
        relax_momentum(
            0..n,
            &diag_slot,
            &volume,
            &grad_x,
            &grad_y,
            &grad_z,
            &ux,
            &uy,
            &uz,
            alpha,
            &mut values,
            &mut rhs_x,
            &mut rhs_y,
            &mut rhs_z,
        );
        let factor = (1.0 - alpha) / alpha;
        for cell in 0..n {
            let old_diag = diag[cell];
            close(
                values[cell],
                old_diag / alpha,
                1e-12,
                "relax_momentum diagonal",
            )?;
            let expected_x = ux[cell] - volume[cell] * grad_x[cell] + factor * old_diag * ux[cell];
            let expected_y = uy[cell] - volume[cell] * grad_y[cell] + factor * old_diag * uy[cell];
            let expected_z = uz[cell] - volume[cell] * grad_z[cell] + factor * old_diag * uz[cell];
            close(rhs_x[cell], expected_x, 1e-10, "relax_momentum rhs_x")?;
            close(rhs_y[cell], expected_y, 1e-10, "relax_momentum rhs_y")?;
            close(rhs_z[cell], expected_z, 1e-10, "relax_momentum rhs_z")?;
        }
    }

    #[test]
    fn rhie_chow_flux_and_mass_correction_match_reference(
        (
            (pairs, face_weight, area_x, area_y, area_z, d_face, g_pressure, density),
            (pressure, grad_x, grad_y, grad_z, ux, uy, uz),
            correction,
        ) in (
            (1usize..=8).prop_flat_map(|m| (
                prop::collection::vec((0usize..N_CELLS, 0usize..N_CELLS), m),
                prop::collection::vec(unit_f64(), m),
                prop::collection::vec(small_f64(), m),
                prop::collection::vec(small_f64(), m),
                prop::collection::vec(small_f64(), m),
                prop::collection::vec(small_f64(), m),
                prop::collection::vec(small_f64(), m),
                small_f64(),
            )),
            (
                prop::collection::vec(small_f64(), N_CELLS),
                prop::collection::vec(small_f64(), N_CELLS),
                prop::collection::vec(small_f64(), N_CELLS),
                prop::collection::vec(small_f64(), N_CELLS),
                prop::collection::vec(small_f64(), N_CELLS),
                prop::collection::vec(small_f64(), N_CELLS),
                prop::collection::vec(small_f64(), N_CELLS),
            ),
            prop::collection::vec(small_f64(), N_CELLS),
        ),
    ) {
        let m = pairs.len();
        let (owners, neighbours) = owners_and_neighbours(&pairs);
        let mut flux = vec![0.0; m];
        rhie_chow_flux_internal_faces(
            0..m,
            &owners,
            &neighbours,
            &face_weight,
            &area_x,
            &area_y,
            &area_z,
            &d_face,
            &g_pressure,
            density,
            &pressure,
            &grad_x,
            &grad_y,
            &grad_z,
            &ux,
            &uy,
            &uz,
            &mut flux,
        );
        let mut expected = vec![0.0; m];
        let mut expected_no_pressure_jump = vec![0.0; m];
        for (face, &(owner, neighbour)) in pairs.iter().enumerate() {
            let w = face_weight[face];
            let other = 1.0 - w;
            let ubx = w * ux[owner] + other * ux[neighbour];
            let uby = w * uy[owner] + other * uy[neighbour];
            let ubz = w * uz[owner] + other * uz[neighbour];
            let gpx = w * grad_x[owner] + other * grad_x[neighbour];
            let gpy = w * grad_y[owner] + other * grad_y[neighbour];
            let gpz = w * grad_z[owner] + other * grad_z[neighbour];
            let conv = density * (ubx * area_x[face] + uby * area_y[face] + ubz * area_z[face]);
            let pressure_term = g_pressure[face] * (pressure[neighbour] - pressure[owner]);
            let gradient_term = density
                * d_face[face]
                * (gpx * area_x[face] + gpy * area_y[face] + gpz * area_z[face]);
            expected[face] = conv - pressure_term + gradient_term;
            expected_no_pressure_jump[face] = conv + gradient_term;
            close(flux[face], expected[face], 1e-10, "rhie_chow flux")?;
        }
        let mut corrected = flux.clone();
        correct_mass_flux_internal_faces(
            0..m,
            &owners,
            &neighbours,
            &g_pressure,
            &correction,
            &mut corrected,
        );
        for (face, &(owner, neighbour)) in pairs.iter().enumerate() {
            let expected_corrected =
                flux[face] - g_pressure[face] * (correction[neighbour] - correction[owner]);
            close(
                corrected[face],
                expected_corrected,
                1e-10,
                "mass flux correction",
            )?;
        }
        let negative_pressure: Vec<f64> = pressure.iter().map(|&value| -value).collect();
        let mut cancelled = flux.clone();
        correct_mass_flux_internal_faces(
            0..m,
            &owners,
            &neighbours,
            &g_pressure,
            &negative_pressure,
            &mut cancelled,
        );
        for face in 0..m {
            close(
                cancelled[face],
                expected_no_pressure_jump[face],
                1e-10,
                "pressure correction cancels pressure jump",
            )?;
        }
    }

    #[test]
    fn correct_cell_velocity_matches_reference(
        case in (1usize..=6).prop_flat_map(|n| (
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(small_f64(), n),
            prop::collection::vec(small_f64(), n),
        )),
    ) {
        let (d_momentum, grad_x, grad_y, grad_z, ux, uy, uz) = case;
        let n = d_momentum.len();
        let mut corrected_x = ux.clone();
        let mut corrected_y = uy.clone();
        let mut corrected_z = uz.clone();
        correct_cell_velocity(
            0..n,
            &d_momentum,
            &grad_x,
            &grad_y,
            &grad_z,
            &mut corrected_x,
            &mut corrected_y,
            &mut corrected_z,
        );
        for cell in 0..n {
            let expected_x = ux[cell] - d_momentum[cell] * grad_x[cell];
            let expected_y = uy[cell] - d_momentum[cell] * grad_y[cell];
            let expected_z = uz[cell] - d_momentum[cell] * grad_z[cell];
            close(corrected_x[cell], expected_x, 1e-12, "correct velocity x")?;
            close(corrected_y[cell], expected_y, 1e-12, "correct velocity y")?;
            close(corrected_z[cell], expected_z, 1e-12, "correct velocity z")?;
        }
    }

    #[test]
    fn wls_gradient_kernel_matches_reference_and_annihilates_constants(
        (row_offsets, col_indices, coeff_x, coeff_y, coeff_z, phi) in wls_case(),
        constant in small_f64(),
    ) {
        let mut grad_x = vec![0.0; N_CELLS];
        let mut grad_y = vec![0.0; N_CELLS];
        let mut grad_z = vec![0.0; N_CELLS];
        wls_gradient(
            0..N_CELLS,
            &row_offsets,
            &col_indices,
            &coeff_x,
            &coeff_y,
            &coeff_z,
            &phi,
            &mut grad_x,
            &mut grad_y,
            &mut grad_z,
        );
        for cell in 0..N_CELLS {
            let start = row_offsets[cell];
            let end = row_offsets[cell + 1];
            let mut expected_x = 0.0;
            let mut expected_y = 0.0;
            let mut expected_z = 0.0;
            for k in start..end {
                let delta = phi[col_indices[k]] - phi[cell];
                expected_x += coeff_x[k] * delta;
                expected_y += coeff_y[k] * delta;
                expected_z += coeff_z[k] * delta;
            }
            close(grad_x[cell], expected_x, 1e-12, "wls gradient x")?;
            close(grad_y[cell], expected_y, 1e-12, "wls gradient y")?;
            close(grad_z[cell], expected_z, 1e-12, "wls gradient z")?;
        }
        let constant_phi = vec![constant; N_CELLS];
        let mut zero_x = vec![0.0; N_CELLS];
        let mut zero_y = vec![0.0; N_CELLS];
        let mut zero_z = vec![0.0; N_CELLS];
        wls_gradient(
            0..N_CELLS,
            &row_offsets,
            &col_indices,
            &coeff_x,
            &coeff_y,
            &coeff_z,
            &constant_phi,
            &mut zero_x,
            &mut zero_y,
            &mut zero_z,
        );
        for cell in 0..N_CELLS {
            close(zero_x[cell], 0.0, 1e-12, "constant wls x")?;
            close(zero_y[cell], 0.0, 1e-12, "constant wls y")?;
            close(zero_z[cell], 0.0, 1e-12, "constant wls z")?;
        }
    }
}
