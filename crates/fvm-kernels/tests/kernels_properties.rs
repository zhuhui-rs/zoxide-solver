//! Property-based tests for FVM kernels.

#![allow(clippy::type_complexity)]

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
use proptest::strategy::BoxedStrategy;

mod common;
use common::{BoundaryKernel, InternalKernel, NeumannKernel};

const N_CELLS: usize = 4;

type BoundaryAssemblyCase = (
    Vec<(usize, usize)>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    f64,
);

#[derive(Clone, Copy)]
enum ValueKind {
    Small,
    NonNeg,
    Unit,
}

fn value_strategy(kind: ValueKind) -> BoxedStrategy<f64> {
    match kind {
        ValueKind::Small => (-100i64..=100).prop_map(|value| value as f64 / 4.0).boxed(),
        ValueKind::NonNeg => (0i64..=100).prop_map(|value| value as f64 / 4.0).boxed(),
        ValueKind::Unit => (0i64..=100).prop_map(|value| value as f64 / 100.0).boxed(),
    }
}

fn f64_vec(kind: ValueKind, len: usize) -> BoxedStrategy<Vec<f64>> {
    prop::collection::vec(value_strategy(kind), len).boxed()
}

fn f64_vecs(kind: ValueKind, count: usize, len: usize) -> BoxedStrategy<Vec<Vec<f64>>> {
    prop::collection::vec(f64_vec(kind, len), count..=count).boxed()
}

fn fixed<const N: usize>(vectors: Vec<Vec<f64>>) -> [Vec<f64>; N] {
    vectors.try_into().expect("fixed number of vectors")
}

fn pair_vec(len: usize) -> BoxedStrategy<Vec<(usize, usize)>> {
    prop::collection::vec((0usize..N_CELLS, 0usize..N_CELLS), len).boxed()
}

fn sized_case<T: std::fmt::Debug + 'static>(
    min: usize,
    max: usize,
    build: impl Fn(usize) -> BoxedStrategy<T> + 'static,
) -> BoxedStrategy<T> {
    (min..=max).prop_flat_map(build).boxed()
}

fn pair_vec_case(kind: ValueKind) -> BoxedStrategy<(Vec<(usize, usize)>, Vec<f64>)> {
    sized_case(1, 8, move |m| (pair_vec(m), f64_vec(kind, m)).boxed())
}

fn face_flux_case() -> BoxedStrategy<(Vec<(usize, usize)>, Vec<f64>, Vec<f64>, Vec<f64>)> {
    sized_case(1, 8, |m| {
        (
            pair_vec(m),
            f64_vec(ValueKind::Small, m),
            f64_vec(ValueKind::Small, m),
            f64_vec(ValueKind::Small, N_CELLS),
        )
            .boxed()
    })
}

fn mass_flux_case() -> BoxedStrategy<(Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, f64)> {
    sized_case(1, 8, |m| {
        (
            f64_vec(ValueKind::Small, m),
            f64_vec(ValueKind::Small, m),
            f64_vec(ValueKind::Small, m),
            value_strategy(ValueKind::Small),
            value_strategy(ValueKind::Small),
            value_strategy(ValueKind::Small),
        )
            .boxed()
    })
}

fn boundary_assembly_case() -> BoxedStrategy<BoundaryAssemblyCase> {
    sized_case(1, 8, |m| {
        (
            pair_vec(m),
            f64_vec(ValueKind::NonNeg, m),
            f64_vecs(ValueKind::Small, 3, m),
            value_strategy(ValueKind::Small),
        )
            .prop_map(|(pairs, conductance, vectors, constant)| {
                let [boundary_values, area, gradient] = fixed::<3>(vectors);
                (
                    pairs,
                    conductance,
                    boundary_values,
                    area,
                    gradient,
                    constant,
                )
            })
            .boxed()
    })
}

fn boundary_convection_case() -> BoxedStrategy<(Vec<(usize, usize)>, Vec<f64>, Vec<f64>)> {
    sized_case(1, 8, |m| {
        (pair_vec(m), f64_vecs(ValueKind::Small, 2, m))
            .prop_map(|(pairs, vectors)| {
                let [flux, boundary_values] = fixed::<2>(vectors);
                (pairs, flux, boundary_values)
            })
            .boxed()
    })
}

fn relax_field_case() -> BoxedStrategy<(Vec<f64>, Vec<f64>, f64, f64)> {
    (0usize..=8)
        .prop_flat_map(|n| {
            (
                f64_vec(ValueKind::Small, n),
                f64_vec(ValueKind::Small, n),
                value_strategy(ValueKind::Unit),
                value_strategy(ValueKind::Unit),
            )
                .boxed()
        })
        .boxed()
}

fn momentum_dirichlet_case() -> BoxedStrategy<(Vec<(usize, usize)>, Vec<Vec<f64>>)> {
    sized_case(1, 8, |m| {
        (pair_vec(m), f64_vecs(ValueKind::Small, 5, m)).boxed()
    })
}

fn relax_momentum_case() -> BoxedStrategy<(Vec<Vec<f64>>, Vec<f64>, f64)> {
    sized_case(1, 6, |n| {
        (
            f64_vecs(ValueKind::Small, 7, n),
            f64_vec(ValueKind::NonNeg, n),
            (25i64..=100).prop_map(|value| value as f64 / 100.0).boxed(),
        )
            .boxed()
    })
}

fn rhie_chow_case() -> BoxedStrategy<(
    Vec<(usize, usize)>,
    Vec<f64>,
    Vec<Vec<f64>>,
    f64,
    Vec<Vec<f64>>,
)> {
    sized_case(1, 8, |m| {
        (
            pair_vec(m),
            f64_vec(ValueKind::Unit, m),
            f64_vecs(ValueKind::Small, 5, m),
            value_strategy(ValueKind::Small),
            f64_vecs(ValueKind::Small, 8, N_CELLS),
        )
            .boxed()
    })
}

fn correct_cell_velocity_case() -> BoxedStrategy<Vec<Vec<f64>>> {
    sized_case(1, 6, |n| f64_vecs(ValueKind::Small, 7, n).boxed())
}

fn wls_case() -> BoxedStrategy<(
    Vec<usize>,
    Vec<usize>,
    (Vec<f64>, Vec<f64>, Vec<f64>),
    Vec<f64>,
)> {
    prop::collection::vec(0usize..=3, N_CELLS)
        .prop_flat_map(|counts| {
            let mut row_offsets = Vec::with_capacity(N_CELLS + 1);
            row_offsets.push(0);
            for count in counts {
                row_offsets.push(row_offsets.last().expect("offset") + count);
            }
            let entries = *row_offsets.last().expect("last offset");
            (
                Just(row_offsets),
                prop::collection::vec(0usize..N_CELLS, entries),
                (
                    f64_vec(ValueKind::Small, entries),
                    f64_vec(ValueKind::Small, entries),
                    f64_vec(ValueKind::Small, entries),
                ),
                f64_vec(ValueKind::Small, N_CELLS),
            )
                .boxed()
        })
        .boxed()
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

fn all_close(actual: &[f64], expected: &[f64], tol: f64, label: &str) -> Result<(), TestCaseError> {
    for (actual, expected) in actual.iter().zip(expected) {
        close(*actual, *expected, tol, label)?;
    }
    Ok(())
}

fn diag_slots(n_cells: usize) -> Vec<usize> {
    (0..n_cells).collect()
}

fn owners_of(pairs: &[(usize, usize)]) -> Vec<usize> {
    pairs.iter().map(|&(owner, _)| owner).collect()
}

fn owners_and_neighbours(pairs: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
    (
        pairs.iter().map(|&(owner, _)| owner).collect(),
        pairs.iter().map(|&(_, neighbour)| neighbour).collect(),
    )
}

fn split_flux(flux: f64, upwind: bool) -> (f64, f64) {
    if upwind {
        if flux > 0.0 {
            (flux, 0.0)
        } else {
            (0.0, flux)
        }
    } else {
        let half = 0.5 * flux;
        (half, half)
    }
}

struct AssemblySlots {
    owners: Vec<usize>,
    neighbours: Vec<usize>,
    diag_slot: Vec<usize>,
    owner_off: Vec<usize>,
    neighbour_off: Vec<usize>,
}

impl AssemblySlots {
    fn new(pairs: &[(usize, usize)]) -> Self {
        let m = pairs.len();
        let (owners, neighbours) = owners_and_neighbours(pairs);
        Self {
            owners,
            neighbours,
            diag_slot: diag_slots(N_CELLS),
            owner_off: (0..m).map(|face| N_CELLS + 2 * face).collect(),
            neighbour_off: (0..m).map(|face| N_CELLS + 2 * face + 1).collect(),
        }
    }

    fn total(&self) -> usize {
        self.diag_slot.len() + 2 * self.owner_off.len()
    }
}

fn check_convection_signs(values: &[f64], slots: &AssemblySlots) -> Result<(), TestCaseError> {
    for cell in 0..slots.diag_slot.len() {
        prop_assert!(values[slots.diag_slot[cell]] >= -1e-12);
    }
    for face in 0..slots.owner_off.len() {
        prop_assert!(values[slots.owner_off[face]] <= 1e-12);
        prop_assert!(values[slots.neighbour_off[face]] <= 1e-12);
    }
    Ok(())
}

fn check_internal_convection(
    kernel: InternalKernel,
    pairs: &[(usize, usize)],
    flux: &[f64],
    upwind: bool,
) -> Result<(), TestCaseError> {
    let slots = AssemblySlots::new(pairs);
    let m = pairs.len();
    let total = slots.total();
    let mut values = vec![0.0; total];
    kernel(
        0..m,
        &slots.owners,
        &slots.neighbours,
        flux,
        &slots.diag_slot,
        &slots.owner_off,
        &slots.neighbour_off,
        &mut values,
    );
    let mut expected = vec![0.0; total];
    for (face, &(owner, neighbour)) in pairs.iter().enumerate() {
        let (positive, negative) = split_flux(flux[face], upwind);
        expected[slots.diag_slot[owner]] += positive;
        expected[slots.owner_off[face]] += negative;
        expected[slots.neighbour_off[face]] -= positive;
        expected[slots.diag_slot[neighbour]] -= negative;
    }
    all_close(&values, &expected, 1e-12, "internal convection")?;
    close(values.iter().sum(), 0.0, 1e-12, "internal convection total")?;
    if upwind {
        check_convection_signs(&values, &slots)?;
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
    let owners = owners_of(pairs);
    let diag_slot = diag_slots(N_CELLS);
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
        let (positive, negative) = split_flux(flux[face], upwind);
        expected_values[owner] += positive;
        expected_rhs[owner] -= negative * boundary[face];
    }
    all_close(
        &values,
        &expected_values,
        1e-12,
        "boundary convection values",
    )?;
    all_close(&rhs, &expected_rhs, 1e-12, "boundary convection rhs")?;
    Ok(())
}

fn check_neumann_convection(
    kernel: NeumannKernel,
    pairs: &[(usize, usize)],
    flux: &[f64],
) -> Result<(), TestCaseError> {
    let m = pairs.len();
    let owners = owners_of(pairs);
    let diag_slot = diag_slots(N_CELLS);
    let mut values = vec![0.0; N_CELLS];
    kernel(0..m, &owners, flux, &diag_slot, &mut values);
    let mut expected = vec![0.0; N_CELLS];
    for (face, &owner) in owners.iter().enumerate() {
        expected[owner] += flux[face];
    }
    all_close(&values, &expected, 1e-12, "neumann convection")
}

fn run_dirichlet_boundary(
    owners: &[usize],
    conductance: &[f64],
    boundary_values: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let diag_slot = diag_slots(N_CELLS);
    let mut values = vec![0.0; N_CELLS];
    let mut rhs = vec![0.0; N_CELLS];
    assemble_dirichlet_boundary(
        0..owners.len(),
        owners,
        conductance,
        boundary_values,
        &diag_slot,
        &mut values,
        &mut rhs,
    );
    (values, rhs)
}

fn check_relaxed(
    initial: &[f64],
    actual: &[f64],
    target: &[f64],
    omega: f64,
    label: &str,
) -> Result<(), TestCaseError> {
    for ((&initial, &actual), &target_value) in initial.iter().zip(actual).zip(target) {
        let expected = initial + omega * (target_value - initial);
        close(actual, expected, 1e-12, label)?;
    }
    Ok(())
}

fn run_wls_gradient(
    row_offsets: &[usize],
    col_indices: &[usize],
    vectors: &[&[f64]; 4],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let [coeff_x, coeff_y, coeff_z, phi] = *vectors;
    let mut grad_x = vec![0.0; N_CELLS];
    let mut grad_y = vec![0.0; N_CELLS];
    let mut grad_z = vec![0.0; N_CELLS];
    wls_gradient(
        0..N_CELLS,
        row_offsets,
        col_indices,
        coeff_x,
        coeff_y,
        coeff_z,
        phi,
        &mut grad_x,
        &mut grad_y,
        &mut grad_z,
    );
    (grad_x, grad_y, grad_z)
}

fn run_relax_momentum(
    diag: &[f64],
    inputs: &[&[f64]; 7],
    alpha: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let [volume, grad_x, grad_y, grad_z, ux, uy, uz] = *inputs;
    let diag_slot = diag_slots(diag.len());
    let mut values = diag.to_vec();
    let mut rhs_x = ux.to_vec();
    let mut rhs_y = uy.to_vec();
    let mut rhs_z = uz.to_vec();
    relax_momentum(
        0..diag.len(),
        &diag_slot,
        volume,
        grad_x,
        grad_y,
        grad_z,
        ux,
        uy,
        uz,
        alpha,
        &mut values,
        &mut rhs_x,
        &mut rhs_y,
        &mut rhs_z,
    );
    (values, rhs_x, rhs_y, rhs_z)
}

fn run_correct_cell_velocity(vectors: &[&[f64]; 7]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let [d_momentum, grad_x, grad_y, grad_z, ux, uy, uz] = *vectors;
    let mut corrected_x = ux.to_vec();
    let mut corrected_y = uy.to_vec();
    let mut corrected_z = uz.to_vec();
    correct_cell_velocity(
        0..d_momentum.len(),
        d_momentum,
        grad_x,
        grad_y,
        grad_z,
        &mut corrected_x,
        &mut corrected_y,
        &mut corrected_z,
    );
    (corrected_x, corrected_y, corrected_z)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn face_flux_kernels_match_two_point_formulas(
        (pairs, conductance, boundary_values, phi) in face_flux_case(),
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
        (area_x, area_y, area_z, ux, uy, uz) in mass_flux_case(),
    ) {
        let m = area_x.len();
        let mut internal = vec![0.0; m];
        let mut boundary = vec![0.0; m];
        mass_flux_internal_faces(0..m, &area_x, &area_y, &area_z, &mut internal, ux, uy, uz);
        mass_flux_boundary_faces(0..m, &area_x, &area_y, &area_z, &mut boundary, ux, uy, uz);
        for face in 0..m {
            let expected = ux * area_x[face] + uy * area_y[face] + uz * area_z[face];
            close(internal[face], expected, 1e-12, "mass_flux_internal_faces")?;
            close(boundary[face], expected, 1e-12, "mass_flux_boundary_faces")?;
        }
    }

    #[test]
    fn diffusion_assembly_scatters_conductances_and_conserves_total(
        (pairs, conductance) in pair_vec_case(ValueKind::NonNeg),
    ) {
        let slots = AssemblySlots::new(&pairs);
        let m = pairs.len();
        let mut values = vec![0.0; slots.total()];
        assemble_internal_faces(
            0..m,
            &slots.owners,
            &slots.neighbours,
            &conductance,
            &slots.diag_slot,
            &slots.owner_off,
            &slots.neighbour_off,
            &mut values,
        );
        let mut expected = vec![0.0; slots.total()];
        for (face, &(owner, neighbour)) in pairs.iter().enumerate() {
            let g = conductance[face];
            for (slot, contribution) in [
                (slots.diag_slot[owner], g),
                (slots.diag_slot[neighbour], g),
                (slots.owner_off[face], -g),
                (slots.neighbour_off[face], -g),
            ] {
                expected[slot] += contribution;
            }
        }
        all_close(&values, &expected, 1e-12, "assemble_internal_faces")?;
        close(values.iter().sum(), 0.0, 1e-12, "diffusion total conservation")?;
        check_convection_signs(&values, &slots)?;
    }

    #[test]
    fn boundary_assembly_matches_reference_and_constant_dirichlet_balance(
        (pairs, conductance, boundary_values, area, gradient, constant) in boundary_assembly_case(),
    ) {
        let owners = owners_of(&pairs);
        let m = pairs.len();
        let (values, mut rhs) = run_dirichlet_boundary(&owners, &conductance, &boundary_values);
        let mut expected_values = vec![0.0; N_CELLS];
        let mut expected_rhs = vec![0.0; N_CELLS];
        for (face, &owner) in owners.iter().enumerate() {
            expected_values[owner] += conductance[face];
            expected_rhs[owner] += conductance[face] * boundary_values[face];
        }
        all_close(&values, &expected_values, 1e-12, "dirichlet values")?;
        all_close(&rhs, &expected_rhs, 1e-12, "dirichlet rhs")?;
        assemble_neumann_boundary(0..m, &owners, &area, &gradient, &mut rhs);
        for (face, &owner) in owners.iter().enumerate() {
            expected_rhs[owner] -= area[face] * gradient[face];
        }
        all_close(&rhs, &expected_rhs, 1e-12, "neumann rhs")?;
        let constant_boundary = vec![constant; m];
        let (const_values, const_rhs) =
            run_dirichlet_boundary(&owners, &conductance, &constant_boundary);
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
        (phi_raw, target, omega1, omega2) in relax_field_case(),
    ) {
        let n = phi_raw.len();
        let mut phi = phi_raw.clone();
        relax_field(0..n, &mut phi, &target, omega1);
        check_relaxed(&phi_raw, &phi, &target, omega1, "relax_field")?;
        let mut composed = phi.clone();
        relax_field(0..n, &mut composed, &target, omega2);
        let combined = omega1 + omega2 - omega1 * omega2;
        check_relaxed(&phi_raw, &composed, &target, combined, "relax_field semigroup")?;
        let mut fixed = target.clone();
        relax_field(0..n, &mut fixed, &target, omega1);
        all_close(&fixed, &target, 1e-12, "relax_field fixed point")?;
    }

    #[test]
    fn internal_convection_kernels_match_reference_and_conserve_total(
        (pairs, flux) in pair_vec_case(ValueKind::Small),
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
        (pairs, vectors) in momentum_dirichlet_case(),
    ) {
        let [conductance, flux, boundary_x, boundary_y, boundary_z] = fixed::<5>(vectors);
        let owners = owners_of(&pairs);
        let m = pairs.len();
        let diag_slot = diag_slots(N_CELLS);
        let [mut values, mut rhs_x, mut rhs_y, mut rhs_z] =
            std::array::from_fn(|_| vec![0.0; N_CELLS]);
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
        let [mut expected_values, mut expected_x, mut expected_y, mut expected_z] =
            std::array::from_fn(|_| vec![0.0; N_CELLS]);
        for (face, &owner) in owners.iter().enumerate() {
            let (positive, negative) = split_flux(flux[face], true);
            let g = conductance[face];
            expected_values[owner] += g + positive;
            let coefficient = g - negative;
            for (expected_rhs, boundary) in [
                (&mut expected_x, &boundary_x),
                (&mut expected_y, &boundary_y),
                (&mut expected_z, &boundary_z),
            ] {
                expected_rhs[owner] += coefficient * boundary[face];
            }
        }
        all_close(&values, &expected_values, 1e-12, "momentum dirichlet values")?;
        all_close(&rhs_x, &expected_x, 1e-12, "momentum dirichlet rhs_x")?;
        all_close(&rhs_y, &expected_y, 1e-12, "momentum dirichlet rhs_y")?;
        all_close(&rhs_z, &expected_z, 1e-12, "momentum dirichlet rhs_z")?;
    }

    #[test]
    fn relax_momentum_matches_under_relaxation_formula(
        (small_vectors, volume, alpha) in relax_momentum_case(),
    ) {
        let [diag, grad_x, grad_y, grad_z, ux, uy, uz] = fixed::<7>(small_vectors);
        let n = diag.len();
        let (values, rhs_x, rhs_y, rhs_z) = run_relax_momentum(
            &diag,
            &[&volume, &grad_x, &grad_y, &grad_z, &ux, &uy, &uz],
            alpha,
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
        (pairs, face_weight, face_vectors, density, cell_vectors) in rhie_chow_case(),
    ) {
        let [area_x, area_y, area_z, d_face, g_pressure] = fixed::<5>(face_vectors);
        let [pressure, grad_x, grad_y, grad_z, ux, uy, uz, correction] =
            fixed::<8>(cell_vectors);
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
            let average = |a: f64, b: f64| w * a + other * b;
            let conv = density
                * (average(ux[owner], ux[neighbour]) * area_x[face]
                    + average(uy[owner], uy[neighbour]) * area_y[face]
                    + average(uz[owner], uz[neighbour]) * area_z[face]);
            let pressure_term = g_pressure[face] * (pressure[neighbour] - pressure[owner]);
            let gradient_term = density
                * d_face[face]
                * (average(grad_x[owner], grad_x[neighbour]) * area_x[face]
                    + average(grad_y[owner], grad_y[neighbour]) * area_y[face]
                    + average(grad_z[owner], grad_z[neighbour]) * area_z[face]);
            expected[face] = conv - pressure_term + gradient_term;
            expected_no_pressure_jump[face] = conv + gradient_term;
            close(flux[face], expected[face], 1e-10, "rhie_chow flux")?;
        }
        let mut corrected = flux.clone();
        correct_mass_flux_internal_faces(
            0..m,
            &owners,
            &g_pressure,
            &correction,
            &mut corrected,
            &neighbours,
        );
        let mut expected_corrected = vec![0.0; m];
        for (face, &(owner, neighbour)) in pairs.iter().enumerate() {
            expected_corrected[face] =
                flux[face] - g_pressure[face] * (correction[neighbour] - correction[owner]);
        }
        all_close(
            &corrected,
            &expected_corrected,
            1e-10,
            "mass flux correction",
        )?;
        let negative_pressure: Vec<f64> = pressure.iter().map(|&value| -value).collect();
        let mut cancelled = flux.clone();
        correct_mass_flux_internal_faces(
            0..m,
            &owners,
            &g_pressure,
            &negative_pressure,
            &mut cancelled,
            &neighbours,
        );
        all_close(
            &cancelled,
            &expected_no_pressure_jump,
            1e-10,
            "pressure correction cancels pressure jump",
        )?;
    }

    #[test]
    fn correct_cell_velocity_matches_reference(vectors in correct_cell_velocity_case()) {
        let [d_momentum, grad_x, grad_y, grad_z, ux, uy, uz] = fixed::<7>(vectors);
        let n = d_momentum.len();
        let (corrected_x, corrected_y, corrected_z) = run_correct_cell_velocity(&[
            &d_momentum, &grad_x, &grad_y, &grad_z, &ux, &uy, &uz,
        ]);
        let mut expected_x = vec![0.0; n];
        let mut expected_y = vec![0.0; n];
        let mut expected_z = vec![0.0; n];
        for cell in 0..n {
            expected_x[cell] = ux[cell] - d_momentum[cell] * grad_x[cell];
            expected_y[cell] = uy[cell] - d_momentum[cell] * grad_y[cell];
            expected_z[cell] = uz[cell] - d_momentum[cell] * grad_z[cell];
        }
        all_close(&corrected_x, &expected_x, 1e-12, "correct velocity x")?;
        all_close(&corrected_y, &expected_y, 1e-12, "correct velocity y")?;
        all_close(&corrected_z, &expected_z, 1e-12, "correct velocity z")?;
    }

    #[test]
    fn wls_gradient_kernel_matches_reference_and_annihilates_constants(
        (row_offsets, col_indices, (coeff_x, coeff_y, coeff_z), phi) in wls_case(),
        constant in value_strategy(ValueKind::Small),
    ) {
        let (grad_x, grad_y, grad_z) = run_wls_gradient(
            &row_offsets,
            &col_indices,
            &[&coeff_x, &coeff_y, &coeff_z, &phi],
        );
        let mut expected_x = vec![0.0; N_CELLS];
        let mut expected_y = vec![0.0; N_CELLS];
        let mut expected_z = vec![0.0; N_CELLS];
        for cell in 0..N_CELLS {
            let start = row_offsets[cell];
            let end = row_offsets[cell + 1];
            for k in start..end {
                let delta = phi[col_indices[k]] - phi[cell];
                expected_x[cell] += coeff_x[k] * delta;
                expected_y[cell] += coeff_y[k] * delta;
                expected_z[cell] += coeff_z[k] * delta;
            }
        }
        all_close(&grad_x, &expected_x, 1e-12, "wls gradient x")?;
        all_close(&grad_y, &expected_y, 1e-12, "wls gradient y")?;
        all_close(&grad_z, &expected_z, 1e-12, "wls gradient z")?;
        let constant_phi = vec![constant; N_CELLS];
        let (zero_x, zero_y, zero_z) = run_wls_gradient(
            &row_offsets,
            &col_indices,
            &[&coeff_x, &coeff_y, &coeff_z, &constant_phi],
        );
        let zeros = vec![0.0; N_CELLS];
        all_close(&zero_x, &zeros, 1e-12, "constant wls x")?;
        all_close(&zero_y, &zeros, 1e-12, "constant wls y")?;
        all_close(&zero_z, &zeros, 1e-12, "constant wls z")?;
    }
}
