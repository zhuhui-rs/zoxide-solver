//! Property-based tests for the S10 SIMPLE operators.

use std::collections::BTreeMap;

use discretization_fvm::{
    CellGradient, FlowFields, FlowPatchBoundary, NsDiscreteProblem, PressureReference,
    SimpleSettings, SimpleSolve,
};
use proptest::prelude::*;
use solver::case_config::{SolverConfig, SolverMethod};
use solver::mesh::{norm3, subtract3, ValidatedGeometry};

const PATCH_NAMES: [&str; 6] = ["left", "right", "bottom", "top", "back", "front"];
const MAX_CELLS: usize = 8;
const MAX_INTERNAL_FACES: usize = 12;

type Params = (f64, f64, f64);
type RhieCase = (
    Vec<[f64; 3]>,
    [u32; 3],
    FlowFields,
    CellGradient,
    Vec<f64>,
    Params,
);
type MomentumCase = (Vec<[f64; 3]>, [u32; 3], FlowFields, Vec<f64>, Params);
type PressureCase = (Vec<[f64; 3]>, [u32; 3], Vec<f64>, Vec<f64>, Params, usize);
type UniformCase = ([u32; 3], [f64; 3], f64, f64, Params, usize);

fn small_f64() -> impl Strategy<Value = f64> {
    (-100i64..=100).prop_map(|value| value as f64 / 4.0)
}

fn velocity3() -> impl Strategy<Value = [f64; 3]> {
    (-8i64..=8, -8i64..=8, -8i64..=8)
        .prop_map(|(x, y, z)| [x as f64 / 8.0, y as f64 / 8.0, z as f64 / 8.0])
}

fn positive_factor() -> impl Strategy<Value = f64> {
    (1i64..=8).prop_map(|value| value as f64 / 4.0)
}

fn params() -> impl Strategy<Value = Params> {
    (
        (1i64..=8).prop_map(|value| value as f64 / 4.0),
        (1i64..=8).prop_map(|value| value as f64 / 20.0),
        (2i64..=10).prop_map(|value| value as f64 / 10.0),
    )
}

fn cell_choice() -> impl Strategy<Value = [u32; 3]> {
    prop_oneof![
        Just([2u32, 2, 1]),
        Just([2, 1, 2]),
        Just([1, 2, 2]),
        Just([2, 2, 2]),
    ]
}

fn small_vec8() -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(small_f64(), MAX_CELLS)
}

fn small_vec12() -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(small_f64(), MAX_INTERNAL_FACES)
}

fn fields_max8() -> impl Strategy<Value = FlowFields> {
    (small_vec8(), small_vec8(), small_vec8(), small_vec8()).prop_map(|(ux, uy, uz, pressure)| {
        FlowFields {
            velocity: [ux, uy, uz],
            pressure,
        }
    })
}

fn gradient_max8() -> impl Strategy<Value = CellGradient> {
    (small_vec8(), small_vec8(), small_vec8()).prop_map(|(x, y, z)| CellGradient { x, y, z })
}

fn velocity_patches() -> impl Strategy<Value = Vec<[f64; 3]>> {
    prop::collection::vec(velocity3(), PATCH_NAMES.len())
}

fn rhie_case() -> impl Strategy<Value = RhieCase> {
    (
        velocity_patches(),
        cell_choice(),
        fields_max8(),
        gradient_max8(),
        small_vec8(),
        params(),
    )
}

fn momentum_case() -> impl Strategy<Value = MomentumCase> {
    (
        velocity_patches(),
        cell_choice(),
        fields_max8(),
        small_vec12(),
        params(),
    )
}

fn pressure_case() -> impl Strategy<Value = PressureCase> {
    (
        velocity_patches(),
        cell_choice(),
        prop::collection::vec(positive_factor(), MAX_INTERNAL_FACES),
        small_vec12(),
        params(),
        0usize..MAX_CELLS,
    )
}

fn uniform_case() -> impl Strategy<Value = UniformCase> {
    (
        cell_choice(),
        velocity3(),
        small_f64(),
        small_f64(),
        params(),
        0usize..MAX_CELLS,
    )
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

fn fields_for(fields: &FlowFields, n_cells: usize) -> FlowFields {
    FlowFields {
        velocity: [
            fields.velocity[0][..n_cells].to_vec(),
            fields.velocity[1][..n_cells].to_vec(),
            fields.velocity[2][..n_cells].to_vec(),
        ],
        pressure: fields.pressure[..n_cells].to_vec(),
    }
}

fn gradient_for(gradient: &CellGradient, n_cells: usize) -> CellGradient {
    CellGradient {
        x: gradient.x[..n_cells].to_vec(),
        y: gradient.y[..n_cells].to_vec(),
        z: gradient.z[..n_cells].to_vec(),
    }
}

fn make_boundaries(velocities: &[[f64; 3]]) -> BTreeMap<String, FlowPatchBoundary> {
    PATCH_NAMES
        .iter()
        .enumerate()
        .map(|(index, name)| {
            (
                (*name).to_owned(),
                FlowPatchBoundary::velocity_dirichlet(velocities[index]),
            )
        })
        .collect()
}

fn make_settings(params: Params, pressure_reference: PressureReference) -> SimpleSettings {
    let (density, viscosity, velocity_relaxation) = params;
    SimpleSettings {
        density,
        viscosity,
        velocity_relaxation,
        pressure_relaxation: 0.3,
        momentum_tolerance: 1e-4,
        continuity_tolerance: 1e-6,
        continuity_absolute_tolerance: 1e-10,
        max_iterations: 200,
        pressure_reference: Some(pressure_reference),
        momentum_solver: SolverConfig {
            method: SolverMethod::Bicgstab,
            tolerance: 1e-12,
            max_iterations: 2000,
        },
        pressure_solver: SolverConfig {
            method: SolverMethod::Pcg,
            tolerance: 1e-12,
            max_iterations: 2000,
        },
    }
}

fn face_weight(geometry: &ValidatedGeometry, face: usize) -> f64 {
    let mesh = &geometry.topology.mesh;
    let owner = mesh.owner[face] as usize;
    let neighbour = mesh.neighbour[face] as usize;
    let owner_to_face = norm3(subtract3(
        geometry.face_centers[face],
        geometry.cell_centers[owner],
    ));
    let face_to_neighbour = norm3(subtract3(
        geometry.cell_centers[neighbour],
        geometry.face_centers[face],
    ));
    let total = owner_to_face + face_to_neighbour;
    if total > 0.0 {
        face_to_neighbour / total
    } else {
        0.5
    }
}

struct ReferenceRhie {
    face_d: Vec<f64>,
    face_g: Vec<f64>,
    internal_flux: Vec<f64>,
}

fn reference_rhie_chow(
    geometry: &ValidatedGeometry,
    density: f64,
    fields: &FlowFields,
    gradient: &CellGradient,
    d_momentum: &[f64],
) -> ReferenceRhie {
    let mesh = &geometry.topology.mesh;
    let n_internal = geometry.topology.n_internal_faces;
    let mut face_d = vec![0.0; n_internal];
    let mut face_g = vec![0.0; n_internal];
    let mut internal_flux = vec![0.0; n_internal];
    for face in 0..n_internal {
        let owner = mesh.owner[face] as usize;
        let neighbour = mesh.neighbour[face] as usize;
        let area_vector = geometry.face_area_vectors[face];
        let area = norm3(area_vector);
        let distance = norm3(subtract3(
            geometry.cell_centers[neighbour],
            geometry.cell_centers[owner],
        ));
        let weight = face_weight(geometry, face);
        let other = 1.0 - weight;
        let d_face = weight * d_momentum[owner] + other * d_momentum[neighbour];
        let g = density * d_face * area / distance;
        face_d[face] = d_face;
        face_g[face] = g;
        let ubx = weight * fields.velocity[0][owner] + other * fields.velocity[0][neighbour];
        let uby = weight * fields.velocity[1][owner] + other * fields.velocity[1][neighbour];
        let ubz = weight * fields.velocity[2][owner] + other * fields.velocity[2][neighbour];
        let gpx = weight * gradient.x[owner] + other * gradient.x[neighbour];
        let gpy = weight * gradient.y[owner] + other * gradient.y[neighbour];
        let gpz = weight * gradient.z[owner] + other * gradient.z[neighbour];
        let conv = density * (ubx * area_vector[0] + uby * area_vector[1] + ubz * area_vector[2]);
        let pressure_term = g * (fields.pressure[neighbour] - fields.pressure[owner]);
        let gradient_term =
            density * d_face * (gpx * area_vector[0] + gpy * area_vector[1] + gpz * area_vector[2]);
        internal_flux[face] = conv - pressure_term + gradient_term;
    }
    ReferenceRhie {
        face_d,
        face_g,
        internal_flux,
    }
}

struct ReferencePressure {
    dense: Vec<Vec<f64>>,
    rhs: Vec<f64>,
    continuity: Vec<f64>,
}

fn reference_continuity(
    geometry: &ValidatedGeometry,
    boundaries: &BTreeMap<String, FlowPatchBoundary>,
    density: f64,
    internal_flux: &[f64],
) -> Vec<f64> {
    let mesh = &geometry.topology.mesh;
    let n_cells = geometry.topology.n_cells;
    let mut continuity = vec![0.0; n_cells];
    for (face, &flux) in internal_flux.iter().enumerate() {
        let owner = mesh.owner[face] as usize;
        let neighbour = mesh.neighbour[face] as usize;
        continuity[owner] += flux;
        continuity[neighbour] -= flux;
    }
    for patch in &mesh.boundaries {
        let boundary = boundaries
            .get(&patch.name)
            .expect("validated boundary map covers every patch");
        let velocity = [
            boundary.velocity[0].value,
            boundary.velocity[1].value,
            boundary.velocity[2].value,
        ];
        let start = patch.start_face as usize;
        let end = start + patch.n_faces as usize;
        for face in start..end {
            let owner = mesh.owner[face] as usize;
            let area_vector = geometry.face_area_vectors[face];
            continuity[owner] += density
                * (velocity[0] * area_vector[0]
                    + velocity[1] * area_vector[1]
                    + velocity[2] * area_vector[2]);
        }
    }
    continuity
}

fn reference_pressure_correction(
    geometry: &ValidatedGeometry,
    boundaries: &BTreeMap<String, FlowPatchBoundary>,
    density: f64,
    face_g: &[f64],
    internal_flux: &[f64],
    reference_cell: usize,
) -> ReferencePressure {
    let mesh = &geometry.topology.mesh;
    let n_cells = geometry.topology.n_cells;
    let mut dense = vec![vec![0.0; n_cells]; n_cells];
    for (face, &g) in face_g.iter().enumerate() {
        let owner = mesh.owner[face] as usize;
        let neighbour = mesh.neighbour[face] as usize;
        if owner != reference_cell {
            dense[owner][owner] += g;
        }
        if neighbour != reference_cell {
            dense[neighbour][neighbour] += g;
        }
        if owner != reference_cell && neighbour != reference_cell {
            dense[owner][neighbour] -= g;
            dense[neighbour][owner] -= g;
        }
    }
    dense[reference_cell][reference_cell] = 1.0;
    let continuity = reference_continuity(geometry, boundaries, density, internal_flux);
    let mut rhs: Vec<f64> = continuity.iter().map(|value| -value).collect();
    rhs[reference_cell] = 0.0;
    ReferencePressure {
        dense,
        rhs,
        continuity,
    }
}

struct ReferenceMomentum {
    dense: Vec<Vec<f64>>,
    rhs: [Vec<f64>; 3],
    diagonal: Vec<f64>,
}

fn reference_momentum(
    geometry: &ValidatedGeometry,
    boundaries: &BTreeMap<String, FlowPatchBoundary>,
    settings: &SimpleSettings,
    fields: &FlowFields,
    gradient: &CellGradient,
    mass_flux: &[f64],
) -> ReferenceMomentum {
    let mesh = &geometry.topology.mesh;
    let n_cells = geometry.topology.n_cells;
    let mut dense = vec![vec![0.0; n_cells]; n_cells];
    let mut rhs_x = vec![0.0; n_cells];
    let mut rhs_y = vec![0.0; n_cells];
    let mut rhs_z = vec![0.0; n_cells];

    for (face, &flux) in mass_flux.iter().enumerate() {
        let owner = mesh.owner[face] as usize;
        let neighbour = mesh.neighbour[face] as usize;
        let area = norm3(geometry.face_area_vectors[face]);
        let distance = norm3(subtract3(
            geometry.cell_centers[neighbour],
            geometry.cell_centers[owner],
        ));
        let g = settings.viscosity * area / distance;
        dense[owner][owner] += g;
        dense[neighbour][neighbour] += g;
        dense[owner][neighbour] -= g;
        dense[neighbour][owner] -= g;

        let (positive, negative) = if flux > 0.0 { (flux, 0.0) } else { (0.0, flux) };
        dense[owner][owner] += positive;
        dense[owner][neighbour] += negative;
        dense[neighbour][owner] -= positive;
        dense[neighbour][neighbour] -= negative;
    }

    for patch in &mesh.boundaries {
        let boundary = boundaries
            .get(&patch.name)
            .expect("validated boundary map covers every patch");
        let vx = boundary.velocity[0].value;
        let vy = boundary.velocity[1].value;
        let vz = boundary.velocity[2].value;
        let start = patch.start_face as usize;
        let end = start + patch.n_faces as usize;
        for face in start..end {
            let owner = mesh.owner[face] as usize;
            let area_vector = geometry.face_area_vectors[face];
            let area = norm3(area_vector);
            let distance = norm3(subtract3(
                geometry.face_centers[face],
                geometry.cell_centers[owner],
            ));
            let g = settings.viscosity * area / distance;
            let flux = settings.density
                * (vx * area_vector[0] + vy * area_vector[1] + vz * area_vector[2]);
            let (positive, negative) = if flux > 0.0 { (flux, 0.0) } else { (0.0, flux) };
            dense[owner][owner] += g + positive;
            rhs_x[owner] += (g - negative) * vx;
            rhs_y[owner] += (g - negative) * vy;
            rhs_z[owner] += (g - negative) * vz;
        }
    }

    let factor = (1.0 - settings.velocity_relaxation) / settings.velocity_relaxation;
    let mut diagonal = vec![0.0; n_cells];
    for cell in 0..n_cells {
        let old_diagonal = dense[cell][cell];
        dense[cell][cell] = old_diagonal / settings.velocity_relaxation;
        diagonal[cell] = dense[cell][cell];
        rhs_x[cell] = rhs_x[cell] - geometry.cell_volumes[cell] * gradient.x[cell]
            + factor * old_diagonal * fields.velocity[0][cell];
        rhs_y[cell] = rhs_y[cell] - geometry.cell_volumes[cell] * gradient.y[cell]
            + factor * old_diagonal * fields.velocity[1][cell];
        rhs_z[cell] = rhs_z[cell] - geometry.cell_volumes[cell] * gradient.z[cell]
            + factor * old_diagonal * fields.velocity[2][cell];
    }
    ReferenceMomentum {
        dense,
        rhs: [rhs_x, rhs_y, rhs_z],
        diagonal,
    }
}

fn check_matrix(
    actual: &linalg::BlockCsrMatrix,
    expected: &[Vec<f64>],
    tol: f64,
    label: &str,
) -> Result<(), TestCaseError> {
    for (row, expected_row) in expected.iter().enumerate() {
        for (col, &expected_value) in expected_row.iter().enumerate() {
            let actual_value = actual.get(row, col).unwrap_or(0.0);
            close(actual_value, expected_value, tol, label)?;
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn rhie_chow_flux_matches_reference_oracle(case in rhie_case()) {
        let (patch_velocities, cells, fields8, gradient8, d_raw, params) = case;
        let geometry = test_support::box_geometry(cells);
        let n_cells = geometry.topology.n_cells;
        let fields = fields_for(&fields8, n_cells);
        let gradient = gradient_for(&gradient8, n_cells);
        let d_momentum = d_raw[..n_cells].to_vec();
        let boundaries = make_boundaries(&patch_velocities);
        let settings = make_settings(params, PressureReference { cell: 0, value: 0.0 });
        let problem = NsDiscreteProblem::build(&geometry, &boundaries, settings)
            .expect("valid SIMPLE problem");
        let actual = problem
            .compute_rhie_chow_flux(&fields, &gradient, &d_momentum)
            .expect("valid shapes");
        let reference = reference_rhie_chow(&geometry, params.0, &fields, &gradient, &d_momentum);
        let n_internal = geometry.topology.n_internal_faces;
        prop_assert_eq!(actual.face_d.len(), n_internal);
        prop_assert_eq!(actual.face_g.len(), n_internal);
        prop_assert_eq!(actual.internal_flux.len(), n_internal);
        prop_assert!(actual.face_d.iter().all(|value| value.is_finite()));
        prop_assert!(actual.face_g.iter().all(|value| value.is_finite()));
        prop_assert!(actual.internal_flux.iter().all(|value| value.is_finite()));
        for face in 0..n_internal {
            close(actual.face_d[face], reference.face_d[face], 1e-10, "face_d")?;
            close(actual.face_g[face], reference.face_g[face], 1e-10, "face_g")?;
            close(
                actual.internal_flux[face],
                reference.internal_flux[face],
                1e-10,
                "rhie_chow flux",
            )?;
        }
    }

    #[test]
    fn rhie_chow_cancels_linear_pressure_on_uniform_flow(
        velocity in velocity3(),
        linear_gradient in velocity3(),
        pressure_offset in small_f64(),
        d_raw in small_vec8(),
        params in params(),
    ) {
        let cells = [2u32, 2, 2];
        let geometry = test_support::box_geometry(cells);
        let n_cells = geometry.topology.n_cells;
        let boundaries = make_boundaries(&[velocity; 6]);
        let settings = make_settings(params, PressureReference { cell: 0, value: 0.0 });
        let problem = NsDiscreteProblem::build(&geometry, &boundaries, settings)
            .expect("valid SIMPLE problem");
        let fields = FlowFields {
            velocity: [
                vec![velocity[0]; n_cells],
                vec![velocity[1]; n_cells],
                vec![velocity[2]; n_cells],
            ],
            pressure: geometry
                .cell_centers
                .iter()
                .map(|center| {
                    pressure_offset
                        + linear_gradient[0] * center[0]
                        + linear_gradient[1] * center[1]
                        + linear_gradient[2] * center[2]
                })
                .collect(),
        };
        let gradient = problem
            .compute_gradient(&fields.pressure)
            .expect("matching field length");
        for cell in 0..n_cells {
            close(gradient.x[cell], linear_gradient[0], 1e-9, "linear gradient x")?;
            close(gradient.y[cell], linear_gradient[1], 1e-9, "linear gradient y")?;
            close(gradient.z[cell], linear_gradient[2], 1e-9, "linear gradient z")?;
        }
        let d_momentum = d_raw[..n_cells].to_vec();
        let actual = problem
            .compute_rhie_chow_flux(&fields, &gradient, &d_momentum)
            .expect("valid shapes");
        for face in 0..geometry.topology.n_internal_faces {
            let area_vector = geometry.face_area_vectors[face];
            let expected = params.0
                * (velocity[0] * area_vector[0]
                    + velocity[1] * area_vector[1]
                    + velocity[2] * area_vector[2]);
            close(actual.internal_flux[face], expected, 1e-8, "uniform flux")?;
        }
    }

    #[test]
    fn pressure_correction_matches_reference_and_pins_reference(case in pressure_case()) {
        let (patch_velocities, cells, face_g_raw, flux_raw, params, reference_raw) = case;
        let geometry = test_support::box_geometry(cells);
        let n_cells = geometry.topology.n_cells;
        let n_internal = geometry.topology.n_internal_faces;
        let reference_cell = reference_raw % n_cells;
        let boundaries = make_boundaries(&patch_velocities);
        let settings = make_settings(
            params,
            PressureReference {
                cell: reference_cell,
                value: 0.0,
            },
        );
        let problem = NsDiscreteProblem::build(&geometry, &boundaries, settings.clone())
            .expect("valid SIMPLE problem");
        let face_g = face_g_raw[..n_internal].to_vec();
        let internal_flux = flux_raw[..n_internal].to_vec();
        let actual = problem
            .assemble_pressure_correction(&face_g, &internal_flux)
            .expect("valid shapes");
        let reference = reference_pressure_correction(
            &geometry,
            &boundaries,
            settings.density,
            &face_g,
            &internal_flux,
            reference_cell,
        );
        prop_assert_eq!(actual.face_g, face_g);
        prop_assert_eq!(actual.continuity.len(), n_cells);
        prop_assert_eq!(actual.rhs.len(), n_cells);
        check_matrix(&actual.matrix, &reference.dense, 1e-10, "pressure matrix")?;
        for cell in 0..n_cells {
            close(actual.continuity[cell], reference.continuity[cell], 1e-10, "continuity")?;
            close(actual.rhs[cell], reference.rhs[cell], 1e-10, "pressure rhs")?;
        }
        for row in 0..n_cells {
            for col in 0..n_cells {
                let forward = actual.matrix.get(row, col).unwrap_or(0.0);
                let backward = actual.matrix.get(col, row).unwrap_or(0.0);
                close(forward, backward, 1e-12, "pressure symmetry")?;
            }
        }
        prop_assert_eq!(actual.matrix.get(reference_cell, reference_cell), Some(1.0));
        for cell in 0..n_cells {
            if cell != reference_cell {
                let value = actual.matrix.get(cell, cell).expect("diagonal");
                prop_assert!(value > 0.0);
                close(
                    actual.matrix.get(cell, reference_cell).unwrap_or(0.0),
                    0.0,
                    1e-12,
                    "pinned column",
                )?;
                close(
                    actual.matrix.get(reference_cell, cell).unwrap_or(0.0),
                    0.0,
                    1e-12,
                    "pinned row",
                )?;
            }
        }
    }

    #[test]
    fn momentum_assembly_matches_reference_oracle(case in momentum_case()) {
        let (patch_velocities, cells, fields8, flux_raw, params) = case;
        let geometry = test_support::box_geometry(cells);
        let n_cells = geometry.topology.n_cells;
        let n_internal = geometry.topology.n_internal_faces;
        let fields = fields_for(&fields8, n_cells);
        let mass_flux = flux_raw[..n_internal].to_vec();
        let boundaries = make_boundaries(&patch_velocities);
        let settings = make_settings(params, PressureReference { cell: 0, value: 0.0 });
        let problem = NsDiscreteProblem::build(&geometry, &boundaries, settings.clone())
            .expect("valid SIMPLE problem");
        let gradient = problem
            .compute_gradient(&fields.pressure)
            .expect("matching field length");
        let actual = problem
            .assemble_momentum(&fields, &mass_flux)
            .expect("valid shapes");
        let reference = reference_momentum(
            &geometry,
            &boundaries,
            &settings,
            &fields,
            &gradient,
            &mass_flux,
        );
        check_matrix(&actual.matrix, &reference.dense, 1e-10, "momentum matrix")?;
        for (component, actual_rhs) in [&actual.rhs_x, &actual.rhs_y, &actual.rhs_z]
            .iter()
            .enumerate()
        {
            prop_assert_eq!(actual_rhs.len(), n_cells);
            for cell in 0..n_cells {
                close(
                    actual_rhs[cell],
                    reference.rhs[component][cell],
                    1e-10,
                    "momentum rhs",
                )?;
            }
        }
        prop_assert_eq!(actual.diagonal.len(), n_cells);
        for cell in 0..n_cells {
            close(
                actual.diagonal[cell],
                reference.diagonal[cell],
                1e-10,
                "momentum diagonal",
            )?;
            close(
                actual.matrix.get(cell, cell).expect("diagonal"),
                reference.diagonal[cell],
                1e-10,
                "momentum diagonal matrix entry",
            )?;
        }
    }

    #[test]
    fn simple_solve_preserves_uniform_flow_and_pressure_reference(case in uniform_case()) {
        let (cells, velocity, reference_value, initial_pressure, params, reference_raw) = case;
        let geometry = test_support::box_geometry(cells);
        let n_cells = geometry.topology.n_cells;
        let reference_cell = reference_raw % n_cells;
        let boundaries = make_boundaries(&[velocity; 6]);
        let settings = make_settings(
            params,
            PressureReference {
                cell: reference_cell,
                value: reference_value,
            },
        );
        let problem = NsDiscreteProblem::build(&geometry, &boundaries, settings)
            .expect("valid SIMPLE problem");
        let initial = FlowFields {
            velocity: [
                vec![velocity[0]; n_cells],
                vec![velocity[1]; n_cells],
                vec![velocity[2]; n_cells],
            ],
            pressure: vec![initial_pressure; n_cells],
        };
        let solution = SimpleSolve
            .solve(&problem, &initial)
            .expect("uniform flow solve must succeed");
        prop_assert!(solution.converged);
        prop_assert!(solution.iterations >= 1);
        prop_assert_eq!(
            solution.momentum_residual_history.len(),
            solution.iterations
        );
        prop_assert_eq!(
            solution.continuity_residual_history.len(),
            solution.iterations
        );
        for (component, &expected) in velocity.iter().enumerate() {
            prop_assert_eq!(solution.fields.velocity[component].len(), n_cells);
            for &value in &solution.fields.velocity[component] {
                close(value, expected, 1e-8, "uniform velocity")?;
            }
        }
        prop_assert_eq!(solution.fields.pressure.len(), n_cells);
        for &pressure in &solution.fields.pressure {
            close(pressure, reference_value, 1e-8, "pressure reference")?;
        }
    }

    #[test]
    fn operators_reject_invalid_shapes_and_settings(cells in cell_choice()) {
        let geometry = test_support::box_geometry(cells);
        let n_cells = geometry.topology.n_cells;
        let n_internal = geometry.topology.n_internal_faces;
        let boundaries = make_boundaries(&[[0.0; 3]; 6]);
        let settings = make_settings((1.0, 0.1, 0.7), PressureReference { cell: 0, value: 0.0 });
        let problem = NsDiscreteProblem::build(&geometry, &boundaries, settings.clone())
            .expect("valid SIMPLE problem");

        prop_assert!(problem.compute_gradient(&vec![0.0; n_cells - 1]).is_err());
        let gradient = problem
            .compute_gradient(&vec![0.0; n_cells])
            .expect("matching gradient length");
        let fields = FlowFields::zeros(n_cells);
        prop_assert!(
            problem
                .compute_rhie_chow_flux(&fields, &gradient, &vec![0.0; n_cells - 1])
                .is_err()
        );
        let wrong_gradient = CellGradient {
            x: vec![0.0; n_cells - 1],
            y: vec![0.0; n_cells],
            z: vec![0.0; n_cells],
        };
        prop_assert!(
            problem
                .compute_rhie_chow_flux(&fields, &wrong_gradient, &vec![0.0; n_cells])
                .is_err()
        );
        prop_assert!(
            problem
                .assemble_pressure_correction(
                    &vec![0.0; n_internal + 1],
                    &vec![0.0; n_internal],
                )
                .is_err()
        );
        prop_assert!(
            problem
                .assemble_pressure_correction(
                    &vec![0.0; n_internal],
                    &vec![0.0; n_internal + 1],
                )
                .is_err()
        );
        prop_assert!(
            problem
                .assemble_momentum(&fields, &vec![0.0; n_internal + 1])
                .is_err()
        );
        prop_assert!(
            problem
                .assemble_momentum(&FlowFields::zeros(n_cells - 1), &vec![0.0; n_internal])
                .is_err()
        );

        let mut bad_reference = settings.clone();
        bad_reference.pressure_reference = Some(PressureReference {
            cell: n_cells,
            value: 0.0,
        });
        prop_assert!(
            NsDiscreteProblem::build(&geometry, &boundaries, bad_reference).is_err()
        );
        let mut bad_density = settings;
        bad_density.density = 0.0;
        prop_assert!(
            NsDiscreteProblem::build(&geometry, &boundaries, bad_density).is_err()
        );
    }
}
