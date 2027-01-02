//! Property-based tests for the S10 SIMPLE operators.

use std::collections::BTreeMap;

use discretization_fvm::{
    CellGradient, FlowFields, FlowPatchBoundary, NsDiscreteProblem, PressureReference,
    SimpleSettings, SimpleSolve,
};
use proptest::prelude::*;
use solver::mesh::{norm3, subtract3, ValidatedGeometry};
use test_support::prop_support::{
    close, positive_factor, scatter_diffusion, scatter_upwind, small_f64, split_upwind,
    upwind_flux, PATCH_NAMES,
};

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

fn velocity3() -> impl Strategy<Value = [f64; 3]> {
    (-8i64..=8, -8i64..=8, -8i64..=8)
        .prop_map(|(x, y, z)| [x as f64 / 8.0, y as f64 / 8.0, z as f64 / 8.0])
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
    let mut settings = test_support::simple_settings();
    settings.density = density;
    settings.viscosity = viscosity;
    settings.velocity_relaxation = velocity_relaxation;
    settings.pressure_reference = Some(pressure_reference);
    settings
}
fn face_weight(geometry: &ValidatedGeometry, face: usize) -> f64 {
    let data = test_support::internal_face_geometry(geometry, face);
    let face_center = geometry.face_centers[face];
    let owner_to_face = norm3(subtract3(face_center, geometry.cell_centers[data.owner]));
    let face_to_neighbour = norm3(subtract3(
        geometry.cell_centers[data.neighbour],
        face_center,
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
    let n_internal = geometry.topology.n_internal_faces;
    let mut face_d = vec![0.0; n_internal];
    let mut face_g = vec![0.0; n_internal];
    let mut internal_flux = vec![0.0; n_internal];
    for face in 0..n_internal {
        let data = test_support::internal_face_geometry(geometry, face);
        let weight = face_weight(geometry, face);
        let other = 1.0 - weight;
        let d_face = weight * d_momentum[data.owner] + other * d_momentum[data.neighbour];
        let g = density * d_face * data.area / data.distance;
        face_d[face] = d_face;
        face_g[face] = g;
        let avg = |values: &[f64]| weight * values[data.owner] + other * values[data.neighbour];
        let conv = density
            * (avg(&fields.velocity[0]) * data.area_vector[0]
                + avg(&fields.velocity[1]) * data.area_vector[1]
                + avg(&fields.velocity[2]) * data.area_vector[2]);
        let pressure_term = g * (fields.pressure[data.neighbour] - fields.pressure[data.owner]);
        let gradient_term = density
            * d_face
            * (avg(&gradient.x) * data.area_vector[0]
                + avg(&gradient.y) * data.area_vector[1]
                + avg(&gradient.z) * data.area_vector[2]);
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

fn for_each_boundary_velocity(
    geometry: &ValidatedGeometry,
    boundaries: &BTreeMap<String, FlowPatchBoundary>,
    mut visit: impl FnMut([f64; 3], test_support::BoundaryFaceGeometry),
) {
    let mesh = &geometry.topology.mesh;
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
            visit(
                velocity,
                test_support::boundary_face_geometry(geometry, face),
            );
        }
    }
}

fn reference_continuity(
    geometry: &ValidatedGeometry,
    boundaries: &BTreeMap<String, FlowPatchBoundary>,
    density: f64,
    internal_flux: &[f64],
) -> Vec<f64> {
    let n_cells = geometry.topology.n_cells;
    let mut continuity = vec![0.0; n_cells];
    for (face, &flux) in internal_flux.iter().enumerate() {
        let data = test_support::internal_face_geometry(geometry, face);
        continuity[data.owner] += flux;
        continuity[data.neighbour] -= flux;
    }
    for_each_boundary_velocity(geometry, boundaries, |velocity, data| {
        continuity[data.owner] += density * upwind_dot(velocity, data.area_vector);
    });
    continuity
}

fn upwind_dot(velocity: [f64; 3], area: [f64; 3]) -> f64 {
    velocity[0] * area[0] + velocity[1] * area[1] + velocity[2] * area[2]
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
    let n_cells = geometry.topology.n_cells;
    let mut dense = vec![vec![0.0; n_cells]; n_cells];
    let mut rhs_x = vec![0.0; n_cells];
    let mut rhs_y = vec![0.0; n_cells];
    let mut rhs_z = vec![0.0; n_cells];

    for (face, &flux) in mass_flux.iter().enumerate() {
        let data = test_support::internal_face_geometry(geometry, face);
        let g = settings.viscosity * data.area / data.distance;
        scatter_diffusion(&mut dense, data.owner, data.neighbour, g);
        let (positive, negative) = split_upwind(flux);
        scatter_upwind(&mut dense, data.owner, data.neighbour, positive, negative);
    }

    for_each_boundary_velocity(geometry, boundaries, |velocity, data| {
        let g = settings.viscosity * data.area / data.distance;
        let (scaled_positive, scaled_negative) = upwind_flux(velocity, data.area_vector);
        let positive = settings.density * scaled_positive;
        let negative = settings.density * scaled_negative;
        dense[data.owner][data.owner] += g + positive;
        rhs_x[data.owner] += (g - negative) * velocity[0];
        rhs_y[data.owner] += (g - negative) * velocity[1];
        rhs_z[data.owner] += (g - negative) * velocity[2];
    });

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

struct SimpleFixture {
    geometry: ValidatedGeometry,
    boundaries: BTreeMap<String, FlowPatchBoundary>,
    settings: SimpleSettings,
    problem: NsDiscreteProblem,
}

fn make_fixture(
    cells: [u32; 3],
    patch_velocities: &[[f64; 3]],
    params: Params,
    pressure_reference: PressureReference,
) -> SimpleFixture {
    let geometry = test_support::box_geometry(cells);
    let boundaries = make_boundaries(patch_velocities);
    let settings = make_settings(params, pressure_reference);
    let problem = NsDiscreteProblem::build(&geometry, &boundaries, settings.clone())
        .expect("valid SIMPLE problem");
    SimpleFixture {
        geometry,
        boundaries,
        settings,
        problem,
    }
}

fn fields_with_velocity(
    geometry: &ValidatedGeometry,
    velocity: [f64; 3],
    pressure: Vec<f64>,
) -> FlowFields {
    let n = geometry.topology.n_cells;
    FlowFields {
        velocity: [
            vec![velocity[0]; n],
            vec![velocity[1]; n],
            vec![velocity[2]; n],
        ],
        pressure,
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn rhie_chow_flux_matches_reference_oracle(case in rhie_case()) {
        let (patch_velocities, cells, fields8, gradient8, d_raw, params) = case;
        let fixture = make_fixture(
            cells,
            &patch_velocities,
            params,
            PressureReference { cell: 0, value: 0.0 },
        );
        let n_cells = fixture.geometry.topology.n_cells;
        let fields = fields_for(&fields8, n_cells);
        let gradient = gradient_for(&gradient8, n_cells);
        let d_momentum = d_raw[..n_cells].to_vec();
        let actual = fixture
            .problem
            .compute_rhie_chow_flux(&fields, &gradient, &d_momentum)
            .expect("valid shapes");
        let reference =
            reference_rhie_chow(&fixture.geometry, params.0, &fields, &gradient, &d_momentum);
        let n_internal = fixture.geometry.topology.n_internal_faces;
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
        let fixture = make_fixture(
            [2, 2, 2],
            &[velocity; 6],
            params,
            PressureReference { cell: 0, value: 0.0 },
        );
        let n_cells = fixture.geometry.topology.n_cells;
        let pressure = test_support::prop_support::linear_field_values(
            &fixture.geometry,
            linear_gradient,
            pressure_offset,
        );
        let fields = fields_with_velocity(&fixture.geometry, velocity, pressure);
        let gradient = fixture
            .problem
            .compute_gradient(&fields.pressure)
            .expect("matching field length");
        for cell in 0..n_cells {
            close(gradient.x[cell], linear_gradient[0], 1e-9, "linear gradient x")?;
            close(gradient.y[cell], linear_gradient[1], 1e-9, "linear gradient y")?;
            close(gradient.z[cell], linear_gradient[2], 1e-9, "linear gradient z")?;
        }
        let d_momentum = d_raw[..n_cells].to_vec();
        let actual = fixture
            .problem
            .compute_rhie_chow_flux(&fields, &gradient, &d_momentum)
            .expect("valid shapes");
        for face in 0..fixture.geometry.topology.n_internal_faces {
            let area_vector = fixture.geometry.face_area_vectors[face];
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
        let reference_cell = reference_raw % test_support::box_geometry(cells).topology.n_cells;
        let fixture = make_fixture(
            cells,
            &patch_velocities,
            params,
            PressureReference {
                cell: reference_cell,
                value: 0.0,
            },
        );
        let n_cells = fixture.geometry.topology.n_cells;
        let n_internal = fixture.geometry.topology.n_internal_faces;
        let face_g = face_g_raw[..n_internal].to_vec();
        let internal_flux = flux_raw[..n_internal].to_vec();
        let actual = fixture
            .problem
            .assemble_pressure_correction(&face_g, &[], &internal_flux, &[])
            .expect("valid shapes");
        let reference = reference_pressure_correction(
            &fixture.geometry,
            &fixture.boundaries,
            fixture.settings.density,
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
        let fixture = make_fixture(
            cells,
            &patch_velocities,
            params,
            PressureReference { cell: 0, value: 0.0 },
        );
        let n_cells = fixture.geometry.topology.n_cells;
        let n_internal = fixture.geometry.topology.n_internal_faces;
        let fields = fields_for(&fields8, n_cells);
        let mass_flux = flux_raw[..n_internal].to_vec();
        let gradient = fixture
            .problem
            .compute_gradient(&fields.pressure)
            .expect("matching field length");
        let actual = fixture
            .problem
            .assemble_momentum(&fields, &mass_flux)
            .expect("valid shapes");
        let reference = reference_momentum(
            &fixture.geometry,
            &fixture.boundaries,
            &fixture.settings,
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
        let reference_cell = reference_raw % test_support::box_geometry(cells).topology.n_cells;
        let fixture = make_fixture(
            cells,
            &[velocity; 6],
            params,
            PressureReference {
                cell: reference_cell,
                value: reference_value,
            },
        );
        let n_cells = fixture.geometry.topology.n_cells;
        let initial = fields_with_velocity(
            &fixture.geometry,
            velocity,
            vec![initial_pressure; n_cells],
        );
        let solution = SimpleSolve
            .solve(&fixture.problem, &initial)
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
                    &[],
                    &vec![0.0; n_internal],
                    &[],
                )
                .is_err()
        );
        prop_assert!(
            problem
                .assemble_pressure_correction(
                    &vec![0.0; n_internal],
                    &[],
                    &vec![0.0; n_internal + 1],
                    &[],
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
