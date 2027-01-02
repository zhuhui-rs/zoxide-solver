//! Property-based tests for the FVM discretization assembly layer.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

use discretization_fvm::{DiscreteProblem, FvmDiscretization};
use pde_model::{BinaryOp, FieldId, OperatorId, PdeExpr, VectorId};
use proptest::prelude::*;
use solver::binding::{resolve_problem, ResolvedProblem};
use solver::case_config::{
    BoundaryConfig, BoundaryKind, CaseConfig, FlowConfig, MeshConfig, OutputConfig,
    RoleSolverConfig, SolverMethod, SCALAR_SOLVER_ROLE,
};
use solver::mesh::{norm3, subtract3};

const PATCH_NAMES: [&str; 6] = ["left", "right", "bottom", "top", "back", "front"];

fn small_f64() -> impl Strategy<Value = f64> {
    (-100i64..=100).prop_map(|value| value as f64 / 4.0)
}

fn vector3() -> impl Strategy<Value = [f64; 3]> {
    (small_f64(), small_f64(), small_f64()).prop_map(|(x, y, z)| [x, y, z])
}

fn positive_factor() -> impl Strategy<Value = f64> {
    (1i64..=8).prop_map(|value| value as f64 / 4.0)
}

fn cell_dims() -> impl Strategy<Value = [u32; 3]> {
    (1u32..=2, 1u32..=2, 1u32..=2).prop_map(|(x, y, z)| [x, y, z])
}

fn patch_kinds() -> impl Strategy<Value = Vec<bool>> {
    prop::collection::vec(any::<bool>(), PATCH_NAMES.len())
}

fn boundary_values() -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(small_f64(), PATCH_NAMES.len())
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

fn make_case(kinds: &[bool], values: &[f64], flow: Option<[f64; 3]>, field: &str) -> CaseConfig {
    let mut boundaries = BTreeMap::new();
    for (index, name) in PATCH_NAMES.iter().enumerate() {
        let mut boundary_values = BTreeMap::new();
        boundary_values.insert(field.to_owned(), values[index]);
        boundaries.insert(
            (*name).to_owned(),
            BoundaryConfig {
                kind: if kinds[index] {
                    BoundaryKind::Dirichlet
                } else {
                    BoundaryKind::Neumann
                },
                values: boundary_values,
            },
        );
    }
    let mut solver = BTreeMap::new();
    solver.insert(
        SCALAR_SOLVER_ROLE.to_owned(),
        RoleSolverConfig {
            method: SolverMethod::Pcg,
            tolerance: 1e-12,
            max_iterations: 1000,
            relaxation: 1.0,
        },
    );
    CaseConfig {
        schema_version: 2,
        mesh: MeshConfig {
            path: PathBuf::from("mesh.toml"),
        },
        materials: None,
        initial: BTreeMap::new(),
        boundaries,
        solver,
        convergence: None,
        pressure_reference: None,
        output: OutputConfig {
            vtk: PathBuf::from("out.vtk"),
        },
        flow: flow.map(|velocity| FlowConfig { velocity }),
    }
}

fn laplacian(field: FieldId) -> PdeExpr {
    PdeExpr::Call(OperatorId::Laplacian, vec![PdeExpr::FieldRef(field)])
}

/// `div(T, U) - outer * (inner * laplacian(T)) - 0`.
fn nested_advection_residual(outer: f64, inner: f64) -> PdeExpr {
    let div = PdeExpr::Call(
        OperatorId::Div,
        vec![
            PdeExpr::FieldRef(FieldId::new(0)),
            PdeExpr::VectorRef(VectorId::new(0)),
        ],
    );
    let inner_diffusion = PdeExpr::Binary(
        BinaryOp::Mul,
        Box::new(PdeExpr::Const(inner)),
        Box::new(laplacian(FieldId::new(0))),
    );
    let outer_diffusion = PdeExpr::Binary(
        BinaryOp::Mul,
        Box::new(PdeExpr::Const(outer)),
        Box::new(inner_diffusion),
    );
    PdeExpr::Binary(
        BinaryOp::Sub,
        Box::new(PdeExpr::Binary(
            BinaryOp::Sub,
            Box::new(div),
            Box::new(outer_diffusion),
        )),
        Box::new(PdeExpr::Const(0.0)),
    )
}

fn reference_assembly(resolved: &ResolvedProblem, gamma: f64) -> (Vec<Vec<f64>>, Vec<f64>) {
    let geometry = &resolved.geometry;
    let mesh = &geometry.topology.mesh;
    let n_cells = geometry.topology.n_cells;
    let n_internal = geometry.topology.n_internal_faces;
    let flow = resolved.config.flow.map(|config| config.velocity);
    let mut dense = vec![vec![0.0; n_cells]; n_cells];
    let mut rhs = vec![0.0; n_cells];

    for face in 0..n_internal {
        let owner = mesh.owner[face] as usize;
        let neighbour = mesh.neighbour[face] as usize;
        let area_vector = geometry.face_area_vectors[face];
        let area = norm3(area_vector);
        let distance = norm3(subtract3(
            geometry.cell_centers[neighbour],
            geometry.cell_centers[owner],
        ));
        let conductance = area / distance * gamma;
        dense[owner][owner] += conductance;
        dense[neighbour][neighbour] += conductance;
        dense[owner][neighbour] -= conductance;
        dense[neighbour][owner] -= conductance;

        if let Some(velocity) = flow {
            let flux = velocity[0] * area_vector[0]
                + velocity[1] * area_vector[1]
                + velocity[2] * area_vector[2];
            let (positive, negative) = if flux > 0.0 { (flux, 0.0) } else { (0.0, flux) };
            dense[owner][owner] += positive;
            dense[owner][neighbour] += negative;
            dense[neighbour][owner] -= positive;
            dense[neighbour][neighbour] -= negative;
        }
    }

    for patch in &mesh.boundaries {
        let start = patch.start_face as usize;
        let end = start + patch.n_faces as usize;
        let binding = resolved
            .region_bindings
            .iter()
            .find(|binding| binding.region == patch.name)
            .expect("resolved problem binds every patch");
        for face in start..end {
            let owner = mesh.owner[face] as usize;
            let area_vector = geometry.face_area_vectors[face];
            let area = norm3(area_vector);
            match binding.kind {
                BoundaryKind::Dirichlet => {
                    let distance = norm3(subtract3(
                        geometry.face_centers[face],
                        geometry.cell_centers[owner],
                    ));
                    let conductance = area / distance * gamma;
                    dense[owner][owner] += conductance;
                    rhs[owner] += conductance * binding.value;
                }
                BoundaryKind::Neumann => {
                    rhs[owner] -= area * binding.value;
                }
                _ => unreachable!("test boundaries use primitive kinds"),
            }
            if let Some(velocity) = flow {
                let flux = velocity[0] * area_vector[0]
                    + velocity[1] * area_vector[1]
                    + velocity[2] * area_vector[2];
                let (positive, negative) = if flux > 0.0 { (flux, 0.0) } else { (0.0, flux) };
                match binding.kind {
                    BoundaryKind::Dirichlet => {
                        dense[owner][owner] += positive;
                        rhs[owner] -= negative * binding.value;
                    }
                    BoundaryKind::Neumann => {
                        dense[owner][owner] += positive + negative;
                    }
                    _ => unreachable!("test boundaries use primitive kinds"),
                }
            }
        }
    }
    (dense, rhs)
}

fn check_boundary_groups(
    resolved: &ResolvedProblem,
    problem: &DiscreteProblem,
) -> Result<(), TestCaseError> {
    let geometry = &resolved.geometry;
    let mesh = &geometry.topology.mesh;
    let n_internal = geometry.topology.n_internal_faces;
    let mut seen_faces = vec![0usize; mesh.owner.len()];

    for colored in &problem.boundary_groups {
        let group = &colored.group;
        let len = group.face_ids.len();
        prop_assert!(len > 0);
        prop_assert_eq!(colored.colors.len(), len);
        prop_assert_eq!(group.owner_cells.len(), len);
        prop_assert_eq!(group.values.len(), len);
        prop_assert_eq!(group.coefficients.len(), len);
        let mut owner_counts: HashMap<usize, usize> = HashMap::new();
        for &owner in &group.owner_cells {
            *owner_counts.entry(owner).or_insert(0) += 1;
        }
        let expected_color_count = owner_counts.values().copied().max().unwrap_or(0);
        prop_assert_eq!(colored.color_count, expected_color_count);
        let mut color_owners = HashSet::new();
        for index in 0..len {
            let face = group.face_ids[index];
            prop_assert!(face >= n_internal && face < mesh.owner.len());
            prop_assert_eq!(mesh.owner[face] as usize, group.owner_cells[index]);
            prop_assert_eq!(seen_faces[face], 0);
            seen_faces[face] += 1;
            let patch = mesh
                .boundaries
                .iter()
                .find(|patch| {
                    let start = patch.start_face as usize;
                    face >= start && face < start + patch.n_faces as usize
                })
                .expect("boundary face belongs to a patch");
            let binding = resolved
                .region_bindings
                .iter()
                .find(|binding| binding.region == patch.name)
                .expect("resolved problem binds every patch");
            prop_assert_eq!(group.kind, binding.kind);
            prop_assert_eq!(group.values[index], binding.value);
            prop_assert!(group.coefficients[index].is_finite());
            prop_assert!(group.coefficients[index] > 0.0);
            let color = colored.colors[index];
            prop_assert!(color < colored.color_count);
            prop_assert!(color_owners.insert((color, group.owner_cells[index])));
        }
    }
    for (face, &count) in seen_faces.iter().enumerate() {
        if face < n_internal {
            prop_assert_eq!(count, 0);
        } else {
            prop_assert_eq!(count, 1);
        }
    }
    Ok(())
}

fn check_against_reference(
    resolved: &ResolvedProblem,
    problem: &DiscreteProblem,
    gamma: f64,
    field_name: &str,
) -> Result<(), TestCaseError> {
    let geometry = &resolved.geometry;
    let n_cells = geometry.topology.n_cells;
    let pattern = problem.matrix.pattern();
    prop_assert_eq!(problem.n_cells, n_cells);
    prop_assert_eq!(problem.field_id, FieldId::new(0));
    prop_assert_eq!(&problem.field_name, field_name);
    let expected_solver = resolved
        .config
        .role_solver(SCALAR_SOLVER_ROLE)
        .expect("test case defines the scalar solver role")
        .linear_config();
    prop_assert_eq!(&problem.solver, &expected_solver);
    prop_assert_eq!(pattern.n_rows(), n_cells);
    prop_assert_eq!(
        pattern.nnz(),
        n_cells + 2 * geometry.topology.n_internal_faces
    );
    prop_assert_eq!(problem.matrix.values().len(), pattern.nnz());
    prop_assert_eq!(problem.rhs.len(), n_cells);
    prop_assert!(problem
        .matrix
        .values()
        .iter()
        .all(|value| value.is_finite()));
    prop_assert!(problem.rhs.iter().all(|value| value.is_finite()));
    let (dense, expected_rhs) = reference_assembly(resolved, gamma);
    for (row, expected_row) in dense.iter().enumerate() {
        for (col, &expected_value) in expected_row.iter().enumerate() {
            let actual = problem.matrix.get(row, col).unwrap_or(0.0);
            close(actual, expected_value, 1e-10, "assembled matrix entry")?;
        }
    }
    for (&actual, &expected) in problem.rhs.iter().zip(&expected_rhs) {
        close(actual, expected, 1e-10, "assembled rhs")?;
    }
    check_boundary_groups(resolved, problem)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn laplace_assembly_matches_reference_oracle(
        cells in cell_dims(),
        kinds in patch_kinds(),
        values in boundary_values(),
    ) {
        let geometry = test_support::box_geometry(cells);
        let config = make_case(&kinds, &values, None, "U");
        let resolved = resolve_problem(test_support::laplace_model(), config, geometry)
            .expect("standard laplace binding must resolve");
        let problem = FvmDiscretization
            .discretize(&resolved)
            .expect("laplace problem must discretize");
        check_against_reference(&resolved, &problem, 1.0, "U")?;
    }

    #[test]
    fn advection_diffusion_assembly_matches_reference_oracle(
        kinds in patch_kinds(),
        values in boundary_values(),
        outer in positive_factor(),
        inner in positive_factor(),
        velocity in vector3(),
        cells in cell_dims(),
    ) {
        let geometry = test_support::box_geometry(cells);
        let mut model = test_support::advection_model();
        model.equations[0].residual = nested_advection_residual(outer, inner);
        let config = make_case(&kinds, &values, Some(velocity), "T");
        let resolved = resolve_problem(model, config, geometry)
            .expect("advection binding must resolve");
        let problem = FvmDiscretization
            .discretize(&resolved)
            .expect("advection-diffusion problem must discretize");
        check_against_reference(&resolved, &problem, outer * inner, "T")?;
    }

    #[test]
    fn laplace_operator_is_m_matrix_and_preserves_constant_dirichlet(
        kinds in patch_kinds(),
        constant in small_f64(),
        cells in cell_dims(),
    ) {
        let values: Vec<f64> = kinds
            .iter()
            .map(|&is_dirichlet| if is_dirichlet { constant } else { 0.0 })
            .collect();
        let geometry = test_support::box_geometry(cells);
        let config = make_case(&kinds, &values, None, "U");
        let resolved = resolve_problem(test_support::laplace_model(), config, geometry)
            .expect("laplace binding must resolve");
        let problem = FvmDiscretization
            .discretize(&resolved)
            .expect("laplace problem must discretize");
        let n_cells = problem.n_cells;
        let mut dirichlet_coefficients = vec![0.0; n_cells];
        for colored in &problem.boundary_groups {
            if colored.group.kind == BoundaryKind::Dirichlet {
                for (&owner, &coefficient) in colored
                    .group
                    .owner_cells
                    .iter()
                    .zip(&colored.group.coefficients)
                {
                    dirichlet_coefficients[owner] += coefficient;
                }
            }
        }
        let pattern = problem.matrix.pattern();
        let values_slice = problem.matrix.values();
        for (row, offsets) in pattern.row_offsets().windows(2).enumerate() {
            let start = offsets[0];
            let end = offsets[1];
            let row_values = &values_slice[start..end];
            let row_sum: f64 = row_values.iter().sum();
            close(
                row_sum,
                dirichlet_coefficients[row],
                1e-10,
                "diffusion row sum equals Dirichlet coefficient",
            )?;
            close(
                problem.rhs[row],
                constant * dirichlet_coefficients[row],
                1e-10,
                "constant Dirichlet exactness",
            )?;
            let diagonal = problem.matrix.get(row, row).expect("diagonal slot exists");
            prop_assert!(diagonal >= -1e-12);
            for (&col, &value) in pattern.col_indices()[start..end]
                .iter()
                .zip(row_values)
            {
                if col != row {
                    prop_assert!(value <= 1e-12);
                    let mirror = problem
                        .matrix
                        .get(col, row)
                        .expect("symmetric off-diagonal slot exists");
                    close(mirror, value, 1e-12, "diffusion matrix symmetry")?;
                }
            }
        }
    }

    #[test]
    fn nested_nonfinite_diffusion_coefficients_are_rejected(
        outer in prop_oneof![
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
            Just(1e308_f64),
        ],
        inner in prop_oneof![
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
            Just(2.0_f64),
        ],
        cells in cell_dims(),
    ) {
        let geometry = test_support::box_geometry(cells);
        let mut model = test_support::advection_model();
        model.equations[0].residual = nested_advection_residual(outer, inner);
        let kinds = vec![true; PATCH_NAMES.len()];
        let values = vec![0.0; PATCH_NAMES.len()];
        let config = make_case(&kinds, &values, Some([1.0, 0.0, 0.0]), "T");
        let resolved = resolve_problem(model, config, geometry)
            .expect("advection binding must resolve");
        let err = FvmDiscretization
            .discretize(&resolved)
            .expect_err("non-finite diffusion coefficient must be rejected");
        prop_assert!(
            err.message().to_ascii_lowercase().contains("finite"),
            "unexpected error: {}",
            err.message()
        );
    }
}
