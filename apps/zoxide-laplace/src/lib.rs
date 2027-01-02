//! End-to-end zoxide Laplace runner library.

use std::path::{Path, PathBuf};

use discretization_fvm::FvmDiscretization;
use solver::binding::resolve_problem;
use solver::case_config::parse_case_config_file;
use solver::context::{Field, SolverContext};
use solver::mesh::{MeshGeometryBuilder, MeshTopologyValidator};
use solver::steady::{SteadyLinearSolve, SteadySolution};

pub mod vtk;

/// Summary of one end-to-end Laplace run.
#[derive(Debug, Clone, PartialEq)]
pub struct RunReport {
    pub n_cells: usize,
    pub iterations: usize,
    pub residual_norm: f64,
    pub residual_history: Vec<f64>,
    pub converged: bool,
    pub field_name: String,
    pub vtk_path: PathBuf,
}

error_macros::define_message_error! {
    /// Structured end-to-end runner error.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct LaplacianRunError;
    fn new;
}

/// Run the full laplace3d pipeline: case config -> mesh -> validation -> binding -> FVM -> solve -> VTK.
pub fn run_laplace_case(case_path: impl AsRef<Path>) -> Result<RunReport, LaplacianRunError> {
    run_case(case_path, pde_dsl::laplace3d())
}

/// Run the full pipeline for a given physics package model:
/// case config -> mesh -> validation -> binding -> FVM -> linear solve -> VTK.
pub fn run_case(
    case_path: impl AsRef<Path>,
    model: pde_model::PdeModel,
) -> Result<RunReport, LaplacianRunError> {
    let config = parse_case_config_file(&case_path)
        .map_err(|err| LaplacianRunError::new(format!("case config: {}", err.message())))?;
    let mesh = mesh_toml::read_mesh_toml_file(&config.mesh.path).map_err(|err| {
        LaplacianRunError::new(format!("mesh file {}: {err}", config.mesh.path.display()))
    })?;
    let topology = MeshTopologyValidator::validate(mesh)
        .map_err(|err| LaplacianRunError::new(format!("mesh topology: {}", err.message())))?;
    let geometry = MeshGeometryBuilder::build(topology)
        .map_err(|err| LaplacianRunError::new(format!("mesh geometry: {}", err.message())))?;

    let resolved = resolve_problem(model, config, geometry)
        .map_err(|err| LaplacianRunError::new(format!("binding: {}", err.message())))?;
    let vtk_path = resolved.config.output.vtk.clone();
    let problem = FvmDiscretization
        .discretize(&resolved)
        .map_err(|err| LaplacianRunError::new(format!("discretization: {}", err.message())))?;

    let field_id = problem.field_id;
    let field_name = problem.field_name.clone();
    let n_cells = problem.n_cells;
    let geometry = resolved.geometry;

    let mut context = SolverContext::new(geometry);
    context
        .set_field(Field {
            id: field_id,
            name: field_name.clone(),
            values: vec![0.0; n_cells],
        })
        .expect("discretized field length matches context cell count");
    context
        .set_linear_system(problem.matrix, problem.rhs, problem.solver)
        .expect("discretized linear system matches context cell count");

    let method_name = match resolved.config.solver.method {
        solver::case_config::SolverMethod::Pcg => "pcg",
        solver::case_config::SolverMethod::Bicgstab => "bicgstab",
    };
    let solution = {
        let view = context
            .linear_problem()
            .map_err(|err| LaplacianRunError::new(format!("solve: {}", err.message())))?;
        SteadyLinearSolve
            .solve(&view)
            .map_err(|err| LaplacianRunError::new(format!("solve: {}", err.message())))?
    };
    if !solution.converged {
        return Err(LaplacianRunError::new(format!(
            "linear solver {method_name} did not converge after {} iterations (residual {:.3e})",
            solution.iterations, solution.residual_norm
        )));
    }
    let SteadySolution {
        values,
        iterations,
        residual_norm,
        residual_history,
        converged,
    } = solution;
    context
        .field_mut(field_id)
        .expect("installed field must exist")
        .values = values;
    let field = context.field(field_id).expect("installed field must exist");
    vtk::write_cell_scalar_vtk(
        &vtk_path,
        &context.geometry.cell_centers,
        &field.name,
        &field.values,
    )
    .map_err(|err| LaplacianRunError::new(format!("vtk output {}: {err}", vtk_path.display())))?;

    Ok(RunReport {
        n_cells,
        iterations,
        residual_norm,
        residual_history,
        converged,
        field_name,
        vtk_path,
    })
}

/// Shared command-line entry point for zoxide runner binaries.
pub fn run_cli(
    program: &str,
    mut run: impl FnMut(&Path) -> Result<RunReport, LaplacianRunError>,
) -> std::process::ExitCode {
    let mut args = std::env::args_os().skip(1);
    let Some(case_arg) = args.next() else {
        eprintln!("usage: {program} <case.toml>");
        return std::process::ExitCode::FAILURE;
    };
    if args.next().is_some() {
        eprintln!("usage: {program} <case.toml>");
        return std::process::ExitCode::FAILURE;
    }
    let case_path = PathBuf::from(case_arg);
    match run(&case_path) {
        Ok(report) => {
            print_report(&report);
            std::process::ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("error: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

/// Print a deterministic residual/iteration log for a completed run.
pub fn print_report(report: &RunReport) {
    println!("cells: {}", report.n_cells);
    println!("field: {}", report.field_name);
    println!("iterations: {}", report.iterations);
    println!("converged: {}", report.converged);
    println!("residual_norm: {:.6e}", report.residual_norm);
    for (index, residual) in report.residual_history.iter().enumerate() {
        println!("residual[{index}] = {:.6e}", residual);
    }
    println!("vtk: {}", report.vtk_path.display());
}
