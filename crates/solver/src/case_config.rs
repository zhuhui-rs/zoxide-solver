//! CaseConfig.toml parsing, schema checks and path resolution.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use serde::Deserialize;

/// Current supported CaseConfig schema version.
pub const CASE_CONFIG_SCHEMA_VERSION: u32 = 1;

/// Parsed case configuration with paths resolved against the case directory.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseConfig {
    pub schema_version: u32,
    pub mesh: MeshConfig,
    pub boundaries: BTreeMap<String, BoundaryConfig>,
    pub solver: SolverConfig,
    pub output: OutputConfig,
    pub flow: Option<FlowConfig>,
}

/// Prescribed flow configuration for problems driven by a given velocity.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlowConfig {
    pub velocity: [f64; 3],
}

/// Mesh input configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshConfig {
    pub path: PathBuf,
}

/// One boundary condition declaration.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundaryConfig {
    pub field: String,
    pub kind: BoundaryKind,
    pub value: f64,
}

/// Supported scalar boundary condition kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BoundaryKind {
    Dirichlet,
    Neumann,
}

/// Linear solver configuration.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolverConfig {
    pub method: SolverMethod,
    pub tolerance: f64,
    pub max_iterations: usize,
}

/// Supported linear solver methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SolverMethod {
    Pcg,
    Bicgstab,
}

/// Output configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputConfig {
    pub vtk: PathBuf,
}

/// Structured CaseConfig parsing/validation error.
#[derive(Debug)]
pub struct CaseConfigError {
    message: String,
}

impl CaseConfigError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Human-readable diagnostic message.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for CaseConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for CaseConfigError {}

impl From<toml::de::Error> for CaseConfigError {
    fn from(error: toml::de::Error) -> Self {
        Self::new(error.to_string())
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCaseConfig {
    schema_version: u32,
    mesh: RawMeshConfig,
    boundaries: BTreeMap<String, BoundaryConfig>,
    solver: SolverConfig,
    output: RawOutputConfig,
    flow: Option<FlowConfig>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMeshConfig {
    path: PathBuf,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawOutputConfig {
    vtk: PathBuf,
}

impl CaseConfig {
    /// Render a deterministic human-readable dump of the resolved configuration.
    pub fn dump(&self) -> String {
        let mut output = String::new();
        output.push_str(&format!("schema_version = {}\n", self.schema_version));
        output.push_str(&format!("mesh.path = {}\n", self.mesh.path.display()));
        if let Some(flow) = &self.flow {
            output.push_str(&format!(
                "flow.velocity = [{:?}, {:?}, {:?}]\n",
                flow.velocity[0], flow.velocity[1], flow.velocity[2]
            ));
        }
        output.push_str("boundaries:\n");
        for (name, boundary) in &self.boundaries {
            output.push_str(&format!(
                "  {name}: field={} kind={} value={:?}\n",
                boundary.field,
                boundary_kind_name(boundary.kind),
                boundary.value
            ));
        }
        output.push_str(&format!(
            "solver.method = {}\n",
            solver_method_name(self.solver.method)
        ));
        output.push_str(&format!("solver.tolerance = {:?}\n", self.solver.tolerance));
        output.push_str(&format!(
            "solver.max_iterations = {}\n",
            self.solver.max_iterations
        ));
        output.push_str(&format!("output.vtk = {}\n", self.output.vtk.display()));
        output
    }
}

fn boundary_kind_name(kind: BoundaryKind) -> &'static str {
    match kind {
        BoundaryKind::Dirichlet => "dirichlet",
        BoundaryKind::Neumann => "neumann",
    }
}

fn solver_method_name(method: SolverMethod) -> &'static str {
    match method {
        SolverMethod::Pcg => "pcg",
        SolverMethod::Bicgstab => "bicgstab",
    }
}

/// Parse CaseConfig from TOML text; relative paths are resolved against `base_dir`.
pub fn parse_case_config_str(
    input: &str,
    base_dir: impl AsRef<Path>,
) -> Result<CaseConfig, CaseConfigError> {
    let raw: RawCaseConfig = toml::from_str(input)?;
    build_case_config(raw, base_dir.as_ref())
}

/// Parse CaseConfig from a TOML file; relative paths resolve against its directory.
pub fn parse_case_config_file(path: impl AsRef<Path>) -> Result<CaseConfig, CaseConfigError> {
    let path = path.as_ref();
    let contents = std::fs::read_to_string(path).map_err(|error| {
        CaseConfigError::new(format!(
            "failed to read case config {}: {error}",
            path.display()
        ))
    })?;
    let base_dir = path.parent().unwrap_or(Path::new("."));
    parse_case_config_str(&contents, base_dir)
}

fn build_case_config(raw: RawCaseConfig, base_dir: &Path) -> Result<CaseConfig, CaseConfigError> {
    if raw.schema_version != CASE_CONFIG_SCHEMA_VERSION {
        return Err(CaseConfigError::new(format!(
            "unsupported case config schema_version {}: expected {}",
            raw.schema_version, CASE_CONFIG_SCHEMA_VERSION
        )));
    }
    if raw.boundaries.is_empty() {
        return Err(CaseConfigError::new(
            "case config must define at least one boundary condition",
        ));
    }
    if !raw.solver.tolerance.is_finite() || raw.solver.tolerance <= 0.0 {
        return Err(CaseConfigError::new(format!(
            "invalid solver tolerance {}: must be a finite positive number",
            raw.solver.tolerance
        )));
    }
    if raw.solver.max_iterations == 0 {
        return Err(CaseConfigError::new(
            "invalid solver max_iterations: must be greater than 0",
        ));
    }
    for (name, boundary) in &raw.boundaries {
        if !boundary.value.is_finite() {
            return Err(CaseConfigError::new(format!(
                "invalid boundary `{name}` value {}: must be a finite constant",
                boundary.value
            )));
        }
    }
    if let Some(flow) = &raw.flow {
        if !flow.velocity.iter().all(|component| component.is_finite()) {
            return Err(CaseConfigError::new(format!(
                "invalid flow velocity {:?}: components must be finite",
                flow.velocity
            )));
        }
    }

    Ok(CaseConfig {
        schema_version: raw.schema_version,
        mesh: MeshConfig {
            path: base_dir.join(raw.mesh.path),
        },
        boundaries: raw.boundaries,
        solver: raw.solver,
        output: OutputConfig {
            vtk: base_dir.join(raw.output.vtk),
        },
        flow: raw.flow,
    })
}
