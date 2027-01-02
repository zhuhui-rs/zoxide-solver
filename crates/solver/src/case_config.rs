//! CaseConfig.toml parsing, schema checks and path resolution.
//!
//! Schema version 2 uses a hard switch (Grill Q4): v1 case files are rejected
//! with an explicit version error. v2 adds materials (density/viscosity),
//! per-equation-role solver configuration with relaxation factors, convergence
//! criteria, constant initial fields, explicit pressure reference, and
//! physical composite boundary kinds with per-component value entries.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;

/// Current supported CaseConfig schema version.
pub const CASE_CONFIG_SCHEMA_VERSION: u32 = 2;

/// Solver role used by scalar physics packages (Laplace / advection-diffusion).
pub const SCALAR_SOLVER_ROLE: &str = "scalar";

/// Parsed case configuration with paths resolved against the case directory.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseConfig {
    pub schema_version: u32,
    pub mesh: MeshConfig,
    /// Material properties for flow physics; required by the NS package.
    pub materials: Option<MaterialsConfig>,
    /// Constant initial field values keyed by field name.
    pub initial: BTreeMap<String, f64>,
    /// Per-region physical or scalar boundary condition declarations.
    pub boundaries: BTreeMap<String, BoundaryConfig>,
    /// Per-equation-role linear solver and relaxation configuration.
    pub solver: BTreeMap<String, RoleSolverConfig>,
    /// SIMPLE outer-loop convergence criteria.
    pub convergence: Option<ConvergenceConfig>,
    /// Optional reference cell/value for closed-domain pressure.
    pub pressure_reference: Option<PressureReferenceConfig>,
    pub output: OutputConfig,
    pub flow: Option<FlowConfig>,
}

impl CaseConfig {
    /// Look up solver configuration by equation role (for example `scalar`,
    /// `momentum`, `pressure_correction`).
    pub fn role_solver(&self, role: &str) -> Option<&RoleSolverConfig> {
        self.solver.get(role)
    }
}

/// Material properties for incompressible flow.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialsConfig {
    pub density: f64,
    pub viscosity: f64,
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
///
/// `values` maps field/component names (for example `U`, or `Ux`/`Uy`/`Uz`/`P`)
/// to constant scalar values; the physics package interprets the keys according
/// to `kind`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundaryConfig {
    pub kind: BoundaryKind,
    pub values: BTreeMap<String, f64>,
}

/// Supported boundary condition kinds.
///
/// `Dirichlet`/`Neumann` are scalar primitive conditions; `Wall`,
/// `VelocityInlet`, `PressureOutlet` and `PressureInlet` are physical
/// composite kinds mapped to per-field primitive conditions by the physics
/// package (B1, Q11/Q16).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryKind {
    Dirichlet,
    Neumann,
    Wall,
    VelocityInlet,
    PressureOutlet,
    PressureInlet,
}

impl BoundaryKind {
    /// Canonical TOML name of this boundary kind.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dirichlet => "dirichlet",
            Self::Neumann => "neumann",
            Self::Wall => "wall",
            Self::VelocityInlet => "velocity_inlet",
            Self::PressureOutlet => "pressure_outlet",
            Self::PressureInlet => "pressure_inlet",
        }
    }
}

/// Linear solver configuration used by the steady linear solve stage.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolverConfig {
    pub method: SolverMethod,
    pub tolerance: f64,
    pub max_iterations: usize,
}

/// Per-role linear solver and relaxation configuration (Q10 V2).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoleSolverConfig {
    pub method: SolverMethod,
    pub tolerance: f64,
    pub max_iterations: usize,
    pub relaxation: f64,
}

impl RoleSolverConfig {
    /// Linear solver configuration without the relaxation factor.
    pub fn linear_config(&self) -> SolverConfig {
        SolverConfig {
            method: self.method,
            tolerance: self.tolerance,
            max_iterations: self.max_iterations,
        }
    }
}

/// Supported linear solver methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SolverMethod {
    Pcg,
    Bicgstab,
}

/// SIMPLE outer-loop convergence criteria (Q12 N2).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConvergenceConfig {
    pub momentum_tolerance: f64,
    pub continuity_tolerance: f64,
    pub continuity_absolute_tolerance: f64,
}

/// Explicit pressure reference for closed domains (Q7).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PressureReferenceConfig {
    pub cell: usize,
    pub value: f64,
}

/// Output configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputConfig {
    pub vtk: PathBuf,
}

error_macros::define_message_error! {
    /// Structured CaseConfig parsing/validation error.
    #[derive(Debug)]
    pub struct CaseConfigError;
    fn new;
}

impl From<toml::de::Error> for CaseConfigError {
    fn from(error: toml::de::Error) -> Self {
        Self::new(error.to_string())
    }
}

#[derive(Debug, Deserialize)]
struct VersionProbe {
    schema_version: u32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCaseConfig {
    schema_version: u32,
    mesh: RawMeshConfig,
    #[serde(default)]
    materials: Option<MaterialsConfig>,
    #[serde(default)]
    initial: BTreeMap<String, f64>,
    boundaries: BTreeMap<String, BoundaryConfig>,
    solver: BTreeMap<String, RoleSolverConfig>,
    #[serde(default)]
    convergence: Option<ConvergenceConfig>,
    #[serde(default)]
    pressure_reference: Option<PressureReferenceConfig>,
    output: RawOutputConfig,
    #[serde(default)]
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
        if let Some(materials) = &self.materials {
            output.push_str(&format!("materials.density = {:?}\n", materials.density));
            output.push_str(&format!(
                "materials.viscosity = {:?}\n",
                materials.viscosity
            ));
        }
        if let Some(flow) = &self.flow {
            output.push_str(&format!(
                "flow.velocity = [{:?}, {:?}, {:?}]\n",
                flow.velocity[0], flow.velocity[1], flow.velocity[2]
            ));
        }
        if !self.initial.is_empty() {
            output.push_str("initial:\n");
            for (name, value) in &self.initial {
                output.push_str(&format!("  {name} = {value:?}\n"));
            }
        }
        output.push_str("boundaries:\n");
        for (name, boundary) in &self.boundaries {
            let values: Vec<String> = boundary
                .values
                .iter()
                .map(|(field, value)| format!("{field}={value:?}"))
                .collect();
            output.push_str(&format!(
                "  {name}: kind={} values={{{}}}\n",
                boundary.kind.as_str(),
                values.join(", ")
            ));
        }
        output.push_str("solver:\n");
        for (role, config) in &self.solver {
            output.push_str(&format!(
                "  {role}: method={} tolerance={:?} max_iterations={} relaxation={:?}\n",
                solver_method_name(config.method),
                config.tolerance,
                config.max_iterations,
                config.relaxation
            ));
        }
        if let Some(convergence) = &self.convergence {
            output.push_str(&format!(
                "convergence.momentum_tolerance = {:?}\n",
                convergence.momentum_tolerance
            ));
            output.push_str(&format!(
                "convergence.continuity_tolerance = {:?}\n",
                convergence.continuity_tolerance
            ));
            output.push_str(&format!(
                "convergence.continuity_absolute_tolerance = {:?}\n",
                convergence.continuity_absolute_tolerance
            ));
        }
        if let Some(reference) = &self.pressure_reference {
            output.push_str(&format!("pressure_reference.cell = {}\n", reference.cell));
            output.push_str(&format!(
                "pressure_reference.value = {:?}\n",
                reference.value
            ));
        }
        output.push_str(&format!("output.vtk = {}\n", self.output.vtk.display()));
        output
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
    let version: VersionProbe = toml::from_str(input)?;
    if version.schema_version != CASE_CONFIG_SCHEMA_VERSION {
        let detail = if version.schema_version == 1 {
            "schema v1 is no longer supported (hard switch, Q4)"
        } else {
            "unsupported case config schema version"
        };
        return Err(CaseConfigError::new(format!(
            "{}: schema_version {}, expected {}",
            detail, version.schema_version, CASE_CONFIG_SCHEMA_VERSION
        )));
    }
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
    if raw.boundaries.is_empty() {
        return Err(CaseConfigError::new(
            "case config must define at least one boundary condition",
        ));
    }
    if raw.solver.is_empty() {
        return Err(CaseConfigError::new(
            "case config must define at least one [solver.<role>] section",
        ));
    }
    if let Some(materials) = &raw.materials {
        if !materials.density.is_finite() || materials.density <= 0.0 {
            return Err(CaseConfigError::new(format!(
                "invalid materials density {}: must be finite and positive",
                materials.density
            )));
        }
        if !materials.viscosity.is_finite() || materials.viscosity <= 0.0 {
            return Err(CaseConfigError::new(format!(
                "invalid materials viscosity {}: must be finite and positive",
                materials.viscosity
            )));
        }
    }
    for (name, value) in &raw.initial {
        if name.is_empty() {
            return Err(CaseConfigError::new("initial field name must not be empty"));
        }
        if !value.is_finite() {
            return Err(CaseConfigError::new(format!(
                "invalid initial value for `{name}` {value}: must be a finite constant"
            )));
        }
    }
    for (name, boundary) in &raw.boundaries {
        if boundary.values.is_empty() {
            return Err(CaseConfigError::new(format!(
                "boundary `{name}` values must contain at least one field/component entry"
            )));
        }
        for (field, value) in &boundary.values {
            if !value.is_finite() {
                return Err(CaseConfigError::new(format!(
                    "invalid boundary `{name}` value for `{field}` {value}: must be a finite constant"
                )));
            }
        }
    }
    for (role, config) in &raw.solver {
        if role.is_empty() {
            return Err(CaseConfigError::new("solver role name must not be empty"));
        }
        if !config.tolerance.is_finite() || config.tolerance <= 0.0 {
            return Err(CaseConfigError::new(format!(
                "invalid solver.{role} tolerance {}: must be finite and positive",
                config.tolerance
            )));
        }
        if config.max_iterations == 0 {
            return Err(CaseConfigError::new(format!(
                "invalid solver.{role} max_iterations 0: must be greater than 0"
            )));
        }
        if !config.relaxation.is_finite() || config.relaxation <= 0.0 || config.relaxation > 1.0 {
            return Err(CaseConfigError::new(format!(
                "invalid solver.{role} relaxation {}: must be finite in (0, 1]",
                config.relaxation
            )));
        }
    }
    if let Some(convergence) = &raw.convergence {
        if !convergence.momentum_tolerance.is_finite() || convergence.momentum_tolerance <= 0.0 {
            return Err(CaseConfigError::new(format!(
                "invalid convergence momentum_tolerance {}: must be finite and positive",
                convergence.momentum_tolerance
            )));
        }
        if !convergence.continuity_tolerance.is_finite() || convergence.continuity_tolerance <= 0.0
        {
            return Err(CaseConfigError::new(format!(
                "invalid convergence continuity_tolerance {}: must be finite and positive",
                convergence.continuity_tolerance
            )));
        }
        if !convergence.continuity_absolute_tolerance.is_finite()
            || convergence.continuity_absolute_tolerance < 0.0
        {
            return Err(CaseConfigError::new(format!(
                "invalid convergence continuity_absolute_tolerance {}: must be finite and non-negative",
                convergence.continuity_absolute_tolerance
            )));
        }
    }
    if let Some(reference) = &raw.pressure_reference {
        if !reference.value.is_finite() {
            return Err(CaseConfigError::new(format!(
                "invalid pressure reference value {}: must be finite",
                reference.value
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
        materials: raw.materials,
        initial: raw.initial,
        boundaries: raw.boundaries,
        solver: raw.solver,
        convergence: raw.convergence,
        pressure_reference: raw.pressure_reference,
        output: OutputConfig {
            vtk: base_dir.join(raw.output.vtk),
        },
        flow: raw.flow,
    })
}
