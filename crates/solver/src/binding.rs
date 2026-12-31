//! Binding between PDE model fields, CaseConfig boundary conditions and mesh regions.

use std::collections::{HashMap, HashSet};
use std::fmt;

use pde_model::{FieldId, PdeModel};

use crate::case_config::{BoundaryKind, CaseConfig};
use crate::mesh::ValidatedGeometry;

/// How a mesh boundary region obtained its boundary condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionMatch {
    /// Matched by an explicitly named boundary table.
    Named,
    /// Matched by the reserved `other` catch-all table.
    Other,
}

/// Boundary condition resolved for one mesh boundary region.
#[derive(Debug, Clone, PartialEq)]
pub struct RegionBinding {
    pub region: String,
    pub field: FieldId,
    pub field_name: String,
    pub kind: BoundaryKind,
    pub value: f64,
    pub matched_by: RegionMatch,
}

/// Fully resolved problem ready for discretization.
#[derive(Debug)]
pub struct ResolvedProblem {
    pub model: PdeModel,
    pub config: CaseConfig,
    pub geometry: ValidatedGeometry,
    pub region_bindings: Vec<RegionBinding>,
}

/// Structured error produced while binding boundaries and model fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingError {
    message: String,
}

impl BindingError {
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

impl fmt::Display for BindingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for BindingError {}

/// Bind CaseConfig boundaries to mesh boundary regions and model field ids.
pub fn resolve_problem(
    model: PdeModel,
    config: CaseConfig,
    geometry: ValidatedGeometry,
) -> Result<ResolvedProblem, BindingError> {
    let field_ids: HashMap<&str, FieldId> = model
        .fields
        .iter()
        .map(|field| (field.name.as_str(), field.id))
        .collect();

    for (name, boundary) in &config.boundaries {
        if !field_ids.contains_key(boundary.field.as_str()) {
            return Err(BindingError::new(format!(
                "boundary `{name}` references undeclared field `{}`",
                boundary.field
            )));
        }
    }

    let mesh_regions: HashSet<&str> = geometry
        .topology
        .mesh
        .boundaries
        .iter()
        .map(|patch| patch.name.as_str())
        .collect();
    for name in config.boundaries.keys() {
        if name != "other" && !mesh_regions.contains(name.as_str()) {
            return Err(BindingError::new(format!(
                "unknown mesh boundary region `{name}` in boundary conditions"
            )));
        }
    }

    let mut region_bindings = Vec::with_capacity(geometry.topology.mesh.boundaries.len());
    for patch in &geometry.topology.mesh.boundaries {
        let (boundary, matched_by) = if let Some(boundary) = config.boundaries.get(&patch.name) {
            (boundary, RegionMatch::Named)
        } else if let Some(boundary) = config.boundaries.get("other") {
            (boundary, RegionMatch::Other)
        } else {
            return Err(BindingError::new(format!(
                "missing boundary condition for mesh boundary region `{}`",
                patch.name
            )));
        };
        let field = field_ids[boundary.field.as_str()];
        region_bindings.push(RegionBinding {
            region: patch.name.clone(),
            field,
            field_name: boundary.field.clone(),
            kind: boundary.kind,
            value: boundary.value,
            matched_by,
        });
    }

    Ok(ResolvedProblem {
        model,
        config,
        geometry,
        region_bindings,
    })
}
