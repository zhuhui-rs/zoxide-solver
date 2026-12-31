//! Boundary groups and deterministic owner-cell coloring.

use std::collections::{HashMap, HashSet};

use solver::case_config::BoundaryKind;

/// Combined contiguous boundary faces sharing one handler kind.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundaryGroup {
    pub kind: BoundaryKind,
    pub face_ids: Vec<usize>,
    pub owner_cells: Vec<usize>,
    pub values: Vec<f64>,
    pub coefficients: Vec<f64>,
}

impl BoundaryGroup {
    pub(crate) fn into_colored(self) -> ColoredBoundaryGroup {
        ColoredBoundaryGroup::new(self)
    }
}

/// Boundary group partitioned into colors with unique owner cells per color.
#[derive(Debug, Clone, PartialEq)]
pub struct ColoredBoundaryGroup {
    pub group: BoundaryGroup,
    pub colors: Vec<usize>,
    pub color_count: usize,
}

impl ColoredBoundaryGroup {
    fn new(group: BoundaryGroup) -> Self {
        let mut owner_colors: HashMap<usize, Vec<bool>> = HashMap::new();
        let mut colors = Vec::with_capacity(group.owner_cells.len());
        let mut color_count = 0;
        for &owner in &group.owner_cells {
            let used = owner_colors.entry(owner).or_default();
            let mut color = 0;
            while used.get(color).copied().unwrap_or(false) {
                color += 1;
            }
            if used.len() <= color {
                used.resize(color + 1, false);
            }
            used[color] = true;
            colors.push(color);
            color_count = color_count.max(color + 1);
        }

        let mut seen = HashSet::new();
        for (index, &color) in colors.iter().enumerate() {
            let key = (color, group.owner_cells[index]);
            assert!(seen.insert(key));
        }

        Self {
            group,
            colors,
            color_count,
        }
    }
}
