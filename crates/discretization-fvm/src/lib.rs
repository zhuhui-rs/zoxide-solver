//! FVM discretization for the orthogonal Laplace MVP.

mod boundary;
mod discretization;
mod gradient;

pub use boundary::{BoundaryGroup, ColoredBoundaryGroup};
pub use discretization::{
    DiscreteProblem, Discretization, DiscretizationCapabilities, DiscretizationError,
    FvmDiscretization,
};
pub use gradient::{CellGradient, GradientError, WlsGradientGeometry};
