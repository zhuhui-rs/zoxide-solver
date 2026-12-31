//! FVM discretization for the orthogonal Laplace MVP.

mod boundary;
mod discretization;

pub use boundary::{BoundaryGroup, ColoredBoundaryGroup};
pub use discretization::{
    DiscreteProblem, DiscretizationCapabilities, DiscretizationError, FvmDiscretization,
};
