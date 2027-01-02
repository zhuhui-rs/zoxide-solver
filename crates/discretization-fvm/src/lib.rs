//! FVM discretization for the orthogonal Laplace MVP.

mod boundary;
mod discretization;
mod gradient;
mod simple;

pub use boundary::{BoundaryGroup, ColoredBoundaryGroup};
pub use discretization::{
    DiscreteProblem, Discretization, DiscretizationCapabilities, DiscretizationError,
    FvmDiscretization,
};
pub use gradient::{CellGradient, GradientError, WlsGradientGeometry};
pub use simple::{
    FieldBoundary, FlowFields, FlowPatchBoundary, MomentumSystem, NsDiscreteProblem,
    NsDiscretization, PressureCorrectionSystem, PressureReference, RhieChowFlux, SimpleError,
    SimpleSettings, SimpleSolution, SimpleSolve, SimpleState, SimpleStrategy, SimpleView,
    SimpleViewParts, SimpleWorkspace,
};
