//! Communication backend contract and serial implementation.

/// Cross-rank communication operations.
pub trait CommBackend {
    /// Process rank in the communicator (zero-based).
    fn rank(&self) -> usize;

    /// Total number of ranks in the communicator.
    fn size(&self) -> usize;

    /// Block until all ranks reach this point.
    fn barrier(&self);

    /// Sum a scalar across all ranks and return the global result.
    fn all_reduce_sum(&self, value: f64) -> f64;
}

/// Single-rank communication backend with no-op communication.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SerialComm;

impl SerialComm {
    /// Construct a serial communicator.
    pub const fn new() -> Self {
        Self
    }
}

impl CommBackend for SerialComm {
    fn rank(&self) -> usize {
        0
    }

    fn size(&self) -> usize {
        1
    }

    fn barrier(&self) {}

    fn all_reduce_sum(&self, value: f64) -> f64 {
        value
    }
}
