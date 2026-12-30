//! Execution backend traits, CpuBackend and SerialComm.

mod backend;
mod comm;
mod cpu;
mod error;

pub use backend::{Backend, MemoryInfo, Pod};
pub use comm::{CommBackend, SerialComm};
pub use cpu::{CpuBackend, CpuBuffer, CpuQueue, CpuView, CpuViewMut};
pub use error::BackendError;
