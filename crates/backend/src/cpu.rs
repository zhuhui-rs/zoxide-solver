//! Host-memory synchronous CPU backend.

use std::cell::Cell;
use std::ops::{Index, IndexMut};
use std::rc::Rc;

use crate::backend::{Backend, MemoryInfo, Pod};
use crate::error::BackendError;

/// Synchronous CPU queue marker (zero-sized).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuQueue;

/// Host-memory backend using `Vec` storage and a synchronous queue.
#[derive(Debug, Default)]
pub struct CpuBackend {
    queue: CpuQueue,
    used_bytes: Rc<Cell<usize>>,
}

impl CpuBackend {
    /// Create a CPU backend with an empty queue and zero tracked allocations.
    pub fn new() -> Self {
        Self::default()
    }

    fn make_buffer<T: Pod>(&self, data: Vec<T>) -> CpuBuffer<T> {
        let bytes = data.len() * std::mem::size_of::<T>();
        self.used_bytes.set(self.used_bytes.get() + bytes);
        CpuBuffer {
            data,
            used_bytes: Rc::clone(&self.used_bytes),
        }
    }
}

/// Backend-owned host buffer.
pub struct CpuBuffer<T: Pod> {
    data: Vec<T>,
    used_bytes: Rc<Cell<usize>>,
}

impl<T: Pod> CpuBuffer<T> {
    /// Number of elements in the buffer.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the buffer contains no elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

impl<T: Pod> Drop for CpuBuffer<T> {
    fn drop(&mut self) {
        let bytes = self.data.len() * std::mem::size_of::<T>();
        self.used_bytes.set(self.used_bytes.get() - bytes);
    }
}

/// Immutable borrowed view over a CPU buffer.
#[derive(Debug)]
pub struct CpuView<'a, T: Pod> {
    data: &'a [T],
}

impl<'a, T: Pod> CpuView<'a, T> {
    /// Number of visible elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the view is empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Borrow the underlying contiguous slice.
    pub fn as_slice(&self) -> &[T] {
        self.data
    }
}

impl<'a, T: Pod> Index<usize> for CpuView<'a, T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

/// Mutable borrowed view over a CPU buffer.
#[derive(Debug)]
pub struct CpuViewMut<'a, T: Pod> {
    data: &'a mut [T],
}

impl<'a, T: Pod> CpuViewMut<'a, T> {
    /// Number of visible elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the view is empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Borrow the underlying mutable contiguous slice.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut *self.data
    }
}

impl<'a, T: Pod> Index<usize> for CpuViewMut<'a, T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl<'a, T: Pod> IndexMut<usize> for CpuViewMut<'a, T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}

impl Backend for CpuBackend {
    type Buffer<T: Pod> = CpuBuffer<T>;
    type View<'a, T: Pod> = CpuView<'a, T>;
    type ViewMut<'a, T: Pod> = CpuViewMut<'a, T>;
    type Queue = CpuQueue;
    type Error = BackendError;

    fn alloc<T: Pod>(&self, len: usize) -> Result<Self::Buffer<T>, Self::Error> {
        let data = vec![T::default(); len];
        Ok(self.make_buffer(data))
    }

    fn upload<T: Pod>(&self, host: &[T]) -> Result<Self::Buffer<T>, Self::Error> {
        Ok(self.make_buffer(host.to_vec()))
    }

    fn download<T: Pod>(&self, buffer: &Self::Buffer<T>, out: &mut [T]) -> Result<(), Self::Error> {
        if buffer.len() != out.len() {
            return Err(BackendError::LengthMismatch {
                expected: buffer.len(),
                actual: out.len(),
            });
        }
        out.copy_from_slice(&buffer.data);
        Ok(())
    }

    fn copy<T: Pod>(
        &self,
        _queue: &Self::Queue,
        src: &Self::Buffer<T>,
        dst: &mut Self::Buffer<T>,
    ) -> Result<(), Self::Error> {
        if src.len() != dst.len() {
            return Err(BackendError::LengthMismatch {
                expected: src.len(),
                actual: dst.len(),
            });
        }
        dst.data.copy_from_slice(&src.data);
        Ok(())
    }

    fn fill<T: Pod>(
        &self,
        _queue: &Self::Queue,
        buffer: &mut Self::Buffer<T>,
        value: T,
    ) -> Result<(), Self::Error> {
        buffer.data.fill(value);
        Ok(())
    }

    fn view<'a, T: Pod>(
        &self,
        buffer: &'a Self::Buffer<T>,
    ) -> Result<Self::View<'a, T>, Self::Error> {
        Ok(CpuView { data: &buffer.data })
    }

    fn view_mut<'a, T: Pod>(
        &self,
        buffer: &'a mut Self::Buffer<T>,
    ) -> Result<Self::ViewMut<'a, T>, Self::Error> {
        Ok(CpuViewMut {
            data: &mut buffer.data,
        })
    }

    fn queue(&self) -> &Self::Queue {
        &self.queue
    }

    fn sync(&self, _queue: &Self::Queue) -> Result<(), Self::Error> {
        Ok(())
    }

    fn memory_info(&self) -> MemoryInfo {
        MemoryInfo {
            used_bytes: self.used_bytes.get(),
        }
    }
}
