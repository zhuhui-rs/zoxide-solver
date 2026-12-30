//! Platform-neutral execution backend contract.

/// Plain-old-data element type that can live in backend buffers.
///
/// The trait is safe to implement: S0 only requires value-copyable,
/// default-initializable scalar elements and performs no transmutation.
pub trait Pod: Copy + Default + 'static {}

impl Pod for f64 {}
impl Pod for f32 {}
impl Pod for i32 {}
impl Pod for i64 {}
impl Pod for u32 {}
impl Pod for u64 {}
impl Pod for usize {}
impl Pod for u8 {}

/// Backend memory usage information.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemoryInfo {
    /// Bytes currently held by live buffers allocated through this backend.
    pub used_bytes: usize,
}

/// Resource and execution infrastructure for a computing platform.
///
/// Implementations own memory allocation, typed buffers/views, a synchronous
/// or asynchronous queue, and error reporting. They must not contain any PDE,
/// discretization, or kernel-specific operations.
pub trait Backend: Sized {
    /// Backend-owned typed buffer.
    type Buffer<T: Pod>;
    /// Immutable borrowed view over a buffer.
    type View<'a, T: Pod>;
    /// Mutable borrowed view over a buffer.
    type ViewMut<'a, T: Pod>;
    /// Queue/handle used to order backend work.
    type Queue;
    /// Backend operation error type.
    type Error: std::error::Error;

    /// Allocate a buffer of `len` default-initialized elements.
    fn alloc<T: Pod>(&self, len: usize) -> Result<Self::Buffer<T>, Self::Error>;

    /// Allocate a buffer and copy host data into it.
    fn upload<T: Pod>(&self, host: &[T]) -> Result<Self::Buffer<T>, Self::Error>;

    /// Copy buffer contents into a host slice of matching length.
    fn download<T: Pod>(&self, buffer: &Self::Buffer<T>, out: &mut [T]) -> Result<(), Self::Error>;

    /// Copy elements from `src` into `dst`, which must have the same length.
    fn copy<T: Pod>(
        &self,
        queue: &Self::Queue,
        src: &Self::Buffer<T>,
        dst: &mut Self::Buffer<T>,
    ) -> Result<(), Self::Error>;

    /// Fill a buffer with `value`.
    fn fill<T: Pod>(
        &self,
        queue: &Self::Queue,
        buffer: &mut Self::Buffer<T>,
        value: T,
    ) -> Result<(), Self::Error>;

    /// Borrow an immutable view over a buffer.
    fn view<'a, T: Pod>(
        &self,
        buffer: &'a Self::Buffer<T>,
    ) -> Result<Self::View<'a, T>, Self::Error>;

    /// Borrow a mutable view over a buffer.
    fn view_mut<'a, T: Pod>(
        &self,
        buffer: &'a mut Self::Buffer<T>,
    ) -> Result<Self::ViewMut<'a, T>, Self::Error>;

    /// Borrow the backend's queue handle.
    fn queue(&self) -> &Self::Queue;

    /// Synchronize work associated with `queue`.
    fn sync(&self, queue: &Self::Queue) -> Result<(), Self::Error>;

    /// Report backend memory usage.
    fn memory_info(&self) -> MemoryInfo;
}
