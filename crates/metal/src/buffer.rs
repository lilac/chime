//! Managed Metal GPU buffers (`StorageModeShared` / `StorageModePrivate`), bounds-checked
//! [`BufferView`] slices, and static [`ScratchArena`] bump allocator (`clade:RFC-66`).

use std::{fmt, marker::PhantomData};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use crate::error::{MetalError, Result};

/// Hardware alignment for Metal buffer sub-allocations (`256` bytes on Apple Silicon).
pub const ARENA_ALIGN: usize = 256;

/// Storage placement for a [`MetalBuffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageMode {
    /// Unified CPU+GPU shared memory (zero-copy host read/write on Apple Silicon).
    Shared,
    /// GPU-private memory (highest hardware compression & bandwidth for KV pools / scratchpad).
    Private,
}

impl StorageMode {
    const fn to_mtl_options(self) -> MTLResourceOptions {
        match self {
            Self::Shared => MTLResourceOptions::StorageModeShared,
            Self::Private => MTLResourceOptions::StorageModePrivate,
        }
    }
}

/// Owned Metal GPU memory buffer.
pub struct MetalBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len_bytes: usize,
    mode: StorageMode,
}

impl fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("len_bytes", &self.len_bytes)
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

// SAFETY: `MTLBuffer` on Apple Silicon is thread-safe for GPU reads; mutable host access requires
// `&mut self` after GPU completion barriers.
#[allow(unsafe_code)]
unsafe impl Send for MetalBuffer {}
#[allow(unsafe_code)]
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    /// Allocates a GPU buffer of at least `len_bytes` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] if Metal refuses the allocation.
    pub fn alloc(
        device: &ProtocolObject<dyn MTLDevice>,
        len_bytes: usize,
        mode: StorageMode,
    ) -> Result<Self> {
        let alloc_len = len_bytes.max(16);
        let raw = device
            .newBufferWithLength_options(alloc_len, mode.to_mtl_options())
            .ok_or_else(|| {
                MetalError::Allocation(format!("failed to allocate {alloc_len} bytes ({mode:?})"))
            })?;
        Ok(Self {
            raw,
            len_bytes: alloc_len,
            mode,
        })
    }

    /// Allocates a [`StorageMode::Shared`] buffer initialized from `bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] if Metal refuses the allocation.
    pub fn from_bytes(device: &ProtocolObject<dyn MTLDevice>, bytes: &[u8]) -> Result<Self> {
        let mut buf = Self::alloc(device, bytes.len(), StorageMode::Shared)?;
        if !bytes.is_empty() {
            buf.write_bytes(0, bytes)?;
        }
        Ok(buf)
    }

    /// Writes `bytes` at `offset` inside a [`StorageMode::Shared`] buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the buffer is private or out of bounds.
    pub fn write_bytes(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        if self.mode != StorageMode::Shared {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::write_bytes",
                reason: "cannot write host bytes to StorageModePrivate buffer".to_owned(),
            });
        }
        if offset
            .checked_add(bytes.len())
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::write_bytes",
                reason: format!(
                    "write [{offset}..+{len}] exceeds buffer size {}",
                    self.len_bytes,
                    len = bytes.len()
                ),
            });
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let ptr = self.raw.contents().as_ptr().cast::<u8>();
        // SAFETY: `self.mode == Shared`, `offset + bytes.len() <= self.len_bytes`, and `&mut self`
        // guarantees exclusive host access.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(offset), bytes.len());
        }
        Ok(())
    }

    /// Writes a typed `Copy` slice at byte offset `0` inside a [`StorageMode::Shared`] buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the buffer is private or too small.
    pub fn write_slice<T: Copy>(&mut self, data: &[T]) -> Result<()> {
        let nbytes = std::mem::size_of_val(data);
        if self.mode != StorageMode::Shared || nbytes > self.len_bytes {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::write_slice",
                reason: format!(
                    "write_slice {}B failed (mode={:?}, cap={})",
                    nbytes, self.mode, self.len_bytes
                ),
            });
        }
        if nbytes == 0 {
            return Ok(());
        }
        let ptr = self.raw.contents().as_ptr().cast::<u8>();
        // SAFETY: `T: Copy`, `nbytes <= self.len_bytes`, exclusive `&mut self`.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), ptr, nbytes);
        }
        Ok(())
    }

    /// Reads `count` elements of `T` from offset `0` of a [`StorageMode::Shared`] buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if private or out of bounds.
    pub fn read_vec<T: Copy + Default>(&self, count: usize) -> Result<Vec<T>> {
        let nbytes =
            count
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: "MetalBuffer::read_vec",
                    reason: "byte length overflow".to_owned(),
                })?;
        if self.mode != StorageMode::Shared || nbytes > self.len_bytes {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::read_vec",
                reason: format!(
                    "read_vec {}B failed (mode={:?}, cap={})",
                    nbytes, self.mode, self.len_bytes
                ),
            });
        }
        let mut out = vec![T::default(); count];
        if nbytes > 0 {
            let src = self.raw.contents().as_ptr().cast::<u8>();
            // SAFETY: Caller invokes after GPU completion barrier; `nbytes <= self.len_bytes`.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(src, out.as_mut_ptr().cast::<u8>(), nbytes);
            }
        }
        Ok(out)
    }

    /// Total allocated bytes.
    #[must_use]
    pub const fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    /// Borrows the full buffer as a [`BufferView`].
    #[must_use]
    pub fn view(&self) -> BufferView<'_> {
        BufferView {
            raw: &self.raw,
            offset: 0,
            len_bytes: self.len_bytes,
            _marker: PhantomData,
        }
    }

    /// Borrows a bounds-checked sub-slice `[offset..offset + len_bytes]`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if out of bounds.
    pub fn slice(&self, offset: usize, len_bytes: usize) -> Result<BufferView<'_>> {
        if offset
            .checked_add(len_bytes)
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::slice",
                reason: format!(
                    "slice [{offset}..+{len_bytes}] exceeds capacity {}",
                    self.len_bytes
                ),
            });
        }
        Ok(BufferView {
            raw: &self.raw,
            offset,
            len_bytes,
            _marker: PhantomData,
        })
    }
}

/// Zero-allocation borrowed slice into an `MTLBuffer`.
#[derive(Clone, Copy)]
pub struct BufferView<'a> {
    raw: &'a ProtocolObject<dyn MTLBuffer>,
    offset: usize,
    len_bytes: usize,
    _marker: PhantomData<&'a ()>,
}

impl fmt::Debug for BufferView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BufferView")
            .field("offset", &self.offset)
            .field("len_bytes", &self.len_bytes)
            .finish_non_exhaustive()
    }
}

impl<'a> BufferView<'a> {
    /// Raw Objective-C `MTLBuffer` reference.
    #[must_use]
    pub const fn raw(&self) -> &'a ProtocolObject<dyn MTLBuffer> {
        self.raw
    }

    /// Byte offset inside `raw`.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// View byte length.
    #[must_use]
    pub const fn len_bytes(&self) -> usize {
        self.len_bytes
    }
}

/// Static GPU bump allocator eliminating per-step Metal buffer allocation churn.
#[derive(Debug)]
pub struct ScratchArena {
    buf: MetalBuffer,
    cursor: usize,
}

impl ScratchArena {
    /// Allocates a static `Private` scratchpad arena of `capacity_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] if Metal fails to allocate the backing buffer.
    pub fn new(device: &ProtocolObject<dyn MTLDevice>, capacity_bytes: usize) -> Result<Self> {
        Ok(Self {
            buf: MetalBuffer::alloc(device, capacity_bytes, StorageMode::Private)?,
            cursor: 0,
        })
    }

    /// Resets the bump cursor to byte `0` for the next forward pass (O(1), zero GPU allocation).
    pub const fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Reserves an aligned slice of `len_bytes` from the arena.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if capacity would be exceeded.
    pub fn alloc_slot(&mut self, len_bytes: usize) -> Result<(usize, usize)> {
        let aligned = (self.cursor + (ARENA_ALIGN - 1)) & !(ARENA_ALIGN - 1);
        let end =
            aligned
                .checked_add(len_bytes.max(16))
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: "ScratchArena::alloc_slot",
                    reason: "arena offset overflow".to_owned(),
                })?;
        if end > self.buf.len_bytes() {
            return Err(MetalError::InvalidArgs {
                kernel: "ScratchArena::alloc_slot",
                reason: format!(
                    "arena exhausted: need {end} bytes, capacity {}",
                    self.buf.len_bytes()
                ),
            });
        }
        self.cursor = end;
        Ok((aligned, len_bytes))
    }

    /// Borrows a previously reserved `(offset, len)` slot as a [`BufferView`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the slot is out of bounds.
    pub fn view_slot(&self, slot: (usize, usize)) -> Result<BufferView<'_>> {
        self.buf.slice(slot.0, slot.1)
    }

    /// Total capacity in bytes.
    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.buf.len_bytes()
    }
}
