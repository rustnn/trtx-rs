//! Runtime cache for TensorRT JIT compilation (serialize / deserialize).
//!
//! [`RuntimeCache`] wraps [`trtx_sys::nvinfer1::IRuntimeCache`] (C++ [`nvinfer1::IRuntimeCache`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/c-api/classnvinfer1_1_1_i_runtime_cache.html).

use crate::error::{PropertySetAttempt, Result};
use crate::host_memory::HostMemory;
use crate::Error;
use cxx::UniquePtr;
use trtx_sys::nvinfer1::{self, IRuntimeCache};

/// [`trtx_sys::nvinfer1::IRuntimeCache`] — C++ [`nvinfer1::IRuntimeCache`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/c-api/classnvinfer1_1_1_i_runtime_cache.html).
pub struct RuntimeCache {
    pub(crate) inner: UniquePtr<IRuntimeCache>,
}

/// # Safety
///
/// IRuntimeCache is internally protected by a shared mutex and
/// UniquePtr holds after initialization a valid IRuntimeCache (or nullptr in mock mode)
unsafe impl Send for RuntimeCache {}
unsafe impl Sync for RuntimeCache {}

impl std::fmt::Debug for RuntimeCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeCache")
            .field("inner", &format!("{:x}", self.inner.as_ptr() as usize))
            .finish_non_exhaustive()
    }
}

impl RuntimeCache {
    pub(crate) fn new(cache: *mut nvinfer1::IRuntimeCache) -> Result<Self> {
        #[cfg(not(feature = "mock"))]
        if cache.is_null() {
            return Err(Error::RuntimeCacheCreationFailed);
        }
        Ok(Self {
            inner: unsafe { UniquePtr::from_raw(cache) },
        })
    }

    /// See [IRuntimeCache::serialize].
    pub fn serialize(&self) -> Result<HostMemory<'_>> {
        #[cfg(not(feature = "mock"))]
        {
            let host_mem = unsafe { self.inner.serialize().as_mut() }
                .ok_or_else(|| Error::Runtime("Failed to serialize IRuntimeCache".to_string()))?;
            Ok(unsafe { HostMemory::from_raw(host_mem) })
        }
        #[cfg(feature = "mock")]
        Ok(unsafe { HostMemory::from_raw(std::ptr::null_mut()) })
    }

    #[cfg(feature = "v_1_8")]
    /// See [IRuntimeCache::hasUnserializedChanges].
    pub fn has_unserialized_changes(&self) -> bool {
        #[cfg(not(feature = "mock"))]
        {
            self.inner.hasUnserializedChanges()
        }
        #[cfg(feature = "mock")]
        false
    }

    /// See [IRuntimeCache::deserialize].
    pub fn deserialize(&self, blob: &[u8]) -> Result<()> {
        if cfg!(not(feature = "mock")) {
            if unsafe {
                self.inner
                    .deserialize(blob.as_ptr() as *const autocxx::c_void, blob.len())
            } {
                Ok(())
            } else {
                Err(Error::FailedToSetProperty(
                    PropertySetAttempt::RuntimeCacheDeserialize,
                ))
            }
        } else {
            Ok(())
        }
    }

    /// See [IRuntimeCache::reset].
    pub fn reset(&self) -> Result<()> {
        if cfg!(not(feature = "mock")) {
            if self.inner.reset() {
                Ok(())
            } else {
                Err(Error::FailedToResetRuntimeCache)
            }
        } else {
            Ok(())
        }
    }
}
