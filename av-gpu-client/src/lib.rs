#[cfg(any(feature = "vulkan", feature = "metal"))]
mod client;
mod device;
mod error;
mod features;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod launch;
pub mod lockfile;
#[cfg(feature = "metal")]
mod metal;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod mirror;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod shaders;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod timing;
pub mod tune;
#[cfg(feature = "vulkan")]
mod vulkan;

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::client::{
    DeviceProperties,
    GpuApi,
    GpuBuffer,
    GpuClient,
    MAX_WRITE_SMALL_BYTES,
    OpenOptions,
    PendingBatchRead,
    PendingRead,
    Placement,
    SubgroupSizes,
};
pub use self::device::{Device, EnumeratedDevice};
pub use self::error::GpuError;
pub use self::features::{
    CooperativeMatrixProperties,
    CooperativeMatrixScope,
    CooperativeMatrixType,
    GpuFeatures,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::launch::{BoundRange, CopyRegion};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::launch::{BufferRange, IndirectLaunch, Launch, WORD_BYTES, check_channels, check_push_size};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::mirror::MirroredBuffer;
#[cfg(feature = "metal")]
pub use self::shaders::msl_source;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::shaders::{KernelEntry, prefix_spec_defines};
#[cfg(feature = "vulkan")]
pub use self::shaders::{spirv_words, words_from_bytes};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::timing::{AsyncSpan, PendingSpan, checked_elapsed};

/// Internal hooks exposed only for integration tests in downstream crates.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod test_support {
    #[cfg(feature = "metal")]
    pub use crate::metal::MetalBackend;

    #[cfg(feature = "metal")]
    pub mod metal {
        pub use crate::metal::{cache_file, is_stale_sibling};
    }

    pub mod tune {
        pub use crate::tune::device::fnv1a_128_hex;
        pub use crate::tune::ledger::{LedgerChoice, Observed};
        pub use crate::tune::report::{
            Choice,
            FamilyGap,
            Pick,
            ProfileReplay,
            SiteReplay,
            replay,
            replay_profiles,
        };
    }

    #[cfg(feature = "vulkan")]
    pub mod vulkan {
        pub use crate::vulkan::{
            CacheIdentity,
            ENVELOPE_BYTES,
            FitCheck,
            HeapBudget,
            Intent,
            RING_SLOTS,
            SubgroupControl,
            cache_file,
            elapsed_between,
            is_stale_sibling,
            seal,
            unseal,
        };
    }
}

#[cfg(all(feature = "metal", not(target_vendor = "apple")))]
compile_error!("the `metal` feature needs an Apple target, such as `aarch64-apple-darwin`");
