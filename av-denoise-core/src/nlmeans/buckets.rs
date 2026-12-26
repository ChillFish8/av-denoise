use crate::gpu::GpuError;
use crate::nlmeans::params::{MAX_SEARCH_RADIUS, SEPARABLE_THRESHOLD};
use crate::tune::sites::WindowCandidate;

/// A size class of the window kernels' workgroup arrays.
///
/// Each bucket sizes its arrays for its largest patch radius and reach, where the reach is the
/// patch radius plus the search radius. Smaller settings run in the same arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowBucket {
    /// Patch radius up to 4 and reach up to 6, the base preset.
    P4R6,
    /// Patch radius up to 4 and reach up to 8, the slow preset.
    P4R8,
    /// Patch radius up to 6 and reach up to 10.
    P6R10,
    /// Patch radius up to 8 and reach up to 12.
    P8R12,
    /// Patch radius up to 8 and reach up to 16, every remaining setting.
    P8R16,
}

impl WindowBucket {
    /// Every bucket, smallest first.
    pub const ALL: &'static [WindowBucket] = &[
        WindowBucket::P4R6,
        WindowBucket::P4R8,
        WindowBucket::P6R10,
        WindowBucket::P8R12,
        WindowBucket::P8R16,
    ];

    /// The first bucket that holds `patch_radius` and a reach of `patch_radius + search_radius`.
    ///
    /// A search radius past [MAX_SEARCH_RADIUS](crate::nlmeans::params::MAX_SEARCH_RADIUS) fails
    /// even where its reach fits a bucket.
    pub fn for_radii(patch_radius: u32, search_radius: u32) -> Result<WindowBucket, GpuError> {
        let reach = patch_radius.saturating_add(search_radius);

        let mut found = None;
        if search_radius <= MAX_SEARCH_RADIUS {
            found = WindowBucket::ALL
                .iter()
                .find(|bucket| patch_radius <= bucket.max_patch() && reach <= bucket.max_reach());
        }

        let Some(bucket) = found else {
            let variant = format!("patch radius {patch_radius} with search radius {search_radius}");
            return Err(GpuError::MissingVariant {
                name: "nlm_window",
                variant,
            });
        };

        Ok(*bucket)
    }

    /// The largest patch radius the bucket holds.
    pub fn max_patch(self) -> u32 {
        match self {
            WindowBucket::P4R6 | WindowBucket::P4R8 => 4,
            WindowBucket::P6R10 => 6,
            WindowBucket::P8R12 | WindowBucket::P8R16 => 8,
        }
    }

    /// The largest patch radius plus search radius the bucket holds.
    pub fn max_reach(self) -> u32 {
        match self {
            WindowBucket::P4R6 => 6,
            WindowBucket::P4R8 => 8,
            WindowBucket::P6R10 => 10,
            WindowBucket::P8R12 => 12,
            WindowBucket::P8R16 => 16,
        }
    }

    /// The entry name suffix, such as `p4r6`.
    #[cfg(any(test, feature = "bench-api"))]
    pub fn suffix(self) -> &'static str {
        match self {
            WindowBucket::P4R6 => "p4r6",
            WindowBucket::P4R8 => "p4r8",
            WindowBucket::P6R10 => "p6r10",
            WindowBucket::P8R12 => "p8r12",
            WindowBucket::P8R16 => "p8r16",
        }
    }
}

/// A size class of the bilateral prefilter's tile, by its largest radius.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BilateralBucket {
    /// Radius up to 2.
    R2,
    /// Radius up to 4.
    R4,
    /// Radius up to 6.
    R6,
    /// Radius up to 9.
    R9,
    /// Radius up to 13.
    R13,
    /// Radius up to 17.
    R17,
    /// Radius up to 22, the largest the prefilter takes.
    R22,
}

impl BilateralBucket {
    /// Every bucket, smallest first.
    pub const ALL: &'static [BilateralBucket] = &[
        BilateralBucket::R2,
        BilateralBucket::R4,
        BilateralBucket::R6,
        BilateralBucket::R9,
        BilateralBucket::R13,
        BilateralBucket::R17,
        BilateralBucket::R22,
    ];

    /// The first bucket that holds `radius`, which must be at least 1.
    pub fn for_radius(radius: u32) -> Result<BilateralBucket, GpuError> {
        let mut found = None;
        if radius >= 1 {
            found = BilateralBucket::ALL
                .iter()
                .find(|bucket| radius <= bucket.max_radius());
        }

        let Some(bucket) = found else {
            let variant = format!("a radius of {radius}");
            return Err(GpuError::MissingVariant {
                name: "nlm_bilateral",
                variant,
            });
        };

        Ok(*bucket)
    }

    /// The largest radius the bucket holds.
    pub fn max_radius(self) -> u32 {
        match self {
            BilateralBucket::R2 => 2,
            BilateralBucket::R4 => 4,
            BilateralBucket::R6 => 6,
            BilateralBucket::R9 => 9,
            BilateralBucket::R13 => 13,
            BilateralBucket::R17 => 17,
            BilateralBucket::R22 => 22,
        }
    }

    /// The entry name suffix, such as `r6`.
    #[cfg(any(test, feature = "bench-api"))]
    pub fn suffix(self) -> &'static str {
        match self {
            BilateralBucket::R2 => "r2",
            BilateralBucket::R4 => "r4",
            BilateralBucket::R6 => "r6",
            BilateralBucket::R9 => "r9",
            BilateralBucket::R13 => "r13",
            BilateralBucket::R17 => "r17",
            BilateralBucket::R22 => "r22",
        }
    }
}

/// A size class of the separable box kernels' tiles, by their largest patch radius.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeparableBucket {
    /// Patch radius 9 to 12.
    P12,
    /// Patch radius 13 to 16.
    P16,
}

impl SeparableBucket {
    /// Every bucket, smallest first.
    pub const ALL: &'static [SeparableBucket] = &[SeparableBucket::P12, SeparableBucket::P16];

    /// The first bucket that holds `patch_radius`, which must be past the separable threshold of 8.
    pub fn for_patch(patch_radius: u32) -> Result<SeparableBucket, GpuError> {
        let mut found = None;
        if patch_radius > SEPARABLE_THRESHOLD {
            found = SeparableBucket::ALL
                .iter()
                .find(|bucket| patch_radius <= bucket.max_patch());
        }

        let Some(bucket) = found else {
            let variant = format!("a patch radius of {patch_radius}");
            return Err(GpuError::MissingVariant {
                name: "nlm_separable",
                variant,
            });
        };

        Ok(*bucket)
    }

    /// The largest patch radius the bucket holds.
    pub fn max_patch(self) -> u32 {
        match self {
            SeparableBucket::P12 => 12,
            SeparableBucket::P16 => 16,
        }
    }

    /// The entry name suffix, such as `p12`.
    #[cfg(any(test, feature = "bench-api"))]
    pub fn suffix(self) -> &'static str {
        match self {
            SeparableBucket::P12 => "p12",
            SeparableBucket::P16 => "p16",
        }
    }
}

/// The workgroup words a window entry declares for `bucket`, `candidate` and `channels`.
///
/// Single kernels size the centre tile with the bucket's reach on every side, while pair kernels
/// size it with the patch radius, one word per channel. Each distance tile holds the block plus
/// the patch radius on every side, with one row sum array beside it. Pair kernels hold two of
/// each, single kernels one. A direct candidate's row sum array is a single unused word.
pub fn window_shared_words(
    bucket: WindowBucket,
    candidate: WindowCandidate,
    channels: u32,
    pair: bool,
) -> u32 {
    let (block_x, block_y) = candidate.block();
    let patch_halo = 2 * bucket.max_patch();
    let center_halo = match pair {
        true => patch_halo,
        false => 2 * bucket.max_reach(),
    };

    let center = (block_x + center_halo) * (block_y + center_halo) * channels;
    let distance_tile = (block_x + patch_halo) * (block_y + patch_halo);
    let row_sums = match candidate.separable() {
        true => (block_y + patch_halo) * block_x,
        false => 1,
    };

    let distance_tiles = match pair {
        true => 2,
        false => 1,
    };

    center + distance_tiles * (distance_tile + row_sums)
}
