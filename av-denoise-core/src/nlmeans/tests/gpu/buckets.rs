use crate::gpu::GpuError;
use crate::nlmeans::gpu::buckets::{BilateralBucket, SeparableBucket, WindowBucket, window_shared_words};
use crate::tune::sites::WindowCandidate;

/// Every window bucket in the order the lookup tries them.
const WINDOW_BUCKETS: [WindowBucket; 5] = [
    WindowBucket::P4R6,
    WindowBucket::P4R8,
    WindowBucket::P6R10,
    WindowBucket::P8R12,
    WindowBucket::P8R16,
];

fn assert_missing_variant<T: std::fmt::Debug>(label: &str, result: Result<T, GpuError>) {
    let error = result.expect_err(label);
    assert!(
        matches!(error, GpuError::MissingVariant { .. }),
        "{label}: expected a missing variant, got {error:?}"
    );
}

#[test]
fn window_bucket_holds_every_window_setting() {
    for patch_radius in 0..=8 {
        for search_radius in 0..=8 {
            let reach = patch_radius + search_radius;
            let expected = WINDOW_BUCKETS
                .into_iter()
                .find(|bucket| patch_radius <= bucket.max_patch() && reach <= bucket.max_reach());

            let bucket = WindowBucket::for_radii(patch_radius, search_radius).unwrap();
            assert_eq!(
                Some(bucket),
                expected,
                "patch {patch_radius}, search {search_radius}"
            );
        }
    }

    assert_eq!(WindowBucket::for_radii(4, 2).unwrap(), WindowBucket::P4R6);
    assert_eq!(WindowBucket::for_radii(4, 4).unwrap(), WindowBucket::P4R8);
    assert_eq!(WindowBucket::for_radii(5, 1).unwrap(), WindowBucket::P6R10);
    assert_eq!(WindowBucket::for_radii(8, 8).unwrap(), WindowBucket::P8R16);
}

#[test]
fn window_bucket_suffixes_name_their_limits() {
    for bucket in WINDOW_BUCKETS {
        let max_patch = bucket.max_patch();
        let max_reach = bucket.max_reach();
        let expected = format!("p{max_patch}r{max_reach}");
        assert_eq!(bucket.suffix(), expected);
    }
}

#[test]
fn bucket_rejects_radii_outside_every_bucket() {
    let window_patch = WindowBucket::for_radii(9, 0);
    assert_missing_variant("window patch 9", window_patch);

    let window_search = WindowBucket::for_radii(0, 9);
    assert_missing_variant("window search 9", window_search);

    let bilateral_zero = BilateralBucket::for_radius(0);
    assert_missing_variant("bilateral radius 0", bilateral_zero);

    let bilateral_wide = BilateralBucket::for_radius(23);
    assert_missing_variant("bilateral radius 23", bilateral_wide);

    let separable_narrow = SeparableBucket::for_patch(8);
    assert_missing_variant("separable patch 8", separable_narrow);

    let separable_wide = SeparableBucket::for_patch(17);
    assert_missing_variant("separable patch 17", separable_wide);
}

#[test]
fn bilateral_bucket_holds_every_radius() {
    for radius in 1..=22 {
        let bucket = BilateralBucket::for_radius(radius).unwrap();
        assert!(radius <= bucket.max_radius(), "radius {radius} in {bucket:?}");

        let smaller = BilateralBucket::ALL.iter().find(|candidate| {
            candidate.max_radius() < bucket.max_radius() && radius <= candidate.max_radius()
        });
        assert_eq!(
            smaller, None,
            "radius {radius} fits a smaller bucket than {bucket:?}"
        );
    }

    assert_eq!(BilateralBucket::for_radius(6).unwrap(), BilateralBucket::R6);
}

#[test]
fn separable_bucket_holds_every_patch() {
    for patch_radius in 9..=12 {
        let bucket = SeparableBucket::for_patch(patch_radius).unwrap();
        assert_eq!(bucket, SeparableBucket::P12, "patch {patch_radius}");
    }

    for patch_radius in 13..=16 {
        let bucket = SeparableBucket::for_patch(patch_radius).unwrap();
        assert_eq!(bucket, SeparableBucket::P16, "patch {patch_radius}");
    }
}

/// One window shape and the workgroup words its entry declares.
struct WindowWordsCase {
    /// The size class of the workgroup arrays.
    bucket: WindowBucket,
    /// The workgroup shape and patch sum form.
    candidate: WindowCandidate,
    /// The interleaved channels per pixel.
    channels: u32,
    /// Whether the kernel weighs a forward and backward neighbour pair.
    pair: bool,
    /// The expected workgroup words.
    words: u32,
}

/// Window shapes with their workgroup words, row for row the shader's `WINDOW_WORDS_TABLE`.
const WINDOW_WORDS_TABLE: [WindowWordsCase; 5] = [
    WindowWordsCase {
        bucket: WindowBucket::P4R6,
        candidate: WindowCandidate::Block32x8,
        channels: 1,
        pair: true,
        words: 2162,
    },
    WindowWordsCase {
        bucket: WindowBucket::P4R6,
        candidate: WindowCandidate::Block32x8,
        channels: 2,
        pair: true,
        words: 3042,
    },
    WindowWordsCase {
        bucket: WindowBucket::P4R6,
        candidate: WindowCandidate::Separable32x8,
        channels: 1,
        pair: true,
        words: 3184,
    },
    WindowWordsCase {
        bucket: WindowBucket::P8R16,
        candidate: WindowCandidate::Separable32x16,
        channels: 2,
        pair: true,
        words: 11264,
    },
    WindowWordsCase {
        bucket: WindowBucket::P4R6,
        candidate: WindowCandidate::Block32x8,
        channels: 1,
        pair: false,
        words: 1521,
    },
];

#[test]
fn window_shared_words_match_the_inventory() {
    for case in &WINDOW_WORDS_TABLE {
        let words = window_shared_words(case.bucket, case.candidate, case.channels, case.pair);
        assert_eq!(words, case.words, "{:?} {:?}", case.bucket, case.candidate);
    }
}
