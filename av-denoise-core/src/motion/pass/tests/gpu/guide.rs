use cubecl::prelude::*;

use crate::gpu::parity::{assert_sum_parity, cubecl_client, read_cubecl};
use crate::gpu::{GpuClient, GpuError};
use crate::motion::gpu::pass::guide::{GpuLevelGuide, run_downsample};
use crate::motion::pass::guide::{LevelGuide, coarse_dims, run_downsample as cubecl_run_downsample};
use crate::motion::pass::params::{LEVELS, LevelSpec};
use crate::motion::pass::tests::levels::{
    CoarseGuides,
    check_coarse_guide_matches_host_reference,
    check_guides_match_host_reference,
};
use crate::motion::pass::tests::reference::Plane;
use crate::motion::tests::gpu::{MOTION_PARITY_SIZES, UNWRITTEN, hashed_values};
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::upload;

/// The row blur and the guide of one level.
struct Blurred {
    /// The plane blurred along each row.
    rows: Vec<f32>,
    /// The plane blurred along both axes.
    guide: Vec<f32>,
}

fn cubecl_guide(client: &Client, plane: &[f32], width: u32, height: u32, level: &LevelSpec) -> Blurred {
    let builder = LevelGuide::new(client, level);
    let plane = upload(client, plane);
    let unwritten = vec![UNWRITTEN; (width * height) as usize];
    let scratch = upload(client, &unwritten);
    let guide = upload(client, &unwritten);

    builder.run(client, &plane, width, height, &scratch, &guide);

    Blurred {
        rows: read_cubecl(client, scratch),
        guide: read_cubecl(client, guide),
    }
}

fn rust_gpu_guide(client: &GpuClient, plane: &[f32], width: u32, height: u32, level: &LevelSpec) -> Blurred {
    let builder = GpuLevelGuide::new(client, level).expect("build the guide");
    let plane = client.upload_read_only(plane).expect("upload the plane");
    let unwritten = vec![UNWRITTEN; (width * height) as usize];
    let scratch = client.upload(&unwritten).expect("upload the scratch");
    let guide = client.upload(&unwritten).expect("upload the guide");

    let queued = builder.run(client, &plane, width, height, &scratch, &guide);
    queued.expect("the guide queues");

    Blurred {
        rows: client.read(&scratch).expect("read the rows"),
        guide: client.read(&guide).expect("read the guide"),
    }
}

/// The coarse guide of the `width` by `height` `guide`, its coarse words starting unwritten.
fn cubecl_downsample(client: &Client, guide: &[f32], width: u32, height: u32) -> Vec<f32> {
    let (coarse_width, coarse_height) = coarse_dims(width, height);
    let guide = upload(client, guide);
    let unwritten = vec![UNWRITTEN; (coarse_width * coarse_height) as usize];
    let coarse = upload(client, &unwritten);

    cubecl_run_downsample(client, &guide, width, height, &coarse);

    read_cubecl(client, coarse)
}

fn rust_gpu_downsample(client: &GpuClient, guide: &[f32], width: u32, height: u32) -> Vec<f32> {
    let (coarse_width, coarse_height) = coarse_dims(width, height);
    let guide = client.upload_read_only(guide).expect("upload the guide");
    let unwritten = vec![UNWRITTEN; (coarse_width * coarse_height) as usize];
    let coarse = client.upload(&unwritten).expect("upload the coarse guide");

    let queued = run_downsample(client, &guide, width, height, &coarse);
    queued.expect("the downsample queues");

    client.read(&coarse).expect("read the coarse guide")
}

#[test]
fn guides_match_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();

    for (width, height) in MOTION_PARITY_SIZES {
        let plane = hashed_values((width * height) as usize, 0x6d1);

        for level in &LEVELS {
            let expected = cubecl_guide(&cubecl, &plane, width, height, level);
            let got = rust_gpu_guide(&gpu, &plane, width, height, level);

            let rows_label = format!("{width}x{height} blur {} rows", level.blur);
            let guide_label = format!("{width}x{height} blur {} guide", level.blur);
            assert_sum_parity(gpu.api(), &rows_label, &expected.rows, &got.rows);
            assert_sum_parity(gpu.api(), &guide_label, &expected.guide, &got.guide);
        }
    }
}

#[test]
fn coarse_guide_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();

    for (width, height) in MOTION_PARITY_SIZES {
        let guide = hashed_values((width * height) as usize, 0x2c4);

        let expected = cubecl_downsample(&cubecl, &guide, width, height);
        let got = rust_gpu_downsample(&gpu, &guide, width, height);

        let label = format!("{width}x{height}");
        assert_sum_parity(gpu.api(), &label, &expected, &got);
    }
}

fn guide_with_test_client(frame: &Plane, level: &LevelSpec) -> Plane {
    let gpu = test_gpu_client();
    let blurred = rust_gpu_guide(&gpu, &frame.samples, frame.width, frame.height, level);

    Plane::new(frame.width, frame.height, blurred.guide)
}

fn coarse_guide_with_test_client(frame: &Plane) -> CoarseGuides {
    let gpu = test_gpu_client();
    let (width, height) = (frame.width, frame.height);
    let blurred = rust_gpu_guide(&gpu, &frame.samples, width, height, &LEVELS[0]);
    let coarse_samples = rust_gpu_downsample(&gpu, &blurred.guide, width, height);
    let (coarse_width, coarse_height) = coarse_dims(width, height);

    CoarseGuides {
        first: Plane::new(width, height, blurred.guide),
        coarse: Plane::new(coarse_width, coarse_height, coarse_samples),
    }
}

#[test]
fn guides_match_host_reference_on_rust_gpu() {
    check_guides_match_host_reference(guide_with_test_client);
}

#[test]
fn coarse_guide_matches_host_reference_on_rust_gpu() {
    check_coarse_guide_matches_host_reference(coarse_guide_with_test_client);
}

#[test]
fn a_blur_without_a_sized_entry_is_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let level = LevelSpec {
        block: 8,
        step: 4,
        radius: 2,
        blur: 0.5,
    };

    let built = GpuLevelGuide::new(&gpu, &level);

    assert!(
        matches!(built, Err(GpuError::MissingVariant { .. })),
        "a blur of 0.5 has a radius of 2, which no entry is sized for"
    );
}
