use crate::gpu::{GpuClient, GpuError};
use crate::motion::gpu::pass::guide::{GpuLevelGuide, run_downsample};
use crate::motion::pass::guide::coarse_dims;
use crate::motion::pass::params::{LEVELS, LevelSpec};
use crate::motion::pass::tests::levels::{
    CoarseGuides,
    check_coarse_guide_matches_host_reference,
    check_guides_match_host_reference,
};
use crate::motion::pass::tests::reference::Plane;
use crate::motion::tests::gpu::UNWRITTEN;
use crate::testing::test_gpu_client;

fn rust_gpu_guide(client: &GpuClient, plane: &[f32], width: u32, height: u32, level: &LevelSpec) -> Vec<f32> {
    let builder = GpuLevelGuide::new(client, level).expect("build the guide");
    let plane = client.upload_read_only(plane).expect("upload the plane");
    let unwritten = vec![UNWRITTEN; (width * height) as usize];
    let scratch = client.upload(&unwritten).expect("upload the scratch");
    let guide = client.upload(&unwritten).expect("upload the guide");

    let queued = builder.run(client, &plane, width, height, &scratch, &guide);
    queued.expect("the guide queues");

    client.read(&guide).expect("read the guide")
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

fn guide_with_test_client(frame: &Plane, level: &LevelSpec) -> Plane {
    let gpu = test_gpu_client();
    let guide = rust_gpu_guide(&gpu, &frame.samples, frame.width, frame.height, level);

    Plane::new(frame.width, frame.height, guide)
}

fn coarse_guide_with_test_client(frame: &Plane) -> CoarseGuides {
    let gpu = test_gpu_client();
    let (width, height) = (frame.width, frame.height);
    let guide = rust_gpu_guide(&gpu, &frame.samples, width, height, &LEVELS[0]);
    let coarse_samples = rust_gpu_downsample(&gpu, &guide, width, height);
    let (coarse_width, coarse_height) = coarse_dims(width, height);

    CoarseGuides {
        first: Plane::new(width, height, guide),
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
