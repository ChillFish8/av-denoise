use crate::gpu::{GpuClient, GpuError};
use crate::motion::pass::guide::{FusedGuides, LevelGuide, coarse_dims, run_downsample};
use crate::motion::pass::params::{LEVELS, LevelSpec};
use crate::motion::pass::tests::levels_checks::{
    CoarseGuides,
    check_coarse_guide_matches_host_reference,
    check_guides_match_host_reference,
};
use crate::motion::pass::tests::reference::Plane;
use crate::motion::tests::UNWRITTEN;
use crate::testing::test_gpu_client;

fn rust_gpu_guide(client: &GpuClient, plane: &[f32], width: u32, height: u32, level: &LevelSpec) -> Vec<f32> {
    let builder = LevelGuide::new(client, level).expect("build the guide");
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

    let built = LevelGuide::new(&gpu, &level);

    assert!(
        matches!(built, Err(GpuError::MissingVariant { .. })),
        "a blur of 0.5 has a radius of 2, which no entry is sized for"
    );
}

#[test]
fn fused_guides_match_separate_level_guides_bit_for_bit() {
    let gpu = test_gpu_client();
    let width = 73u32;
    let height = 51u32;
    let count = (width * height) as usize;
    let plane: Vec<f32> = (0..count)
        .map(|index| {
            let raw = ((index * 7919 + 104_729) % 4096) as f32;
            raw / 4095.0
        })
        .collect();

    let fused = FusedGuides::new(&gpu, &LEVELS).expect("build fused guides");
    let source = gpu.upload_read_only(&plane).expect("upload plane");
    let unwritten = vec![UNWRITTEN; count];
    let scratch_0 = gpu.upload(&unwritten).expect("upload scratch 0");
    let scratch_1 = gpu.upload(&unwritten).expect("upload scratch 1");
    let scratch_2 = gpu.upload(&unwritten).expect("upload scratch 2");
    let guide_0 = gpu.upload(&unwritten).expect("upload guide 0");
    let guide_1 = gpu.upload(&unwritten).expect("upload guide 1");
    let guide_2 = gpu.upload(&unwritten).expect("upload guide 2");

    let scratch = [&scratch_0, &scratch_1, &scratch_2];
    let guides = [&guide_0, &guide_1, &guide_2];
    let queued = fused.run(&gpu, &source, width, height, scratch, guides);
    queued.expect("fused guides queue");

    let fused_outputs: [Vec<f32>; 3] = [
        gpu.read(&guide_0).expect("read fused guide 0"),
        gpu.read(&guide_1).expect("read fused guide 1"),
        gpu.read(&guide_2).expect("read fused guide 2"),
    ];

    for (level_index, level) in LEVELS.iter().enumerate() {
        let separate = rust_gpu_guide(&gpu, &plane, width, height, level);
        let actual = &fused_outputs[level_index];
        assert_eq!(actual.len(), separate.len());
        for (pixel, (&got, &expected)) in actual.iter().zip(&separate).enumerate() {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "level {level_index} pixel {pixel} differed: got {got} vs {expected}"
            );
        }
    }
}

#[test]
fn fused_guides_refuse_unexpected_radii() {
    let gpu = test_gpu_client();
    let mut bad_levels = LEVELS;
    bad_levels[1].blur = 0.5;

    let built = FusedGuides::new(&gpu, &bad_levels);

    assert!(
        matches!(built, Err(GpuError::MissingVariant { .. })),
        "fused guides require tap radii [6, 5, 3]"
    );
}
