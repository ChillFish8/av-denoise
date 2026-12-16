use super::colour_checks::{check_high_bit_depth_maps_to_the_same_means, colour_planes, pack};
use crate::engine::{ChromaLayout, ChromaSiting, Geometry, SampleFormat};
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::noise::colour::ColourGrid;
use crate::noise::colour_blocks::ColourBlocks;
use crate::testing::test_gpu_client;

/// A frame geometry of `width` by `height` with `chroma` planes in `format`.
fn geometry(width: u32, height: u32, chroma: ChromaLayout, format: SampleFormat) -> Geometry {
    Geometry {
        width,
        height,
        chroma,
        input: format,
        output: format,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

/// Uploads 8-bit `codes` in the geometry's format and reads both grids' block means back.
fn rust_gpu_means(gpu: &GpuClient, geometry: Geometry, codes: &[Vec<u32>; 3]) -> [Vec<f32>; 2] {
    let built = ColourBlocks::new(gpu, geometry, 0).expect("the block means allocate");
    let blocks = built.expect("a colour frame has block means");

    let mut planes = Vec::with_capacity(codes.len());
    for (plane_index, plane) in codes.iter().enumerate() {
        let is_chroma = plane_index > 0;
        let bytes = pack(plane, geometry.input, is_chroma);
        let buffer = gpu.upload(&bytes).expect("upload the plane");
        planes.push(buffer);
    }

    let queued = blocks.queue([&planes[0], &planes[1], &planes[2]], 0);
    queued.expect("the block means queue");

    [ColourGrid::Luma, ColourGrid::Chroma].map(|grid| {
        let means = blocks.read(grid, 0).expect("frame 0's means are held");
        gpu.read(&means).expect("the means read back")
    })
}

/// The rust-gpu [MeansRunner](crate::noise::tests::colour_checks::MeansRunner).
fn measured_means_on_rust_gpu(geometry: Geometry, codes: &[Vec<u32>; 3]) -> [Vec<f32>; 2] {
    let gpu = test_gpu_client();
    rust_gpu_means(&gpu, geometry, codes)
}

#[test]
fn high_bit_depth_maps_to_the_same_means_on_rust_gpu() {
    check_high_bit_depth_maps_to_the_same_means(measured_means_on_rust_gpu);
}

#[test]
fn an_empty_frame_queues_its_block_means_on_rust_gpu() {
    let gpu = test_gpu_client();
    let empty = geometry(0, 0, ChromaLayout::Yuv420, SampleFormat::U8);
    let built = ColourBlocks::new(&gpu, empty, 0).expect("the block means allocate");
    let blocks = built.expect("a colour frame has block means");
    let dummy = gpu.dummy_buffer();

    let queued = blocks.queue([dummy, dummy, dummy], 0);
    queued.expect("the empty frame queues");

    let held = blocks.read(ColourGrid::Luma, 0);
    assert!(held.is_some(), "the empty frame's slot is tagged");
}

#[test]
fn a_frame_without_held_means_reads_none_on_rust_gpu() {
    let gpu = test_gpu_client();
    let frame = geometry(64, 48, ChromaLayout::Yuv444, SampleFormat::U8);
    let codes = colour_planes(frame.width, frame.height, frame.width, frame.height);
    let built = ColourBlocks::new(&gpu, frame, 0).expect("the block means allocate");
    let blocks = built.expect("a colour frame has block means");

    let mut planes = Vec::with_capacity(codes.len());
    for plane in &codes {
        let bytes = pack(plane, frame.input, false);
        let buffer = gpu.upload(&bytes).expect("upload the plane");
        planes.push(buffer);
    }

    let queued = blocks.queue([&planes[0], &planes[1], &planes[2]], 0);
    queued.expect("the block means queue");

    assert!(blocks.read(ColourGrid::Luma, 0).is_some(), "frame 0 is held");
    assert!(
        blocks.read(ColourGrid::Chroma, 2).is_none(),
        "frame 2 was never measured"
    );
}

#[test]
fn greyscale_has_no_block_means_on_rust_gpu() {
    let gpu = test_gpu_client();
    let gray = geometry(64, 48, ChromaLayout::Gray, SampleFormat::U8);

    let built = ColourBlocks::new(&gpu, gray, 0).expect("nothing allocates");
    assert!(built.is_none(), "a gray frame has no block means");
}

/// Fails unless `result` is a launch mismatch on `what`.
fn assert_mismatch(result: Result<(), GpuError>, what: &str) {
    let refused = matches!(&result, Err(GpuError::LaunchMismatch { what: got, .. }) if *got == what);
    assert!(refused, "a short {what} gave {result:?}");
}

/// One word of zeroes, shorter than any input a frame reads.
fn short_buffer(gpu: &GpuClient) -> GpuBuffer {
    gpu.upload(&[0_u32]).expect("upload the short buffer")
}

#[test]
fn short_planes_are_refused() {
    let gpu = test_gpu_client();
    let frame = geometry(64, 48, ChromaLayout::Yuv420, SampleFormat::U8);
    let built = ColourBlocks::new(&gpu, frame, 0).expect("the block means allocate");
    let blocks = built.expect("a colour frame has block means");
    let luma_bytes = vec![0_u8; 64 * 48];
    let luma = gpu.upload(&luma_bytes).expect("upload the luma");
    let chroma_bytes = vec![0_u8; 32 * 24];
    let chroma = gpu.upload(&chroma_bytes).expect("upload the chroma");
    let short = short_buffer(&gpu);

    let refused = blocks.queue([&short, &chroma, &chroma], 0);
    assert_mismatch(refused, "luma plane bytes");
    let refused = blocks.queue([&luma, &short, &chroma], 0);
    assert_mismatch(refused, "cb plane bytes");
    let refused = blocks.queue([&luma, &chroma, &short], 0);
    assert_mismatch(refused, "cr plane bytes");
    assert!(
        blocks.read(ColourGrid::Luma, 0).is_none(),
        "a refused frame is not held"
    );
}
