use super::{UNWRITTEN, gpu_align, hashed_values};
use crate::engine::align::StorageAlign;
use crate::gpu::parity::{assert_same_bits, assert_within};
use crate::gpu::{GpuClient, GpuError};
use crate::motion::global::{HIGH_PASS_RADIUS, PYRAMID_SLOTS};
use crate::motion::gpu::producer_kernels::{high_pass_into, run_block_means, run_model_identity};
use crate::motion::gpu::pyramid::PyramidSlot;
use crate::motion::pyramid::pyramid_slot_byte_offset;
use crate::motion::{MAX_PYRAMID_LEVELS, MODEL_WORDS, MotionCtx, pyramid_pixels_per_frame};
use crate::testing::test_gpu_client;

const BLKSIZE: u32 = 16;
const STEP: u32 = 8;
const SEARCH_RADIUS: u32 = 4;

/// The pyramid slot each high-pass test writes, the last.
const SLOT: u32 = PYRAMID_SLOTS - 1;

/// The model ring slots of the identity tests.
const RING_DEPTH: u32 = 4;

/// The tolerance of the host references, whose rounding may differ from the kernels' in the last
/// bit.
const HOST_TOLERANCE: f32 = 1.0e-6;

/// The producer's deep search over a `width` by `height` frame.
fn producer_ctx(width: u32, height: u32, align: StorageAlign) -> MotionCtx {
    MotionCtx::new(
        BLKSIZE,
        STEP,
        SEARCH_RADIUS,
        MAX_PYRAMID_LEVELS,
        width,
        height,
        align,
    )
}

/// The words of `sad`, three confidence strides, every one unwritten.
fn unwritten_sad(ctx: &MotionCtx) -> Vec<f32> {
    let words = 3 * ctx.conf_stride() as usize;
    vec![UNWRITTEN; words]
}

fn rust_gpu_block_means(
    client: &GpuClient,
    ctx: &MotionCtx,
    width: u32,
    height: u32,
    luma: &[f32],
) -> Vec<f32> {
    let luma = client.upload_read_only(luma).expect("upload the luma");
    let sad_words = unwritten_sad(ctx);
    let sad = client.upload(&sad_words).expect("upload the sad");

    let queued = run_block_means(client, ctx, width, height, &luma, &sad);
    queued.expect("the block means queue");

    client.read(&sad).expect("read the sad")
}

#[test]
fn block_means_average_each_clamped_block_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (41, 27);
    let align = gpu_align(&gpu);
    let ctx = producer_ctx(width, height, align);
    let luma = hashed_values((width * height) as usize, 0x3ea);

    let got = rust_gpu_block_means(&gpu, &ctx, width, height, &luma);

    let mut expected = unwritten_sad(&ctx);
    let means_start = 2 * ctx.conf_stride() as usize;
    let inverse_pixels = 1.0_f32 / (BLKSIZE * BLKSIZE) as f32;
    for block in 0..ctx.blocks_x * ctx.blocks_y {
        let origin_x = (block % ctx.blocks_x) * STEP;
        let origin_y = (block / ctx.blocks_x) * STEP;
        let mut total = 0.0_f32;

        for pixel_y in 0..BLKSIZE {
            let source_y = (origin_y + pixel_y).min(height - 1);
            for pixel_x in 0..BLKSIZE {
                let source_x = (origin_x + pixel_x).min(width - 1);
                total += luma[(source_y * width + source_x) as usize];
            }
        }

        expected[means_start + block as usize] = total * inverse_pixels;
    }

    assert_within("block means", &expected, &got, HOST_TOLERANCE);
}

/// The row averages and the pyramid after one high pass.
struct HighPassed {
    /// The luma averaged along each row.
    rows: Vec<f32>,
    /// Every pyramid word.
    pyramid: Vec<f32>,
}

fn rust_gpu_high_pass(
    client: &GpuClient,
    ctx: &MotionCtx,
    width: u32,
    height: u32,
    luma: &[f32],
) -> HighPassed {
    let pixels = luma.len();
    let luma = client.upload_read_only(luma).expect("upload the luma");
    let rows_words = vec![UNWRITTEN; pixels];
    let rows = client.upload(&rows_words).expect("upload the rows");
    let per_frame = pyramid_pixels_per_frame(width, height, ctx.pyramid_levels, ctx.align);
    let pyramid_words = vec![UNWRITTEN; per_frame * PYRAMID_SLOTS as usize];
    let pyramid = client.upload(&pyramid_words).expect("upload the pyramid");
    let slot = PyramidSlot {
        width,
        height,
        frame_count: PYRAMID_SLOTS,
        slot: SLOT,
        align: ctx.align,
    };
    let level0 = slot.range(&pyramid, 0);

    let queued = high_pass_into(client, &luma, &rows, level0, width, height);
    queued.expect("the high pass queues");

    HighPassed {
        rows: client.read(&rows).expect("read the rows"),
        pyramid: client.read(&pyramid).expect("read the pyramid"),
    }
}

/// The mean of the taps [HIGH_PASS_RADIUS] either side of `centre`, clamped to `0..len`, read
/// with `at`.
fn host_box(centre: u32, len: u32, at: impl Fn(u32) -> f32) -> f32 {
    let taps = 2 * HIGH_PASS_RADIUS + 1;
    let inverse_taps = 1.0_f32 / taps as f32;
    let mut total = 0.0_f32;

    for tap in 0..taps {
        let source = centre as i32 + tap as i32 - HIGH_PASS_RADIUS as i32;
        let clamped = source.clamp(0, len as i32 - 1) as u32;
        total += at(clamped);
    }

    total * inverse_taps
}

#[test]
fn high_pass_removes_the_local_box_mean_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (29, 23);
    let align = gpu_align(&gpu);
    let ctx = producer_ctx(width, height, align);
    let luma = hashed_values((width * height) as usize, 0x77);

    let got = rust_gpu_high_pass(&gpu, &ctx, width, height, &luma);

    let mut rows = Vec::with_capacity(luma.len());
    for y in 0..height {
        for x in 0..width {
            let mean = host_box(x, width, |column| luma[(y * width + column) as usize]);
            rows.push(mean);
        }
    }

    let mut high_passed = Vec::with_capacity(luma.len());
    for y in 0..height {
        for x in 0..width {
            let mean = host_box(y, height, |row| rows[(row * width + x) as usize]);
            let sample = luma[(y * width + x) as usize];
            high_passed.push(sample - mean);
        }
    }

    let offset_bytes = pyramid_slot_byte_offset(width, height, PYRAMID_SLOTS, 0, SLOT, ctx.align);
    let start = offset_bytes as usize / size_of::<f32>();
    let level0 = &got.pyramid[start..start + luma.len()];
    assert_within("rows", &rows, &got.rows, HOST_TOLERANCE);
    assert_within("level 0", &high_passed, level0, HOST_TOLERANCE);
}

fn rust_gpu_identity(client: &GpuClient, models: &[f32], slot: u32) -> Result<Vec<f32>, GpuError> {
    let ring = client.upload(models)?;
    run_model_identity(client, &ring, slot)?;

    client.read(&ring)
}

/// A model ring whose every word is distinct.
fn hashed_ring() -> Vec<f32> {
    let words = (RING_DEPTH * MODEL_WORDS) as usize;
    (0..words).map(|word| 10.5 + word as f32).collect()
}

#[test]
fn model_identity_writes_only_its_slot_on_rust_gpu() {
    let gpu = test_gpu_client();
    let models = hashed_ring();
    let slot = 2;

    let identity = rust_gpu_identity(&gpu, &models, slot);
    let got = identity.expect("the identity queues");

    let mut expected = models.clone();
    let base = (slot * MODEL_WORDS) as usize;
    expected[base..base + MODEL_WORDS as usize].copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 0.0]);
    assert_same_bits("ring", &expected, &got);
}

#[test]
fn a_model_slot_past_the_ring_is_refused() {
    let gpu = test_gpu_client();
    let models = hashed_ring();

    let refused = rust_gpu_identity(&gpu, &models, RING_DEPTH);
    assert!(
        matches!(refused, Err(GpuError::BindingRange { .. })),
        "a slot past the ring gave {refused:?}"
    );
}
