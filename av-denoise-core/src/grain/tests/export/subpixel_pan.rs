use std::f32::consts::PI;

use super::{
    FOUR_TWO_ZERO,
    GRID_CHROMA_HEIGHT,
    GRID_CHROMA_WIDTH,
    GRID_FRAMES,
    GRID_HEIGHT,
    GRID_WIDTH,
    frames_counted,
    lags_per_pixel,
    make_client,
    merged_chroma_table,
    merged_table,
    total_pixels,
    unbiased_lag_correlation,
};
use crate::bench_api::HostIo;
use crate::engine::align::StorageAlign;
use crate::front::lookahead_frames;
use crate::grain::chunk::TableSums;
use crate::grain::tests::synthetic::gaussian_field;
use crate::motion::luma_ring::LumaMotionRing;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::shared::SharedMotion;
use crate::nl4d::{Nl4dDenoiser, Nl4dParams};
use crate::options::ChannelMode;
use crate::testing::signals::centre;

const PAN_SIGMA: f32 = 10.0 / 255.0;
const LUMA_PAN_STEP: f32 = 0.35;
const CHROMA_PAN_STEP: f32 = 0.175;
const LUMA_TILE: f32 = 96.0;
const TILE_TRANSITION: f32 = 2.0;
const VARIANCE_INFLATION_LIMIT: f64 = 1.15;
const TRUE_VARIANCE_TOLERANCE: f64 = 0.15;
const LAG_CORR_TOLERANCE: f64 = 0.08;

struct PlaneMeasurement {
    table: TableSums,
    frames: u32,
    width: u32,
    height: u32,
}

struct ClipMeasurement {
    luma: PlaneMeasurement,
    cb: PlaneMeasurement,
    cr: PlaneMeasurement,
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let norm = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    norm * norm * (3.0 - 2.0 * norm)
}

/// Evaluates the clean mixed-patch scene at continuous luma coordinates `(luma_x, luma_y)`.
///
/// Even tiles are flat mid-gray (`0.5`). Odd tiles carry high-contrast multi-frequency sine
/// texture whose uncompensated sub-pixel pan residual would decisively inflate variance and bias
/// spatial correlations if leaked, smoothly windowed at tile borders so sub-pixel pans shift
/// continuously without nearest-neighbor stepping.
fn mixed_patch_clean(luma_x: f32, luma_y: f32) -> f32 {
    let tile_x = (luma_x / LUMA_TILE).floor() as i32;
    let tile_y = (luma_y / LUMA_TILE).floor() as i32;
    if (tile_x + tile_y).rem_euclid(2) == 0 {
        return 0.5;
    }

    let local_x = luma_x.rem_euclid(LUMA_TILE);
    let local_y = luma_y.rem_euclid(LUMA_TILE);
    let dist_x = local_x.min(LUMA_TILE - local_x);
    let dist_y = local_y.min(LUMA_TILE - local_y);
    let envelope = smoothstep(0.0, TILE_TRANSITION, dist_x) * smoothstep(0.0, TILE_TRANSITION, dist_y);
    let wave_a = (2.0 * PI * luma_x / 6.0).sin();
    let wave_b = (2.0 * PI * (luma_x + luma_y) / 8.0).sin();

    0.5 + envelope * (0.22 * wave_a + 0.10 * wave_b)
}

fn mixed_patch_plane(width: u32, height: u32, scale: f32, offset: f32, seed: u64) -> Vec<f32> {
    let grain = gaussian_field(width as usize, height as usize, seed);
    let mut plane = Vec::with_capacity(grain.len());

    for row in 0..height {
        let luma_y = scale * row as f32;
        for col in 0..width {
            let luma_x = scale * (col as f32 + offset);
            let clean = mixed_patch_clean(luma_x, luma_y);
            let sample = grain[(row * width + col) as usize] as f32;
            plane.push((clean + PAN_SIGMA * sample).clamp(0.0, 1.0));
        }
    }

    plane
}

fn run_mixed_patch_clip(luma_pan: f32, chroma_pan: f32) -> ClipMeasurement {
    let client = make_client();
    let luma_params = Nl4dParams {
        grain_data: true,
        ..Nl4dParams::default()
    };
    let chroma_params = Nl4dParams {
        channels: ChannelMode::Chroma,
        grain_data: true,
        ..Nl4dParams::default()
    };

    let align = StorageAlign::from_gpu_client(&client);
    let radius = chroma_params.temporal_radius;
    let grid = fine_motion_ctx(GRID_CHROMA_WIDTH, GRID_CHROMA_HEIGHT, 0, align);
    let window_slots = LumaMotionRing::window_slots_for(radius, 0);
    let reading_slots = lookahead_frames(radius);
    let ring = LumaMotionRing::new(
        &client,
        &grid,
        radius,
        FOUR_TWO_ZERO,
        window_slots,
        reading_slots,
        true,
    )
    .expect("luma motion ring");
    let (luma_motion, chroma_motion) = SharedMotion::pair(Some(ring));

    let mut luma = Nl4dDenoiser::new(&client, luma_params, GRID_WIDTH, GRID_HEIGHT).expect("luma pass");
    let mut chroma = Nl4dDenoiser::new(&client, chroma_params, GRID_CHROMA_WIDTH, GRID_CHROMA_HEIGHT)
        .expect("chroma pass");

    luma.set_shared_motion(luma_motion).expect("luma motion");
    chroma.set_shared_motion(chroma_motion).expect("chroma motion");

    for frame_index in 0..GRID_FRAMES as u32 {
        let luma_offset = luma_pan * frame_index as f32;
        let chroma_offset = chroma_pan * frame_index as f32;
        let seed = 3 * frame_index as u64 + 1200;
        let luma_frame = mixed_patch_plane(GRID_WIDTH, GRID_HEIGHT, 1.0, luma_offset, seed);
        let cb_plane = mixed_patch_plane(
            GRID_CHROMA_WIDTH,
            GRID_CHROMA_HEIGHT,
            2.0,
            chroma_offset,
            seed + 1,
        );
        let cr_plane = mixed_patch_plane(
            GRID_CHROMA_WIDTH,
            GRID_CHROMA_HEIGHT,
            2.0,
            chroma_offset,
            seed + 2,
        );
        let chroma_frame: Vec<f32> = cb_plane
            .iter()
            .zip(&cr_plane)
            .flat_map(|(&cb_sample, &cr_sample)| [cb_sample, cr_sample])
            .collect();

        luma.push_frame(&luma_frame);
        luma.denoise().expect("luma denoise");

        let centred_chroma = centre(&chroma_frame, 2);
        chroma.push_frame(&centred_chroma);
        chroma.denoise().expect("chroma denoise");
    }

    let luma_chunks = luma.drain_grain_chunks().expect("luma drain");
    let chroma_chunks = chroma.drain_grain_chunks().expect("chroma drain");
    let luma_frames = frames_counted(&luma_chunks);
    let chroma_frames = frames_counted(&chroma_chunks);

    ClipMeasurement {
        luma: PlaneMeasurement {
            table: merged_table(&luma_chunks),
            frames: luma_frames,
            width: GRID_WIDTH,
            height: GRID_HEIGHT,
        },
        cb: PlaneMeasurement {
            table: merged_chroma_table(&chroma_chunks, 0),
            frames: chroma_frames,
            width: GRID_CHROMA_WIDTH,
            height: GRID_CHROMA_HEIGHT,
        },
        cr: PlaneMeasurement {
            table: merged_chroma_table(&chroma_chunks, 1),
            frames: chroma_frames,
            width: GRID_CHROMA_WIDTH,
            height: GRID_CHROMA_HEIGHT,
        },
    }
}

#[test]
fn slow_subpixel_pan_on_textured_patches_does_not_inflate_grain_reading() {
    let still = run_mixed_patch_clip(0.0, 0.0);
    let pan = run_mixed_patch_clip(LUMA_PAN_STEP, CHROMA_PAN_STEP);
    let true_variance = (PAN_SIGMA as f64).powi(2);

    let planes = [
        ("luma", &still.luma, &pan.luma),
        ("Cb", &still.cb, &pan.cb),
        ("Cr", &still.cr, &pan.cr),
    ];

    for (label, still_plane, pan_plane) in planes {
        let still_pixels = total_pixels(&still_plane.table);
        let pan_pixels = total_pixels(&pan_plane.table);
        let still_flat_cap =
            0.5 * still_plane.frames as f64 * (still_plane.width * still_plane.height) as f64;
        let pan_flat_cap = 0.5 * pan_plane.frames as f64 * (pan_plane.width * pan_plane.height) as f64;

        assert!(still_pixels > 0.0, "{label}: expected accepted still pixels");
        assert!(pan_pixels > 0.0, "{label}: expected accepted slow-pan pixels");
        assert!(
            still_pixels < still_flat_cap,
            "{label}: still pixels {still_pixels} should stay below flat-tile cap {still_flat_cap}"
        );
        assert!(
            pan_pixels < pan_flat_cap,
            "{label}: slow-pan pixels {pan_pixels} should stay below flat-tile cap {pan_flat_cap}"
        );
        assert!(
            pan_pixels >= 0.5 * still_pixels,
            "{label}: slow-pan pixels {pan_pixels} should be at least half of still {still_pixels}"
        );

        let still_var = lags_per_pixel(&still_plane.table)[0];
        let pan_var = lags_per_pixel(&pan_plane.table)[0];
        let inflation_ratio = pan_var / still_var;

        assert!(
            inflation_ratio <= VARIANCE_INFLATION_LIMIT,
            "{label}: slow-pan variance {pan_var:.6e} inflated vs still {still_var:.6e} (ratio {inflation_ratio:.4})"
        );
        assert!(
            (still_var / true_variance - 1.0).abs() <= TRUE_VARIANCE_TOLERANCE,
            "{label}: still variance {still_var:.6e} far from true sigma^2 {true_variance:.6e}"
        );
        assert!(
            (pan_var / true_variance - 1.0).abs() <= TRUE_VARIANCE_TOLERANCE,
            "{label}: slow-pan variance {pan_var:.6e} far from true sigma^2 {true_variance:.6e}"
        );

        for (dy, dx) in [(0, 1), (1, 0)] {
            let still_corr = unbiased_lag_correlation(&still_plane.table, dy, dx);
            let pan_corr = unbiased_lag_correlation(&pan_plane.table, dy, dx);

            assert!(
                pan_corr.abs() < LAG_CORR_TOLERANCE,
                "{label}: slow-pan lag ({dy}, {dx}) correlation {pan_corr:.4} exceeds tolerance"
            );
            assert!(
                (pan_corr - still_corr).abs() < LAG_CORR_TOLERANCE,
                "{label}: slow-pan lag ({dy}, {dx}) correlation {pan_corr:.4} drifted from still {still_corr:.4}"
            );
        }
    }
}
