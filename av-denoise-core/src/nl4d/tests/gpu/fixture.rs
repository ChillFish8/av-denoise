use std::f32::consts::TAU;
use std::sync::Arc;

use crate::collab::constants::{cross_frame_accum_scale, dct_noise_profile, kaiser_window};
use crate::nl4d::gpu::pass::{PassConfig, PassFrameInputs, PushStep};
use crate::nl4d::nl4d_pool_ratio;
use crate::nlmeans::ChannelMode;
use crate::noise::{
    DerivedValues,
    IMMERKAER_LANES,
    READING_SIGMA,
    READING_SIGMA_LOW,
    READING_WORDS,
    history_capacity,
};

/// Frames pushed through the stream parity test.
pub(crate) const STREAM_FRAMES: usize = 40;

/// Frame index where a scene cut resets the stream.
pub(crate) const CUT_FRAME: usize = 23;

/// Frame index where a continuation stream opens without head passes.
pub(crate) const CONTINUATION_FRAME: usize = 31;

/// Frame width of the pass chain fixture.
pub(crate) const FIXTURE_WIDTH: u32 = 128;

/// Frame height of the pass chain fixture.
pub(crate) const FIXTURE_HEIGHT: u32 = 96;

/// Spatial search radius used by the pass chain fixture.
const SPATIAL_RADIUS: u32 = 9;

/// Grain standard deviation added to the synthetic panning frames.
const FIXTURE_SIGMA: f32 = 6.0 / 255.0;

/// Minimum motion confidence for temporal members.
const C_MIN: f32 = 0.05;

/// Hard threshold in standard deviations.
const LAMBDA_HT: f32 = 2.7;

/// Kaiser aggregation window beta.
const KAISER_BETA: f32 = 2.0;

/// Pre-recorded frames and front inputs shared by both pass chain twins.
pub(crate) struct PassFixture {
    /// Static geometry and parameters.
    pub config: PassConfig,
    /// Synthetic grainy panning frames pushed in order.
    pub frames: Vec<Vec<f32>>,
    /// Per-push motion and noise inputs uploaded identically by both backends.
    pub schedule: Arc<Vec<PushStep>>,
}

impl PassFixture {
    /// Builds a pure-host fixture without opening CubeCL, for Vulkan validation-layer runs.
    pub(crate) fn synthetic_for_validation(temporal_radius: u32, channels: u32) -> Self {
        let frames = build_stream_frames(FIXTURE_WIDTH, FIXTURE_HEIGHT, channels);
        let blksize = 8u32;
        let blk_step = 8u32;
        let blocks_x = FIXTURE_WIDTH / blk_step;
        let blocks_y = FIXTURE_HEIGHT / blk_step;
        let blocks = blocks_x * blocks_y;
        let mv_stride = blocks * 2;
        let conf_stride = blocks;
        let neighbours = 2 * temporal_radius;
        let total_frames = 1 + 2 * temporal_radius;

        let derived = DerivedValues {
            sigma: [FIXTURE_SIGMA, FIXTURE_SIGMA],
            ..DerivedValues::default()
        };
        let derived_noise = derived.to_words().to_vec();
        let capacity = history_capacity(temporal_radius) as usize;
        let mut history_records = vec![0.0f32; capacity * READING_WORDS as usize];
        for slot in 0..capacity {
            let base = slot * READING_WORDS as usize;
            history_records[base + READING_SIGMA as usize] = FIXTURE_SIGMA;
            history_records[base + READING_SIGMA_LOW as usize] = FIXTURE_SIGMA;
        }
        let history_results = vec![0.0f32; capacity * IMMERKAER_LANES as usize];

        let mv_field = vec![0i32; (neighbours * mv_stride) as usize];
        let confidence = vec![0.9f32; (neighbours * conf_stride) as usize];

        let mut schedule = Vec::with_capacity(STREAM_FRAMES);
        let mut loaded = 0usize;
        let mut passes_run = 0u32;
        let mut is_continuation = false;
        let mut stream_frame = 0u32;

        for push in 0..STREAM_FRAMES {
            if push == CUT_FRAME {
                loaded = 0;
                passes_run = 0;
                is_continuation = false;
                stream_frame = 0;
            }

            if push == CONTINUATION_FRAME {
                loaded = 0;
                passes_run = 0;
                is_continuation = true;
                stream_frame = 0;
            }

            let ring_index = stream_frame;
            stream_frame += 1;
            loaded = (loaded + 1).min(total_frames as usize);

            if loaded < total_frames as usize {
                schedule.push(PushStep {
                    head_passes: Vec::new(),
                    middle_pass: None,
                });
                continue;
            }

            let oldest_frame = ring_index + 1 - total_frames;
            let opens_scene = passes_run == 0 && !is_continuation;
            let mut head_passes = Vec::new();
            if opens_scene {
                for centre in 0..temporal_radius {
                    let centre_frame = oldest_frame + centre;
                    let centre_slot = centre_frame % total_frames;
                    let neighbour_slots = synthetic_neighbour_slots(oldest_frame, centre, total_frames);
                    head_passes.push(PassFrameInputs {
                        centre_slot,
                        centre_frame,
                        mv_field: mv_field.clone(),
                        confidence: confidence.clone(),
                        neighbour_slots,
                        derived_noise: derived_noise.clone(),
                        history_records: history_records.clone(),
                        history_results: history_results.clone(),
                    });
                    passes_run += 1;
                }
            }

            let centre_frame = oldest_frame + temporal_radius;
            let centre_slot = centre_frame % total_frames;
            let neighbour_slots = synthetic_neighbour_slots(oldest_frame, temporal_radius, total_frames);
            let middle = PassFrameInputs {
                centre_slot,
                centre_frame,
                mv_field: mv_field.clone(),
                confidence: confidence.clone(),
                neighbour_slots,
                derived_noise: derived_noise.clone(),
                history_records: history_records.clone(),
                history_results: history_results.clone(),
            };
            passes_run += 1;

            schedule.push(PushStep {
                head_passes,
                middle_pass: Some(middle),
            });
        }

        let config = make_config(
            temporal_radius,
            channels,
            blksize,
            blk_step,
            blocks_x,
            blocks_y,
            mv_stride,
            conf_stride,
        );

        Self {
            config,
            frames,
            schedule: Arc::new(schedule),
        }
    }

    /// Returns a [PassConfig] copy with the requested search and profile flags.
    pub(crate) fn config_with(&self, f16_search: bool, split_search: bool) -> PassConfig {
        let mut config = self.config.clone();
        config.f16_search = f16_search;
        config.split_search = split_search;

        config
    }
}

fn channel_mode_for(channels: u32) -> ChannelMode {
    if channels == 1 {
        ChannelMode::Luma
    } else {
        ChannelMode::Chroma
    }
}

fn synthetic_neighbour_slots(oldest_frame: u32, centre: u32, total_frames: u32) -> Vec<u32> {
    let mut slots = Vec::with_capacity((total_frames - 1) as usize);
    for position in 0..total_frames {
        if position != centre {
            let slot = (oldest_frame + position) % total_frames;
            slots.push(slot);
        }
    }

    slots
}

#[expect(
    clippy::too_many_arguments,
    reason = "assembles the flat PassConfig geometry from the front's motion context"
)]
fn make_config(
    temporal_radius: u32,
    channels: u32,
    blksize: u32,
    blk_step: u32,
    blocks_x: u32,
    blocks_y: u32,
    mv_stride: u32,
    conf_stride: u32,
) -> PassConfig {
    let mode = channel_mode_for(channels);
    let kaiser = kaiser_window(KAISER_BETA).to_vec();
    let dct_profile = dct_noise_profile(0.0).to_vec();

    PassConfig {
        width: FIXTURE_WIDTH,
        height: FIXTURE_HEIGHT,
        channels,
        temporal_radius,
        spatial_radius: SPATIAL_RADIUS,
        f16_search: false,
        split_search: false,
        pooled: true,
        grain_matching: channels == 1,
        grain_data: true,
        blksize,
        blk_step,
        blocks_x,
        blocks_y,
        mv_stride,
        conf_stride,
        c_min: C_MIN,
        lambda_ht: LAMBDA_HT,
        accum_scale: cross_frame_accum_scale(SPATIAL_RADIUS, temporal_radius),
        pool_ratio: nl4d_pool_ratio(mode),
        dct_profile,
        kaiser,
    }
}

/// Builds 40 synthetic grainy panning frames with a scene cut at [CUT_FRAME].
fn build_stream_frames(width: u32, height: u32, channels: u32) -> Vec<Vec<f32>> {
    let mut frames = Vec::with_capacity(STREAM_FRAMES);
    for index in 0..STREAM_FRAMES {
        let frame = synth_pan_frame(width, height, channels, index);
        frames.push(frame);
    }

    frames
}

/// Generates one synthetic grainy panning frame for stream index `index`.
fn synth_pan_frame(width: u32, height: u32, channels: u32, index: usize) -> Vec<f32> {
    let second_scene = index >= CUT_FRAME;
    let scene_t = if second_scene {
        (index - CUT_FRAME) as f32
    } else {
        index as f32
    };
    let pan_x = if second_scene {
        -1.5 * scene_t
    } else {
        2.0 * scene_t
    };
    let pan_y = if second_scene { 1.0 * scene_t } else { -scene_t };
    let freq_x = if second_scene { 5.0 } else { 3.0 };
    let freq_y = if second_scene { 4.0 } else { 2.0 };

    let mut state = 0x517c_c1b7_2722_0a95u64 ^ ((index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let samples = (width * height * channels) as usize;
    let mut frame = Vec::with_capacity(samples);

    for y in 0..height {
        for x in 0..width {
            let u = (x as f32 + pan_x) / width as f32;
            let v = (y as f32 + pan_y) / height as f32;
            let wave_a = (u * freq_x * TAU).sin() * (v * freq_y * TAU).cos();
            let wave_b = ((u + v) * 2.0 * TAU).sin();
            let base = 0.5 + 0.14 * wave_a + 0.06 * wave_b;

            for channel in 0..channels {
                let offset = if channel == 0 { 0.0 } else { 0.04 };
                let noise = next_gaussian(&mut state) * FIXTURE_SIGMA;
                let value = (base + offset + noise).clamp(0.05, 0.95);
                frame.push(value);
            }
        }
    }

    frame
}

fn next_uniform(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6_364_136_223_846_793_005);
    *state = state.wrapping_add(1_442_695_040_888_963_407);
    let bits = (*state >> 40) as u32;

    (bits as f32 + 0.5) / (1u32 << 24) as f32
}

fn next_gaussian(state: &mut u64) -> f32 {
    let u1 = next_uniform(state).max(1.0e-7);
    let u2 = next_uniform(state);
    let radius = (-2.0 * u1.ln()).sqrt();
    let angle = TAU * u2;

    radius * angle.cos()
}
