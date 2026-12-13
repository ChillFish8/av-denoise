use super::helpers::make_client;
use crate::engine::align::StorageAlign;
use crate::front::{BufferSize, front_buffer_sizes, lookahead_frames};
use crate::gpu::{GpuBuffer, GpuClient};
use crate::motion::Subsampling;
use crate::motion::luma_ring::{LumaMotionRing, RingRole};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::shared::SharedMotion;
use crate::nlmeans::denoiser::front_params_from_nlm;
use crate::nlmeans::*;
use crate::options::*;
use crate::testing::models::ModelFitter;

// Odd dimensions leave ragged block grids and unaligned slots, so every padding rule is exercised.
const WIDTH: u32 = 101;
const HEIGHT: u32 = 67;
const FOUR_TWO_ZERO: Subsampling = Subsampling {
    shift_x: 1,
    shift_y: 1,
};
/// The motion pass allocates these on its first frame, so they have no allocation to compare.
const PASS_BUFFERS: [&str; 9] = [
    "motion pass vectors",
    "motion pass offsets",
    "motion pass costs",
    "motion pass stats",
    "motion pass plane",
    "gathered motion field",
    "gathered confidence",
    "look-ahead reading field",
    "look-ahead reading confidence",
];

fn allocated_elements(buffer: Option<&GpuBuffer>) -> Option<u64> {
    buffer.map(|buffer| buffer.bytes() / 4)
}

/// The front end's computed count for `name`, which must appear exactly once.
fn computed(buffers: &[BufferSize], name: &str) -> Option<u64> {
    let mut matching = buffers.iter().filter(|(buffer, _)| *buffer == name);
    let (_, elements) = matching.next()?;
    assert!(matching.next().is_none(), "{name} listed twice");

    *elements
}

fn assert_sizes_match_allocations(params: NlmParams) {
    let client = make_client();
    assert_front_sizes_match(&client, params, None);
}

fn assert_front_sizes_match(client: &GpuClient, params: NlmParams, motion: Option<SharedMotion>) {
    let reads_luma_motion = motion.as_ref().is_some_and(SharedMotion::reads_luma_motion);
    let front_params = front_params_from_nlm(&params);
    let sizes = front_buffer_sizes(client, &front_params, WIDTH, HEIGHT, reads_luma_motion);
    let mut denoiser = NlmDenoiser::new(client, params, WIDTH, HEIGHT).expect("build denoiser");
    if let Some(motion) = motion {
        denoiser.set_shared_motion(motion).expect("set shared motion");
    }

    // The sizes count the spectrum, which only this setting allocates.
    denoiser.set_frame_spectrum(true).expect("set frame spectrum");

    let noise = denoiser.measured_noise();
    let partials = noise.and_then(|noise| noise.partials());
    let stats = noise.and_then(|noise| noise.stats());
    let reading_buffers = noise.map(|noise| noise.buffers_for_test()).unwrap_or_default();

    let front_pairs = [
        ("noise partials ring", partials),
        ("temporal stats ring", stats),
        ("motion pyramid ring", denoiser.front.pyramid_input.as_ref()),
    ];
    let mut pairs = front_pairs.to_vec();
    pairs.extend(reading_buffers);

    let lookahead_buffers = denoiser
        .front
        .lookahead
        .as_ref()
        .map(|lookahead| lookahead.buffers_for_test());
    pairs.extend(lookahead_buffers.into_iter().flatten());

    for &(name, handle) in &pairs {
        let allocated = allocated_elements(handle);
        let expected = computed(&sizes.buffers, name);
        assert_eq!(expected, allocated, "{name}");
    }

    let runs_motion = denoiser.front.frame_pass.is_some();
    let has_neighbours = denoiser.params.temporal_radius > 0;
    for name in PASS_BUFFERS {
        let counted = sizes.buffers.iter().any(|(buffer, _)| *buffer == name);
        let gathered = name.starts_with("gathered");
        let allocated = runs_motion && (has_neighbours || !gathered);
        let expected = allocated && (!reads_luma_motion || name.contains("field"));
        assert_eq!(counted, expected, "{name}");
    }

    for (name, _) in &sizes.buffers {
        let known = pairs.iter().any(|(pair_name, _)| pair_name == name) || PASS_BUFFERS.contains(name);
        assert!(known, "{name} has no allocation to compare against");
    }
}

fn hq_params(temporal_radius: u32) -> NlmParams {
    NlmParams {
        temporal_radius,
        hq: Some(HqParams::default()),
        ..NlmParams::default()
    }
}

#[test]
fn radius_three_motion_sizes_match_the_allocations() {
    let params = hq_params(3);

    assert_sizes_match_allocations(params);
}

#[test]
fn luma_motion_reader_sizes_match_the_allocations() {
    let client = make_client();
    let params = hq_params(3);
    let align = StorageAlign::from_gpu_client(&client);
    let grid = fine_motion_ctx(WIDTH, HEIGHT, 0, align);
    let reading_slots = lookahead_frames(params.temporal_radius);
    let ring = LumaMotionRing::new(
        &client,
        &grid,
        params.temporal_radius,
        FOUR_TWO_ZERO,
        reading_slots,
        false,
    )
    .expect("build luma motion ring");
    let fitter = ModelFitter::new(&client, WIDTH, HEIGHT);
    let shared = SharedMotion {
        luma_motion: Some(RingRole::Reader(ring)),
        ..fitter.motion()
    };

    assert_front_sizes_match(&client, params, Some(shared));
}

#[test]
fn radius_one_motion_sizes_match_the_allocations() {
    let params = hq_params(1);

    assert_sizes_match_allocations(params);
}

#[test]
fn fast_temporal_sizes_match_the_allocations() {
    let params = NlmParams {
        temporal_radius: 2,
        ..NlmParams::default()
    };

    assert_sizes_match_allocations(params);
}

#[test]
fn spatial_sizes_match_the_allocations() {
    let params = hq_params(0);

    assert_sizes_match_allocations(params);
}

#[test]
fn chroma_motion_sizes_match_the_allocations() {
    let params = NlmParams {
        channels: ChannelMode::Chroma,
        ..hq_params(2)
    };

    assert_sizes_match_allocations(params);
}
