use cubecl::prelude::*;
use cubecl::server::Handle;

use super::helpers::make_client;
use super::models::ModelFitter;
use crate::engine::align::StorageAlign;
use crate::motion::{LumaMotionRing, MotionCtx, RingRole, SharedMotion, Subsampling};
use crate::nlmeans::denoiser::{BufferSize, front_buffer_sizes};
use crate::nlmeans::*;

// Odd dimensions leave ragged block grids and unaligned slots, so every padding rule is exercised.
const WIDTH: u32 = 101;
const HEIGHT: u32 = 67;
const FOUR_TWO_ZERO: Subsampling = Subsampling {
    shift_x: 1,
    shift_y: 1,
};

fn allocated_elements(handle: Option<&Handle>) -> Option<u64> {
    handle.map(|handle| handle.size_in_used() / 4)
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

fn assert_front_sizes_match(client: &Client, params: NlmParams, motion: Option<SharedMotion>) {
    let reads_luma_motion = motion.as_ref().is_some_and(SharedMotion::reads_luma_motion);
    let sizes = front_buffer_sizes(client, &params, WIDTH, HEIGHT, reads_luma_motion);
    let mut denoiser = NlmDenoiser::new(client, params, WIDTH, HEIGHT);
    if let Some(motion) = motion {
        denoiser.set_shared_motion(motion);
    }

    // The sizes count the curve batch and the spectrum, which only these settings allocate.
    denoiser.set_luma_noise_fields(true);
    denoiser.set_frame_spectrum(true);

    let truemotion = denoiser.truemotion_bufs.as_ref();
    let truemotion_seeds = truemotion.map(|[seeds, _, _]| seeds);
    let truemotion_field = truemotion.map(|[_, field, _]| field);
    let truemotion_changes = truemotion.map(|[_, _, changes]| changes);

    let noise = denoiser.measured_noise();
    let partials = noise.map(|noise| noise.partials());
    let stats = noise.and_then(|noise| noise.stats());
    let reading_buffers = noise.map(|noise| noise.buffers_for_test()).unwrap_or_default();

    let front_pairs = [
        ("noise partials ring", partials),
        ("temporal stats ring", stats),
        ("motion field", denoiser.mv_field_buf.as_ref()),
        ("truemotion seeds", truemotion_seeds),
        ("truemotion field", truemotion_field),
        ("truemotion changes", truemotion_changes),
        ("motion pyramid ring", denoiser.pyramid_input.as_ref()),
        ("motion pair ring", denoiser.pair_ring_buf.as_ref()),
        ("motion escalation state", denoiser.escalation_buf.as_ref()),
        ("confidence", denoiser.confidence_buf.as_ref()),
        ("confidence pyramid ring", denoiser.confidence_pyramid.as_ref()),
        (
            "confidence vector scratch",
            denoiser.confidence_mv_scratch.as_ref(),
        ),
    ];
    let mut pairs = front_pairs.to_vec();
    pairs.extend(reading_buffers);

    let lookahead_buffers = denoiser
        .lookahead
        .as_ref()
        .map(|lookahead| lookahead.buffers_for_test());
    pairs.extend(lookahead_buffers.into_iter().flatten());

    for &(name, handle) in &pairs {
        let allocated = allocated_elements(handle);
        let expected = computed(&sizes.buffers, name);
        assert_eq!(expected, allocated, "{name}");
    }

    for (name, _) in &sizes.buffers {
        let known = pairs.iter().any(|(pair_name, _)| pair_name == name);
        assert!(known, "{name} has no allocation to compare against");
    }
}

fn hq_params(temporal_radius: u32, motion_compensation: MotionCompensationMode) -> NlmParams {
    NlmParams {
        temporal_radius,
        motion_compensation,
        hq: Some(HqParams::default()),
        ..NlmParams::default()
    }
}

#[test]
fn chained_motion_sizes_match_the_allocations() {
    let motion = MotionCompensationMode::Mvtools {
        blksize: 16,
        overlap: 8,
        search_radius: 4,
        max_search_escalation: 8,
        pyramid_levels: 3,
        estimation: MotionEstimation::chained_default(),
    };
    let params = hq_params(3, motion);

    assert_sizes_match_allocations(params);
}

#[test]
fn luma_motion_reader_sizes_match_the_allocations() {
    let client = make_client();
    let motion = MotionCompensationMode::Mvtools {
        blksize: 16,
        overlap: 8,
        search_radius: 4,
        max_search_escalation: 8,
        pyramid_levels: 3,
        estimation: MotionEstimation::chained_default(),
    };
    let params = hq_params(3, motion);
    let align = StorageAlign::from_client(&client);
    let motion_ctx = MotionCtx::new(motion, WIDTH, HEIGHT, align).expect("a searching mode");
    let ring = LumaMotionRing::new(&client, &motion_ctx, params.temporal_radius, FOUR_TWO_ZERO);
    let fitter = ModelFitter::new(&client, WIDTH, HEIGHT, motion);
    let shared = SharedMotion {
        luma_motion: Some(RingRole::Reader(ring)),
        ..fitter.motion()
    };

    assert_front_sizes_match(&client, params, Some(shared));
}

#[test]
fn direct_motion_sizes_match_the_allocations() {
    let motion = MotionCompensationMode::mvtools_default();
    let params = hq_params(1, motion);

    assert_sizes_match_allocations(params);
}

#[test]
fn confidence_only_sizes_match_the_allocations() {
    let params = hq_params(2, MotionCompensationMode::None);

    assert_sizes_match_allocations(params);
}

#[test]
fn spatial_sizes_match_the_allocations() {
    let params = hq_params(0, MotionCompensationMode::None);

    assert_sizes_match_allocations(params);
}
