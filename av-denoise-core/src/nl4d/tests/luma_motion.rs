use cubecl::prelude::*;

use super::helpers::make_client;
use super::noise_reading::{frame_sigma, moved_share};
use crate::bench_api::HostIo;
use crate::engine::align::StorageAlign;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::pass::ring::pass_reach;
use crate::motion::{LumaMotionRing, MotionCtx, RingRole, SharedMotion, Subsampling};
use crate::nl4d::denoiser::buffer_sizes;
use crate::nl4d::{MotionSnapshot, Nl4dDenoiser, Nl4dParams};
use crate::nlmeans::denoiser::lookahead_frames;
use crate::nlmeans::tests::helpers::{interleave_planes, panning_frames, raw_reading_sigma};
use crate::nlmeans::tests::luma_motion::{flat_chroma, panning_luma};
use crate::nlmeans::tests::models::{ModelFitter, matched_flags, mean_over_blocks, stays_inside};
use crate::nlmeans::{ChannelMode, NlmParams};

const WIDTH: u32 = 192;
const HEIGHT: u32 = 96;
const CHROMA_WIDTH: u32 = WIDTH / 2;
const CHROMA_HEIGHT: u32 = HEIGHT / 2;
/// An even luma pan, so the chroma pan is a whole number of chroma pixels.
const PAN: u32 = 4;
const SIGMA: f32 = 2.0 / 255.0;
const FRAMES: usize = 12 + lookahead_frames(2) as usize;
/// Chroma pixels a scored block keeps from the plane's edge after moving.
const MARGIN: u32 = 2;
const FOUR_TWO_ZERO: Subsampling = Subsampling {
    shift_x: 1,
    shift_y: 1,
};

fn chroma_params() -> Nl4dParams {
    let defaults = Nl4dParams::default();
    let nlm = NlmParams {
        channels: ChannelMode::Chroma,
        ..defaults.nlm
    };

    Nl4dParams { nlm, ..defaults }
}

fn ring(client: &Client, params: &Nl4dParams) -> LumaMotionRing {
    let align = StorageAlign::from_client(client);
    let mode = params.nlm.motion_compensation;
    let chroma_ctx = MotionCtx::new(mode, CHROMA_WIDTH, CHROMA_HEIGHT, align).expect("a searching mode");

    let ring = LumaMotionRing::new(client, &chroma_ctx, params.temporal_radius, FOUR_TWO_ZERO);
    let grid = fine_motion_ctx(CHROMA_WIDTH, CHROMA_HEIGHT, 0, align);

    let reading_slots = lookahead_frames(params.temporal_radius);

    ring.for_motion_pass(client, &grid, reading_slots)
}

/// Streams a panning luma clip and a flat chroma clip, with the chroma pass reading luma motion when
/// `shared`, and returns the luma and chroma passes.
fn stream_passes(shared: bool) -> (Nl4dDenoiser, Nl4dDenoiser) {
    let client = make_client();
    let luma_params = Nl4dParams::default();
    let chroma_params = chroma_params();
    let mode = luma_params.nlm.motion_compensation;
    let mut fitter = ModelFitter::new(&client, WIDTH, HEIGHT, mode);
    let ring = ring(&client, &chroma_params);
    let mut luma = Nl4dDenoiser::new(&client, luma_params, WIDTH, HEIGHT).expect("luma pass");
    let mut chroma =
        Nl4dDenoiser::new(&client, chroma_params, CHROMA_WIDTH, CHROMA_HEIGHT).expect("chroma pass");

    if shared {
        let writer = RingRole::Writer(ring.clone());
        let reader = RingRole::Reader(ring);
        let luma_motion = shared_motion(&fitter, writer);
        let chroma_motion = shared_motion(&fitter, reader);
        luma.set_shared_motion(luma_motion);
        chroma.set_shared_motion(chroma_motion);
    }

    let luma_clip = panning_luma(WIDTH, HEIGHT, PAN, SIGMA, FRAMES);
    let chroma_clip = flat_chroma(CHROMA_WIDTH, CHROMA_HEIGHT, SIGMA, FRAMES);
    for (luma_frame, chroma_frame) in luma_clip.iter().zip(&chroma_clip) {
        fitter.fit(luma_frame);
        luma.push_frame(luma_frame);
        luma.denoise().expect("luma denoise");
        chroma.push_frame(chroma_frame);
        chroma.denoise().expect("chroma denoise");
    }

    (luma, chroma)
}

/// The chroma pass's last motion field, streamed as [stream_passes] does.
fn chroma_motion(shared: bool) -> MotionSnapshot {
    let (_, chroma) = stream_passes(shared);

    chroma.motion_snapshot().expect("a chroma pass ran")
}

/// The share of blocks inside both frames whose vector is within a chroma pixel of the mapped pan,
/// for each neighbour.
fn followed_shares(snapshot: &MotionSnapshot) -> Vec<f32> {
    let fields = snapshot.offsets.iter().zip(&snapshot.vectors);

    fields
        .map(|(&offset, vectors)| {
            let shift_x = -((PAN / 2) as i32) * offset;
            let matched = matched_flags(vectors, [shift_x, 0]);
            let inside = |col: u32, row: u32| {
                let origin_x = col * snapshot.step;
                let origin_y = row * snapshot.step;
                let inside_x = stays_inside(origin_x, snapshot.blksize, shift_x, CHROMA_WIDTH, MARGIN);
                let inside_y = stays_inside(origin_y, snapshot.blksize, 0, CHROMA_HEIGHT, MARGIN);
                inside_x && inside_y
            };

            mean_over_blocks(&matched, snapshot.blocks_x, snapshot.blocks_y, inside)
        })
        .collect()
}

/// The camera models of `fitter`, playing `role` in a luma motion ring.
fn shared_motion(fitter: &ModelFitter, role: RingRole) -> SharedMotion {
    let motion = fitter.motion();

    SharedMotion {
        luma_motion: Some(role),
        ..motion
    }
}

#[test]
fn the_chroma_pass_uses_luma_vectors() {
    let unshared = chroma_motion(false);
    let unshared_shares = followed_shares(&unshared);
    let misses = unshared_shares.iter().any(|&share| share < 0.5);
    assert!(
        misses,
        "test premise: a chroma search on flat chroma misses the pan, got {unshared_shares:?}"
    );

    let shared = chroma_motion(true);
    let shares = followed_shares(&shared);
    for (neighbour, &share) in shares.iter().enumerate() {
        assert_eq!(share, 1.0, "neighbour {neighbour}, all {shares:?}");
    }
}

#[test]
fn a_chroma_front_reading_luma_motion_runs_no_pass() {
    let (luma, chroma) = stream_passes(true);

    assert!(luma.front_for_test().runs_own_pass_for_test());
    assert!(!chroma.front_for_test().runs_own_pass_for_test());
}

#[test]
fn a_chroma_reader_counts_no_pass_buffers() {
    let client = make_client();
    let params = chroma_params();
    let reader = buffer_sizes(&client, &params, CHROMA_WIDTH, CHROMA_HEIGHT, true);
    let writer = buffer_sizes(&client, &params, CHROMA_WIDTH, CHROMA_HEIGHT, false);
    let counts = |sizes: &[(&str, Option<u64>)], name: &str| sizes.iter().any(|(entry, _)| *entry == name);

    for name in ["motion pass vectors", "motion pass stats", "gathered confidence"] {
        assert!(counts(&writer, name), "a writer counts {name}");
        assert!(!counts(&reader, name), "a reader counts {name}");
    }

    assert!(counts(&reader, "gathered motion field"));
}

/// A 4:2:0 chroma pan of [FRAMES] frames, half the luma pan, with texture in both channels.
fn panning_chroma() -> Vec<Vec<f32>> {
    let shift = PAN / 2;
    let u_planes = panning_frames(CHROMA_WIDTH, CHROMA_HEIGHT, shift, FRAMES, SIGMA, 21);
    let v_planes = panning_frames(CHROMA_WIDTH, CHROMA_HEIGHT, shift, FRAMES, SIGMA, 22);

    u_planes
        .iter()
        .zip(&v_planes)
        .map(|(u_plane, v_plane)| interleave_planes(&[u_plane, v_plane]))
        .collect()
}

/// Streams a textured pan through a luma front and a chroma front reading its pass, and calls
/// `after_read` with each stream frame the chroma front has just read.
fn stream_shared_reads(chroma_clip: &[Vec<f32>], mut after_read: impl FnMut(usize, &Nl4dDenoiser)) {
    let client = make_client();
    let luma_params = Nl4dParams::default();
    let chroma_params = chroma_params();
    let mode = luma_params.nlm.motion_compensation;
    let reach = pass_reach(luma_params.temporal_radius) as usize;
    let mut fitter = ModelFitter::new(&client, WIDTH, HEIGHT, mode);
    let ring = ring(&client, &chroma_params);
    let mut luma = Nl4dDenoiser::new(&client, luma_params, WIDTH, HEIGHT).expect("luma pass");
    let mut chroma =
        Nl4dDenoiser::new(&client, chroma_params, CHROMA_WIDTH, CHROMA_HEIGHT).expect("chroma pass");

    let writer = RingRole::Writer(ring.clone());
    let reader = RingRole::Reader(ring);
    let luma_motion = shared_motion(&fitter, writer);
    let chroma_motion = shared_motion(&fitter, reader);
    luma.set_shared_motion(luma_motion);
    chroma.set_shared_motion(chroma_motion);

    let luma_clip = panning_frames(WIDTH, HEIGHT, PAN, FRAMES, SIGMA, 5);
    let frames = luma_clip.iter().zip(chroma_clip);
    for (index, (luma_frame, chroma_frame)) in frames.enumerate() {
        fitter.fit(luma_frame);
        luma.push_frame(luma_frame);
        luma.denoise().expect("luma denoise");
        chroma.push_frame(chroma_frame);
        chroma.denoise().expect("chroma denoise");

        if index < 2 * reach {
            continue;
        }

        // The first centres wait for the whole of the stream's first pass window.
        let first_read = if index == 2 * reach { 0 } else { index - reach };
        for read in first_read..=index - reach {
            after_read(read, &chroma);
        }
    }
}

#[test]
fn a_chroma_reader_reads_its_noise_along_the_shared_luma_pan() {
    let chroma_clip = panning_chroma();

    let mut compared = 0;
    stream_shared_reads(&chroma_clip, |frame, chroma| {
        let followed = moved_share(chroma, frame, 2);
        assert!(
            followed >= 0.5,
            "frame {frame}: only {followed} of the blocks followed the pan"
        );

        let reading = frame_sigma(chroma, frame);
        let next = &chroma_clip[frame + 1];
        let current = &chroma_clip[frame];
        let reference = raw_reading_sigma(next, current, CHROMA_WIDTH, CHROMA_HEIGHT, 2);
        let (Some(reading), Some(reference)) = (reading, reference) else {
            return;
        };

        for channel in 0..2 {
            let error = (reading[channel] - SIGMA).abs() / SIGMA;
            assert!(
                error <= 0.1,
                "frame {frame} channel {channel}: reading {} is {error:.3} off the true {SIGMA}",
                reading[channel]
            );

            // The raw reading carries the panning texture at about 12x the noise, so a reading
            // that does not follow the pan reads near 1.0x raw here.
            assert!(
                reading[channel] <= 0.25 * reference[channel],
                "frame {frame} channel {channel}: reading {} is not clearly below the raw \
                 reference {}",
                reading[channel],
                reference[channel]
            );
        }

        compared += 1;
    });

    assert!(compared > 0, "no chroma frame was read with a sample");
}
