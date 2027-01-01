use super::helpers::make_client;
use crate::bench_api::HostIo;
use crate::engine::align::StorageAlign;
use crate::front::lookahead_frames;
use crate::gpu::GpuClient;
use crate::motion::Subsampling;
use crate::motion::luma_ring::LumaMotionRing;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::pass::ring::pass_reach;
use crate::motion::shared::SharedMotion;
use crate::nl4d::denoiser::{BufferSizeFlags, buffer_sizes};
use crate::nl4d::{MotionSnapshot, Nl4dDenoiser, Nl4dParams};
use crate::options::ChannelMode;
use crate::testing::models::{matched_flags, mean_over_blocks, stays_inside};
use crate::testing::signals::{
    flat_chroma,
    interleave_planes,
    panning_frames,
    panning_luma,
    raw_reading_sigma,
};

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
    Nl4dParams {
        channels: ChannelMode::Chroma,
        ..Nl4dParams::default()
    }
}

fn ring(client: &GpuClient, params: &Nl4dParams) -> LumaMotionRing {
    let align = StorageAlign::from_gpu_client(client);
    let grid = fine_motion_ctx(CHROMA_WIDTH, CHROMA_HEIGHT, 0, align);
    let reading_slots = lookahead_frames(params.temporal_radius);
    let radius = params.temporal_radius;
    let window_slots = LumaMotionRing::window_slots_for(radius, 0);

    LumaMotionRing::new(
        client,
        &grid,
        radius,
        FOUR_TWO_ZERO,
        window_slots,
        reading_slots,
        false,
    )
    .expect("luma motion ring")
}

/// Streams a panning luma clip and a flat chroma clip, with the chroma pass reading luma motion when
/// `shared`, and returns the luma and chroma passes.
fn stream_passes(shared: bool) -> (Nl4dDenoiser, Nl4dDenoiser) {
    let client = make_client();
    let luma_params = Nl4dParams::default();
    let chroma_params = chroma_params();
    let ring = ring(&client, &chroma_params);
    let mut luma = Nl4dDenoiser::new(&client, luma_params, WIDTH, HEIGHT).expect("luma pass");
    let mut chroma =
        Nl4dDenoiser::new(&client, chroma_params, CHROMA_WIDTH, CHROMA_HEIGHT).expect("chroma pass");

    if shared {
        let (luma_motion, chroma_motion) = SharedMotion::pair(Some(ring));
        luma.set_shared_motion(luma_motion).expect("luma motion");
        chroma.set_shared_motion(chroma_motion).expect("chroma motion");
    }

    let luma_clip = panning_luma(WIDTH, HEIGHT, PAN, SIGMA, FRAMES);
    let chroma_clip = flat_chroma(CHROMA_WIDTH, CHROMA_HEIGHT, SIGMA, FRAMES);
    for (luma_frame, chroma_frame) in luma_clip.iter().zip(&chroma_clip) {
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

    chroma
        .motion_snapshot()
        .expect("snapshot")
        .expect("a chroma pass ran")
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

fn counts_buffer(sizes: &[(&str, Option<u64>)], name: &str) -> bool {
    sizes.iter().any(|(entry, _)| *entry == name)
}

#[test]
fn a_chroma_reader_counts_no_pass_buffers() {
    let client = make_client();
    let params = chroma_params();
    let reader_flags = BufferSizeFlags {
        reads_luma_motion: true,
        ..BufferSizeFlags::default()
    };
    let reader = buffer_sizes(&client, &params, CHROMA_WIDTH, CHROMA_HEIGHT, reader_flags);
    let writer = buffer_sizes(
        &client,
        &params,
        CHROMA_WIDTH,
        CHROMA_HEIGHT,
        BufferSizeFlags::default(),
    );

    for name in ["motion pass vectors", "motion pass stats", "gathered confidence"] {
        assert!(counts_buffer(&writer, name), "a writer counts {name}");
        assert!(!counts_buffer(&reader, name), "a reader counts {name}");
    }

    assert!(counts_buffer(&reader, "gathered motion field"));
}

#[test]
fn buffer_sizes_tracks_writer_subpixel_and_lockstep_delay_ring() {
    let client = make_client();
    let params = Nl4dParams::default();

    let writer_subpixel = buffer_sizes(
        &client,
        &params,
        WIDTH,
        HEIGHT,
        BufferSizeFlags {
            writes_subpixel_motion: true,
            ..BufferSizeFlags::default()
        },
    );
    assert!(
        counts_buffer(&writer_subpixel, "gathered subpixel motion field"),
        "writer with subpixel ring must count gathered subpixel motion field"
    );
    assert!(
        !counts_buffer(&writer_subpixel, "stabiliser denoised ring"),
        "unstabilised pass must not count stabiliser denoised ring"
    );

    let lockstep_delay = buffer_sizes(
        &client,
        &params,
        WIDTH,
        HEIGHT,
        BufferSizeFlags {
            lockstep_post_stages: 1,
            ..BufferSizeFlags::default()
        },
    );
    assert!(
        counts_buffer(&lockstep_delay, "stabiliser delay slot"),
        "unstabilised real pass in lockstep must count stabiliser delay slot"
    );
    for forbidden in [
        "stabiliser denoised ring",
        "stabiliser saved vectors",
        "stabiliser saved confidence",
        "stabiliser block weights",
        "stabiliser output",
    ] {
        assert!(
            !counts_buffer(&lockstep_delay, forbidden),
            "delay pass must not count {forbidden}"
        );
    }

    let guides_delay = buffer_sizes(
        &client,
        &params,
        WIDTH,
        HEIGHT,
        BufferSizeFlags {
            guides_only: true,
            lockstep_post_stages: 2,
            ..BufferSizeFlags::default()
        },
    );
    assert!(
        !counts_buffer(&guides_delay, "stabiliser delay slot"),
        "guides_only pass must not count stabiliser delay slot"
    );
    assert!(
        !counts_buffer(&guides_delay, "stabiliser denoised ring"),
        "guides_only pass must not count stabiliser denoised ring"
    );

    let wiener_only_params = Nl4dParams {
        wiener: Some(crate::nl4d::WienerStrength::MEDIUM),
        ..params.clone()
    };
    let wiener_only = buffer_sizes(
        &client,
        &wiener_only_params,
        WIDTH,
        HEIGHT,
        BufferSizeFlags::default(),
    );
    for required in [
        "gathered subpixel motion field",
        "post-stage saved vectors",
        "post-stage saved confidence",
        "wiener denoised ring",
        "wiener filtered blocks",
        "wiener output",
    ] {
        assert!(
            counts_buffer(&wiener_only, required),
            "wiener-only pass must count {required}"
        );
    }

    let wiener_lockstep_2 = buffer_sizes(
        &client,
        &wiener_only_params,
        WIDTH,
        HEIGHT,
        BufferSizeFlags {
            lockstep_post_stages: 2,
            ..BufferSizeFlags::default()
        },
    );
    assert!(
        counts_buffer(&wiener_lockstep_2, "stabiliser delay slot"),
        "1-stage pass under lockstep_post_stages=2 must count stabiliser delay slot"
    );

    let both_params = Nl4dParams {
        wiener: Some(crate::nl4d::WienerStrength::MEDIUM),
        stabilize: Some(crate::nl4d::StabilizeStrength::LOW),
        ..params
    };
    let both_sizes = buffer_sizes(&client, &both_params, WIDTH, HEIGHT, BufferSizeFlags::default());
    for required in [
        "post-stage saved vectors",
        "post-stage saved confidence",
        "wiener denoised ring",
        "wiener filtered blocks",
        "stabiliser denoised ring",
        "stabiliser block weights",
        "stabiliser output",
    ] {
        assert!(
            counts_buffer(&both_sizes, required),
            "two-stage pass must count {required}"
        );
    }
    assert!(
        !counts_buffer(&both_sizes, "wiener output"),
        "chained two-stage pass omits standalone wiener output buffers"
    );

    let single_vec = wiener_only
        .iter()
        .find(|&&(name, _)| name == "post-stage saved vectors")
        .and_then(|&(_, count)| count)
        .expect("single-stage saved vectors");
    let both_vec = both_sizes
        .iter()
        .find(|&&(name, _)| name == "post-stage saved vectors")
        .and_then(|&(_, count)| count)
        .expect("two-stage saved vectors");
    let radius = u64::from(both_params.temporal_radius);
    assert_eq!(
        both_vec * (2 * radius + 1),
        single_vec * (3 * radius + 1),
        "two-stage saved vectors must scale from 2R+1 to 3R+1 slots"
    );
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
    let reach = pass_reach(luma_params.temporal_radius) as usize;
    let ring = ring(&client, &chroma_params);
    let mut luma = Nl4dDenoiser::new(&client, luma_params, WIDTH, HEIGHT).expect("luma pass");
    let mut chroma =
        Nl4dDenoiser::new(&client, chroma_params, CHROMA_WIDTH, CHROMA_HEIGHT).expect("chroma pass");

    let (luma_motion, chroma_motion) = SharedMotion::pair(Some(ring));
    luma.set_shared_motion(luma_motion).expect("luma motion");
    chroma.set_shared_motion(chroma_motion).expect("chroma motion");

    let luma_clip = panning_frames(WIDTH, HEIGHT, PAN, FRAMES, SIGMA, 5);
    let frames = luma_clip.iter().zip(chroma_clip);
    for (index, (luma_frame, chroma_frame)) in frames.enumerate() {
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
        if !chroma.front_for_test().window_ready() {
            return;
        }

        let Some(snapshot) = chroma.noise_snapshot() else {
            return;
        };
        let reading = snapshot.derived.sigma;
        let next = &chroma_clip[frame + 1];
        let current = &chroma_clip[frame];
        let Some(reference) = raw_reading_sigma(next, current, CHROMA_WIDTH, CHROMA_HEIGHT, 2) else {
            return;
        };

        for channel in 0..2 {
            let error = (reading[channel] - SIGMA).abs() / SIGMA;
            assert!(
                error <= 0.35,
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

#[test]
fn zero_copy_post_stages_match_grain_enabled_path_bit_exact_on_non_aligned_dims() {
    let client = crate::testing::test_gpu_client();
    let width = 37_u32;
    let height = 23_u32;
    let clip = panning_frames(width, height, 1, 9, SIGMA, 77);

    let run_mode = |grain_data: bool| -> Vec<Vec<f32>> {
        let params = Nl4dParams {
            temporal_radius: 1,
            wiener: Some(crate::nl4d::WienerStrength::MEDIUM),
            stabilize: Some(crate::nl4d::StabilizeStrength::MEDIUM),
            grain_data,
            ..Nl4dParams::default()
        };
        let mut denoiser = Nl4dDenoiser::new(&client, params, width, height).expect("create denoiser");
        let mut outputs = Vec::new();

        for frame in &clip {
            denoiser.push_frame(frame);
            if let Some(out) = denoiser.denoise().expect("denoise") {
                outputs.push(out);
            }
        }
        denoiser.flush(|out| outputs.push(out.to_vec())).expect("flush");

        outputs
    };

    let without_grain = run_mode(false);
    let with_grain = run_mode(true);

    assert_eq!(without_grain.len(), clip.len());
    assert_eq!(with_grain.len(), clip.len());
    for (frame_idx, (no_grain, grain)) in without_grain.iter().zip(with_grain.iter()).enumerate() {
        assert_eq!(no_grain.len(), grain.len());
        for (px_idx, (&a, &b)) in no_grain.iter().zip(grain.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "frame {frame_idx} px {px_idx}: zero-copy and grain-enabled post-stage outputs must be bit-identical"
            );
        }
    }
}
