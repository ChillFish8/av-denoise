use super::helpers::{make_client, static_clip_params};
use crate::bench_api::HostIo;
use crate::collab::constants::{GROUP_USES_GRID, MEMBER_WORDS};
use crate::collab::geometry::refs_along;
use crate::collab::{MAX_K, PATCH_AREA, PATCH_SIZE, grid_frames};
use crate::motion::pass::tests::fixtures::{GRAIN_SIGMA, Plane, add, fbm_frames, flat_plate, grain};
use crate::nl4d::Nl4dDenoiser;
use crate::tune::PipelineProfile;

const WIDTH: u32 = 256;
const HEIGHT: u32 = 160;
const RADIUS: u32 = 2;
const PAN: (i32, i32) = (3, 2);
/// Anchors this close to a border may follow a clamped or edge-block vector.
const INTERIOR: u32 = 16;
/// The blur that turns white grain into the probe's `corr20` grain.
const CORR20_CLUMP: f32 = 2.0;
/// The most member-to-reference grain correlation the pass may leave on a still flat plate.
const MAX_GRAIN_CORRELATION: f64 = 0.30;
/// The least share of a clean pan's blocks with positive confidence, since border blocks may
/// follow a clamped vector.
const MIN_CLEAN_CONFIDENT_SHARE: f32 = 0.8;

/// One temporal member of a grid group.
struct Member {
    anchor: (u32, u32),
    position: (u32, u32),
    frame: u32,
}

/// The members of the last pass, the stream frame it was centred on and the confidence it read.
struct Grouping {
    centre_frame: u32,
    members: Vec<Member>,
    /// Each neighbour's block confidence.
    confidence: Vec<Vec<f32>>,
}

fn unpack(word: u32) -> (u32, u32, u32) {
    let x = word & 0x1FFF;
    let y = (word >> 13) & 0x1FFF;
    let t = word >> 26;

    (x, y, t)
}

/// Pushes every frame through a split-search denoiser and reads the last pass's grid members.
fn last_grouping(frames: &[Plane]) -> Grouping {
    let client = make_client();
    let params = static_clip_params(RADIUS);
    let engine_kernels = crate::tune::EngineKernels {
        profile: PipelineProfile::SplitSearch,
        ..crate::tune::EngineKernels::default()
    };
    let kernels = crate::tune::KernelSelector::new(&client, engine_kernels);
    let mut denoiser = Nl4dDenoiser::with_kernels(&client, params, WIDTH, HEIGHT, kernels, false, false)
        .expect("valid params");

    for frame in frames {
        denoiser.push_frame(&frame.samples);
        denoiser.denoise().expect("denoise");
    }

    let motion = denoiser
        .motion_snapshot()
        .expect("motion snapshot")
        .expect("a pass ran");
    let snapshot = denoiser.group_snapshot_for_test();
    let (words, centre_frame, neighbour_frames) = snapshot.expect("a pass ran with the split search");
    let refs = (words.len() / MEMBER_WORDS as usize) as u32;
    let refs_x = refs_along(WIDTH);
    let frames_per_volume = grid_frames(RADIUS);
    let volumes = MAX_K / frames_per_volume;
    let mut members = Vec::new();

    for reference in 0..refs {
        let base = (reference * MEMBER_WORDS) as usize;
        let group_word = words[base + MAX_K as usize];
        let uses_grid = group_word & GROUP_USES_GRID != 0;
        if !uses_grid || reference / refs_x >= refs_along(HEIGHT) {
            continue;
        }

        for volume in 0..volumes {
            let first = base + (volume * frames_per_volume) as usize;
            let (anchor_x, anchor_y, _) = unpack(words[first]);
            for offset in 1..frames_per_volume as usize {
                let (x, y, t) = unpack(words[first + offset]);
                let frame = neighbour_frames[(t - 1) as usize];
                let member = Member {
                    anchor: (anchor_x, anchor_y),
                    position: (x, y),
                    frame,
                };
                members.push(member);
            }
        }
    }

    Grouping {
        centre_frame,
        members,
        confidence: motion.confidence,
    }
}

fn interior(position: (u32, u32)) -> bool {
    let (x, y) = position;
    let max_x = WIDTH - PATCH_SIZE - INTERIOR;
    let max_y = HEIGHT - PATCH_SIZE - INTERIOR;

    (INTERIOR..=max_x).contains(&x) && (INTERIOR..=max_y).contains(&y)
}

/// Textured frames at `shifts` with fresh white grain, so the grouping runs on grained content.
fn grainy_frames(shifts: &[(i32, i32)], first_seed: u32) -> Vec<Plane> {
    let pictures = fbm_frames(WIDTH, HEIGHT, shifts);

    pictures
        .iter()
        .zip(first_seed..)
        .map(|(picture, seed)| {
            let frame_grain = grain(WIDTH, HEIGHT, GRAIN_SIGMA, 0.0, seed);
            add(picture, &frame_grain)
        })
        .collect()
}

fn pan_shifts(count: i32) -> Vec<(i32, i32)> {
    (0..count).map(|frame| (PAN.0 * frame, PAN.1 * frame)).collect()
}

fn pan_frames(count: i32) -> Vec<Plane> {
    let shifts = pan_shifts(count);

    grainy_frames(&shifts, 300)
}

fn patch(plane: &Plane, position: (u32, u32)) -> Vec<f64> {
    let (x, y) = position;
    let mut samples = Vec::with_capacity(PATCH_AREA as usize);
    for row in y..y + PATCH_SIZE {
        for column in x..x + PATCH_SIZE {
            let index = (row * plane.width + column) as usize;
            let sample = f64::from(plane.samples[index]);
            samples.push(sample);
        }
    }

    samples
}

fn correlation(first: &[f64], second: &[f64]) -> f64 {
    let count = first.len() as f64;
    let first_mean = first.iter().sum::<f64>() / count;
    let second_mean = second.iter().sum::<f64>() / count;
    let mut product = 0.0;
    let mut first_energy = 0.0;
    let mut second_energy = 0.0;
    for (first_value, second_value) in first.iter().zip(second) {
        let first_centred = first_value - first_mean;
        let second_centred = second_value - second_mean;
        product += first_centred * second_centred;
        first_energy += first_centred * first_centred;
        second_energy += second_centred * second_centred;
    }

    product / (first_energy * second_energy).sqrt()
}

/// Asserts every interior member of `grouping` sits at its anchor moved by the pan.
fn assert_members_follow_the_pan(grouping: &Grouping) {
    let interior_members: Vec<&Member> = grouping
        .members
        .iter()
        .filter(|member| interior(member.anchor))
        .collect();
    assert!(
        interior_members.len() > 500,
        "only {} interior members",
        interior_members.len()
    );

    let mut exact = 0usize;
    for member in &interior_members {
        let lag = member.frame as i32 - grouping.centre_frame as i32;
        let expected_x = member.anchor.0 as i32 + PAN.0 * lag;
        let expected_y = member.anchor.1 as i32 + PAN.1 * lag;
        let actual = (member.position.0 as i32, member.position.1 as i32);
        let dx = (actual.0 - expected_x).abs();
        let dy = (actual.1 - expected_y).abs();

        assert!(
            dx <= 1 && dy <= 1,
            "anchor {:?} at lag {lag}: got {actual:?}, expected ({expected_x}, {expected_y}) within 1 px",
            member.anchor
        );
        if dx == 0 && dy == 0 {
            exact += 1;
        }
    }

    let exact_share = exact as f64 / interior_members.len() as f64;
    assert!(
        exact_share >= 0.98,
        "at least 98% of interior members must match the pan exactly, got {:.2}% ({exact}/{})",
        exact_share * 100.0,
        interior_members.len()
    );
}

#[test]
fn members_follow_the_pass_vectors() {
    let frames = pan_frames(12);
    let grouping = last_grouping(&frames);

    assert_members_follow_the_pan(&grouping);
}

/// A noise-free pan reads a grain variance near zero, which the pass floors.
#[test]
fn a_clean_pan_groups_every_lag_with_confidence() {
    let shifts = pan_shifts(12);
    let frames = fbm_frames(WIDTH, HEIGHT, &shifts);
    let grouping = last_grouping(&frames);

    for (neighbour, confidence) in grouping.confidence.iter().enumerate() {
        let positive = confidence.iter().filter(|value| **value > 0.0).count();
        let share = positive as f32 / confidence.len() as f32;
        assert!(
            share >= MIN_CLEAN_CONFIDENT_SHARE,
            "neighbour {neighbour}: {positive} of {} blocks confident",
            confidence.len()
        );
    }

    assert_members_follow_the_pan(&grouping);
}

/// The cut falls between frames 7 and 8, so only lag +2 of centre 6 crosses it and the other three
/// lags still fill every volume.
#[test]
fn cut_lags_fall_back_to_the_centre() {
    let before = pan_frames(8);
    let elsewhere = [(1000 + PAN.0 * 8, 700)];
    let after = grainy_frames(&elsewhere, 400);
    let frames: Vec<Plane> = before.into_iter().chain(after).collect();

    let grouping = last_grouping(&frames);
    let cut_members = grouping.members.iter().filter(|member| member.frame > 7).count();

    assert_eq!(grouping.centre_frame, 6);
    assert!(
        grouping.members.len() > 500,
        "only {} members",
        grouping.members.len()
    );
    assert_eq!(cut_members, 0, "members taken from after the cut");
}

#[test]
fn flat_plate_member_grain_correlation_drops() {
    let plate = flat_plate(WIDTH, HEIGHT);
    let grains: Vec<Plane> = (0..12)
        .map(|frame| grain(WIDTH, HEIGHT, GRAIN_SIGMA, CORR20_CLUMP, 100 + frame))
        .collect();
    let frames: Vec<Plane> = grains
        .iter()
        .map(|frame_grain| add(&plate, frame_grain))
        .collect();

    let grouping = last_grouping(&frames);
    let centre_grain = &grains[grouping.centre_frame as usize];
    let correlations: Vec<f64> = grouping
        .members
        .iter()
        .map(|member| {
            let reference = patch(centre_grain, member.anchor);
            let member_grain = &grains[member.frame as usize];
            let candidate = patch(member_grain, member.position);
            correlation(&reference, &candidate)
        })
        .collect();

    let count = correlations.len() as f64;
    let mean = correlations.iter().sum::<f64>() / count;
    assert!(correlations.len() > 500, "only {count} members");
    assert!(
        mean < MAX_GRAIN_CORRELATION,
        "mean member grain correlation {mean:.3}"
    );
}
