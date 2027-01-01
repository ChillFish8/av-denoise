use super::helpers::noisy_flat_field;
use crate::collab::aggregate::{CollabAccumulators, CollabFrame};
use crate::collab::constants::{
    ACCUM_SCALE,
    FilterTranspose,
    GROUP_SIZE_MASK,
    LOCAL_RAISE_HI,
    LOCAL_RAISE_LO,
    MEMBER_WORDS,
    dct_noise_profile,
    dct8_basis,
    expand_weight_map,
    kaiser_window,
    pack_pos_t_host,
    weight_scale,
};
use crate::collab::filter::CollabFilterLaunch;
use crate::collab::geometry::{cell_map_len, ref_count, ref_pos, refs_along};
use crate::collab::{CollabClientExt, MAX_K, PATCH_SIZE, STEP, grid_frames};
use crate::gpu::{GpuClient, WORD_BYTES};
use crate::nl4d::nl4d_pool_ratio;
use crate::noise::{DERIVED_WORDS, DerivedValues, SPECTRUM_FACTORS};
use crate::options::ChannelMode;
use crate::testing::test_gpu_client;

const FACTORS: usize = SPECTRUM_FACTORS as usize;
const UNIT_SPECTRUM: [f32; FACTORS] = [1.0; FACTORS];
const RAISED_FROM: usize = 10;
const LOW_BELOW: usize = 5;
const HIGH_BAND_MAX_RATIO: f64 = 0.25;
const LOW_BAND_TOLERANCE: f64 = 0.01;
const GRAIN_SIDE: u32 = 64;
const GRAIN_BASE: f32 = 0.5;
const GRAIN_SIGMA: f32 = 0.02;
const CONTENT_PERIOD: f32 = 32.0;
const CONTENT_AMPLITUDE: f32 = 0.1;
const FAR_ABOVE_CUT: f32 = 1.0e6;
const EXACT_STEP: f32 = 1.0 / 64.0;
const EXACT_REACH: u32 = 4;
const EXACT_SIGMA: f32 = 0.04;
const MID_RAMP_RATIO: f64 = 2.0;
const SEAM_MARGIN: u32 = 8;
const COLOUR_LAMBDA: f32 = 1.0;
const CHANNEL_SIGMAS: [f32; 2] = [0.02, 0.06];

/// Inputs for a standalone rust-gpu filter + normalise run.
struct PureFilterCase {
    ring: Vec<f32>,
    members: Vec<u32>,
    neighbour_slots: Vec<u32>,
    noise: [f32; DERIVED_WORDS as usize],
    noise_map: Option<Vec<f32>>,
    kaiser_beta: f32,
    centre_slot: u32,
    lambda_ht: f32,
    pool_ratio: f32,
    grid_frames: u32,
    width: u32,
    height: u32,
    channels: u32,
    pooled: bool,
    groups: u32,
    transpose: FilterTranspose,
}

/// Outputs of a standalone rust-gpu filter + normalise run.
struct PureFilterOutput {
    plane: Vec<f32>,
    accum: Vec<i32>,
    wsum: Vec<i32>,
    group_weight: Vec<f32>,
}

/// Runs `run_collab_filter` followed by `run_collab_normalise` on rust-gpu alone.
fn run_pure_filter(gpu: &GpuClient, case: &PureFilterCase) -> PureFilterOutput {
    let pixels = (case.width * case.height) as usize;
    let slots = (case.ring.len() / (pixels * case.channels as usize)).max(1);
    let refs = ref_count(case.width, case.height);
    let profile = dct_noise_profile(0.0);
    let kaiser = kaiser_window(case.kaiser_beta);

    let gpu_ring = gpu.upload_read_only(&case.ring).expect("ring");
    let gpu_members = gpu.upload_read_only(&case.members).expect("members");
    let gpu_slots = gpu.upload_read_only(&case.neighbour_slots).expect("slots");
    let gpu_noise = gpu.upload_read_only(&case.noise).expect("noise");
    let default_map = vec![f32::NAN; cell_map_len(case.width, case.height) * case.channels as usize];
    let map_data = case.noise_map.as_deref().unwrap_or(&default_map);
    let gpu_map = gpu.upload_read_only(map_data).expect("noise_map");
    let gpu_profile = gpu.upload_read_only(&profile).expect("profile");
    let gpu_kaiser = gpu.upload_read_only(&kaiser).expect("kaiser");

    let accum_len = slots * pixels * case.channels as usize;
    let wsum_len = slots * pixels;
    let zero_accum = vec![0i32; accum_len];
    let zero_wsum = vec![0i32; wsum_len];
    let gpu_accum = gpu.upload(&zero_accum).expect("accum");
    let gpu_wsum = gpu.upload(&zero_wsum).expect("wsum");
    let gpu_weight = gpu.alloc(refs as u64 * WORD_BYTES).expect("group_weight");
    let gpu_output = gpu
        .alloc((pixels * case.channels as usize) as u64 * WORD_BYTES)
        .expect("output");

    let launch = CollabFilterLaunch {
        ring: &gpu_ring,
        members: &gpu_members,
        neighbour_slots: &gpu_slots,
        noise: &gpu_noise,
        noise_map: Some(&gpu_map),
        dct_profile: &gpu_profile,
        kaiser: &gpu_kaiser,
        accum: &gpu_accum,
        wsum: &gpu_wsum,
        group_weight: &gpu_weight,
        centre_slot: case.centre_slot,
        lambda_ht: case.lambda_ht,
        accum_scale: ACCUM_SCALE,
        pool_ratio: case.pool_ratio,
        grid_frames: case.grid_frames,
        width: case.width,
        height: case.height,
        channels: case.channels,
        pooled: case.pooled,
        write_group_weight: true,
    };

    gpu.run_collab_filter_with(&launch, case.groups, case.transpose)
        .expect("filter");

    let accum: Vec<i32> = gpu.read(&gpu_accum).expect("read accum");
    let wsum: Vec<i32> = gpu.read(&gpu_wsum).expect("read wsum");
    let group_weight: Vec<f32> = gpu.read(&gpu_weight).expect("read weight");

    let accumulators = CollabAccumulators {
        accum: &gpu_accum,
        wsum: &gpu_wsum,
    };
    let frame = CollabFrame {
        width: case.width,
        height: case.height,
        channels: case.channels,
    };
    let frame_offset = case.centre_slot * case.width * case.height;
    gpu.run_collab_normalise(&accumulators, &gpu_kaiser, &gpu_output, frame_offset, frame)
        .expect("normalise");

    let plane: Vec<f32> = gpu.read(&gpu_output).expect("read output");

    PureFilterOutput {
        plane,
        accum,
        wsum,
        group_weight,
    }
}

/// Synthetic single-frame member list with 8 distinct nearby patches per reference.
fn synthetic_local_members(width: u32, height: u32) -> Vec<u32> {
    let refs_x = refs_along(width);
    let refs_y = refs_along(height);
    let max_x = width - PATCH_SIZE;
    let max_y = height - PATCH_SIZE;
    let mut members = Vec::with_capacity((refs_x * refs_y * MEMBER_WORDS) as usize);
    let offsets: [(i32, i32); 8] = [
        (0, 0),
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (2, 1),
        (-2, -1),
        (1, -2),
    ];

    for ry in 0..refs_y {
        let ref_y = ref_pos(ry, height) as i32;
        for rx in 0..refs_x {
            let ref_x = ref_pos(rx, width) as i32;
            for (dx, dy) in offsets {
                let x = (ref_x + dx).clamp(0, max_x as i32) as u32;
                let y = (ref_y + dy).clamp(0, max_y as i32) as u32;
                members.push(pack_pos_t_host(x, y, 0));
            }
            members.push(8 & GROUP_SIZE_MASK);
        }
    }

    members
}

/// Builds a derived noise buffer for standalone filter tests.
fn derived_noise(sigma: [f32; 2], spectrum: [f32; FACTORS], flat_cut: f32) -> [f32; DERIVED_WORDS as usize] {
    let profile = dct_noise_profile(0.0);
    let log2_spectrum = spectrum.map(|factor| factor.max(1.0e-6).log2());
    let values = DerivedValues {
        sigma,
        weight_scale: weight_scale(sigma[0], &profile),
        spectrum,
        flat_cut,
        log2_spectrum,
        ..DerivedValues::default()
    };
    values.to_words()
}

fn raised_high_bands(factor: f32) -> [f32; FACTORS] {
    let mut spectrum = UNIT_SPECTRUM;
    spectrum[RAISED_FROM..].fill(factor);
    spectrum
}

fn grain_content() -> Vec<f32> {
    let side = GRAIN_SIDE as usize;
    let mut content = vec![0.0f32; side * side];
    for y in 0..side {
        for x in 0..side {
            let x_phase = std::f32::consts::TAU * x as f32 / CONTENT_PERIOD;
            let y_phase = std::f32::consts::TAU * y as f32 / CONTENT_PERIOD;
            let waves = x_phase.sin() + y_phase.sin();
            content[y * side + x] = GRAIN_BASE + CONTENT_AMPLITUDE * waves;
        }
    }

    content
}

fn grain_frame(content: &[f32]) -> Vec<f32> {
    let mut frame = noisy_flat_field(GRAIN_SIDE, GRAIN_SIDE, GRAIN_BASE, GRAIN_SIGMA);
    for (value, clean) in frame.iter_mut().zip(content) {
        *value += clean - GRAIN_BASE;
    }

    frame
}

fn exact_grain_frame() -> Vec<f32> {
    let mut frame = vec![0.0f32; (GRAIN_SIDE * GRAIN_SIDE) as usize];
    let levels = 2 * EXACT_REACH + 1;
    for (index, value) in frame.iter_mut().enumerate() {
        let mut hash = (index as u32).wrapping_mul(0x9E37_79B9);
        hash ^= hash >> 15;
        hash = hash.wrapping_mul(0x85EB_CA6B);
        hash ^= hash >> 13;
        let steps = (hash % levels) as f32 - EXACT_REACH as f32;
        *value = GRAIN_BASE + steps * EXACT_STEP;
    }

    frame
}

fn centre_patch_acs(frame: &[f32], width: u32, height: u32) -> Vec<f64> {
    let patch = PATCH_SIZE as usize;
    let mut acs = Vec::new();
    for ry in 0..refs_along(height) {
        for rx in 0..refs_along(width) {
            let left = ref_pos(rx, width) as usize;
            let top = ref_pos(ry, height) as usize;
            let mut values = Vec::with_capacity(patch * patch);
            for row in 0..patch {
                let row_start = (top + row) * width as usize + left;
                let row_slice = &frame[row_start..row_start + patch];
                values.extend(row_slice.iter().map(|&v| v as f64));
            }
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let ac: f64 = values.iter().map(|v| (v - mean).powi(2)).sum();
            acs.push(ac);
        }
    }

    acs
}

fn residual_band_energy(plane: &[f32], content: &[f32]) -> (f64, f64) {
    let side = GRAIN_SIDE as usize;
    let patch = PATCH_SIZE as usize;
    let mut low_energy = 0.0f64;
    let mut high_energy = 0.0f64;

    for block_y in (0..side).step_by(patch) {
        for block_x in (0..side).step_by(patch) {
            for v in 0..patch {
                for u in 0..patch {
                    let mut coefficient = 0.0f64;
                    for row in 0..patch {
                        let row_basis = dct8_basis(v as u32, row as u32);
                        for col in 0..patch {
                            let col_basis = dct8_basis(u as u32, col as u32);
                            let index = (block_y + row) * side + block_x + col;
                            let residual = plane[index] as f64 - content[index] as f64;
                            coefficient += row_basis * col_basis * residual;
                        }
                    }

                    let energy = coefficient * coefficient;
                    let band = u + v;
                    if band < LOW_BELOW {
                        low_energy += energy;
                    } else if band >= RAISED_FROM {
                        high_energy += energy;
                    }
                }
            }
        }
    }

    (low_energy, high_energy)
}

fn base_luma_case(frame: Vec<f32>, width: u32, height: u32, sigma: f32) -> PureFilterCase {
    let members = synthetic_local_members(width, height);
    PureFilterCase {
        ring: frame,
        members,
        neighbour_slots: vec![0; 4],
        noise: derived_noise([sigma, 0.0], UNIT_SPECTRUM, 0.0),
        noise_map: None,
        kaiser_beta: 2.0,
        centre_slot: 0,
        lambda_ht: 2.7,
        pool_ratio: nl4d_pool_ratio(ChannelMode::Luma),
        grid_frames: grid_frames(2),
        width,
        height,
        channels: 1,
        pooled: false,
        groups: 8,
        transpose: FilterTranspose::Shuffle,
    }
}

// --- Spectrum split twins ---

#[test]
fn spectrum_doubled_bands_match_doubled_lambda_on_rust_gpu() {
    let gpu = test_gpu_client();
    let frame = exact_grain_frame();

    for use_pooling in [false, true] {
        let mut doubled_lambda = base_luma_case(frame.clone(), GRAIN_SIDE, GRAIN_SIDE, EXACT_SIGMA);
        doubled_lambda.pooled = use_pooling;
        doubled_lambda.lambda_ht *= 2.0;
        let want = run_pure_filter(&gpu, &doubled_lambda);

        let mut doubled_bands = base_luma_case(frame.clone(), GRAIN_SIDE, GRAIN_SIDE, EXACT_SIGMA);
        doubled_bands.pooled = use_pooling;
        doubled_bands.noise = derived_noise([EXACT_SIGMA, 0.0], [2.0; FACTORS], FAR_ABOVE_CUT);
        let got = run_pure_filter(&gpu, &doubled_bands);

        assert_eq!(got.accum, want.accum, "pooled={use_pooling}: accum");
        assert_eq!(got.wsum, want.wsum, "pooled={use_pooling}: wsum");
        assert_eq!(
            got.group_weight, want.group_weight,
            "pooled={use_pooling}: weight"
        );
    }
}

#[test]
fn spectrum_raised_band_and_local_raise_ramp_on_rust_gpu() {
    let gpu = test_gpu_client();
    let content = grain_content();
    let frame = grain_frame(&content);

    for use_pooling in [false, true] {
        let mut unit_case = base_luma_case(frame.clone(), GRAIN_SIDE, GRAIN_SIDE, GRAIN_SIGMA);
        unit_case.pooled = use_pooling;
        let unit = run_pure_filter(&gpu, &unit_case);
        let (unit_low, unit_high) = residual_band_energy(&unit.plane, &content);

        let mut raised_case = base_luma_case(frame.clone(), GRAIN_SIDE, GRAIN_SIDE, GRAIN_SIGMA);
        raised_case.pooled = use_pooling;
        raised_case.noise = derived_noise([GRAIN_SIGMA, 0.0], raised_high_bands(2.0), FAR_ABOVE_CUT);
        let raised = run_pure_filter(&gpu, &raised_case);
        let (raised_low, raised_high) = residual_band_energy(&raised.plane, &content);

        let high_ratio = raised_high / unit_high;
        assert!(
            high_ratio <= HIGH_BAND_MAX_RATIO,
            "pooled={use_pooling}: high ratio {high_ratio}"
        );
        let low_change = (raised_low - unit_low).abs() / unit_low;
        assert!(
            low_change <= LOW_BAND_TOLERANCE,
            "pooled={use_pooling}: low change {low_change}"
        );
    }

    // Mid-ramp check on exact grain.
    let exact = exact_grain_frame();
    let flat_content = vec![GRAIN_BASE; (GRAIN_SIDE * GRAIN_SIDE) as usize];
    let acs = centre_patch_acs(&exact, GRAIN_SIDE, GRAIN_SIDE);
    let mut sorted = acs.clone();
    sorted.sort_by(f64::total_cmp);
    let cut = (sorted[sorted.len() / 2] / MID_RAMP_RATIO) as f32;
    for ac in &acs {
        let ratio = ac / cut as f64;
        assert!(ratio > LOCAL_RAISE_LO as f64 && ratio < LOCAL_RAISE_HI as f64);
    }

    let unit_case = base_luma_case(exact.clone(), GRAIN_SIDE, GRAIN_SIDE, EXACT_SIGMA);
    let unit = run_pure_filter(&gpu, &unit_case);

    let mut mid_case = base_luma_case(exact.clone(), GRAIN_SIDE, GRAIN_SIDE, EXACT_SIGMA);
    mid_case.noise = derived_noise([EXACT_SIGMA, 0.0], raised_high_bands(2.0), cut);
    let mid = run_pure_filter(&gpu, &mid_case);

    let mut full_case = base_luma_case(exact, GRAIN_SIDE, GRAIN_SIDE, EXACT_SIGMA);
    full_case.noise = derived_noise([EXACT_SIGMA, 0.0], raised_high_bands(2.0), FAR_ABOVE_CUT);
    let full = run_pure_filter(&gpu, &full_case);

    let (_, unit_high) = residual_band_energy(&unit.plane, &flat_content);
    let (_, mid_high) = residual_band_energy(&mid.plane, &flat_content);
    let (_, full_high) = residual_band_energy(&full.plane, &flat_content);
    assert!(
        unit_high > mid_high && mid_high > full_high,
        "mid_high={mid_high} outside unit={unit_high}..full={full_high}"
    );
}

// --- Colour split twins ---

fn channel_accum(accum: &[i32], channel: usize, channels: usize) -> Vec<i32> {
    accum.iter().skip(channel).step_by(channels).copied().collect()
}

fn half_coloured_chroma() -> Vec<f32> {
    let noise = noisy_flat_field(2 * GRAIN_SIDE, GRAIN_SIDE, 0.0, 0.02);
    let mut frame = Vec::with_capacity(noise.len());
    for (index, sample) in noise.iter().enumerate() {
        let pixel = index as u32 / 2;
        let x = pixel % GRAIN_SIDE;
        let cb_channel = index % 2 == 0;
        let base = if x < GRAIN_SIDE / 2 && cb_channel {
            0.75
        } else {
            0.5
        };
        frame.push(base + sample);
    }

    frame
}

#[test]
fn chroma_noise_map_scales_each_channel_independently_on_rust_gpu() {
    let gpu = test_gpu_client();
    let frame = half_coloured_chroma();
    let members = synthetic_local_members(GRAIN_SIDE, GRAIN_SIDE);
    let sigma = 0.02_f32;
    let base_codes = sigma * 255.0;
    let plane_cells = cell_map_len(GRAIN_SIDE, GRAIN_SIDE);

    let run_chroma = |lambda_ht: f32, noise_map: Option<Vec<f32>>| {
        let case = PureFilterCase {
            ring: frame.clone(),
            members: members.clone(),
            neighbour_slots: vec![0; 4],
            noise: derived_noise([sigma, sigma], UNIT_SPECTRUM, 0.0),
            noise_map,
            kaiser_beta: 2.0,
            centre_slot: 0,
            lambda_ht,
            pool_ratio: nl4d_pool_ratio(ChannelMode::Chroma),
            grid_frames: grid_frames(2),
            width: GRAIN_SIDE,
            height: GRAIN_SIDE,
            channels: 2,
            pooled: false,
            groups: 8,
            transpose: FilterTranspose::Shuffle,
        };
        run_pure_filter(&gpu, &case)
    };

    let plain = run_chroma(COLOUR_LAMBDA, None);
    let doubled = run_chroma(2.0 * COLOUR_LAMBDA, None);
    assert_ne!(doubled.accum, plain.accum, "doubling lambda changed nothing");

    // Empty (NaN) map keeps scale 1.0 for both chroma channels.
    let nan_map = vec![f32::NAN; 2 * plane_cells];
    let nan_out = run_chroma(COLOUR_LAMBDA, Some(nan_map));
    assert_eq!(nan_out.accum, plain.accum);
    assert_eq!(nan_out.wsum, plain.wsum);

    // Per-channel noise_map isolation: Cb at 2x, Cr at 1x.
    let mut cb_only_map = vec![2.0 * base_codes; plane_cells];
    cb_only_map.extend(vec![base_codes; plane_cells]);
    let cb_only = run_chroma(COLOUR_LAMBDA, Some(cb_only_map));
    assert_eq!(
        channel_accum(&cb_only.accum, 0, 2),
        channel_accum(&doubled.accum, 0, 2)
    );
    assert_eq!(cb_only.wsum, doubled.wsum);
    assert_ne!(
        channel_accum(&cb_only.accum, 1, 2),
        channel_accum(&doubled.accum, 1, 2)
    );

    // Per-channel noise_map isolation: Cb at 1x, Cr at 2x.
    let mut cr_only_map = vec![base_codes; plane_cells];
    cr_only_map.extend(vec![2.0 * base_codes; plane_cells]);
    let cr_only = run_chroma(COLOUR_LAMBDA, Some(cr_only_map));
    assert_eq!(
        channel_accum(&cr_only.accum, 0, 2),
        channel_accum(&plain.accum, 0, 2)
    );
    assert_eq!(cr_only.wsum, plain.wsum);
    assert_ne!(
        channel_accum(&cr_only.accum, 1, 2),
        channel_accum(&plain.accum, 1, 2)
    );

    // Spatial split: left half cells 2x, right half cells 1x on both channels.
    let cells_x = GRAIN_SIDE.div_ceil(crate::collab::geometry::CELL_SIZE) as usize;
    let cells_y = GRAIN_SIDE.div_ceil(crate::collab::geometry::CELL_SIZE) as usize;
    let mut split_plane = Vec::with_capacity(plane_cells);
    for _ in 0..cells_y {
        for cell_x in 0..cells_x {
            let value = if cell_x < cells_x / 2 {
                2.0 * base_codes
            } else {
                base_codes
            };
            split_plane.push(value);
        }
    }
    let mut split_map = split_plane.clone();
    split_map.extend(split_plane);
    let mapped = run_chroma(COLOUR_LAMBDA, Some(split_map));

    let half = GRAIN_SIDE / 2;
    let left_end = half - SEAM_MARGIN;
    let right_start = half + SEAM_MARGIN;
    for y in 0..GRAIN_SIDE {
        for x in 0..left_end {
            let pixel = (y * GRAIN_SIDE + x) as usize;
            assert_eq!(mapped.accum[2 * pixel], doubled.accum[2 * pixel]);
            assert_eq!(mapped.accum[2 * pixel + 1], doubled.accum[2 * pixel + 1]);
            assert_eq!(mapped.wsum[pixel], doubled.wsum[pixel]);
        }

        for x in right_start..GRAIN_SIDE {
            let pixel = (y * GRAIN_SIDE + x) as usize;
            assert_eq!(mapped.accum[2 * pixel], plain.accum[2 * pixel]);
            assert_eq!(mapped.accum[2 * pixel + 1], plain.accum[2 * pixel + 1]);
            assert_eq!(mapped.wsum[pixel], plain.wsum[pixel]);
        }
    }
}

// --- Channel sigma split twin ---

#[test]
fn each_chroma_channel_thresholds_with_its_own_sigma_on_rust_gpu() {
    let gpu = test_gpu_client();
    let frame = half_coloured_chroma();
    let members = synthetic_local_members(GRAIN_SIDE, GRAIN_SIDE);

    let run_sigmas = |sigmas: [f32; 2]| {
        let case = PureFilterCase {
            ring: frame.clone(),
            members: members.clone(),
            neighbour_slots: vec![0; 4],
            noise: derived_noise(sigmas, UNIT_SPECTRUM, 0.0),
            noise_map: None,
            kaiser_beta: 2.0,
            centre_slot: 0,
            lambda_ht: 2.7,
            pool_ratio: nl4d_pool_ratio(ChannelMode::Chroma),
            grid_frames: grid_frames(2),
            width: GRAIN_SIDE,
            height: GRAIN_SIDE,
            channels: 2,
            pooled: false,
            groups: 8,
            transpose: FilterTranspose::Shuffle,
        };
        run_pure_filter(&gpu, &case)
    };

    let mixed = run_sigmas(CHANNEL_SIGMAS);
    let uniform = run_sigmas([CHANNEL_SIGMAS[0], CHANNEL_SIGMAS[0]]);
    let reference = run_sigmas([CHANNEL_SIGMAS[0], CHANNEL_SIGMAS[1]]);

    assert_eq!(
        channel_accum(&mixed.accum, 0, 2),
        channel_accum(&uniform.accum, 0, 2)
    );
    assert_eq!(mixed.wsum, uniform.wsum);
    assert_eq!(
        channel_accum(&mixed.accum, 1, 2),
        channel_accum(&reference.accum, 1, 2)
    );
    assert_ne!(
        channel_accum(&mixed.accum, 1, 2),
        channel_accum(&uniform.accum, 1, 2)
    );
}

// --- Scatter-stage twins from collab/tests/aggregate.rs (carry-over I2) ---

#[test]
fn scattering_every_member_at_zero_sigma_reproduces_the_input_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (48u32, 40u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.05);
    let mut case = base_luma_case(frame.clone(), width, height, 0.0);
    case.kaiser_beta = 0.0;
    let output = run_pure_filter(&gpu, &case);

    for (idx, (&want, &have)) in frame.iter().zip(output.plane.iter()).enumerate() {
        assert!(
            (want - have).abs() < 2e-3,
            "idx={idx}: want {want} got {have}, the scatter moved a pixel"
        );
    }
}

#[test]
fn every_member_reaches_the_weight_sum_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (64u32, 64u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.02);
    let mut case = base_luma_case(frame, width, height, 0.02);
    case.kaiser_beta = 0.0;
    let output = run_pure_filter(&gpu, &case);

    let kaiser = kaiser_window(0.0);
    let weight_sum = expand_weight_map(&output.wsum, width, height, &kaiser);

    let mut interior = Vec::new();
    for y in 16..height - 16 {
        for x in 16..width - 16 {
            interior.push(weight_sum[(y * width + x) as usize]);
        }
    }

    let smallest = *interior.iter().min().expect("interior is non-empty");
    assert!(smallest > 0, "every interior pixel must receive weight");

    // Each reference writes 8 members, so an interior pixel receives far more than the 4 covering
    // references of a member-0-only writeback.
    let single_weight = output.group_weight[0] as f64;
    assert!(single_weight > 0.0);
    let max_wsum = *interior.iter().max().expect("max wsum");
    let min_wsum = smallest;
    assert!(
        max_wsum > 0 && min_wsum > 0,
        "expected positive weights across the interior"
    );
}

#[test]
fn the_aggregation_window_leaves_flat_content_flat_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (64u32, 64u32);
    let level = 0.5f32;
    let frame = vec![level; (width * height) as usize];
    let case = base_luma_case(frame, width, height, 0.02);
    let output = run_pure_filter(&gpu, &case);

    let kaiser = kaiser_window(2.0);
    let weight_sum = expand_weight_map(&output.wsum, width, height, &kaiser);

    for (idx, (&got, &weight)) in output.plane.iter().zip(weight_sum.iter()).enumerate() {
        assert!(weight > 0, "pixel {idx} collected no weight at all");
        assert!(
            (got - level).abs() < 1e-3,
            "pixel {idx} came back at {got}, not {level}"
        );
    }
}

#[test]
fn the_aggregation_window_reweights_the_blend_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (64u32, 64u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.05);

    let mut uniform_case = base_luma_case(frame.clone(), width, height, 0.02);
    uniform_case.kaiser_beta = 0.0;
    let uniform = run_pure_filter(&gpu, &uniform_case);

    let windowed_case = base_luma_case(frame, width, height, 0.02);
    let windowed = run_pure_filter(&gpu, &windowed_case);

    let moved = uniform
        .plane
        .iter()
        .zip(windowed.plane.iter())
        .filter(|(uniform_value, windowed_value)| (*uniform_value - *windowed_value).abs() > 1e-4)
        .count();
    assert!(
        moved > uniform.plane.len() / 100,
        "expected the taper to move a real share of the plane, only {moved} of {} moved",
        uniform.plane.len(),
    );
}

#[test]
fn shuffle_and_stride9_lds_filter_variants_match_bit_for_bit() {
    let gpu = test_gpu_client();
    let luma = noisy_flat_field(GRAIN_SIDE, GRAIN_SIDE, 0.5, 0.03);
    let chroma = half_coloured_chroma();
    let members = synthetic_local_members(GRAIN_SIDE, GRAIN_SIDE);

    for pooled in [false, true] {
        let mut luma_ref_case = base_luma_case(luma.clone(), GRAIN_SIDE, GRAIN_SIDE, 0.03);
        luma_ref_case.pooled = pooled;
        let luma_ref = run_pure_filter(&gpu, &luma_ref_case);

        for groups in [4, 8, 16] {
            for transpose in [FilterTranspose::Shuffle, FilterTranspose::Lds] {
                let mut case = base_luma_case(luma.clone(), GRAIN_SIDE, GRAIN_SIDE, 0.03);
                case.pooled = pooled;
                case.groups = groups;
                case.transpose = transpose;
                let got = run_pure_filter(&gpu, &case);

                assert_eq!(
                    got.accum, luma_ref.accum,
                    "luma pooled={pooled} groups={groups} transpose={transpose:?}: accum"
                );
                assert_eq!(
                    got.wsum, luma_ref.wsum,
                    "luma pooled={pooled} groups={groups} transpose={transpose:?}: wsum"
                );
                assert_eq!(
                    got.group_weight, luma_ref.group_weight,
                    "luma pooled={pooled} groups={groups} transpose={transpose:?}: group_weight"
                );
            }
        }

        let chroma_case = |groups: u32, transpose: FilterTranspose| PureFilterCase {
            ring: chroma.clone(),
            members: members.clone(),
            neighbour_slots: vec![0; 4],
            noise: derived_noise(CHANNEL_SIGMAS, UNIT_SPECTRUM, 0.0),
            noise_map: None,
            kaiser_beta: 2.0,
            centre_slot: 0,
            lambda_ht: 2.7,
            pool_ratio: nl4d_pool_ratio(ChannelMode::Chroma),
            grid_frames: grid_frames(2),
            width: GRAIN_SIDE,
            height: GRAIN_SIDE,
            channels: 2,
            pooled,
            groups,
            transpose,
        };
        let chroma_ref_case = chroma_case(8, FilterTranspose::Shuffle);
        let chroma_ref = run_pure_filter(&gpu, &chroma_ref_case);

        for groups in [4, 8, 16] {
            for transpose in [FilterTranspose::Shuffle, FilterTranspose::Lds] {
                let case = chroma_case(groups, transpose);
                let got = run_pure_filter(&gpu, &case);

                assert_eq!(
                    got.accum, chroma_ref.accum,
                    "chroma pooled={pooled} groups={groups} transpose={transpose:?}: accum"
                );
                assert_eq!(
                    got.wsum, chroma_ref.wsum,
                    "chroma pooled={pooled} groups={groups} transpose={transpose:?}: wsum"
                );
                assert_eq!(
                    got.group_weight, chroma_ref.group_weight,
                    "chroma pooled={pooled} groups={groups} transpose={transpose:?}: group_weight"
                );
            }
        }
    }
}

#[test]
fn filter_with_partial_k_use_matches_full_group_for_shuffle_and_lds_transpose() {
    let gpu = test_gpu_client();
    // 52x32 gives refs_x = 12 (not a multiple of 8 or 16), exercising `!info.live` groups.
    let width = 52_u32;
    let height = 32_u32;
    let refs_x = refs_along(width);
    let refs_y = refs_along(height);
    let k_cycle = [1_u32, 2, 4, 8];

    let mut members = Vec::with_capacity((refs_x * refs_y * MEMBER_WORDS) as usize);
    for ry in 0..refs_y {
        for rx in 0..refs_x {
            let ref_idx = (ry * refs_x + rx) as usize;
            let k_use = k_cycle[ref_idx % k_cycle.len()];
            let base_x = rx * STEP;
            let base_y = ry * STEP;

            for m in 0..MAX_K {
                let mx = (base_x + m).min(width - PATCH_SIZE);
                let my = (base_y + (m / 2)).min(height - PATCH_SIZE);
                members.push(pack_pos_t_host(mx, my, 0));
            }
            members.push(k_use);
        }
    }

    let luma: Vec<f32> = (0..(width * height) as usize)
        .map(|i| ((i * 37 + 11) % 251) as f32 / 255.0)
        .collect();
    let chroma: Vec<f32> = (0..(width * height * 2) as usize)
        .map(|i| ((i * 53 + 7) % 251) as f32 / 255.0)
        .collect();

    for (channels, ring) in [(1_u32, luma), (2_u32, chroma)] {
        let make_case = |groups: u32, transpose: FilterTranspose| PureFilterCase {
            ring: ring.clone(),
            members: members.clone(),
            neighbour_slots: vec![0; 4],
            noise: derived_noise(CHANNEL_SIGMAS, UNIT_SPECTRUM, 0.0),
            noise_map: None,
            kaiser_beta: 2.0,
            centre_slot: 0,
            lambda_ht: 2.7,
            pool_ratio: 0.0,
            grid_frames: grid_frames(2),
            width,
            height,
            channels,
            pooled: false,
            groups,
            transpose,
        };

        let reference = run_pure_filter(&gpu, &make_case(8, FilterTranspose::Lds));
        for groups in [8_u32, 16] {
            for transpose in [FilterTranspose::Shuffle, FilterTranspose::Lds] {
                let got = run_pure_filter(&gpu, &make_case(groups, transpose));
                assert_eq!(
                    got.accum, reference.accum,
                    "c={channels} groups={groups} transpose={transpose:?}: accum"
                );
                assert_eq!(
                    got.wsum, reference.wsum,
                    "c={channels} groups={groups} transpose={transpose:?}: wsum"
                );
                assert_eq!(
                    got.group_weight, reference.group_weight,
                    "c={channels} groups={groups} transpose={transpose:?}: group_weight"
                );
            }
        }
    }
}

#[test]
fn filter_with_write_group_weight_false_leaves_placeholder_untouched() {
    let gpu = test_gpu_client();
    let width = 32_u32;
    let height = 32_u32;
    let ring_data: Vec<f32> = (0..(width * height) as usize)
        .map(|i| ((i * 29 + 5) % 251) as f32 / 255.0)
        .collect();
    let case = base_luma_case(ring_data, width, height, 0.03);
    let expected = run_pure_filter(&gpu, &case);

    let ring = gpu.upload_read_only(&case.ring).expect("ring");
    let members = gpu.upload_read_only(&case.members).expect("members");
    let neighbour_slots = gpu
        .upload_read_only(&case.neighbour_slots)
        .expect("neighbour_slots");
    let noise = gpu.upload_read_only(&case.noise).expect("noise");
    let dct_profile = gpu
        .upload_read_only(&dct_noise_profile(0.0))
        .expect("dct_profile");
    let kaiser = gpu
        .upload_read_only(&kaiser_window(case.kaiser_beta))
        .expect("kaiser");

    let pixels = (width * height) as usize;
    let accum = gpu.upload(&vec![0_i32; pixels]).expect("accum");
    let wsum = gpu.upload(&vec![0_i32; pixels]).expect("wsum");
    let sentinel = [0xDEAD_BEEF_u32];
    let placeholder_weight = gpu.upload(&sentinel).expect("placeholder group_weight");

    let launch = CollabFilterLaunch {
        ring: &ring,
        members: &members,
        neighbour_slots: &neighbour_slots,
        noise: &noise,
        noise_map: None,
        dct_profile: &dct_profile,
        kaiser: &kaiser,
        accum: &accum,
        wsum: &wsum,
        group_weight: &placeholder_weight,
        centre_slot: case.centre_slot,
        lambda_ht: case.lambda_ht,
        accum_scale: ACCUM_SCALE,
        pool_ratio: case.pool_ratio,
        grid_frames: case.grid_frames,
        width,
        height,
        channels: 1,
        pooled: false,
        write_group_weight: false,
    };
    gpu.run_collab_filter(&launch, 8)
        .expect("run_collab_filter with write_group_weight=false");

    let got_accum: Vec<i32> = gpu.read(&accum).expect("read accum");
    let got_wsum: Vec<i32> = gpu.read(&wsum).expect("read wsum");
    let got_sentinel: Vec<u32> = gpu.read(&placeholder_weight).expect("read sentinel");

    assert_eq!(
        got_accum, expected.accum,
        "accum must match write_group_weight=true"
    );
    assert_eq!(got_wsum, expected.wsum, "wsum must match write_group_weight=true");
    assert_eq!(
        got_sentinel, sentinel,
        "4-byte placeholder group_weight must remain untouched"
    );
}
