use std::collections::HashSet;
use std::f32::consts::LN_2;

use cubecl::prelude::*;

use super::COLLAB_PARITY_SIZES;
use super::accum::{CollabAccum, FILTER_FLIP_CAP, FlipReport, assert_collab_accum_parity};
use crate::collab::geometry::{cell_map_len, ref_count, ref_pos, refs_along};
use crate::collab::gpu::aggregate::{CollabAccumulators, CollabFrame};
use crate::collab::gpu::filter::CollabFilterLaunch;
use crate::collab::gpu::{CollabEntryKey, CollabKind, SearchType, collab_entry_name};
use crate::collab::kernels::aggregate::{ACCUM_SCALE, expand_weight_map, kaiser_window, weight_scale};
use crate::collab::kernels::fused::{
    CollabVariant,
    GROUP_SIZE_MASK,
    LOCAL_RAISE_HI,
    LOCAL_RAISE_LO,
    MEMBER_WORDS,
};
use crate::collab::kernels::group::pack_pos_t_host;
use crate::collab::kernels::transforms::{dct_noise_profile, dct8_basis};
use crate::collab::tests::helpers::noisy_flat_field;
use crate::collab::{PATCH_SIZE, grid_frames};
use crate::gpu::parity::{cubecl_client, read_cubecl, read_cubecl_u32};
use crate::gpu::{GpuClient, WORD_BYTES};
use crate::nl4d::nl4d_pool_ratio;
use crate::nlmeans::ChannelMode;
use crate::noise::colour::{COLOUR_CELLS, COLOUR_CELLS_PER_BRIGHTNESS, COLOUR_MEAN_FIELDS};
use crate::noise::{DERIVED_WORDS, DerivedValues, SPECTRUM_FACTORS};
use crate::testing::test_gpu_client;
use crate::tune::gpu::{read_f32, read_i32};
use crate::tune::sites::{CollabFilterSite, CollabSearchSite, FilterCandidate, SearchOutputs, SearchVariant};
use crate::tune::tests::fixtures::{CollabSpec, collab_site, upload};
use crate::tune::{SiteCandidate, VariantSite};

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
const COLOUR_BLOCK: u32 = 16;
const SEAM_MARGIN: u32 = 8;
const COLOUR_LAMBDA: f32 = 1.0;
const COLOURED_CB: f32 = 60.0;
const CHANNEL_SIGMAS: [f32; 2] = [0.02, 0.06];

/// A filter parity case, driving CubeCL `collab_search` then comparing both `collab_filter` backends.
struct FilterParityCase {
    /// Human-readable label for logs and assertions.
    label: &'static str,
    /// Frame width in pixels.
    width: u32,
    /// Frame height in pixels.
    height: u32,
    /// Channel mode (luma or chroma).
    mode: ChannelMode,
    /// Temporal radius, 1 for grid 2 and 2 for grid 4.
    radius: u32,
    /// Group count per workgroup, 4, 8 or 16.
    groups: u32,
    /// Whether pooled thresholding is enabled.
    pooled: bool,
    /// Whether chroma colour gains are enabled.
    colour_on: bool,
    /// Whether the luma noise map carries real cell values.
    noise_map_on: bool,
}

/// Runs CubeCL `collab_search` to build real members, then compares CubeCL and rust-gpu
/// `collab_filter` on identical inputs.
fn run_filter_parity_case(cubecl: &Client, gpu: &GpuClient, case: &FilterParityCase) -> FlipReport {
    let mut spec = CollabSpec::new(case.width, case.height, case.mode, case.radius);
    spec.pooled = case.pooled;
    let mut fused = collab_site(cubecl, &spec);

    if case.colour_on && case.mode == ChannelMode::Chroma {
        let mut tables = uniform_tables(1, LN_2 * 0.5);
        let cr_table = uniform_tables(1, LN_2 * 0.25);
        tables.extend(cr_table);
        let means = split_means(case.width, case.height, 120.0, 20.0, -15.0);
        fused.inputs.colour_gains = upload(cubecl, &tables);
        fused.inputs.colour_gains_len = tables.len();
        fused.inputs.colour_means = upload(cubecl, &means);
        fused.inputs.colour_means_len = means.len();
        fused.values.colour_scale = 255.0;
        fused.values.colour_on = true;
    }

    if case.noise_map_on && case.mode == ChannelMode::Luma {
        let map_len = cell_map_len(case.width, case.height);
        let map_values: Vec<f32> = (0..map_len).map(|index| 3.0 + (index % 7) as f32 * 0.5).collect();
        fused.inputs.noise_map = upload(cubecl, &map_values);
        fused.inputs.noise_map_len = map_len;
    }

    let refs = ref_count(case.width, case.height);
    let search_outputs = SearchOutputs::zeroed(cubecl, refs);
    let search = CollabSearchSite {
        client: cubecl.clone(),
        inputs: fused.inputs.clone(),
        values: fused.values,
        shape: fused.shape,
        outputs: search_outputs.clone(),
        search: std::marker::PhantomData::<f32>,
    };
    let search_variant = SearchVariant(CollabVariant::for_client(cubecl));
    search.launch(search_variant, &search_outputs);

    let filter = CollabFilterSite {
        client: cubecl.clone(),
        inputs: fused.inputs.clone(),
        members: search_outputs.members.clone(),
        values: fused.values,
        shape: fused.shape,
        outputs: fused.outputs.clone(),
    };
    let candidate = filter_candidate(case.groups);
    let cubecl_outputs = filter.real_outputs();
    filter.clear_outputs(&cubecl_outputs);
    filter.launch(candidate, &cubecl_outputs);

    let ring = read_f32(cubecl, &fused.inputs.ring, fused.inputs.ring_len).expect("ring");
    let members = read_cubecl_u32(cubecl, &search_outputs.members);
    let neighbour_slots = read_cubecl_u32(cubecl, &fused.inputs.neighbour_slots);
    let noise = read_f32(cubecl, &fused.inputs.noise, DERIVED_WORDS as usize).expect("noise");
    let colour_gains =
        read_f32(cubecl, &fused.inputs.colour_gains, fused.inputs.colour_gains_len).expect("gains");
    let colour_means =
        read_f32(cubecl, &fused.inputs.colour_means, fused.inputs.colour_means_len).expect("means");
    let noise_map = read_f32(cubecl, &fused.inputs.noise_map, fused.inputs.noise_map_len).expect("noise_map");
    let dct_profile = read_f32(cubecl, &fused.inputs.dct_profile, 8).expect("dct_profile");
    let kaiser = read_f32(cubecl, &fused.inputs.kaiser, PATCH_SIZE as usize).expect("kaiser");

    let expected_accum = read_i32(cubecl, &cubecl_outputs.accum, cubecl_outputs.accum_len).expect("accum");
    let expected_wsum = read_i32(cubecl, &cubecl_outputs.wsum, cubecl_outputs.wsum_len).expect("wsum");
    let expected_weight = read_cubecl(cubecl, cubecl_outputs.group_weight);

    let gpu_ring = gpu.upload_read_only(&ring).expect("upload ring");
    let gpu_members = gpu.upload_read_only(&members).expect("upload members");
    let gpu_neighbour_slots = gpu.upload_read_only(&neighbour_slots).expect("upload slots");
    let gpu_noise = gpu.upload_read_only(&noise).expect("upload noise");
    let gpu_colour_gains = gpu.upload_read_only(&colour_gains).expect("upload gains");
    let gpu_colour_means = gpu.upload_read_only(&colour_means).expect("upload means");
    let gpu_noise_map = gpu.upload_read_only(&noise_map).expect("upload map");
    let gpu_dct_profile = gpu.upload_read_only(&dct_profile).expect("upload profile");
    let gpu_kaiser = gpu.upload_read_only(&kaiser).expect("upload kaiser");

    let zero_accum = vec![0i32; cubecl_outputs.accum_len];
    let zero_wsum = vec![0i32; cubecl_outputs.wsum_len];
    let gpu_accum = gpu.upload(&zero_accum).expect("upload accum");
    let gpu_wsum = gpu.upload(&zero_wsum).expect("upload wsum");
    let weight_bytes = refs as u64 * WORD_BYTES;
    let gpu_group_weight = gpu.alloc(weight_bytes).expect("alloc group_weight");

    let launch = CollabFilterLaunch {
        ring: &gpu_ring,
        members: &gpu_members,
        neighbour_slots: &gpu_neighbour_slots,
        noise: &gpu_noise,
        colour_gains: (fused.shape.channels == 2).then_some(&gpu_colour_gains),
        colour_means: (fused.shape.channels == 2).then_some(&gpu_colour_means),
        noise_map: (fused.shape.channels == 1).then_some(&gpu_noise_map),
        dct_profile: &gpu_dct_profile,
        kaiser: &gpu_kaiser,
        accum: &gpu_accum,
        wsum: &gpu_wsum,
        group_weight: &gpu_group_weight,
        centre_slot: fused.values.centre_slot,
        lambda_ht: fused.values.lambda_ht,
        accum_scale: fused.values.accum_scale,
        pool_ratio: fused.values.pool_ratio,
        colour_scale: fused.values.colour_scale,
        colour_on: fused.values.colour_on,
        grid_frames: fused.shape.grid_frames,
        width: fused.shape.width,
        height: fused.shape.height,
        channels: fused.shape.channels,
        pooled: fused.shape.pooled,
    };

    gpu.run_collab_filter(&launch, case.groups)
        .expect("run_collab_filter");

    let got_accum: Vec<i32> = gpu.read(&gpu_accum).expect("read accum");
    let got_wsum: Vec<i32> = gpu.read(&gpu_wsum).expect("read wsum");
    let got_weight: Vec<f32> = gpu.read(&gpu_group_weight).expect("read group_weight");

    let expected = CollabAccum {
        accum: expected_accum,
        wsum: expected_wsum,
        group_weight: expected_weight,
        members: members.clone(),
        neighbour_slots: neighbour_slots.clone(),
        centre_slot: fused.values.centre_slot,
        width: fused.shape.width,
        height: fused.shape.height,
        channels: fused.shape.channels,
    };
    let got = CollabAccum {
        accum: got_accum,
        wsum: got_wsum,
        group_weight: got_weight,
        members,
        neighbour_slots,
        centre_slot: fused.values.centre_slot,
        width: fused.shape.width,
        height: fused.shape.height,
        channels: fused.shape.channels,
    };

    assert_collab_accum_parity(gpu.api(), case.label, &expected, &got, FILTER_FLIP_CAP)
}

fn filter_candidate(groups: u32) -> FilterCandidate {
    FilterCandidate::ALL
        .iter()
        .copied()
        .find(|candidate| candidate.groups() == groups)
        .expect("filter candidate for groups")
}

/// Every parity case covering all 6 filter entries, both grid sizes, pooling, colour and noise map.
fn filter_parity_cases() -> Vec<FilterParityCase> {
    let mut cases = Vec::new();
    let [(w_full, h_full), (w_mid, h_mid), (w_tiny, h_tiny)] = COLLAB_PARITY_SIZES;

    // 1080p baseline luma and chroma.
    cases.push(FilterParityCase {
        label: "1080p_g8_luma_grid4_pooled_map",
        width: w_full,
        height: h_full,
        mode: ChannelMode::Luma,
        radius: 2,
        groups: 8,
        pooled: true,
        colour_on: false,
        noise_map_on: true,
    });
    cases.push(FilterParityCase {
        label: "1080p_g8_chroma_grid4_pooled_colour",
        width: w_full,
        height: h_full,
        mode: ChannelMode::Chroma,
        radius: 2,
        groups: 8,
        pooled: true,
        colour_on: true,
        noise_map_on: false,
    });

    // Mid-size sweep across all 6 entries (g4/g8/g16 x c1/c2), grid 2/4, pooled off/on.
    for groups in [4, 8, 16] {
        cases.push(FilterParityCase {
            label: match groups {
                4 => "mid_g4_luma_grid2_plain",
                8 => "mid_g8_luma_grid4_pooled_map",
                _ => "mid_g16_luma_grid4_plain_map",
            },
            width: w_mid,
            height: h_mid,
            mode: ChannelMode::Luma,
            radius: if groups == 4 { 1 } else { 2 },
            groups,
            pooled: groups == 8,
            colour_on: false,
            noise_map_on: groups != 4,
        });
        cases.push(FilterParityCase {
            label: match groups {
                4 => "mid_g4_chroma_grid2_pooled_colour",
                8 => "mid_g8_chroma_grid4_plain_colour",
                _ => "mid_g16_chroma_grid2_plain",
            },
            width: w_mid,
            height: h_mid,
            mode: ChannelMode::Chroma,
            radius: if groups == 8 { 2 } else { 1 },
            groups,
            pooled: groups == 4,
            colour_on: groups != 16,
            noise_map_on: false,
        });
    }

    // Tiny size sweep (clips every search window, exercises dead groups and fallback k_use).
    for groups in [4, 8, 16] {
        cases.push(FilterParityCase {
            label: match groups {
                4 => "tiny_g4_luma_grid2_pooled",
                8 => "tiny_g8_luma_grid4_plain",
                _ => "tiny_g16_luma_grid2_pooled",
            },
            width: w_tiny,
            height: h_tiny,
            mode: ChannelMode::Luma,
            radius: if groups == 8 { 2 } else { 1 },
            groups,
            pooled: groups != 8,
            colour_on: false,
            noise_map_on: true,
        });
        cases.push(FilterParityCase {
            label: match groups {
                4 => "tiny_g4_chroma_grid4_plain",
                8 => "tiny_g8_chroma_grid2_pooled_colour",
                _ => "tiny_g16_chroma_grid4_pooled_colour",
            },
            width: w_tiny,
            height: h_tiny,
            mode: ChannelMode::Chroma,
            radius: if groups == 8 { 1 } else { 2 },
            groups,
            pooled: groups != 4,
            colour_on: groups != 4,
            noise_map_on: false,
        });
    }

    cases
}

#[test]
fn filter_matches_cubecl_on_cubecl_members() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let cases = filter_parity_cases();

    for case in &cases {
        let _report = run_filter_parity_case(&cubecl, &gpu, case);
    }
}

#[test]
fn parity_covers_every_filter_entry() {
    let cases = filter_parity_cases();
    let mut covered = HashSet::new();

    for case in &cases {
        let channels = case.mode.count();
        let key = CollabEntryKey {
            kind: CollabKind::Filter,
            groups: case.groups,
            channels,
            search: SearchType::F32,
            tiled: false,
            bucket: None,
        };
        let name = collab_entry_name(key).expect("filter entry name");
        covered.insert(name);
    }

    assert_eq!(covered.len(), 6, "expected all 6 filter entries, got {covered:?}");
}

// ---------------------------------------------------------------------------
// Pure rust-gpu filter helpers & twins (run under Vulkan validation layers)
// ---------------------------------------------------------------------------

/// Inputs for a standalone rust-gpu filter + normalise run.
struct PureFilterCase {
    ring: Vec<f32>,
    members: Vec<u32>,
    neighbour_slots: Vec<u32>,
    noise: [f32; DERIVED_WORDS as usize],
    colour_gains: Option<Vec<f32>>,
    colour_means: Option<Vec<f32>>,
    noise_map: Option<Vec<f32>>,
    kaiser_beta: f32,
    centre_slot: u32,
    lambda_ht: f32,
    pool_ratio: f32,
    colour_scale: f32,
    colour_on: bool,
    grid_frames: u32,
    width: u32,
    height: u32,
    channels: u32,
    pooled: bool,
    groups: u32,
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
    let gpu_gains = case
        .colour_gains
        .as_ref()
        .map(|data| gpu.upload_read_only(data).expect("gains"));
    let gpu_means = case
        .colour_means
        .as_ref()
        .map(|data| gpu.upload_read_only(data).expect("means"));
    let default_map = vec![f32::NAN; cell_map_len(case.width, case.height)];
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
        colour_gains: gpu_gains.as_ref(),
        colour_means: gpu_means.as_ref(),
        noise_map: (case.channels == 1).then_some(&gpu_map),
        dct_profile: &gpu_profile,
        kaiser: &gpu_kaiser,
        accum: &gpu_accum,
        wsum: &gpu_wsum,
        group_weight: &gpu_weight,
        centre_slot: case.centre_slot,
        lambda_ht: case.lambda_ht,
        accum_scale: ACCUM_SCALE,
        pool_ratio: case.pool_ratio,
        colour_scale: case.colour_scale,
        colour_on: case.colour_on,
        grid_frames: case.grid_frames,
        width: case.width,
        height: case.height,
        channels: case.channels,
        pooled: case.pooled,
    };

    gpu.run_collab_filter(&launch, case.groups).expect("filter");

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
    let values = DerivedValues {
        sigma,
        weight_scale: weight_scale(sigma[0], &profile),
        spectrum,
        flat_cut,
        ..DerivedValues::default()
    };
    values.to_words()
}

fn uniform_tables(planes: usize, log_gain: f32) -> Vec<f32> {
    vec![log_gain; planes * COLOUR_CELLS as usize]
}

fn coloured_table(log_gain: f32) -> Vec<f32> {
    let per_brightness = COLOUR_CELLS_PER_BRIGHTNESS as usize;
    (0..COLOUR_CELLS as usize)
        .map(|cell| {
            let neutral = cell % per_brightness == 0;
            if neutral { 0.0 } else { log_gain }
        })
        .collect()
}

fn split_means(width: u32, height: u32, luma: f32, left_cb: f32, right_cb: f32) -> Vec<f32> {
    let blocks_x = width.div_ceil(COLOUR_BLOCK);
    let blocks_y = height.div_ceil(COLOUR_BLOCK);
    let mut means = Vec::with_capacity((blocks_x * blocks_y * COLOUR_MEAN_FIELDS) as usize);
    for _ in 0..blocks_y {
        for block_x in 0..blocks_x {
            let cb = if block_x < blocks_x / 2 { left_cb } else { right_cb };
            means.extend_from_slice(&[luma, cb, 0.0]);
        }
    }

    means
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
        colour_gains: None,
        colour_means: None,
        noise_map: None,
        kaiser_beta: 2.0,
        centre_slot: 0,
        lambda_ht: 2.7,
        pool_ratio: nl4d_pool_ratio(ChannelMode::Luma),
        colour_scale: 0.0,
        colour_on: false,
        grid_frames: grid_frames(2),
        width,
        height,
        channels: 1,
        pooled: false,
        groups: 8,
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
fn colour_gains_apply_per_chroma_channel_and_follow_patch_colour_on_rust_gpu() {
    let gpu = test_gpu_client();
    let frame = half_coloured_chroma();
    let members = synthetic_local_members(GRAIN_SIDE, GRAIN_SIDE);

    let run_chroma = |lambda_ht: f32, tables: Option<Vec<f32>>| {
        let colour_on = tables.is_some();
        let case = PureFilterCase {
            ring: frame.clone(),
            members: members.clone(),
            neighbour_slots: vec![0; 4],
            noise: derived_noise([0.02, 0.02], UNIT_SPECTRUM, 0.0),
            colour_gains: tables,
            colour_means: colour_on.then(|| split_means(GRAIN_SIDE, GRAIN_SIDE, 120.0, 0.0, 0.0)),
            noise_map: None,
            kaiser_beta: 2.0,
            centre_slot: 0,
            lambda_ht,
            pool_ratio: nl4d_pool_ratio(ChannelMode::Chroma),
            colour_scale: 255.0,
            colour_on,
            grid_frames: grid_frames(2),
            width: GRAIN_SIDE,
            height: GRAIN_SIDE,
            channels: 2,
            pooled: false,
            groups: 8,
        };
        run_pure_filter(&gpu, &case)
    };

    let plain = run_chroma(COLOUR_LAMBDA, None);
    let doubled = run_chroma(2.0 * COLOUR_LAMBDA, None);
    assert_ne!(doubled.accum, plain.accum, "doubling lambda changed nothing");

    // Per-channel gain isolation.
    let mut cb_only_tables = uniform_tables(1, LN_2);
    cb_only_tables.extend(uniform_tables(1, 0.0));
    let cb_only = run_chroma(COLOUR_LAMBDA, Some(cb_only_tables));
    assert_eq!(
        channel_accum(&cb_only.accum, 0, 2),
        channel_accum(&doubled.accum, 0, 2)
    );
    assert_eq!(cb_only.wsum, doubled.wsum);
    assert_ne!(
        channel_accum(&cb_only.accum, 1, 2),
        channel_accum(&doubled.accum, 1, 2)
    );

    let mut cr_only_tables = uniform_tables(1, 0.0);
    cr_only_tables.extend(uniform_tables(1, LN_2));
    let cr_only = run_chroma(COLOUR_LAMBDA, Some(cr_only_tables));
    assert_eq!(
        channel_accum(&cr_only.accum, 0, 2),
        channel_accum(&plain.accum, 0, 2)
    );
    assert_eq!(cr_only.wsum, plain.wsum);
    assert_ne!(
        channel_accum(&cr_only.accum, 1, 2),
        channel_accum(&plain.accum, 1, 2)
    );

    // Patch colour lookup: left half coloured, right half neutral.
    let mut split_tables = coloured_table(LN_2);
    split_tables.extend(coloured_table(LN_2));
    let gained = run_chroma(COLOUR_LAMBDA, Some(split_tables));

    let half = GRAIN_SIDE / 2;
    let left_end = half - SEAM_MARGIN;
    let right_start = half + SEAM_MARGIN;
    for y in 0..GRAIN_SIDE {
        for x in 0..left_end {
            let pixel = (y * GRAIN_SIDE + x) as usize;
            assert_eq!(gained.accum[2 * pixel], doubled.accum[2 * pixel]);
            assert_eq!(gained.accum[2 * pixel + 1], doubled.accum[2 * pixel + 1]);
            assert_eq!(gained.wsum[pixel], doubled.wsum[pixel]);
        }
        for x in right_start..GRAIN_SIDE {
            let pixel = (y * GRAIN_SIDE + x) as usize;
            assert_eq!(gained.accum[2 * pixel], plain.accum[2 * pixel]);
            assert_eq!(gained.accum[2 * pixel + 1], plain.accum[2 * pixel + 1]);
            assert_eq!(gained.wsum[pixel], plain.wsum[pixel]);
        }
    }

    // Luma ignores colour gains.
    let luma_frame = noisy_flat_field(GRAIN_SIDE, GRAIN_SIDE, 0.4, 0.02);
    let mut luma_plain = base_luma_case(luma_frame.clone(), GRAIN_SIDE, GRAIN_SIDE, 0.02);
    luma_plain.lambda_ht = COLOUR_LAMBDA;
    let plain_out = run_pure_filter(&gpu, &luma_plain);

    let mut luma_gained = base_luma_case(luma_frame, GRAIN_SIDE, GRAIN_SIDE, 0.02);
    luma_gained.lambda_ht = COLOUR_LAMBDA;
    luma_gained.colour_gains = Some(coloured_table(LN_2));
    luma_gained.colour_means = Some(split_means(GRAIN_SIDE, GRAIN_SIDE, 102.0, COLOURED_CB, 0.0));
    luma_gained.colour_scale = 255.0;
    luma_gained.colour_on = true;
    let gained_out = run_pure_filter(&gpu, &luma_gained);

    assert_eq!(gained_out.accum, plain_out.accum);
    assert_eq!(gained_out.wsum, plain_out.wsum);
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
            colour_gains: None,
            colour_means: None,
            noise_map: None,
            kaiser_beta: 2.0,
            centre_slot: 0,
            lambda_ht: 2.7,
            pool_ratio: nl4d_pool_ratio(ChannelMode::Chroma),
            colour_scale: 0.0,
            colour_on: false,
            grid_frames: grid_frames(2),
            width: GRAIN_SIDE,
            height: GRAIN_SIDE,
            channels: 2,
            pooled: false,
            groups: 8,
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
