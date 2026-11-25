use std::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::collab::geometry::{cell_map_len, ref_count, refs_along};
use crate::collab::kernels::aggregate::{cross_frame_accum_scale, kaiser_window, weight_scale};
use crate::collab::kernels::transforms::dct_noise_profile;
use crate::collab::{MAX_K, grid_frames, nan_cell_map, needs_warp_uniform_search};
use crate::engine::align::StorageAlign;
use crate::motion::THSAD_PIXEL;
use crate::nl4d::nl4d_pool_ratio;
use crate::nlmeans::ChannelMode;
use crate::noise::tests::{CollabNoise, collab_noise_buffer, nlm_noise_buffer, sad_floor_buffer};
use crate::noise::{
    DERIVED_H2_INV_NORM,
    DERIVED_PILOT_H2_INV_NORM,
    DERIVED_SAD_FLOOR,
    DerivedValues,
    NOISE_CURVE_BINS,
};
use crate::tune::SiteCandidate;
use crate::tune::gpu::{zero_words, zeroed_words};
use crate::tune::sites::{
    AccumulateSite,
    CollabFilterSite,
    CollabInputs,
    CollabOutputs,
    CollabSearchSite,
    CollabShape,
    CollabSite,
    CollabValues,
    CollabVariant,
    ConfidenceBinding,
    SearchOutputs,
    TruemotionOutputs,
    TruemotionSite,
    TruemotionValues,
    WindowPass,
    WindowSite,
    allocate_accum,
};

/// Frames in every fixture ring. The centre is slot 1, with a neighbour either side.
pub(crate) const RING_FRAMES: u32 = 3;

/// Gives hashed content weights spread over most of 0..1 at the fixture patch sizes.
pub(crate) const H2_INV_NORM: f32 = 0.5;

/// The noise offset every fixture pair subtracts.
pub(crate) const NOISE_OFFSET: f32 = 1.0;

/// A value between 0.2 and 0.8, distinct for every index and seed.
pub(crate) fn hashed_unit(index: u32, seed: u32) -> f32 {
    let mut hash = index.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2C1B_3C6D);
    hash ^= hash >> 12;

    let unit = hash as f32 / u32::MAX as f32;
    0.2 + 0.6 * unit
}

/// A ring of `frames` frames of hashed values, with `channels` lanes per pixel.
pub(crate) fn hashed_ring(width: u32, height: u32, channels: u32, frames: u32, seed: u32) -> Vec<f32> {
    let len = width * height * channels * frames;
    (0..len).map(|index| hashed_unit(index, seed)).collect()
}

/// A unit-variance pseudo-Gaussian sample at `idx`, decorrelated across `seed` values.
///
/// It sums four hash-derived uniforms between -0.5 and 0.5 (Irwin-Hall), whose variance is 1/3.
pub(crate) fn seeded_unit_gaussian(idx: u32, seed: u32) -> f32 {
    let unit_std = (1.0f32 / 3.0f32).sqrt();

    let mut sum = 0.0f32;
    for k in 0..4u32 {
        let mut hash = (idx * 4 + k)
            .wrapping_mul(2654435761)
            .wrapping_add(seed.wrapping_mul(0x9E37_79B9).wrapping_add(k));
        hash ^= hash >> 15;
        hash = hash.wrapping_mul(0x85EB_CA6B);
        hash ^= hash >> 13;
        sum += (hash as f32 / u32::MAX as f32) - 0.5;
    }

    sum / unit_std
}

/// Adds independent pseudo-Gaussian noise to a `width * height` clean field, clamping once after.
///
/// Two calls with different `seed`s over the same `clean` field produce two independently noisy
/// copies of it.
pub(crate) fn noisy_field_over(clean: &[f32], width: u32, height: u32, sigma: f32, seed: u32) -> Vec<f32> {
    let mut frame = vec![0.0f32; (width * height) as usize];
    for idx in 0..(width * height) {
        let sample = seeded_unit_gaussian(idx, seed);
        frame[idx as usize] = (clean[idx as usize] + sample * sigma).clamp(0.0, 1.0);
    }

    frame
}

/// A `size * size` flat `base` field with [noisy_field_over] noise added.
pub(crate) fn noisy_copy(size: u32, base: f32, sigma: f32, seed: u32) -> Vec<f32> {
    let clean = vec![base; (size * size) as usize];
    noisy_field_over(&clean, size, size, sigma, seed)
}

pub(crate) fn upload(client: &Client, values: &[f32]) -> Handle {
    let bytes = f32::as_bytes(values);
    client.create_from_slice(bytes)
}

/// The geometry and switches of one windowed launch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WindowSpec {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) channels: ChannelMode,
    pub(crate) patch_radius: u32,
    pub(crate) search_radius: u32,
    pub(crate) pair: bool,
    pub(crate) reference: bool,
    pub(crate) confidence: bool,
    /// Whether the strength is read from the pilot's derived word.
    pub(crate) pilot: bool,
}

impl WindowSpec {
    pub(crate) fn single(width: u32, height: u32, channels: ChannelMode) -> Self {
        Self {
            width,
            height,
            channels,
            patch_radius: 2,
            search_radius: 3,
            pair: false,
            reference: false,
            confidence: false,
            pilot: false,
        }
    }

    pub(crate) fn pair(width: u32, height: u32, channels: ChannelMode) -> Self {
        Self {
            pair: true,
            ..Self::single(width, height, channels)
        }
    }
}

/// Confidences that vary by block, on an 8-pixel block grid.
fn confidence_binding(client: &Client, spec: &WindowSpec) -> ConfidenceBinding {
    let step = 8;
    let blocks_x = spec.width.div_ceil(step);
    let blocks_y = spec.height.div_ceil(step);
    let blocks = blocks_x * blocks_y;
    let forward_values: Vec<f32> = (0..blocks).map(|block| hashed_unit(block, 7)).collect();
    let backward_values: Vec<f32> = (0..blocks).map(|block| hashed_unit(block, 8)).collect();
    let forward = upload(client, &forward_values);
    let backward = upload(client, &backward_values);

    ConfidenceBinding {
        enabled: spec.confidence,
        forward,
        backward,
        len: blocks as usize,
        step,
        blocks_x,
        blocks_y,
    }
}

pub(crate) fn window_site(client: &Client, spec: &WindowSpec) -> WindowSite {
    let channels = spec.channels.count();
    let pixels = (spec.width * spec.height) as usize;
    let ring = hashed_ring(spec.width, spec.height, channels, RING_FRAMES, 1);
    let input = upload(client, &ring);
    let reference = spec.reference.then(|| {
        let reference_ring = hashed_ring(spec.width, spec.height, channels, RING_FRAMES, 2);
        upload(client, &reference_ring)
    });
    let outputs = allocate_accum(client, pixels * channels as usize, pixels);
    let h2_field = if spec.pilot {
        DERIVED_PILOT_H2_INV_NORM
    } else {
        DERIVED_H2_INV_NORM
    };
    let noise = nlm_noise_buffer(client, h2_field, H2_INV_NORM, NOISE_OFFSET);

    let pass = if spec.pair {
        let confidence = confidence_binding(client, spec);
        WindowPass::Pair {
            frame_fwd: 2,
            frame_bwd: 0,
            confidence,
        }
    } else {
        let side = 2 * spec.search_radius + 1;
        let offsets_len = (side * side) as usize;
        let offsets: Vec<f32> = (0..offsets_len).map(|index| 0.25 * (index % 5) as f32).collect();
        let offsets = upload(client, &offsets);
        WindowPass::Single { offsets, offsets_len }
    };

    WindowSite {
        client: client.clone(),
        pass,
        input,
        reference,
        ring_len: ring.len(),
        outputs,
        frame_t: 1,
        noise,
        h2_field,
        width: spec.width,
        height: spec.height,
        channels,
        patch_radius: spec.patch_radius,
        search_radius: spec.search_radius,
    }
}

/// The geometry of one accumulate launch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AccumulateSpec {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) channels: ChannelMode,
    pub(crate) q_x: i32,
    pub(crate) q_y: i32,
}

pub(crate) fn accumulate_site(client: &Client, spec: &AccumulateSpec) -> AccumulateSite {
    let channels = spec.channels.count();
    let pixels = (spec.width * spec.height) as usize;
    let ring = hashed_ring(spec.width, spec.height, channels, RING_FRAMES, 3);
    let input = upload(client, &ring);
    let weight_values: Vec<f32> = (0..pixels as u32).map(|index| hashed_unit(index, 4)).collect();
    let weights = upload(client, &weight_values);
    let outputs = allocate_accum(client, pixels * channels as usize, pixels);

    AccumulateSite {
        client: client.clone(),
        input,
        ring_len: ring.len(),
        weights,
        outputs,
        frame: 1,
        q_x: spec.q_x,
        q_y: spec.q_y,
        width: spec.width,
        height: spec.height,
        channels,
    }
}

/// Motion block geometry of the collab and truemotion fixtures.
pub(crate) const BLK_STEP: u32 = 8;
pub(crate) const BLKSIZE: u32 = 16;

/// The geometry and switches of one `collab_fused` launch over a cross-frame ring.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CollabSpec {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) channels: ChannelMode,
    pub(crate) radius: u32,
    pub(crate) spatial_radius: u32,
    pub(crate) pooled: bool,
    /// Every pixel the same, so every candidate distance ties.
    pub(crate) flat: bool,
    pub(crate) f16_search: bool,
}

impl CollabSpec {
    /// Hashed content at spatial radius 9, with the pooled threshold and the f16 search off.
    pub(crate) fn new(width: u32, height: u32, channels: ChannelMode, radius: u32) -> Self {
        Self {
            width,
            height,
            channels,
            radius,
            spatial_radius: 9,
            pooled: false,
            flat: false,
            f16_search: false,
        }
    }
}

/// The ring a collab fixture searches.
fn collab_ring(spec: &CollabSpec) -> Vec<f32> {
    let channels = spec.channels.count();
    let frames = 2 * spec.radius + 1;

    if spec.flat {
        let len = spec.width * spec.height * channels * frames;
        return vec![0.5f32; len as usize];
    }

    hashed_ring(spec.width, spec.height, channels, frames, 5)
}

/// A cross-frame ring of hashed content with motion and confidence fields that vary by block.
///
/// The confidences run from below `c_min` to 1, so some blocks skip their window and the rest are
/// searched. The centre is the middle slot, and the neighbour slots list the frames behind it and
/// then the frames ahead of it, nearest first.
pub(crate) fn collab_site(client: &Client, spec: &CollabSpec) -> CollabSite<f32> {
    let channels = spec.channels.count();
    let frames = 2 * spec.radius + 1;
    let pixels = (spec.width * spec.height) as usize;
    let ring_values = collab_ring(spec);
    let ring = upload(client, &ring_values);

    let blocks_x = spec.width.div_ceil(BLK_STEP);
    let blocks_y = spec.height.div_ceil(BLK_STEP);
    let conf_stride = blocks_x * blocks_y;
    let mv_stride = conf_stride * 2;
    let neighbours = 2 * spec.radius;
    let mut mv_values = vec![0i32; (neighbours * mv_stride).max(2) as usize];
    let mut confidence_values = vec![1.0f32; (neighbours * conf_stride).max(1) as usize];

    for t in 0..neighbours {
        for block in 0..conf_stride {
            let mv_index = (t * mv_stride + block * 2) as usize;
            let conf_index = (t * conf_stride + block) as usize;
            mv_values[mv_index] = (block % 11) as i32 - 5 + t as i32;
            mv_values[mv_index + 1] = 4 - (block % 9) as i32 - t as i32;
            confidence_values[conf_index] = ((block * 7 + t * 3) % 11) as f32 / 10.0;
        }
    }

    let mv_bytes = i32::as_bytes(&mv_values);
    let mv_field = client.create_from_slice(mv_bytes);
    let confidence = upload(client, &confidence_values);

    let centre_slot = spec.radius;
    let behind = (0..spec.radius).map(|offset| centre_slot - 1 - offset);
    let ahead = (0..spec.radius).map(|offset| centre_slot + 1 + offset);
    let mut slot_values: Vec<u32> = behind.chain(ahead).collect();
    if slot_values.is_empty() {
        slot_values.push(0);
    }

    let slot_bytes = u32::as_bytes(&slot_values);
    let neighbour_slots = client.create_from_slice(slot_bytes);

    let profile = dct_noise_profile(0.0);
    let sigma_value = 6.0 / 255.0;
    let live_channels = spec.channels.count() as usize;
    let sigma_values = vec![sigma_value; live_channels];
    let weight_norm = weight_scale(sigma_value, &profile);
    let noise_values = CollabNoise {
        sigma: &sigma_values,
        weight_scale: weight_norm,
        curve_valid: false,
    };
    let noise = collab_noise_buffer(client, noise_values);

    let curve_values = [0.0f32; NOISE_CURVE_BINS];
    let noise_curve = upload(client, &curve_values);
    let dct_profile = upload(client, &profile);
    let kaiser_taps = kaiser_window(0.0);
    let kaiser = upload(client, &kaiser_taps);
    let noise_map = nan_cell_map(client, spec.width, spec.height);

    let spatial_radius = spec.spatial_radius;
    let refs = ref_count(spec.width, spec.height);
    let accum_len = pixels * channels as usize * frames as usize;
    let wsum_len = pixels * frames as usize;
    let accum = client.empty(accum_len * size_of::<i32>());
    let wsum = client.empty(wsum_len * size_of::<i32>());
    let group_weight = client.empty(refs * size_of::<f32>());
    zero_words(client, &accum, accum_len);
    zero_words(client, &wsum, wsum_len);
    zero_words(client, &group_weight, refs);

    let inputs = CollabInputs {
        ring: ring.clone(),
        ring_len: ring_values.len(),
        search_ring: ring,
        search_len: channels as usize,
        mv_field,
        mv_len: mv_values.len(),
        confidence,
        conf_len: confidence_values.len(),
        neighbour_slots,
        neighbour_slots_len: slot_values.len(),
        noise,
        noise_curve,
        colour_gains: zeroed_words(client, 1),
        colour_gains_len: 1,
        colour_means: zeroed_words(client, 1),
        colour_means_len: 1,
        noise_map,
        noise_map_len: cell_map_len(spec.width, spec.height),
        dct_profile,
        kaiser,
    };
    let accum_scale = cross_frame_accum_scale(spatial_radius, spec.radius);
    let pool_ratio = if spec.pooled {
        nl4d_pool_ratio(spec.channels)
    } else {
        0.0
    };
    let values = CollabValues {
        centre_slot,
        c_min: 0.05,
        lambda_ht: 2.7,
        accum_scale,
        pool_ratio,
        colour_scale: 0.0,
        colour_on: false,
    };
    let frames_per_volume = grid_frames(spec.radius);
    let refs_x = refs_along(spec.width);
    let refs_y = refs_along(spec.height);
    let uniform_walk_only = needs_warp_uniform_search(client);
    let shape = CollabShape {
        f16_search: false,
        radius: spec.radius,
        grid_frames: frames_per_volume,
        refine: 2,
        mv_stride,
        conf_stride,
        blk_step: BLK_STEP,
        blksize: BLKSIZE,
        blocks_x,
        blocks_y,
        width: spec.width,
        height: spec.height,
        channels,
        k_max: MAX_K,
        spatial_radius,
        refs_x,
        refs_y,
        pooled: spec.pooled,
        uniform_walk_only,
    };
    let outputs = CollabOutputs {
        accum,
        wsum,
        group_weight,
        accum_len,
        wsum_len,
        refs,
    };

    CollabSite {
        client: client.clone(),
        inputs,
        values,
        shape,
        outputs,
        search: PhantomData,
    }
}

/// [collab_site] scoring its candidates from an f16 copy of the ring.
pub(crate) fn collab_site_f16(client: &Client, spec: &CollabSpec) -> CollabSite<half::f16> {
    let site = collab_site(client, spec);
    let ring_values = collab_ring(spec);
    let search_values: Vec<half::f16> = ring_values
        .iter()
        .map(|&value| half::f16::from_f32(value))
        .collect();
    let search_bytes = half::f16::as_bytes(&search_values);
    let search_ring = client.create_from_slice(search_bytes);

    let inputs = CollabInputs {
        search_ring,
        search_len: search_values.len(),
        ..site.inputs
    };
    let shape = CollabShape {
        f16_search: true,
        ..site.shape
    };

    CollabSite {
        client: site.client,
        inputs,
        values: site.values,
        shape,
        outputs: site.outputs,
        search: PhantomData,
    }
}

/// The search and filter sites for the same pass as `site`, sharing a zeroed member buffer.
pub(crate) fn split_sites<S: Float>(site: &CollabSite<S>) -> (CollabSearchSite<S>, CollabFilterSite) {
    let client = &site.client;
    let search_outputs = SearchOutputs::zeroed(client, site.outputs.refs);
    let members = search_outputs.members.clone();

    let search = CollabSearchSite {
        client: client.clone(),
        inputs: site.inputs.clone(),
        values: site.values,
        shape: site.shape,
        outputs: search_outputs,
        search: PhantomData,
    };
    let filter = CollabFilterSite {
        client: client.clone(),
        inputs: site.inputs.clone(),
        members,
        values: site.values,
        shape: site.shape,
        outputs: site.outputs.clone(),
    };

    (search, filter)
}

/// The content a truemotion fixture scores its candidates against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TruemotionContent {
    /// Distinct values everywhere. Neighbour `n` is the centre shifted by `(2 - n, 1 + n % 2)` and
    /// lightly perturbed.
    Textured,
    /// Every pixel the same, so every candidate scores a SAD of zero.
    Flat,
    /// A 4x4 tile repeated across every frame, so candidates a whole tile apart score equal SADs.
    Periodic,
}

/// Which candidates and penalty a truemotion fixture runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TruemotionStage {
    /// The field's own candidates under the unscaled penalty, as the verbatim reference runs them.
    Legacy,
    /// Seeds, a camera model, the refine, the surcharge, the fade and the noise-scaled penalty.
    Shipped,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TruemotionSpec {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) content: TruemotionContent,
    pub(crate) field_lambda: f32,
    pub(crate) neighbours: u32,
    pub(crate) stage: TruemotionStage,
}

/// The shift textured neighbour `neighbour` holds the centre at.
fn truemotion_shift(neighbour: u32) -> (i32, i32) {
    let shift_x = 2 - neighbour as i32;
    let shift_y = 1 + (neighbour as i32 % 2);
    (shift_x, shift_y)
}

/// The centre frame and one frame per neighbour.
///
/// Textured neighbours are each shifted by their own amount. Flat and periodic neighbours repeat
/// the centre, so their candidates keep tying pixel for pixel.
fn truemotion_frames(spec: &TruemotionSpec) -> Vec<Vec<f32>> {
    let pixels = (spec.width * spec.height) as usize;
    let tile: Vec<f32> = (0..16).map(|index| hashed_unit(index, 11)).collect();
    let centre: Vec<f32> = match spec.content {
        TruemotionContent::Flat => vec![0.5f32; pixels],
        TruemotionContent::Periodic => (0..pixels as u32)
            .map(|index| {
                let x = index % spec.width;
                let y = index / spec.width;
                tile[((y % 4) * 4 + x % 4) as usize]
            })
            .collect(),
        TruemotionContent::Textured => (0..pixels as u32).map(|index| hashed_unit(index, 12)).collect(),
    };

    let mut frames = vec![centre.clone()];

    if spec.content != TruemotionContent::Textured {
        for _ in 0..spec.neighbours {
            let duplicate = centre.clone();
            frames.push(duplicate);
        }

        return frames;
    }

    for neighbour in 0..spec.neighbours {
        let (shift_x, shift_y) = truemotion_shift(neighbour);
        let moved: Vec<f32> = (0..pixels as u32)
            .map(|index| {
                let x = (index % spec.width) as i32;
                let y = (index / spec.width) as i32;
                let source_x = (x - shift_x).clamp(0, spec.width as i32 - 1) as u32;
                let source_y = (y - shift_y).clamp(0, spec.height as i32 - 1) as u32;
                let source = centre[(source_y * spec.width + source_x) as usize];
                let perturbation = (hashed_unit(index + neighbour * 7919, 13) - 0.5) * 0.02;
                source + perturbation
            })
            .collect();
        frames.push(moved);
    }

    frames
}

/// The pyramid slot a truemotion fixture stores neighbour `neighbour` in.
///
/// The neighbours fill slots `0..neighbours` in reverse, so the table is never the identity once
/// there are two or more. The centre takes the last slot.
pub(crate) fn truemotion_neighbour_slot(neighbours: u32, neighbour: u32) -> u32 {
    neighbours - 1 - neighbour
}

/// A motion field of `neighbours` neighbours, `mv_stride` values apart, from a hashed pattern.
fn patterned_field(neighbours: usize, mv_stride: usize, blocks: usize, seed: i32) -> Vec<i32> {
    let mut field_values = vec![0i32; neighbours * mv_stride];
    for neighbour in 0..neighbours {
        for index in 0..2 * blocks {
            let pattern = (index % 7) as i32 - 3 + ((index / 14) % 3) as i32;
            let value = pattern + neighbour as i32 + seed * ((index / 6) % 2) as i32;
            field_values[neighbour * mv_stride + index] = value;
        }
    }

    field_values
}

/// A truemotion site over `spec.neighbours` neighbours laid out with the production padding.
pub(crate) fn truemotion_site(client: &Client, spec: &TruemotionSpec) -> TruemotionSite {
    let align = StorageAlign::from_client(client);
    let pixels = (spec.width * spec.height) as usize;
    let slot_pixels = align.pad_elems::<f32>(pixels);
    let frames = truemotion_frames(spec);

    let neighbour_table: Vec<u32> = (0..spec.neighbours)
        .map(|neighbour| truemotion_neighbour_slot(spec.neighbours, neighbour))
        .collect();

    let mut pyramid_values = vec![0.0f32; frames.len() * slot_pixels];
    let neighbour_frames = frames.iter().skip(1);
    for (&slot, frame) in neighbour_table.iter().zip(neighbour_frames) {
        let start = slot as usize * slot_pixels;
        pyramid_values[start..start + pixels].copy_from_slice(frame);
    }

    let centre_start = spec.neighbours as usize * slot_pixels;
    pyramid_values[centre_start..centre_start + pixels].copy_from_slice(&frames[0]);

    let pyramid = upload(client, &pyramid_values);
    let table_bytes = u32::as_bytes(&neighbour_table);
    let neighbour_slots = client.create_from_slice(table_bytes);

    let blocks_x = spec.width.div_ceil(BLK_STEP);
    let blocks_y = spec.height.div_ceil(BLK_STEP);
    let blocks = (blocks_x * blocks_y) as usize;
    let mv_stride = align.pad_elems::<i32>(2 * blocks);
    let conf_stride = align.pad_elems::<f32>(blocks);
    let neighbours = spec.neighbours as usize;

    let field_values = patterned_field(neighbours, mv_stride, blocks, 0);
    let field_bytes = i32::as_bytes(&field_values);
    let mv_in = client.create_from_slice(field_bytes);

    let shipped = spec.stage == TruemotionStage::Shipped;
    let vectors_len = neighbours * mv_stride;
    let confidence_len = neighbours * conf_stride;
    let vectors = client.empty(vectors_len * size_of::<i32>());
    let confidence = client.empty(confidence_len * size_of::<f32>());
    zero_words(client, &vectors, vectors_len);
    zero_words(client, &confidence, confidence_len);
    let sad = shipped.then(|| {
        let sad_len = 2 * confidence_len;
        let sad = client.empty(sad_len * size_of::<f32>());
        zero_words(client, &sad, sad_len);
        sad
    });
    let changes = shipped.then(|| {
        let changes = client.empty(confidence_len * size_of::<u32>());
        zero_words(client, &changes, confidence_len);
        changes
    });
    let outputs = TruemotionOutputs {
        vectors,
        vectors_len,
        confidence,
        confidence_len,
        writes_confidence: true,
        sad,
        changes,
        blocks,
        neighbours: spec.neighbours,
        mv_stride: mv_stride as u32,
        conf_stride: conf_stride as u32,
    };

    let block_area = (BLKSIZE * BLKSIZE) as f32;
    let thsad = block_area * THSAD_PIXEL;
    let lambda_base = spec.field_lambda * thsad;

    if !shipped {
        let noise_words = DerivedValues::default().to_words();
        let noise = upload(client, &noise_words);
        let values = TruemotionValues {
            lambda_base,
            lambda_noise: 0.0,
            surcharge: 0.0,
            fade_level: 0.0,
            thsad,
            sad_field: DERIVED_SAD_FLOOR,
        };

        return TruemotionSite {
            client: client.clone(),
            pyramid,
            pyramid_len: pyramid_values.len(),
            centre_slot: spec.neighbours,
            neighbour_slots,
            slot_pixels: slot_pixels as u32,
            mv_in,
            seeds: None,
            predictions: None,
            changes_in: None,
            outputs,
            values,
            noise,
            reads_floor: false,
            refine_radius: 0,
            width: spec.width,
            height: spec.height,
            blksize: BLKSIZE,
            step: BLK_STEP,
            blocks_x,
            blocks_y,
        };
    }

    let seed_values = patterned_field(neighbours, mv_stride, blocks, 3);
    let seed_bytes = i32::as_bytes(&seed_values);
    let seeds = client.create_from_slice(seed_bytes);

    let mut prediction_words = Vec::with_capacity(neighbours * 6);
    for neighbour in 0..spec.neighbours {
        let (shift_x, shift_y) = truemotion_shift(neighbour);
        let model = [1.0, 0.0, 0.0, 1.0, shift_x as f32, shift_y as f32];
        prediction_words.extend_from_slice(&model);
    }

    let predictions = upload(client, &prediction_words);

    // Every third block and its neighbours rescore, the rest keep their vectors unscored.
    let change_words: Vec<u32> = (0..confidence_len)
        .map(|index| u32::from(index % 3 == 0))
        .collect();
    let change_bytes = u32::as_bytes(&change_words);
    let changes_in = client.create_from_slice(change_bytes);
    let sad_floor = 0.3 * thsad;
    let noise = sad_floor_buffer(client, DERIVED_SAD_FLOOR, sad_floor);
    let values = TruemotionValues {
        lambda_base,
        lambda_noise: spec.field_lambda,
        surcharge: 0.125,
        fade_level: 2.0 * thsad,
        thsad,
        sad_field: DERIVED_SAD_FLOOR,
    };

    TruemotionSite {
        client: client.clone(),
        pyramid,
        pyramid_len: pyramid_values.len(),
        centre_slot: spec.neighbours,
        neighbour_slots,
        slot_pixels: slot_pixels as u32,
        mv_in,
        seeds: Some(seeds),
        predictions: Some(predictions),
        changes_in: Some(changes_in),
        outputs,
        values,
        noise,
        reads_floor: true,
        refine_radius: 1,
        width: spec.width,
        height: spec.height,
        blksize: BLKSIZE,
        step: BLK_STEP,
        blocks_x,
        blocks_y,
    }
}

/// Chunk `chunk` of the listed collab variants cut into `chunk_count` equal chunks, counting from 0.
pub(crate) fn variant_chunk(chunk: usize, chunk_count: usize) -> &'static [CollabVariant] {
    let listed = CollabVariant::ALL.len();
    assert_eq!(
        listed % chunk_count,
        0,
        "{listed} variants do not split into {chunk_count} equal chunks"
    );

    let chunk_len = listed / chunk_count;
    let start = chunk * chunk_len;
    let end = start + chunk_len;

    &CollabVariant::ALL[start..end]
}

/// Writes one test per named chunk, each passing `subject` and that chunk of the listed variants
/// to `check`.
macro_rules! variant_chunk_tests {
    (
        $check:ident($subject:expr), $chunk_count:literal chunks,
        [$($name:ident => $chunk:literal),+ $(,)?]
    ) => {
        $(
            #[test]
            fn $name() {
                let subject = $subject;
                let variants = $crate::tune::tests::fixtures::variant_chunk($chunk, $chunk_count);
                $check(subject, variants);
            }
        )+
    };
}

pub(crate) use variant_chunk_tests;
