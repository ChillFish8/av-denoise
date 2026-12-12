use av_denoise_core::bench_api::collab::geometry::{cell_map_len, ref_count};
use av_denoise_core::bench_api::collab::{
    Centre,
    CollabAccumulators,
    CollabClientExt,
    CollabFilterLaunch,
    CollabFrame,
    CollabFusedLaunch,
    CollabSearchLaunch,
    CollabVariant,
    MEMBER_WORDS,
    PATCH_SIZE,
    cross_frame_accum_scale,
    dct_noise_profile,
    grid_frames,
    kaiser_window,
    weight_scale,
};
use av_denoise_core::bench_api::grain_autocov::{GrainAutocov, decaying_grain_table};
use av_denoise_core::bench_api::io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::tune_sites::{FilterCandidate, SearchVariant};
use av_denoise_core::bench_api::{DerivedValues, NOISE_CHANNELS};
use av_denoise_core::tune::SiteCandidate;

use super::{CHANNELS, HEIGHT, WIDTH, make_synthetic_frame, measure_or_report};

const RADIUS: u32 = 2;
const SPATIAL_RADIUS: u32 = 9;
const BLK_STEP: u32 = 4;
const BLKSIZE: u32 = 8;
const N_FRAMES: u32 = 2 * RADIUS + 1;
const CENTRE_SLOT: u32 = RADIUS;
const NEIGHBOUR_SLOTS: [u32; 4] = [0, 1, 3, 4];
const SIGMA: f32 = 0.02;
const LAMBDA_HT: f32 = 4.158;

pub fn run_all(gpu: &GpuClient) {
    for &(channels, channel_name) in CHANNELS {
        let name = format!("collab_normalise_1080p_{channel_name}");
        let launch = normalise_launch(gpu, channels);
        measure_or_report(&name, gpu, launch);
    }

    for &(channels, channel_name) in CHANNELS {
        let name = format!("collab_zero_accum_1080p_{channel_name}");
        let launch = zero_accum_launch(gpu, channels);
        measure_or_report(&name, gpu, launch);
    }

    run_filter_rows(gpu);
    run_search_rows(gpu, false);
    if gpu.properties().supports_f16 {
        run_search_rows(gpu, true);
    }
    run_fused_rows(gpu);
    run_pass_chain_rows(gpu);
}

fn aligned_stride(elements: u32, element_bytes: u64, align: u64) -> u32 {
    let bytes = u64::from(elements) * element_bytes;
    let padded = bytes.next_multiple_of(align.max(element_bytes));
    (padded / element_bytes) as u32
}

fn synthetic_ring(channels: u32) -> Vec<f32> {
    let frame_data = make_synthetic_frame(WIDTH, HEIGHT, channels);
    let mut ring_data = Vec::with_capacity(frame_data.len() * N_FRAMES as usize);
    for _ in 0..N_FRAMES {
        ring_data.extend_from_slice(&frame_data);
    }

    ring_data
}

fn synthetic_noise(channels: u32, profile: &[f32; 8]) -> Vec<f32> {
    let mut sigma = [0.0f32; NOISE_CHANNELS as usize];
    sigma[..channels as usize].fill(SIGMA);
    let derived = DerivedValues {
        sigma,
        weight_scale: weight_scale(SIGMA, profile),
        ..DerivedValues::default()
    };

    derived.to_words().to_vec()
}

fn run_filter_rows(gpu: &GpuClient) {
    for &(channels, channel_name) in CHANNELS {
        for &candidate in FilterCandidate::ALL {
            let candidate_name = candidate.name();
            let name = format!("collab_filter/{candidate_name}/1080p_{channel_name}");
            let launch = filter_launch(gpu, channels, candidate);
            measure_or_report(&name, gpu, launch);
        }
    }
}

fn run_search_rows(gpu: &GpuClient, f16_search: bool) {
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let tiled = SearchVariant(CollabVariant {
        centre: Centre::Tiled,
        ..CollabVariant::BASELINE
    });
    let strip_shared = SearchVariant(CollabVariant {
        centre: Centre::StripShared,
        ..CollabVariant::BASELINE
    });
    let sliding_box = SearchVariant(CollabVariant {
        centre: Centre::SlidingBox,
        ..CollabVariant::BASELINE
    });
    let suffix = if f16_search { "_f16" } else { "" };

    for &(channels, channel_name) in CHANNELS {
        for spatial_radius in [SPATIAL_RADIUS, 16] {
            for variant in [baseline, tiled, strip_shared, sliding_box] {
                let candidate_name = variant.name();
                let name =
                    format!("collab_search/{candidate_name}/1080p_{channel_name}{suffix}_r{spatial_radius}");
                let launch = search_launch(gpu, channels, spatial_radius, f16_search, variant);
                measure_or_report(&name, gpu, launch);
            }
        }
    }
}

fn run_fused_rows(gpu: &GpuClient) {
    let supports_f16 = gpu.properties().supports_f16;
    let search_modes: &[bool] = if supports_f16 { &[false, true] } else { &[false] };

    for &f16_search in search_modes {
        let suffix = if f16_search { "_f16" } else { "" };
        for &(channels, channel_name) in CHANNELS {
            let name = format!("collab_fused/baseline/1080p_{channel_name}{suffix}");
            let launch = fused_launch(gpu, channels, f16_search, CollabVariant::BASELINE);
            measure_or_report(&name, gpu, launch);
        }
    }
}

fn run_pass_chain_rows(gpu: &GpuClient) {
    for &split in &[true, false] {
        let kind = if split { "split" } else { "fused" };
        let name = format!("collab_pass_chain/{kind}_1080p_c1");
        let launch = pass_chain_launch(gpu, split);
        measure_or_report(&name, gpu, launch);
    }
}

fn frame(channels: u32) -> CollabFrame {
    CollabFrame {
        width: WIDTH,
        height: HEIGHT,
        channels,
    }
}

fn fused_launch(
    gpu: &GpuClient,
    channels: u32,
    f16_search: bool,
    variant: CollabVariant,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let ring_data = synthetic_ring(channels);
    let blocks_x = WIDTH.div_ceil(BLK_STEP);
    let blocks_y = HEIGHT.div_ceil(BLK_STEP);
    let align = gpu.properties().storage_offset_alignment;
    let mv_s = aligned_stride(blocks_x * blocks_y * 2, WORD_BYTES, align);
    let conf_s = aligned_stride(blocks_x * blocks_y, WORD_BYTES, align);
    let neighbours = 2 * RADIUS;

    let mv_data = vec![0_i32; (neighbours * mv_s) as usize];
    let conf_data = vec![1.0_f32; (neighbours * conf_s) as usize];
    let profile_data = dct_noise_profile(0.0);
    let noise_data = synthetic_noise(channels, &profile_data);
    let kaiser_data = kaiser_window(2.0);
    let grain_data = decaying_grain_table(SIGMA);
    let map_data = vec![f32::NAN; cell_map_len(WIDTH, HEIGHT)];
    let zero_colour = [0.0_f32; 1];

    let ring = gpu.upload_read_only(&ring_data)?;
    let search_ring = if f16_search {
        let f16_data: Vec<half::f16> = ring_data.iter().map(|&v| half::f16::from_f32(v)).collect();
        let buf = gpu.upload_read_only(&f16_data)?;
        Some(buf)
    } else {
        None
    };
    let mv_field = gpu.upload_read_only(&mv_data)?;
    let confidence = gpu.upload_read_only(&conf_data)?;
    let neighbour_slots = gpu.upload_read_only(&NEIGHBOUR_SLOTS)?;
    let noise = gpu.upload_read_only(&noise_data)?;
    let colour_gains = gpu.upload_read_only(&zero_colour)?;
    let colour_means = gpu.upload_read_only(&zero_colour)?;
    let noise_map = gpu.upload_read_only(&map_data)?;
    let dct_profile = gpu.upload_read_only(&profile_data)?;
    let kaiser = gpu.upload_read_only(&kaiser_data)?;
    let grain_autocov = gpu.upload_read_only(&grain_data)?;

    let pixels = u64::from(WIDTH) * u64::from(HEIGHT);
    let frames = u64::from(N_FRAMES);
    let accum = gpu.alloc(pixels * u64::from(channels) * frames * WORD_BYTES)?;
    let wsum = gpu.alloc(pixels * frames * WORD_BYTES)?;
    let refs = ref_count(WIDTH, HEIGHT) as u64;
    let group_weight = gpu.alloc(refs * WORD_BYTES)?;

    let accum_scale = cross_frame_accum_scale(SPATIAL_RADIUS, RADIUS);
    let frames_per_volume = grid_frames(RADIUS);

    let launch = move |gpu: &GpuClient| {
        let params = CollabFusedLaunch {
            ring: &ring,
            search_ring: search_ring.as_ref(),
            mv_field: &mv_field,
            confidence: &confidence,
            neighbour_slots: &neighbour_slots,
            noise: &noise,
            colour_gains: (channels == 2).then_some(&colour_gains),
            colour_means: (channels == 2).then_some(&colour_means),
            noise_map: (channels == 1).then_some(&noise_map),
            dct_profile: &dct_profile,
            kaiser: &kaiser,
            grain_autocov: (channels == 1).then_some(&grain_autocov),
            accum: &accum,
            wsum: &wsum,
            group_weight: &group_weight,
            centre_slot: CENTRE_SLOT,
            c_min: 0.05,
            lambda_ht: LAMBDA_HT,
            accum_scale,
            colour_scale: 0.0,
            colour_on: false,
            pool_ratio: 0.0,
            radius: RADIUS,
            grid_frames: frames_per_volume,
            mv_stride: mv_s,
            conf_stride: conf_s,
            blk_step: BLK_STEP,
            blksize: BLKSIZE,
            blocks_x,
            blocks_y,
            width: WIDTH,
            height: HEIGHT,
            channels,
            spatial_radius: SPATIAL_RADIUS,
            pooled: false,
        };
        gpu.run_collab_fused(&params, variant)
    };

    Ok(launch)
}

fn filter_launch(
    gpu: &GpuClient,
    channels: u32,
    candidate: FilterCandidate,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let ring_data = synthetic_ring(channels);
    let blocks_x = WIDTH.div_ceil(BLK_STEP);
    let blocks_y = HEIGHT.div_ceil(BLK_STEP);
    let align = gpu.properties().storage_offset_alignment;
    let mv_s = aligned_stride(blocks_x * blocks_y * 2, WORD_BYTES, align);
    let conf_s = aligned_stride(blocks_x * blocks_y, WORD_BYTES, align);
    let neighbours = 2 * RADIUS;

    let mv_data = vec![0_i32; (neighbours * mv_s) as usize];
    let conf_data = vec![1.0_f32; (neighbours * conf_s) as usize];
    let profile_data = dct_noise_profile(0.0);
    let noise_data = synthetic_noise(channels, &profile_data);
    let kaiser_data = kaiser_window(2.0);
    let grain_data = decaying_grain_table(SIGMA);
    let map_data = vec![f32::NAN; cell_map_len(WIDTH, HEIGHT)];
    let zero_colour = [0.0_f32; 1];

    let ring = gpu.upload_read_only(&ring_data)?;
    let mv_field = gpu.upload_read_only(&mv_data)?;
    let confidence = gpu.upload_read_only(&conf_data)?;
    let neighbour_slots = gpu.upload_read_only(&NEIGHBOUR_SLOTS)?;
    let noise = gpu.upload_read_only(&noise_data)?;
    let colour_gains = gpu.upload_read_only(&zero_colour)?;
    let colour_means = gpu.upload_read_only(&zero_colour)?;
    let noise_map = gpu.upload_read_only(&map_data)?;
    let dct_profile = gpu.upload_read_only(&profile_data)?;
    let kaiser = gpu.upload_read_only(&kaiser_data)?;
    let grain_autocov = if channels == 1 {
        let buf = gpu.upload_read_only(&grain_data)?;
        Some(buf)
    } else {
        None
    };

    let refs = ref_count(WIDTH, HEIGHT);
    let members = gpu.alloc((refs * MEMBER_WORDS as usize) as u64 * WORD_BYTES)?;
    let grid = grid_frames(RADIUS);

    let search_params = CollabSearchLaunch {
        ring: &ring,
        search_ring: None,
        mv_field: &mv_field,
        confidence: &confidence,
        neighbour_slots: &neighbour_slots,
        grain_autocov: grain_autocov.as_ref(),
        members: &members,
        centre_slot: CENTRE_SLOT,
        c_min: 0.05,
        radius: RADIUS,
        grid_frames: grid,
        mv_stride: mv_s,
        conf_stride: conf_s,
        blk_step: BLK_STEP,
        blksize: BLKSIZE,
        blocks_x,
        blocks_y,
        width: WIDTH,
        height: HEIGHT,
        channels,
        spatial_radius: SPATIAL_RADIUS,
    };
    gpu.run_collab_search(&search_params, SearchVariant(CollabVariant::BASELINE))?;

    let pixels = u64::from(WIDTH) * u64::from(HEIGHT);
    let frames = u64::from(N_FRAMES);
    let accum = gpu.alloc(pixels * u64::from(channels) * frames * WORD_BYTES)?;
    let wsum = gpu.alloc(pixels * frames * WORD_BYTES)?;
    let group_weight = gpu.alloc(refs as u64 * WORD_BYTES)?;
    let accum_scale = cross_frame_accum_scale(SPATIAL_RADIUS, RADIUS);

    let launch = move |gpu: &GpuClient| {
        let params = CollabFilterLaunch {
            ring: &ring,
            members: &members,
            neighbour_slots: &neighbour_slots,
            noise: &noise,
            colour_gains: (channels == 2).then_some(&colour_gains),
            colour_means: (channels == 2).then_some(&colour_means),
            noise_map: (channels == 1).then_some(&noise_map),
            dct_profile: &dct_profile,
            kaiser: &kaiser,
            accum: &accum,
            wsum: &wsum,
            group_weight: &group_weight,
            centre_slot: CENTRE_SLOT,
            lambda_ht: LAMBDA_HT,
            accum_scale,
            pool_ratio: 0.0,
            colour_scale: 0.0,
            colour_on: false,
            grid_frames: grid,
            width: WIDTH,
            height: HEIGHT,
            channels,
            pooled: false,
        };
        gpu.run_collab_filter_with(&params, candidate.groups(), candidate.transpose())
    };

    Ok(launch)
}

fn search_launch(
    gpu: &GpuClient,
    channels: u32,
    spatial_radius: u32,
    f16_search: bool,
    variant: SearchVariant,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let ring_data = synthetic_ring(channels);
    let blocks_x = WIDTH.div_ceil(BLK_STEP);
    let blocks_y = HEIGHT.div_ceil(BLK_STEP);
    let align = gpu.properties().storage_offset_alignment;
    let mv_s = aligned_stride(blocks_x * blocks_y * 2, WORD_BYTES, align);
    let conf_s = aligned_stride(blocks_x * blocks_y, WORD_BYTES, align);
    let neighbours = 2 * RADIUS;

    let mv_data = vec![0_i32; (neighbours * mv_s) as usize];
    let conf_data = vec![1.0_f32; (neighbours * conf_s) as usize];
    let grain_data = decaying_grain_table(SIGMA);

    let ring = gpu.upload_read_only(&ring_data)?;
    let search_ring = if f16_search {
        let f16_data: Vec<half::f16> = ring_data.iter().map(|&v| half::f16::from_f32(v)).collect();
        let buf = gpu.upload_read_only(&f16_data)?;
        Some(buf)
    } else {
        None
    };
    let mv_field = gpu.upload_read_only(&mv_data)?;
    let confidence = gpu.upload_read_only(&conf_data)?;
    let neighbour_slots = gpu.upload_read_only(&NEIGHBOUR_SLOTS)?;
    let grain_autocov = if channels == 1 {
        let buf = gpu.upload_read_only(&grain_data)?;
        Some(buf)
    } else {
        None
    };

    let refs = ref_count(WIDTH, HEIGHT);
    let members = gpu.alloc((refs * MEMBER_WORDS as usize) as u64 * WORD_BYTES)?;
    let grid = grid_frames(RADIUS);

    let launch = move |gpu: &GpuClient| {
        let params = CollabSearchLaunch {
            ring: &ring,
            search_ring: search_ring.as_ref(),
            mv_field: &mv_field,
            confidence: &confidence,
            neighbour_slots: &neighbour_slots,
            grain_autocov: grain_autocov.as_ref(),
            members: &members,
            centre_slot: CENTRE_SLOT,
            c_min: 0.05,
            radius: RADIUS,
            grid_frames: grid,
            mv_stride: mv_s,
            conf_stride: conf_s,
            blk_step: BLK_STEP,
            blksize: BLKSIZE,
            blocks_x,
            blocks_y,
            width: WIDTH,
            height: HEIGHT,
            channels,
            spatial_radius,
        };
        gpu.run_collab_search(&params, variant)
    };

    Ok(launch)
}

fn normalise_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame = frame(channels);
    let pixels = frame.pixels() as usize;
    let accum_data: Vec<i32> = (0..pixels * channels as usize)
        .map(|index| (index % 97) as i32 * 8192)
        .collect();
    let wsum_data: Vec<i32> = (0..pixels)
        .map(|index| ((index % 31) + 20) as i32 * 8192)
        .collect();
    let window = kaiser_window(2.0);
    assert_eq!(window.len(), PATCH_SIZE as usize);

    let accum = gpu.upload(&accum_data)?;
    let wsum = gpu.upload_read_only(&wsum_data)?;
    let kaiser = gpu.upload_read_only(&window)?;
    let output_bytes = accum_data.len() as u64 * WORD_BYTES;
    let output = gpu.alloc(output_bytes)?;

    let launch = move |gpu: &GpuClient| {
        let accumulators = CollabAccumulators {
            accum: &accum,
            wsum: &wsum,
        };
        gpu.run_collab_normalise(&accumulators, &kaiser, &output, 0, frame)
    };

    Ok(launch)
}

fn zero_accum_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame = frame(channels);
    let pixels = frame.pixels();
    let accum = gpu.alloc(u64::from(pixels * channels) * WORD_BYTES)?;
    let wsum = gpu.alloc(u64::from(pixels) * WORD_BYTES)?;

    let launch = move |gpu: &GpuClient| {
        let accumulators = CollabAccumulators {
            accum: &accum,
            wsum: &wsum,
        };
        gpu.run_collab_zero_accum(&accumulators, 0, pixels, channels)
    };

    Ok(launch)
}

fn pass_chain_launch(
    gpu: &GpuClient,
    split: bool,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let autocov = GrainAutocov::new(gpu)?;
    let ring_data = synthetic_ring(1);
    let blocks_x = WIDTH.div_ceil(BLK_STEP);
    let blocks_y = HEIGHT.div_ceil(BLK_STEP);
    let align = gpu.properties().storage_offset_alignment;
    let mv_s = aligned_stride(blocks_x * blocks_y * 2, WORD_BYTES, align);
    let conf_s = aligned_stride(blocks_x * blocks_y, WORD_BYTES, align);
    let neighbours = 2 * RADIUS;

    let mv_data = vec![0_i32; (neighbours * mv_s) as usize];
    let conf_data = vec![1.0_f32; (neighbours * conf_s) as usize];
    let profile_data = dct_noise_profile(0.0);
    let noise_data = synthetic_noise(1, &profile_data);
    let kaiser_data = kaiser_window(2.0);
    let grain_data = decaying_grain_table(SIGMA);
    let map_data = vec![f32::NAN; cell_map_len(WIDTH, HEIGHT)];

    let ring = gpu.upload_read_only(&ring_data)?;
    let mv_field = gpu.upload_read_only(&mv_data)?;
    let confidence = gpu.upload_read_only(&conf_data)?;
    let neighbour_slots = gpu.upload_read_only(&NEIGHBOUR_SLOTS)?;
    let noise = gpu.upload_read_only(&noise_data)?;
    let noise_map = gpu.upload_read_only(&map_data)?;
    let dct_profile = gpu.upload_read_only(&profile_data)?;
    let kaiser = gpu.upload_read_only(&kaiser_data)?;
    let grain_autocov = gpu.upload_read_only(&grain_data)?;

    let pixels = WIDTH * HEIGHT;
    let frames = u64::from(N_FRAMES);
    let accum = gpu.alloc(u64::from(pixels) * frames * WORD_BYTES)?;
    let wsum = gpu.alloc(u64::from(pixels) * frames * WORD_BYTES)?;
    let refs = ref_count(WIDTH, HEIGHT);
    let group_weight = gpu.alloc(refs as u64 * WORD_BYTES)?;
    let members = if split {
        let buf = gpu.alloc((refs * MEMBER_WORDS as usize) as u64 * WORD_BYTES)?;
        Some(buf)
    } else {
        None
    };
    let output = gpu.alloc(u64::from(pixels) * WORD_BYTES)?;

    let accum_scale = cross_frame_accum_scale(SPATIAL_RADIUS, RADIUS);
    let frames_per_volume = grid_frames(RADIUS);
    let luma_frame = frame(1);

    let launch = move |gpu: &GpuClient| {
        autocov.queue(gpu, 0)?;

        if let Some(members) = members.as_ref() {
            let search = CollabSearchLaunch {
                ring: &ring,
                search_ring: None,
                mv_field: &mv_field,
                confidence: &confidence,
                neighbour_slots: &neighbour_slots,
                grain_autocov: Some(&grain_autocov),
                members,
                centre_slot: CENTRE_SLOT,
                c_min: 0.05,
                radius: RADIUS,
                grid_frames: frames_per_volume,
                mv_stride: mv_s,
                conf_stride: conf_s,
                blk_step: BLK_STEP,
                blksize: BLKSIZE,
                blocks_x,
                blocks_y,
                width: WIDTH,
                height: HEIGHT,
                channels: 1,
                spatial_radius: SPATIAL_RADIUS,
            };
            gpu.run_collab_search(&search, SearchVariant(CollabVariant::BASELINE))?;

            let filter = CollabFilterLaunch {
                ring: &ring,
                members,
                neighbour_slots: &neighbour_slots,
                noise: &noise,
                colour_gains: None,
                colour_means: None,
                noise_map: Some(&noise_map),
                dct_profile: &dct_profile,
                kaiser: &kaiser,
                accum: &accum,
                wsum: &wsum,
                group_weight: &group_weight,
                centre_slot: CENTRE_SLOT,
                lambda_ht: LAMBDA_HT,
                accum_scale,
                pool_ratio: 0.0,
                colour_scale: 0.0,
                colour_on: false,
                grid_frames: frames_per_volume,
                width: WIDTH,
                height: HEIGHT,
                channels: 1,
                pooled: false,
            };
            gpu.run_collab_filter(&filter, 8)?;
        } else {
            let fused = CollabFusedLaunch {
                ring: &ring,
                search_ring: None,
                mv_field: &mv_field,
                confidence: &confidence,
                neighbour_slots: &neighbour_slots,
                noise: &noise,
                colour_gains: None,
                colour_means: None,
                noise_map: Some(&noise_map),
                dct_profile: &dct_profile,
                kaiser: &kaiser,
                grain_autocov: Some(&grain_autocov),
                accum: &accum,
                wsum: &wsum,
                group_weight: &group_weight,
                centre_slot: CENTRE_SLOT,
                c_min: 0.05,
                lambda_ht: LAMBDA_HT,
                accum_scale,
                colour_scale: 0.0,
                colour_on: false,
                pool_ratio: 0.0,
                radius: RADIUS,
                grid_frames: frames_per_volume,
                mv_stride: mv_s,
                conf_stride: conf_s,
                blk_step: BLK_STEP,
                blksize: BLKSIZE,
                blocks_x,
                blocks_y,
                width: WIDTH,
                height: HEIGHT,
                channels: 1,
                spatial_radius: SPATIAL_RADIUS,
                pooled: false,
            };
            gpu.run_collab_fused(&fused, CollabVariant::BASELINE)?;
        }

        let accumulators = CollabAccumulators {
            accum: &accum,
            wsum: &wsum,
        };
        gpu.run_collab_normalise(&accumulators, &kaiser, &output, 0, luma_frame)?;
        gpu.run_collab_zero_accum(&accumulators, 0, pixels, 1)
    };

    Ok(launch)
}
