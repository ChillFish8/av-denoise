use std::marker::PhantomData;
use std::sync::Arc;

use av_denoise_core::bench_api::collab::geometry::{ref_count, refs_along};
use av_denoise_core::bench_api::collab::kernels::aggregate::{
    collab_normalise,
    collab_zero_accum,
    cross_frame_accum_scale,
    kaiser_window,
};
use av_denoise_core::bench_api::collab::kernels::fused::{Centre, CollabVariant, MEMBER_WORDS};
use av_denoise_core::bench_api::collab::{PATCH_SIZE, grid_frames};
use av_denoise_core::bench_api::collab_gpu::{
    CollabAccumulators,
    CollabFilterLaunch,
    CollabFrame,
    CollabFusedLaunch,
    CollabSearchLaunch,
};
use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::grain_autocov::{GpuGrainAutocov, GrainAutocov, decaying_grain_table};
use av_denoise_core::bench_api::tune_sites::{
    CollabFilterSite,
    CollabInputs,
    CollabOutputs,
    CollabSearchSite,
    CollabShape,
    CollabSite,
    CollabValues,
    FilterCandidate,
    SearchOutputs,
    SearchVariant,
};
use av_denoise_core::bench_api::{BLOCK_X, BLOCK_Y, MAX_GRID_1D};
use av_denoise_core::tune::{SiteCandidate, VariantSite};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::compare_or_report;
use crate::kernels::collab_aggregate::{CollabNormaliseBench, CollabZeroAccumBench};
use crate::kernels::collab_fused::{CollabFusedBench, CollabFusedInput};
use crate::kernels::collab_split::{CollabSplitBench, CollabSplitInput, SplitKernel};
use crate::kernels::nl4d_geometry::{
    BLK_STEP,
    BLKSIZE,
    CENTRE_SLOT,
    LAMBDA_HT,
    N_FRAMES,
    NEIGHBOUR_SLOTS,
    RADIUS,
    SIGMA,
    SPATIAL_RADIUS,
    conf_stride,
    mv_stride,
};
use crate::kernels::{CHANNELS, HEIGHT, WIDTH, block_sync, make_synthetic_frame, shapes_with_channels};

/// Runs every collab and nl4d row, CubeCL against rust-gpu.
pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    for &(channels, channel_name) in CHANNELS {
        let bench = CollabNormaliseBench {
            client: cubecl.clone(),
            channels,
            channel_name,
        };
        let launch = normalise_launch(gpu, channels);
        compare_or_report(cubecl, &bench, gpu, launch);
    }

    for &(channels, channel_name) in CHANNELS {
        let bench = CollabZeroAccumBench {
            client: cubecl.clone(),
            channels,
            channel_name,
        };
        let launch = zero_accum_launch(gpu, channels);
        compare_or_report(cubecl, &bench, gpu, launch);
    }

    run_filter_rows(cubecl, gpu);
    run_search_f32(cubecl, gpu);
    run_search_f16(cubecl, gpu);
    run_fused_rows(cubecl, gpu);
    run_pass_chain_rows(cubecl, gpu);
}

/// Runs the split and fused luma pass-chain rows in production order.
pub fn run_pass_chain_rows(cubecl: &Client, gpu: &GpuClient) {
    for &split in &[true, false] {
        let bench = CollabPassChainBench {
            client: cubecl.clone(),
            split,
        };
        let prepared = bench.prepare();
        let launch = pass_chain_launch(cubecl, gpu, &prepared.fused, split);
        compare_or_report(cubecl, &bench, gpu, launch);
    }
}

/// Runs the `collab_fused` rows: baseline and split-mv, luma and chroma, at f32 and f16.
pub fn run_fused_rows(cubecl: &Client, gpu: &GpuClient) {
    let supports_f16 = gpu.properties().supports_f16;
    let search_modes: &[bool] = if supports_f16 { &[false, true] } else { &[false] };

    for &split_mv in &[false, true] {
        for &f16_search in search_modes {
            for &(channels, channel_name) in CHANNELS {
                let bench = CollabFusedBench {
                    client: cubecl.clone(),
                    channels,
                    channel_name,
                    split_mv,
                    colour: false,
                    pooled: false,
                    f16_search,
                    candidate: CollabVariant::BASELINE,
                };
                let prepared = bench.prepare();
                let launch = fused_launch(
                    cubecl,
                    gpu,
                    &prepared,
                    channels,
                    f16_search,
                    CollabVariant::BASELINE,
                );
                compare_or_report(cubecl, &bench, gpu, launch);
            }
        }
    }
}

/// Runs the f32 `collab_search` rows: baseline and tiled, luma and chroma, at R9 and radius 16.
pub fn run_search_f32(cubecl: &Client, gpu: &GpuClient) {
    run_search_rows(cubecl, gpu, false);
}

/// Runs the f16 `collab_search` rows: baseline and tiled, luma and chroma, at R9 and radius 16.
pub fn run_search_f16(cubecl: &Client, gpu: &GpuClient) {
    if !gpu.properties().supports_f16 {
        return;
    }

    run_search_rows(cubecl, gpu, true);
}

fn run_search_rows(cubecl: &Client, gpu: &GpuClient, f16_search: bool) {
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let tiled = SearchVariant(CollabVariant {
        centre: Centre::Tiled,
        ..CollabVariant::BASELINE
    });

    for &(channels, channel_name) in CHANNELS {
        for variant in [baseline, tiled] {
            let bench = CollabSplitBench {
                client: cubecl.clone(),
                channels,
                channel_name,
                kernel: SplitKernel::Search(variant),
                f16_search,
            };
            let launch = search_launch(gpu, channels, SPATIAL_RADIUS, f16_search, variant);
            compare_or_report(cubecl, &bench, gpu, launch);
        }

        for variant in [baseline, tiled] {
            let bench = SearchRadiusBench {
                client: cubecl.clone(),
                channels,
                channel_name,
                spatial_radius: 16,
                f16_search,
                variant,
            };
            let launch = search_launch(gpu, channels, 16, f16_search, variant);
            compare_or_report(cubecl, &bench, gpu, launch);
        }
    }
}

/// CubeCL `collab_search` benchmark at an arbitrary `spatial_radius`.
struct SearchRadiusBench {
    client: Client,
    channels: u32,
    channel_name: &'static str,
    spatial_radius: u32,
    f16_search: bool,
    variant: SearchVariant,
}

#[derive(Clone)]
struct SearchRadiusInput {
    fused: CollabFusedInput,
    members: cubecl::server::Handle,
}

impl SearchRadiusBench {
    fn fused(&self) -> CollabFusedBench {
        CollabFusedBench {
            client: self.client.clone(),
            channels: self.channels,
            channel_name: self.channel_name,
            split_mv: false,
            colour: false,
            pooled: false,
            f16_search: self.f16_search,
            candidate: CollabVariant::BASELINE,
        }
    }

    fn site_f32(&self, input: &SearchRadiusInput) -> CollabSearchSite<f32> {
        let fused_bench = self.fused();
        let mut fused = fused_bench.site(&input.fused);
        fused.shape.spatial_radius = self.spatial_radius;
        let refs = ref_count(WIDTH, HEIGHT);
        let outputs = SearchOutputs {
            members: input.members.clone(),
            refs,
        };

        CollabSearchSite {
            client: self.client.clone(),
            inputs: fused.inputs,
            values: fused.values,
            shape: fused.shape,
            outputs,
            search: PhantomData,
        }
    }

    fn site_f16(&self, input: &SearchRadiusInput) -> CollabSearchSite<half::f16> {
        let fused_bench = self.fused();
        let mut fused = fused_bench.site_f16(&input.fused);
        fused.shape.spatial_radius = self.spatial_radius;
        let refs = ref_count(WIDTH, HEIGHT);
        let outputs = SearchOutputs {
            members: input.members.clone(),
            refs,
        };

        CollabSearchSite {
            client: self.client.clone(),
            inputs: fused.inputs,
            values: fused.values,
            shape: fused.shape,
            outputs,
            search: PhantomData,
        }
    }
}

impl Benchmark for SearchRadiusBench {
    type Input = SearchRadiusInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let fused_bench = self.fused();
        let fused = fused_bench.prepare();
        let refs = ref_count(WIDTH, HEIGHT);
        let members = SearchOutputs::zeroed(&self.client, refs);

        SearchRadiusInput {
            fused,
            members: members.members,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        if self.f16_search {
            let site = self.site_f16(&args);
            let outputs = site.real_outputs();
            site.launch(self.variant, &outputs);
        } else {
            let site = self.site_f32(&args);
            let outputs = site.real_outputs();
            site.launch(self.variant, &outputs);
        }
        Ok(())
    }

    fn name(&self) -> String {
        let site = SearchVariant::SITE;
        let candidate = self.variant.name();
        let sr = self.spatial_radius;
        let search = if self.f16_search { "_f16" } else { "" };
        format!("{site}/{candidate}/1080p_{}{search}_r{sr}", self.channel_name)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(self.channels)
    }
}

/// Runs the six split collab filter rows (groups 8, 4, 16 for luma and chroma).
pub fn run_filter_rows(cubecl: &Client, gpu: &GpuClient) {
    for &(channels, channel_name) in CHANNELS {
        let probe = CollabSplitBench {
            client: cubecl.clone(),
            channels,
            channel_name,
            kernel: SplitKernel::Filter(FilterCandidate::ALL[0]),
            f16_search: false,
        };
        let prepared = probe.prepare();

        for &candidate in FilterCandidate::ALL {
            let bench = CollabSplitBench {
                client: cubecl.clone(),
                channels,
                channel_name,
                kernel: SplitKernel::Filter(candidate),
                f16_search: false,
            };
            let launch = filter_launch(cubecl, gpu, &prepared, channels, candidate.groups());
            compare_or_report(cubecl, &bench, gpu, launch);
        }
    }
}

/// The 1080p frame every collab row runs on.
fn frame(channels: u32) -> CollabFrame {
    CollabFrame {
        width: WIDTH,
        height: HEIGHT,
        channels,
    }
}

fn read_f32_handle(client: &Client, handle: &Handle) -> Vec<f32> {
    let bytes = client.read_one(handle.clone()).expect("read cubecl f32 buffer");
    f32::from_bytes(&bytes).to_vec()
}

fn read_u32_handle(client: &Client, handle: &Handle) -> Vec<u32> {
    let bytes = client.read_one(handle.clone()).expect("read cubecl u32 buffer");
    u32::from_bytes(&bytes).to_vec()
}

fn read_i32_handle(client: &Client, handle: &Handle) -> Vec<i32> {
    let bytes = client.read_one(handle.clone()).expect("read cubecl i32 buffer");
    i32::from_bytes(&bytes).to_vec()
}

/// A `run_collab_fused` launch over the 1080p inputs `CollabFusedBench` prepares.
fn fused_launch(
    cubecl: &Client,
    gpu: &GpuClient,
    prepared: &CollabFusedInput,
    channels: u32,
    f16_search: bool,
    variant: CollabVariant,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let ring_data = read_f32_handle(cubecl, &prepared.ring);
    let mv_data = read_i32_handle(cubecl, &prepared.mv_field);
    let conf_data = read_f32_handle(cubecl, &prepared.confidence);
    let slots_data = read_u32_handle(cubecl, &prepared.neighbour_slots);
    let noise_data = read_f32_handle(cubecl, &prepared.noise);
    let gains_data = read_f32_handle(cubecl, &prepared.colour_gains);
    let means_data = read_f32_handle(cubecl, &prepared.colour_means);
    let map_data = read_f32_handle(cubecl, &prepared.noise_map);
    let profile_data = read_f32_handle(cubecl, &prepared.dct_profile);
    let kaiser_data = read_f32_handle(cubecl, &prepared.kaiser);
    let grain_data = read_f32_handle(cubecl, &prepared.grain_autocov);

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
    let neighbour_slots = gpu.upload_read_only(&slots_data)?;
    let noise = gpu.upload_read_only(&noise_data)?;
    let colour_gains = gpu.upload_read_only(&gains_data)?;
    let colour_means = gpu.upload_read_only(&means_data)?;
    let noise_map = gpu.upload_read_only(&map_data)?;
    let dct_profile = gpu.upload_read_only(&profile_data)?;
    let kaiser = gpu.upload_read_only(&kaiser_data)?;
    let grain_autocov = gpu.upload_read_only(&grain_data)?;

    let pixels = u64::from(WIDTH) * u64::from(HEIGHT);
    let frames = u64::from(N_FRAMES);
    let accum_bytes = pixels * u64::from(channels) * frames * WORD_BYTES;
    let wsum_bytes = pixels * frames * WORD_BYTES;
    let refs = ref_count(WIDTH, HEIGHT) as u64;
    let weight_bytes = refs * WORD_BYTES;

    let accum = gpu.alloc(accum_bytes)?;
    let wsum = gpu.alloc(wsum_bytes)?;
    let group_weight = gpu.alloc(weight_bytes)?;

    let blocks_x = WIDTH.div_ceil(BLK_STEP);
    let blocks_y = HEIGHT.div_ceil(BLK_STEP);
    let neighbours = 2 * RADIUS;
    let mv_s = (mv_data.len() as u32) / neighbours;
    let conf_s = (conf_data.len() as u32) / neighbours;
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

/// A `run_collab_filter` launch over the 1080p ring and search members `CollabSplitBench` prepares.
fn filter_launch(
    cubecl: &Client,
    gpu: &GpuClient,
    prepared: &CollabSplitInput,
    channels: u32,
    groups: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let fused = &prepared.fused;
    let ring_data = read_f32_handle(cubecl, &fused.ring);
    let members_data = read_u32_handle(cubecl, &prepared.members);
    let slots_data = read_u32_handle(cubecl, &fused.neighbour_slots);
    let noise_data = read_f32_handle(cubecl, &fused.noise);
    let gains_data = read_f32_handle(cubecl, &fused.colour_gains);
    let means_data = read_f32_handle(cubecl, &fused.colour_means);
    let map_data = read_f32_handle(cubecl, &fused.noise_map);
    let profile_data = read_f32_handle(cubecl, &fused.dct_profile);
    let kaiser_data = read_f32_handle(cubecl, &fused.kaiser);

    let ring = gpu.upload_read_only(&ring_data)?;
    let members = gpu.upload_read_only(&members_data)?;
    let neighbour_slots = gpu.upload_read_only(&slots_data)?;
    let noise = gpu.upload_read_only(&noise_data)?;
    let colour_gains = gpu.upload_read_only(&gains_data)?;
    let colour_means = gpu.upload_read_only(&means_data)?;
    let noise_map = gpu.upload_read_only(&map_data)?;
    let dct_profile = gpu.upload_read_only(&profile_data)?;
    let kaiser = gpu.upload_read_only(&kaiser_data)?;

    let pixels = u64::from(WIDTH) * u64::from(HEIGHT);
    let frames = u64::from(N_FRAMES);
    let accum_bytes = pixels * u64::from(channels) * frames * WORD_BYTES;
    let wsum_bytes = pixels * frames * WORD_BYTES;
    let refs = ref_count(WIDTH, HEIGHT) as u64;
    let weight_bytes = refs * WORD_BYTES;

    let accum = gpu.alloc(accum_bytes)?;
    let wsum = gpu.alloc(wsum_bytes)?;
    let group_weight = gpu.alloc(weight_bytes)?;

    let accum_scale = cross_frame_accum_scale(SPATIAL_RADIUS, RADIUS);
    let frames_per_volume = grid_frames(RADIUS);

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
            grid_frames: frames_per_volume,
            width: WIDTH,
            height: HEIGHT,
            channels,
            pooled: false,
        };
        gpu.run_collab_filter(&params, groups)
    };

    Ok(launch)
}

/// A `run_collab_search` launch over the 1080p bench geometry.
fn search_launch(
    gpu: &GpuClient,
    channels: u32,
    spatial_radius: u32,
    f16_search: bool,
    variant: SearchVariant,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame_data = make_synthetic_frame(WIDTH, HEIGHT, channels);
    let mut ring_data = Vec::with_capacity(frame_data.len() * N_FRAMES as usize);
    for _ in 0..N_FRAMES {
        ring_data.extend_from_slice(&frame_data);
    }

    let blocks_x = WIDTH.div_ceil(BLK_STEP);
    let blocks_y = HEIGHT.div_ceil(BLK_STEP);
    let align = gpu.properties().storage_offset_alignment;
    let mv_s = mv_stride(blocks_x, blocks_y, align);
    let conf_s = conf_stride(blocks_x, blocks_y, align);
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
    let members_bytes = (refs * MEMBER_WORDS as usize) as u64 * WORD_BYTES;
    let members = gpu.alloc(members_bytes)?;
    let grid = grid_frames(RADIUS);
    let _refs_x = refs_along(WIDTH);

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

/// A `run_collab_normalise` launch on the accumulators `CollabNormaliseBench` fills.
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

/// A `run_collab_zero_accum` launch over one region, as `CollabZeroAccumBench` clears.
fn zero_accum_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame = frame(channels);
    let pixels = frame.pixels();
    let accum_bytes = u64::from(pixels * channels) * WORD_BYTES;
    let wsum_bytes = u64::from(pixels) * WORD_BYTES;
    let accum = gpu.alloc(accum_bytes)?;
    let wsum = gpu.alloc(wsum_bytes)?;

    let launch = move |gpu: &GpuClient| {
        let accumulators = CollabAccumulators {
            accum: &accum,
            wsum: &wsum,
        };
        gpu.run_collab_zero_accum(&accumulators, 0, pixels, channels)
    };

    Ok(launch)
}

/// Threads in one `collab_zero_accum` workgroup for the pass-chain bench.
const ZERO_THREADS: u32 = 256;

/// CubeCL inputs for one steady-state luma pass chain.
#[derive(Clone)]
struct CollabPassChainInput {
    /// Autocovariance inputs and output table.
    autocov: Arc<GrainAutocov>,
    /// Shared collab inputs from `CollabFusedBench`.
    fused: CollabFusedInput,
    /// Split search member buffer when running the split chain.
    members: Option<Handle>,
    /// Normalised output frame buffer.
    output: Handle,
}

/// Steady-state luma pass chain on CubeCL, running autocov, search and filter or fused, normalise
/// and zero.
struct CollabPassChainBench {
    /// CubeCL client.
    client: Client,
    /// Whether to run split search and filter instead of fused.
    split: bool,
}

impl Benchmark for CollabPassChainBench {
    type Input = CollabPassChainInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let grain_autocov = GrainAutocov::new(&self.client);
        let autocov = Arc::new(grain_autocov);
        let fused_bench = CollabFusedBench {
            client: self.client.clone(),
            channels: 1,
            channel_name: "c1",
            split_mv: false,
            colour: false,
            pooled: false,
            f16_search: false,
            candidate: CollabVariant::BASELINE,
        };
        let fused = fused_bench.prepare();
        let refs = ref_count(WIDTH, HEIGHT);
        let members = if self.split {
            let bytes = refs * MEMBER_WORDS as usize * size_of::<u32>();
            Some(self.client.empty(bytes))
        } else {
            None
        };
        let output_bytes = (WIDTH * HEIGHT) as usize * size_of::<f32>();
        let output = self.client.empty(output_bytes);

        CollabPassChainInput {
            autocov,
            fused,
            members,
            output,
        }
    }

    fn execute(&self, input: Self::Input) -> Result<Self::Output, String> {
        input.autocov.queue(0);

        let pixels = (WIDTH * HEIGHT) as usize;
        let ring_len = pixels * N_FRAMES as usize;
        let neighbours = 2 * RADIUS;
        let blocks_x = WIDTH.div_ceil(BLK_STEP);
        let blocks_y = HEIGHT.div_ceil(BLK_STEP);
        let align = self.client.properties().memory.alignment;
        let mv_s = mv_stride(blocks_x, blocks_y, align);
        let conf_s = conf_stride(blocks_x, blocks_y, align);
        let refs_x = refs_along(WIDTH);
        let refs_y = refs_along(HEIGHT);
        let refs = ref_count(WIDTH, HEIGHT);

        let inputs = CollabInputs {
            ring: input.fused.ring.clone(),
            ring_len,
            search_ring: input.fused.ring.clone(),
            search_len: 1,
            mv_field: input.fused.mv_field.clone(),
            mv_len: (neighbours * mv_s) as usize,
            confidence: input.fused.confidence.clone(),
            conf_len: (neighbours * conf_s) as usize,
            neighbour_slots: input.fused.neighbour_slots.clone(),
            neighbour_slots_len: neighbours as usize,
            noise: input.fused.noise.clone(),
            colour_gains: input.fused.colour_gains.clone(),
            colour_gains_len: 1,
            colour_means: input.fused.colour_means.clone(),
            colour_means_len: 1,
            noise_map: input.fused.noise_map.clone(),
            noise_map_len: refs,
            dct_profile: input.fused.dct_profile.clone(),
            kaiser: input.fused.kaiser.clone(),
            grain_autocov: input.fused.grain_autocov.clone(),
        };
        let values = CollabValues {
            centre_slot: CENTRE_SLOT,
            c_min: 0.05,
            lambda_ht: LAMBDA_HT,
            accum_scale: cross_frame_accum_scale(SPATIAL_RADIUS, RADIUS),
            pool_ratio: 0.0,
            colour_scale: 0.0,
            colour_on: false,
        };
        let shape = CollabShape {
            f16_search: false,
            radius: RADIUS,
            grid_frames: grid_frames(RADIUS),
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
            refs_x,
            refs_y,
            pooled: false,
            grain_matching: true,
            uniform_walk_only: false,
        };
        let outputs = CollabOutputs {
            accum: input.fused.accum.clone(),
            wsum: input.fused.wsum.clone(),
            group_weight: input.fused.group_weight.clone(),
            accum_len: ring_len,
            wsum_len: ring_len,
            refs,
        };

        if let Some(members) = input.members.as_ref() {
            let search_outputs = SearchOutputs {
                members: members.clone(),
                refs,
            };
            let search_site = CollabSearchSite::<f32> {
                client: self.client.clone(),
                inputs: inputs.clone(),
                values,
                shape,
                outputs: search_outputs.clone(),
                search: PhantomData,
            };
            let filter_site = CollabFilterSite {
                client: self.client.clone(),
                inputs,
                members: members.clone(),
                values,
                shape,
                outputs: outputs.clone(),
            };
            search_site.launch(SearchVariant(CollabVariant::BASELINE), &search_outputs);
            filter_site.launch(FilterCandidate::Groups8, &outputs);
        } else {
            let site = CollabSite::<f32> {
                client: self.client.clone(),
                inputs,
                values,
                shape,
                outputs: outputs.clone(),
                search: PhantomData,
            };
            site.launch(CollabVariant::BASELINE, &outputs);
        }

        let cubes_x = WIDTH.div_ceil(BLOCK_X);
        let cubes_y = HEIGHT.div_ceil(BLOCK_Y);
        let zero_groups = (pixels as u32).div_ceil(ZERO_THREADS).min(MAX_GRID_1D);
        unsafe {
            collab_normalise::launch_unchecked(
                &self.client,
                CubeCount::new_2d(cubes_x, cubes_y),
                CubeDim::new_2d(BLOCK_X, BLOCK_Y),
                1,
                BufferArg::from_raw_parts(input.fused.accum.clone(), ring_len),
                BufferArg::from_raw_parts(input.fused.wsum.clone(), ring_len),
                BufferArg::from_raw_parts(input.fused.kaiser.clone(), PATCH_SIZE as usize),
                BufferArg::from_raw_parts(input.output.clone(), pixels),
                0,
                WIDTH,
                HEIGHT,
                1,
            );
            collab_zero_accum::launch_unchecked(
                &self.client,
                CubeCount::new_1d(zero_groups),
                CubeDim::new_1d(ZERO_THREADS),
                BufferArg::from_raw_parts(input.fused.accum, ring_len),
                BufferArg::from_raw_parts(input.fused.wsum, ring_len),
                0,
                pixels as u32,
                1,
                zero_groups * ZERO_THREADS,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        if self.split {
            "collab_pass/split_luma".to_string()
        } else {
            "collab_pass/fused_luma".to_string()
        }
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// Rust-gpu steady-state luma pass chain matching [CollabPassChainBench].
fn pass_chain_launch(
    cubecl: &Client,
    gpu: &GpuClient,
    prepared: &CollabFusedInput,
    split: bool,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let autocov = GpuGrainAutocov::new(gpu)?;

    let ring_data = read_f32_handle(cubecl, &prepared.ring);
    let mv_data = read_i32_handle(cubecl, &prepared.mv_field);
    let conf_data = read_f32_handle(cubecl, &prepared.confidence);
    let slots_data = read_u32_handle(cubecl, &prepared.neighbour_slots);
    let noise_data = read_f32_handle(cubecl, &prepared.noise);
    let map_data = read_f32_handle(cubecl, &prepared.noise_map);
    let profile_data = read_f32_handle(cubecl, &prepared.dct_profile);
    let kaiser_data = read_f32_handle(cubecl, &prepared.kaiser);
    let grain_data = read_f32_handle(cubecl, &prepared.grain_autocov);

    let ring = gpu.upload_read_only(&ring_data)?;
    let mv_field = gpu.upload_read_only(&mv_data)?;
    let confidence = gpu.upload_read_only(&conf_data)?;
    let neighbour_slots = gpu.upload_read_only(&slots_data)?;
    let noise = gpu.upload_read_only(&noise_data)?;
    let noise_map = gpu.upload_read_only(&map_data)?;
    let dct_profile = gpu.upload_read_only(&profile_data)?;
    let kaiser = gpu.upload_read_only(&kaiser_data)?;
    let grain_autocov = gpu.upload_read_only(&grain_data)?;

    let pixels = u64::from(WIDTH) * u64::from(HEIGHT);
    let frames = u64::from(N_FRAMES);
    let accum_bytes = pixels * frames * WORD_BYTES;
    let refs = ref_count(WIDTH, HEIGHT) as u64;
    let accum = gpu.alloc(accum_bytes)?;
    let wsum = gpu.alloc(accum_bytes)?;
    let group_weight = gpu.alloc(refs * WORD_BYTES)?;
    let output = gpu.alloc(pixels * WORD_BYTES)?;
    let members = if split {
        let bytes = refs * u64::from(MEMBER_WORDS) * WORD_BYTES;
        Some(gpu.alloc(bytes)?)
    } else {
        None
    };

    let blocks_x = WIDTH.div_ceil(BLK_STEP);
    let blocks_y = HEIGHT.div_ceil(BLK_STEP);
    let neighbours = 2 * RADIUS;
    let mv_s = (mv_data.len() as u32) / neighbours;
    let conf_s = (conf_data.len() as u32) / neighbours;
    let accum_scale = cross_frame_accum_scale(SPATIAL_RADIUS, RADIUS);
    let frames_per_volume = grid_frames(RADIUS);
    let pass_frame = frame(1);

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
            gpu.run_collab_filter(&filter, CollabVariant::BASELINE.groups)?;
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
        gpu.run_collab_normalise(&accumulators, &kaiser, &output, 0, pass_frame)?;
        gpu.run_collab_zero_accum(&accumulators, 0, pass_frame.pixels(), 1)
    };

    Ok(launch)
}
