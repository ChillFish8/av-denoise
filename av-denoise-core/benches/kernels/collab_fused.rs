use std::marker::PhantomData;

use av_denoise_core::bench_api::collab::geometry::{cell_map_len, ref_count, refs_along};
use av_denoise_core::bench_api::collab::kernels::aggregate::{
    cross_frame_accum_scale,
    kaiser_window,
    weight_scale,
};
use av_denoise_core::bench_api::collab::kernels::transforms::dct_noise_profile;
use av_denoise_core::bench_api::collab::{grid_frames, nan_cell_map, needs_warp_uniform_search};
use av_denoise_core::bench_api::grain_autocov::decaying_grain_table;
use av_denoise_core::bench_api::noise_colour::{colour_gain_words, colour_mean_words};
use av_denoise_core::bench_api::tune_sites::{
    CollabInputs,
    CollabOutputs,
    CollabShape,
    CollabSite,
    CollabValues,
    CollabVariant,
};
use av_denoise_core::bench_api::{DerivedValues, NOISE_CHANNELS};
use av_denoise_core::tune::{DeviceLimits, SiteCandidate, VariantSite, fit_candidates};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::nl4d_geometry::{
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
use super::{HEIGHT, WIDTH, block_sync, make_synthetic_frame, shapes_with_channels};

/// The fused collaborative kernel at the library's default search geometry over a 1080p frame ring.
///
/// This is the whole collaborative stage in one launch, matching, filtering and scatter. One 64-lane
/// cube carries eight reference patches of eight lanes each, so the grid is an eighth as wide along
/// x as the reference count.
///
/// Confidence is uniformly 1.0, so every neighbour gives each volume a member.
///
/// `split_mv` picks one of two motion fields. `false` gives a zeroed field, so every member lands
/// on its anchor. `true` gives each block a vector from its own grid parity, eight pixels apart, so
/// neighbouring anchors' members scatter across the frame.
pub struct CollabFusedBench {
    pub client: Client,
    pub channels: u32,
    pub channel_name: &'static str,
    pub split_mv: bool,
    /// Launches with the colour gains on, over hashed gain tables and block means.
    pub colour: bool,
    /// Launches with the pooled threshold on.
    pub pooled: bool,
    /// Scores candidates from an f16 copy of the ring.
    pub f16_search: bool,
    pub candidate: CollabVariant,
}

/// The element counts of `accum` and `wsum` over the bench ring.
fn accumulator_lens(channels: u32) -> (usize, usize) {
    let pixels = (WIDTH * HEIGHT) as usize;
    let frames = N_FRAMES as usize;
    let wsum_len = pixels * frames;
    let accum_len = pixels * channels as usize * frames;

    (accum_len, wsum_len)
}

/// The variants this device runs for a bench of `channels`, baseline first.
pub fn fitted_variants(client: &Client, channels: u32, channel_name: &'static str) -> Vec<CollabVariant> {
    let bench = CollabFusedBench {
        client: client.clone(),
        channels,
        channel_name,
        split_mv: false,
        colour: false,
        pooled: false,
        f16_search: false,
        candidate: CollabVariant::BASELINE,
    };
    let input = bench.prepare();
    let site = bench.site(&input);
    let limits = DeviceLimits::from_client(client);
    let fitted = fit_candidates(&site, &limits);

    fitted.expect("the baseline fits the bench device")
}

/// The luma pool ratio at the default lambda. The kernel's cost does not depend on its value.
const POOL_RATIO: f32 = 2.2 / 3.78;

/// `count` hashed values spread between `-spread` and `spread`.
fn hashed_values(count: usize, spread: f32) -> Vec<f32> {
    (0..count as u32)
        .map(|index| {
            let mut hash = index.wrapping_mul(0x9E37_79B9);
            hash ^= hash >> 15;
            hash = hash.wrapping_mul(0x2C1B_3C6D);
            hash ^= hash >> 12;
            let unit = (hash >> 8) as f32 / (1u32 << 24) as f32;

            spread * (2.0 * unit - 1.0)
        })
        .collect()
}

fn launch_site<S: Float>(site: &CollabSite<S>, candidate: CollabVariant) {
    let real_outputs = site.real_outputs();
    site.launch(candidate, &real_outputs);
}

/// How far apart two neighbouring blocks' vectors sit in the split field, in pixels.
const SPLIT_MV_SPACING: i32 = 8;

#[derive(Clone)]
pub struct CollabFusedInput {
    pub ring: Handle,
    /// The ring rounded to f16 on the host, built only for an f16 bench.
    pub search_ring: Option<Handle>,
    pub mv_field: Handle,
    pub confidence: Handle,
    pub neighbour_slots: Handle,
    /// The derived noise values, with every channel at `SIGMA`.
    pub noise: Handle,
    pub dct_profile: Handle,
    /// The uniform aggregation window.
    ///
    /// The bench measures the kernel's own cost, and a taper changes none of the work it does.
    pub kaiser: Handle,
    /// A grain autocovariance at `SIGMA` that halves with each lag step, read only by luma.
    pub grain_autocov: Handle,
    pub accum: Handle,
    pub wsum: Handle,
    pub group_weight: Handle,
    pub ring_len: usize,
    /// One hashed log gain table per channel.
    pub colour_gains: Handle,
    /// Hashed block means over the frame.
    pub colour_means: Handle,
    /// A noise map with no value in any cell.
    pub noise_map: Handle,
}

impl CollabFusedBench {
    /// The tunable site over `args`, with the library's default search geometry.
    pub fn site(&self, args: &CollabFusedInput) -> CollabSite<f32> {
        let (accum_len, wsum_len) = accumulator_lens(self.channels);
        let refs = ref_count(WIDTH, HEIGHT);
        let refs_x = refs_along(WIDTH);
        let refs_y = refs_along(HEIGHT);

        let blocks_x = WIDTH.div_ceil(BLK_STEP);
        let blocks_y = HEIGHT.div_ceil(BLK_STEP);
        let align = self.client.properties().memory.alignment;
        let neighbour_mv_stride = mv_stride(blocks_x, blocks_y, align);
        let neighbour_conf_stride = conf_stride(blocks_x, blocks_y, align);

        let accum_scale = cross_frame_accum_scale(SPATIAL_RADIUS, RADIUS);
        let frames_per_volume = grid_frames(RADIUS);

        let inputs = CollabInputs {
            ring: args.ring.clone(),
            ring_len: args.ring_len,
            search_ring: args.ring.clone(),
            search_len: self.channels as usize,
            mv_field: args.mv_field.clone(),
            mv_len: (2 * RADIUS * neighbour_mv_stride) as usize,
            confidence: args.confidence.clone(),
            conf_len: (2 * RADIUS * neighbour_conf_stride) as usize,
            neighbour_slots: args.neighbour_slots.clone(),
            neighbour_slots_len: NEIGHBOUR_SLOTS.len(),
            noise: args.noise.clone(),
            colour_gains: args.colour_gains.clone(),
            colour_gains_len: colour_gain_words(self.channels),
            colour_means: args.colour_means.clone(),
            colour_means_len: colour_mean_words(WIDTH, HEIGHT),
            noise_map: args.noise_map.clone(),
            noise_map_len: cell_map_len(WIDTH, HEIGHT),
            dct_profile: args.dct_profile.clone(),
            kaiser: args.kaiser.clone(),
            grain_autocov: args.grain_autocov.clone(),
        };
        let values = CollabValues {
            centre_slot: CENTRE_SLOT,
            c_min: 0.0,
            lambda_ht: LAMBDA_HT,
            accum_scale,
            pool_ratio: POOL_RATIO,
            colour_scale: 255.0,
            colour_on: self.colour,
        };
        let uniform_walk_only = needs_warp_uniform_search(&self.client);
        let shape = CollabShape {
            f16_search: false,
            radius: RADIUS,
            grid_frames: frames_per_volume,
            mv_stride: neighbour_mv_stride,
            conf_stride: neighbour_conf_stride,
            blk_step: BLK_STEP,
            blksize: BLKSIZE,
            blocks_x,
            blocks_y,
            width: WIDTH,
            height: HEIGHT,
            channels: self.channels,
            spatial_radius: SPATIAL_RADIUS,
            refs_x,
            refs_y,
            pooled: self.pooled,
            grain_matching: self.channels == 1,
            uniform_walk_only,
        };
        let outputs = CollabOutputs {
            accum: args.accum.clone(),
            wsum: args.wsum.clone(),
            group_weight: args.group_weight.clone(),
            accum_len,
            wsum_len,
            refs,
        };
        CollabSite::<f32> {
            client: self.client.clone(),
            inputs,
            values,
            shape,
            outputs,
            search: PhantomData,
        }
    }

    /// [CollabFusedBench::site] scoring its candidates from the f16 ring in `args`.
    pub fn site_f16(&self, args: &CollabFusedInput) -> CollabSite<half::f16> {
        let site = self.site(args);
        let search_ring = args
            .search_ring
            .clone()
            .expect("an f16 bench builds the f16 ring");
        let inputs = CollabInputs {
            search_ring,
            search_len: args.ring_len,
            ..site.inputs
        };
        let shape = CollabShape {
            f16_search: true,
            ..site.shape
        };

        CollabSite::<half::f16> {
            client: site.client,
            inputs,
            values: site.values,
            shape,
            outputs: site.outputs,
            search: PhantomData,
        }
    }
}

impl Benchmark for CollabFusedBench {
    type Input = CollabFusedInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let mut ring_data = Vec::new();
        for _ in 0..N_FRAMES {
            let frame = make_synthetic_frame(WIDTH, HEIGHT, self.channels);
            ring_data.extend(frame);
        }

        let ring_bytes = f32::as_bytes(&ring_data);
        let ring = self.client.create_from_slice(ring_bytes);

        // Rounded on the host, as the denoiser's cast rounds it on the device.
        let search_ring = if self.f16_search {
            let search_values: Vec<half::f16> = ring_data
                .iter()
                .map(|&value| half::f16::from_f32(value))
                .collect();
            let search_bytes = half::f16::as_bytes(&search_values);
            let handle = self.client.create_from_slice(search_bytes);
            Some(handle)
        } else {
            None
        };

        let blocks_x = WIDTH.div_ceil(BLK_STEP);
        let blocks_y = HEIGHT.div_ceil(BLK_STEP);
        let align = self.client.properties().memory.alignment;
        let neighbour_mv_stride = mv_stride(blocks_x, blocks_y, align);
        let neighbour_conf_stride = conf_stride(blocks_x, blocks_y, align);

        let mut mv_data = vec![0i32; (2 * RADIUS * neighbour_mv_stride) as usize];
        if self.split_mv {
            for slot in 0..2 * RADIUS {
                for block_y in 0..blocks_y {
                    for block_x in 0..blocks_x {
                        let base = (slot * neighbour_mv_stride + (block_y * blocks_x + block_x) * 2) as usize;
                        mv_data[base] = (block_x % 2) as i32 * SPLIT_MV_SPACING;
                        mv_data[base + 1] = (block_y % 2) as i32 * SPLIT_MV_SPACING;
                    }
                }
            }
        }

        let mv_bytes = i32::as_bytes(&mv_data);
        let mv_field = self.client.create_from_slice(mv_bytes);
        let conf_data = vec![1.0f32; (2 * RADIUS * neighbour_conf_stride) as usize];
        let conf_bytes = f32::as_bytes(&conf_data);
        let confidence = self.client.create_from_slice(conf_bytes);
        let slots_bytes = u32::as_bytes(&NEIGHBOUR_SLOTS);
        let neighbour_slots = self.client.create_from_slice(slots_bytes);

        let profile_host = dct_noise_profile(0.0);
        let mut sigma = [0.0f32; NOISE_CHANNELS as usize];
        sigma[..self.channels as usize].fill(SIGMA);
        let group_weight_scale = weight_scale(SIGMA, &profile_host);
        let derived = DerivedValues {
            sigma,
            weight_scale: group_weight_scale,
            ..DerivedValues::default()
        };
        let noise_words = derived.to_words();
        let noise_bytes = f32::as_bytes(&noise_words);
        let noise = self.client.create_from_slice(noise_bytes);

        let profile_bytes = f32::as_bytes(&profile_host);
        let dct_profile = self.client.create_from_slice(profile_bytes);
        let kaiser_host = kaiser_window(0.0);
        let kaiser_bytes = f32::as_bytes(&kaiser_host);
        let kaiser = self.client.create_from_slice(kaiser_bytes);
        let grain_host = decaying_grain_table(SIGMA);
        let grain_bytes = f32::as_bytes(&grain_host);
        let grain_autocov = self.client.create_from_slice(grain_bytes);

        // One accumulator region per ring slot, the same shape `Nl4dDenoiser` allocates, so the
        // scatter crosses the same address range it does in the pipeline.
        let (accum_len, wsum_len) = accumulator_lens(self.channels);
        let accum = self.client.empty(accum_len * size_of::<i32>());
        let wsum = self.client.empty(wsum_len * size_of::<i32>());
        let refs = ref_count(WIDTH, HEIGHT);
        let group_weight = self.client.empty(refs * size_of::<f32>());

        let gains_host = hashed_values(colour_gain_words(self.channels), 0.5);
        let gains_bytes = f32::as_bytes(&gains_host);
        let colour_gains = self.client.create_from_slice(gains_bytes);
        let means_host = hashed_values(colour_mean_words(WIDTH, HEIGHT), 100.0);
        let means_bytes = f32::as_bytes(&means_host);
        let colour_means = self.client.create_from_slice(means_bytes);
        let noise_map = nan_cell_map(&self.client, WIDTH, HEIGHT);

        CollabFusedInput {
            ring,
            search_ring,
            mv_field,
            confidence,
            neighbour_slots,
            noise,
            dct_profile,
            kaiser,
            grain_autocov,
            accum,
            wsum,
            group_weight,
            ring_len: ring_data.len(),
            colour_gains,
            colour_means,
            noise_map,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        if self.f16_search {
            let site = self.site_f16(&args);
            launch_site(&site, self.candidate);
        } else {
            let site = self.site(&args);
            launch_site(&site, self.candidate);
        }

        Ok(())
    }

    fn name(&self) -> String {
        let field = if self.split_mv { "_split_mv" } else { "" };
        let colour = if self.colour { "_colour" } else { "" };
        let pool = if self.pooled { "_pooled" } else { "" };
        let search = if self.f16_search { "_f16" } else { "" };

        format!(
            "{}/{}/1080p_{}{field}{colour}{pool}{search}",
            CollabVariant::SITE,
            self.candidate.name(),
            self.channel_name,
        )
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(self.channels)
    }
}
