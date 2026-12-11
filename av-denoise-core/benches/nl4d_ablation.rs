//! Per-frame cost of the three collab kernels at the geometry the pipeline runs them at
//!
//! Luma and chroma run in separate denoisers, and at 4:2:0 the chroma planes are half-size on each
//! axis. A bench that ran chroma at full resolution would report four times the real work, so both
//! planes are measured and summed into one frame's kernel cost.

use std::time::Duration;

use av_denoise_core::bench_api::collab::geometry::{cell_map_len, ref_count};
use av_denoise_core::bench_api::collab::{
    CollabVariant,
    cross_frame_accum_scale,
    dct_noise_profile,
    grid_frames,
    kaiser_window,
    weight_scale,
};
use av_denoise_core::bench_api::collab_gpu::{CollabAccumulators, CollabFrame, CollabFusedLaunch};
use av_denoise_core::bench_api::gpu_io::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::grain_autocov::decaying_grain_table;
use av_denoise_core::bench_api::{DerivedValues, Device, NOISE_CHANNELS};
use clap::Parser;

#[derive(Clone, Copy)]
struct PlaneGeometry {
    width: u32,
    height: u32,
    channels: u32,
    label: &'static str,
}

const PLANES: &[PlaneGeometry] = &[
    PlaneGeometry {
        width: 1920,
        height: 1080,
        channels: 1,
        label: "luma   1920x1080 c1",
    },
    PlaneGeometry {
        width: 960,
        height: 540,
        channels: 2,
        label: "chroma  960x540  c2",
    },
];

const RADIUS: u32 = 2;
const SPATIAL_RADIUS: u32 = 9;
const BLK_STEP: u32 = 4;
const BLKSIZE: u32 = 8;
const N_FRAMES: u32 = 2 * RADIUS + 1;
const CENTRE_SLOT: u32 = RADIUS;
const NEIGHBOUR_SLOTS: [u32; 4] = [0, 1, 3, 4];
const SIGMA: f32 = 0.02;
const LAMBDA_HT: f32 = 4.158;
const POOL_RATIO: f32 = 2.42 / LAMBDA_HT;
const WARMUPS: usize = 5;
const SAMPLES: usize = 30;

fn frame_data(geometry: PlaneGeometry) -> Vec<f32> {
    let mut data = Vec::with_capacity((geometry.width * geometry.height * geometry.channels) as usize);
    for y in 0..geometry.height {
        for x in 0..geometry.width {
            let base = 0.5 + 0.2 * (x as f32 * 0.05).sin() * (y as f32 * 0.03).cos();
            for channel in 0..geometry.channels {
                let seed = (y * geometry.width + x) * geometry.channels + channel;
                let hash = seed
                    .wrapping_mul(2654435761)
                    .wrapping_add(seed.wrapping_mul(340573321));
                let noise = (hash as f32 / u32::MAX as f32 - 0.5) * 0.1;
                let sample = (base + noise).clamp(0.0, 1.0);
                data.push(sample);
            }
        }
    }

    data
}

struct Rig {
    client: GpuClient,
    geometry: PlaneGeometry,
    ring: GpuBuffer,
    search_ring: GpuBuffer,
    mv_field: GpuBuffer,
    confidence: GpuBuffer,
    neighbour_slots: GpuBuffer,
    accum: GpuBuffer,
    wsum: GpuBuffer,
    output: GpuBuffer,
    group_weight: GpuBuffer,
    noise: GpuBuffer,
    dct_profile: GpuBuffer,
    grain_table: GpuBuffer,
    noise_map: GpuBuffer,
    kaiser_off: GpuBuffer,
    kaiser_on: GpuBuffer,
    blocks_x: u32,
    blocks_y: u32,
    mv_stride: u32,
    conf_stride: u32,
}

impl Rig {
    fn new(client: GpuClient, geometry: PlaneGeometry) -> Self {
        let mut ring_data = Vec::new();
        for _ in 0..N_FRAMES {
            let frame = frame_data(geometry);
            ring_data.extend(frame);
        }

        let ring = client.upload_read_only(&ring_data).expect("upload ring");
        let search_values: Vec<half::f16> = ring_data
            .iter()
            .map(|value| half::f16::from_f32(*value))
            .collect();
        let search_ring = client
            .upload_read_only(&search_values)
            .expect("upload search ring");

        let blocks_x = geometry.width.div_ceil(BLK_STEP);
        let blocks_y = geometry.height.div_ceil(BLK_STEP);
        let align = client.properties().storage_offset_alignment;
        let blocks = u64::from(blocks_x * blocks_y);
        let pad = |bytes: u64| bytes.next_multiple_of(align.max(WORD_BYTES));
        let mv_stride = (pad(blocks * 2 * WORD_BYTES) / WORD_BYTES) as u32;
        let conf_stride = (pad(blocks * WORD_BYTES) / WORD_BYTES) as u32;
        let mv_len = (2 * RADIUS * mv_stride) as usize;
        let conf_len = (2 * RADIUS * conf_stride) as usize;

        let refs = ref_count(geometry.width, geometry.height);
        let pixels = u64::from(geometry.width) * u64::from(geometry.height);
        let frame_len = pixels * u64::from(geometry.channels);

        let mv_field = client.upload_read_only(&vec![0i32; mv_len]).expect("upload mv");
        let confidence = client
            .upload_read_only(&vec![1.0f32; conf_len])
            .expect("upload conf");
        let neighbour_slots = client.upload_read_only(&NEIGHBOUR_SLOTS).expect("upload slots");
        let accum = client
            .alloc(frame_len * u64::from(N_FRAMES) * WORD_BYTES)
            .expect("alloc accum");
        let wsum = client
            .alloc(pixels * u64::from(N_FRAMES) * WORD_BYTES)
            .expect("alloc wsum");
        let output = client.alloc(frame_len * WORD_BYTES).expect("alloc output");
        let group_weight = client
            .alloc(refs as u64 * WORD_BYTES)
            .expect("alloc group weight");

        let profile_host = dct_noise_profile(0.0);
        let mut sigma = [0.0f32; NOISE_CHANNELS as usize];
        sigma[..geometry.channels as usize].fill(SIGMA);
        let group_weight_scale = weight_scale(SIGMA, &profile_host);
        let derived = DerivedValues {
            sigma,
            weight_scale: group_weight_scale,
            ..DerivedValues::default()
        };
        let noise = client
            .upload_read_only(&derived.to_words())
            .expect("upload noise");
        let dct_profile = client.upload_read_only(&profile_host).expect("upload profile");
        let grain_table = client
            .upload_read_only(&decaying_grain_table(SIGMA))
            .expect("upload grain");
        let noise_map = client
            .upload_read_only(&vec![f32::NAN; cell_map_len(geometry.width, geometry.height)])
            .expect("upload noise map");
        let kaiser_off = client
            .upload_read_only(&kaiser_window(0.0))
            .expect("upload kaiser off");
        let kaiser_on = client
            .upload_read_only(&kaiser_window(2.0))
            .expect("upload kaiser on");

        Self {
            client,
            geometry,
            ring,
            search_ring,
            mv_field,
            confidence,
            neighbour_slots,
            accum,
            wsum,
            output,
            group_weight,
            noise,
            dct_profile,
            grain_table,
            noise_map,
            kaiser_off,
            kaiser_on,
            blocks_x,
            blocks_y,
            mv_stride,
            conf_stride,
        }
    }

    fn fused(&self) -> Result<(), GpuError> {
        self.fused_launch(&self.kaiser_off, false, false, false)
    }

    fn fused_kaiser(&self) -> Result<(), GpuError> {
        self.fused_launch(&self.kaiser_on, false, false, false)
    }

    fn fused_prod(&self) -> Result<(), GpuError> {
        let grain_matching = self.geometry.channels == 1;
        self.fused_launch(&self.kaiser_on, true, false, grain_matching)
    }

    fn fused_prod_f16(&self) -> Result<(), GpuError> {
        let grain_matching = self.geometry.channels == 1;
        self.fused_launch(&self.kaiser_on, true, true, grain_matching)
    }

    fn fused_launch(
        &self,
        kaiser: &GpuBuffer,
        pooled: bool,
        f16_search: bool,
        grain_matching: bool,
    ) -> Result<(), GpuError> {
        let geometry = self.geometry;
        let accum_scale = cross_frame_accum_scale(SPATIAL_RADIUS, RADIUS);
        let frames_per_volume = grid_frames(RADIUS);
        let params = CollabFusedLaunch {
            ring: &self.ring,
            search_ring: f16_search.then_some(&self.search_ring),
            mv_field: &self.mv_field,
            confidence: &self.confidence,
            neighbour_slots: &self.neighbour_slots,
            noise: &self.noise,
            colour_gains: None,
            colour_means: None,
            noise_map: (geometry.channels == 1).then_some(&self.noise_map),
            dct_profile: &self.dct_profile,
            kaiser,
            grain_autocov: grain_matching.then_some(&self.grain_table),
            accum: &self.accum,
            wsum: &self.wsum,
            group_weight: &self.group_weight,
            centre_slot: CENTRE_SLOT,
            c_min: 0.0,
            lambda_ht: LAMBDA_HT,
            accum_scale,
            colour_scale: 0.0,
            colour_on: false,
            pool_ratio: POOL_RATIO,
            radius: RADIUS,
            grid_frames: frames_per_volume,
            mv_stride: self.mv_stride,
            conf_stride: self.conf_stride,
            blk_step: BLK_STEP,
            blksize: BLKSIZE,
            blocks_x: self.blocks_x,
            blocks_y: self.blocks_y,
            width: geometry.width,
            height: geometry.height,
            channels: geometry.channels,
            spatial_radius: SPATIAL_RADIUS,
            pooled,
        };

        self.client.run_collab_fused(&params, CollabVariant::BASELINE)
    }

    fn normalise(&self) -> Result<(), GpuError> {
        let accumulators = CollabAccumulators {
            accum: &self.accum,
            wsum: &self.wsum,
        };
        let frame = CollabFrame {
            width: self.geometry.width,
            height: self.geometry.height,
            channels: self.geometry.channels,
        };

        self.client
            .run_collab_normalise(&accumulators, &self.kaiser_off, &self.output, 0, frame)
    }

    fn zero(&self) -> Result<(), GpuError> {
        let accumulators = CollabAccumulators {
            accum: &self.accum,
            wsum: &self.wsum,
        };
        let pixels = self.geometry.width * self.geometry.height;

        self.client
            .run_collab_zero_accum(&accumulators, 0, pixels, self.geometry.channels)
    }
}

fn measure_median_ms(
    client: &GpuClient,
    mut step: impl FnMut() -> Result<(), GpuError>,
) -> Result<f64, GpuError> {
    for _ in 0..WARMUPS {
        let _ = client.profile(|_| step())?;
    }

    let mut samples: Vec<Duration> = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let ((), elapsed) = client.profile(|_| step())?;
        samples.push(elapsed);
    }

    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    Ok(median.as_secs_f64() * 1000.0)
}

#[derive(clap::Parser, Debug)]
struct Cli {
    #[arg(long, default_value = "default")]
    device: Device,
    #[arg(long, hide = true)]
    bench: bool,
}

fn main() {
    let cli = Cli::parse();

    let client = GpuClient::open(cli.device).expect("opening GPU device");
    let alignment = client.properties().storage_offset_alignment;
    println!("\ncollab kernels at real per-frame geometry, device timestamps");
    println!("  device: {}", client.properties().name);
    println!("  buffer alignment: {alignment} bytes\n");

    let kernels = [
        ("zero_accum", false),
        ("fused", false),
        ("fused_kaiser", false),
        ("fused_prod", false),
        ("fused_prod_f16", false),
        ("normalise", true),
    ];
    let mut totals = vec![0.0f64; kernels.len()];
    let f16_supported = client.properties().supports_f16;

    for plane in PLANES {
        let rig = Rig::new(client.clone(), *plane);
        for (index, (kernel, prime)) in kernels.iter().enumerate() {
            if *kernel == "fused_prod_f16" && !f16_supported {
                println!("  {kernel:<15} skipped, the device has no f16 search");
                continue;
            }

            if *prime {
                rig.fused().expect("prime fused");
                rig.client.sync().expect("sync prime");
            }

            let name = format!("{:<15} {}", kernel, rig.geometry.label);
            let measured = measure_median_ms(&rig.client, || match *kernel {
                "fused" => rig.fused(),
                "fused_kaiser" => rig.fused_kaiser(),
                "fused_prod" => rig.fused_prod(),
                "fused_prod_f16" => rig.fused_prod_f16(),
                "normalise" => rig.normalise(),
                _ => rig.zero(),
            });
            match measured {
                Ok(median_ms) => {
                    totals[index] += median_ms;
                    println!("  {name:<40} {median_ms:>8.3} ms");
                },
                Err(err) => println!("  {name:<40}  error: {err}"),
            }
        }

        println!();
    }

    println!("  --- per frame, both planes summed ---");
    let mut grand_total = 0.0;
    for (index, (kernel, _)) in kernels.iter().enumerate() {
        grand_total += totals[index];
        println!("  {:<40} {:>8.3} ms", *kernel, totals[index]);
    }

    println!("  {:<40} {:>8.3} ms", "COLLAB TOTAL", grand_total);
    println!();
}
