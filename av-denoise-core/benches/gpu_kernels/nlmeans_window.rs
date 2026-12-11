use av_denoise_core::bench_api::gpu_io::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::nlmeans_gpu::{
    AccumBuffers,
    ConfidenceViews,
    NlmGeometry,
    WindowLaunch,
    WindowRadii,
    aligned_slot_words,
};
use av_denoise_core::bench_api::tune_sites::WindowCandidate;
use av_denoise_core::bench_api::{DERIVED_H2_INV_NORM, DerivedValues};
use av_denoise_core::tune::SiteCandidate;

use super::{
    HEIGHT,
    PATCH_RADIUS,
    SEARCH_RADIUS,
    WIDTH,
    h2_inv_norm,
    make_synthetic_frame,
    measure_or_report,
};

const CHANNEL_LABELS: [(u32, &str); 2] = [(1, "c1"), (2, "c2")];

const BASE_RADII: WindowRadii = WindowRadii {
    patch_radius: PATCH_RADIUS,
    search_radius: SEARCH_RADIUS,
};

const WIDE_RADII: [WindowRadii; 2] = [
    WindowRadii {
        patch_radius: 4,
        search_radius: 4,
    },
    WindowRadii {
        patch_radius: 8,
        search_radius: 8,
    },
];

const CONF_STEP: u32 = 8;

pub fn run_all(gpu: &GpuClient) {
    for &candidate in WindowCandidate::ALL {
        let candidate_name = candidate.name();
        for (has_reference, kind) in [(false, "single"), (true, "single_ref")] {
            for (channels, channel_name) in CHANNEL_LABELS {
                let name = format!("nlm_window/{candidate_name}/{kind}_1080p_{channel_name}");
                let launch = single_launch(gpu, channels, candidate, has_reference, BASE_RADII);
                measure_or_report(&name, gpu, launch);
            }
        }
    }

    for radii in WIDE_RADII {
        let candidate = WindowCandidate::Block32x8;
        let candidate_name = candidate.name();
        let patch_radius = radii.patch_radius;
        let search_radius = radii.search_radius;
        for (channels, channel_name) in CHANNEL_LABELS {
            let name = format!(
                "nlm_window/{candidate_name}/single_1080p_{channel_name}_p{patch_radius}s{search_radius}"
            );
            let launch = single_launch(gpu, channels, candidate, false, radii);
            measure_or_report(&name, gpu, launch);
        }
    }

    run_pair_rows(gpu);
}

pub fn run_pair_rows(gpu: &GpuClient) {
    for &candidate in WindowCandidate::ALL {
        let candidate_name = candidate.name();
        for (has_reference, kind) in [(false, "pair"), (true, "pair_ref")] {
            for (channels, channel_name) in CHANNEL_LABELS {
                let name = format!("nlm_window/{candidate_name}/{kind}_1080p_{channel_name}");
                let launch = pair_launch(gpu, channels, candidate, has_reference, false);
                measure_or_report(&name, gpu, launch);
            }
        }
    }

    let candidate = WindowCandidate::Block32x8;
    let candidate_name = candidate.name();
    for (channels, channel_name) in CHANNEL_LABELS {
        let name = format!("nlm_window/{candidate_name}/pair_1080p_{channel_name}_conf");
        let launch = pair_launch(gpu, channels, candidate, false, true);
        measure_or_report(&name, gpu, launch);
    }
}

fn pair_launch(
    gpu: &GpuClient,
    channels: u32,
    candidate: WindowCandidate,
    has_reference: bool,
    with_confidence: bool,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let window = GpuPairWindow::new(gpu, channels, candidate, has_reference, with_confidence)?;

    let launch = move |gpu: &GpuClient| window.run(gpu);

    Ok(launch)
}

fn single_launch(
    gpu: &GpuClient,
    channels: u32,
    candidate: WindowCandidate,
    has_reference: bool,
    radii: WindowRadii,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let window = GpuSingleWindow::new(gpu, channels, candidate, has_reference, radii)?;

    let launch = move |gpu: &GpuClient| window.run(gpu);

    Ok(launch)
}

struct GpuSingleWindow {
    geometry: NlmGeometry,
    candidate: WindowCandidate,
    radii: WindowRadii,
    input: GpuBuffer,
    reference: Option<GpuBuffer>,
    noise: GpuBuffer,
    offsets: GpuBuffer,
    accum: AccumBuffers,
}

impl GpuSingleWindow {
    fn new(
        gpu: &GpuClient,
        channels: u32,
        candidate: WindowCandidate,
        has_reference: bool,
        radii: WindowRadii,
    ) -> Result<GpuSingleWindow, GpuError> {
        let geometry = NlmGeometry {
            width: WIDTH,
            height: HEIGHT,
            channels,
        };
        let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);
        let input = gpu.upload(&frame)?;
        let mut reference = None;
        if has_reference {
            let copy = gpu.upload(&frame)?;
            reference = Some(copy);
        }

        let derived = DerivedValues {
            h2_inv_norm: h2_inv_norm(),
            ..DerivedValues::default()
        };
        let noise_words = derived.to_words();
        let noise = gpu.upload(&noise_words)?;
        let zero_offsets = zero_offsets(radii);
        let offsets = gpu.upload(&zero_offsets)?;
        let accum = zeroed_accum(gpu, geometry)?;

        Ok(GpuSingleWindow {
            geometry,
            candidate,
            radii,
            input,
            reference,
            noise,
            offsets,
            accum,
        })
    }

    fn run(&self, gpu: &GpuClient) -> Result<(), GpuError> {
        let launch = WindowLaunch {
            candidate: self.candidate,
            geometry: self.geometry,
            radii: self.radii,
            input: &self.input,
            reference: self.reference.as_ref(),
            noise: &self.noise,
            frame_t: 0,
            h2_field: DERIVED_H2_INV_NORM,
        };

        launch.single(gpu, &self.offsets, &self.accum)
    }
}

fn zero_offsets(radii: WindowRadii) -> Vec<f32> {
    let side = (2 * radii.search_radius + 1) as usize;

    vec![0.0_f32; side * side]
}

fn zeroed_accum(gpu: &GpuClient, geometry: NlmGeometry) -> Result<AccumBuffers, GpuError> {
    let pixels = geometry.pixels() as usize;
    let words = geometry.frame_words() as usize;
    let zero_words = vec![0.0_f32; words];
    let zero_pixels = vec![0.0_f32; pixels];

    Ok(AccumBuffers {
        accum: gpu.upload(&zero_words)?,
        weight_sum: gpu.upload(&zero_pixels)?,
        max_weight: gpu.upload(&zero_pixels)?,
    })
}

struct GpuPairWindow {
    geometry: NlmGeometry,
    candidate: WindowCandidate,
    input: GpuBuffer,
    reference: Option<GpuBuffer>,
    noise: GpuBuffer,
    accum: AccumBuffers,
    confidence: Option<GpuBenchConfidence>,
}

struct GpuBenchConfidence {
    buffer: GpuBuffer,
    block_bytes: u64,
    second_offset: u64,
    blocks_x: u32,
    blocks_y: u32,
}

impl GpuPairWindow {
    fn new(
        gpu: &GpuClient,
        channels: u32,
        candidate: WindowCandidate,
        has_reference: bool,
        with_confidence: bool,
    ) -> Result<GpuPairWindow, GpuError> {
        let geometry = NlmGeometry {
            width: WIDTH,
            height: HEIGHT,
            channels,
        };
        let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);
        let input = gpu.upload(&frame)?;
        let mut reference = None;
        if has_reference {
            let copy = gpu.upload(&frame)?;
            reference = Some(copy);
        }

        let derived = DerivedValues {
            h2_inv_norm: h2_inv_norm(),
            ..DerivedValues::default()
        };
        let noise_words = derived.to_words();
        let noise = gpu.upload(&noise_words)?;
        let accum = zeroed_accum(gpu, geometry)?;

        let mut confidence = None;
        if with_confidence {
            let blocks_x = WIDTH.div_ceil(CONF_STEP);
            let blocks_y = HEIGHT.div_ceil(CONF_STEP);
            let blocks = blocks_x * blocks_y;
            let alignment = gpu.properties().storage_offset_alignment;
            let slot_words = aligned_slot_words(blocks, alignment) as usize;
            let host = vec![0.8_f32; slot_words * 2];
            let buffer = gpu.upload(&host)?;
            confidence = Some(GpuBenchConfidence {
                buffer,
                block_bytes: u64::from(blocks) * WORD_BYTES,
                second_offset: slot_words as u64 * WORD_BYTES,
                blocks_x,
                blocks_y,
            });
        }

        Ok(GpuPairWindow {
            geometry,
            candidate,
            input,
            reference,
            noise,
            accum,
            confidence,
        })
    }

    fn run(&self, gpu: &GpuClient) -> Result<(), GpuError> {
        let views = self.confidence.as_ref().map(|conf| ConfidenceViews {
            forward: conf.buffer.range(0, conf.block_bytes),
            backward: conf.buffer.range(conf.second_offset, conf.block_bytes),
            step: CONF_STEP,
            blocks_x: conf.blocks_x,
            blocks_y: conf.blocks_y,
        });
        let launch = WindowLaunch {
            candidate: self.candidate,
            geometry: self.geometry,
            radii: BASE_RADII,
            input: &self.input,
            reference: self.reference.as_ref(),
            noise: &self.noise,
            frame_t: 0,
            h2_field: DERIVED_H2_INV_NORM,
        };

        launch.pair(gpu, (0, 0), views, &self.accum)
    }
}
