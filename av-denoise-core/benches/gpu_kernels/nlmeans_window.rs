use av_denoise_core::bench_api::gpu_io::{GpuBuffer, GpuClient, GpuError};
use av_denoise_core::bench_api::nlmeans_gpu::{AccumBuffers, NlmGeometry, WindowLaunch, WindowRadii};
use av_denoise_core::bench_api::tune_sites::{AccumOutputs, WindowCandidate, WindowPass, WindowSite};
use av_denoise_core::bench_api::{DERIVED_H2_INV_NORM, DerivedValues};
use av_denoise_core::tune::{SiteCandidate, VariantSite};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;

use super::compare_or_report;
use crate::kernels::fused_window::{WindowBench, WindowKernel};
use crate::kernels::{HEIGHT, PATCH_RADIUS, SEARCH_RADIUS, WIDTH, h2_inv_norm, make_synthetic_frame};

/// The row label of each channel count.
const CHANNEL_LABELS: [(u32, &str); 2] = [(1, "c1"), (2, "c2")];

/// The base preset's radii, which every candidate runs at.
const BASE_RADII: WindowRadii = WindowRadii {
    patch_radius: PATCH_RADIUS,
    search_radius: SEARCH_RADIUS,
};

/// The wider radii the baseline candidate also runs at, the slow preset and the widest setting.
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

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    let kernels = [WindowKernel::Single, WindowKernel::SingleRef];

    for &candidate in WindowCandidate::ALL {
        for kernel in kernels {
            for (channels, channel_name) in CHANNEL_LABELS {
                let bench = WindowBench {
                    client: cubecl.clone(),
                    channels,
                    channel_name,
                    kernel,
                    candidate,
                };
                let launch = single_launch(gpu, &bench, BASE_RADII);
                compare_or_report(cubecl, &bench, gpu, launch);
            }
        }
    }

    for radii in WIDE_RADII {
        for (channels, channel_name) in CHANNEL_LABELS {
            let inner = WindowBench {
                client: cubecl.clone(),
                channels,
                channel_name,
                kernel: WindowKernel::Single,
                candidate: WindowCandidate::Block32x8,
            };
            let bench = WideWindowBench { inner, radii };
            let launch = single_launch(gpu, &bench.inner, radii);
            compare_or_report(cubecl, &bench, gpu, launch);
        }
    }
}

/// The rust-gpu single window over the frame, strength and zero offsets the CubeCL row reads.
fn single_launch(
    gpu: &GpuClient,
    bench: &WindowBench,
    radii: WindowRadii,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let has_reference = bench.kernel == WindowKernel::SingleRef;
    let window = GpuSingleWindow::new(gpu, bench.channels, bench.candidate, has_reference, radii)?;

    let launch = move |gpu: &GpuClient| window.run(gpu);

    Ok(launch)
}

/// The buffers and settings of one rust-gpu single window over a 1080p frame.
struct GpuSingleWindow {
    /// The size and channels of the frame.
    geometry: NlmGeometry,
    /// The workgroup shape and patch sum form.
    candidate: WindowCandidate,
    /// The patch and search radii.
    radii: WindowRadii,
    /// The one-frame ring.
    input: GpuBuffer,
    /// A copy of the frame the distances read, when the row has one.
    reference: Option<GpuBuffer>,
    /// The derived words.
    noise: GpuBuffer,
    /// One zero offset per window offset.
    offsets: GpuBuffer,
    /// The sums every launch adds into.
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

/// One zero offset per window offset of `radii`.
fn zero_offsets(radii: WindowRadii) -> Vec<f32> {
    let side = (2 * radii.search_radius + 1) as usize;

    vec![0.0_f32; side * side]
}

/// Sums of zero for one frame of `geometry`, as the CubeCL row starts from.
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

/// A [WindowBench] single window at radii past the base preset.
struct WideWindowBench {
    /// The row at the base preset, whose frame, strength and sums this row reuses.
    inner: WindowBench,
    /// The patch and search radii.
    radii: WindowRadii,
}

impl Benchmark for WideWindowBench {
    type Input = (WindowSite, AccumOutputs);
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let (mut site, outputs) = self.inner.prepare();
        let zero_offsets = zero_offsets(self.radii);
        let offsets_bytes = f32::as_bytes(&zero_offsets);
        let offsets = self.inner.client.create_from_slice(offsets_bytes);

        site.pass = WindowPass::Single {
            offsets,
            offsets_len: zero_offsets.len(),
        };
        site.patch_radius = self.radii.patch_radius;
        site.search_radius = self.radii.search_radius;

        (site, outputs)
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let (site, outputs) = input;
        site.launch(self.inner.candidate, &outputs);

        Ok(())
    }

    fn name(&self) -> String {
        let base = self.inner.name();
        let patch_radius = self.radii.patch_radius;
        let search_radius = self.radii.search_radius;

        format!("{base}_p{patch_radius}s{search_radius}")
    }

    fn sync(&self) {
        self.inner.sync();
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        self.inner.shapes()
    }
}
