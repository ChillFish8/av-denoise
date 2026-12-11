use cubecl::prelude::*;

use crate::gpu::parity::{
    FieldBound,
    assert_field_parity,
    assert_fma_field_parity,
    assert_same_bits,
    cubecl_client,
    read_cubecl,
};
use crate::gpu::{GpuClient, GpuError, WORD_BYTES};
use crate::nlmeans::gpu::NlmGeometry;
use crate::nlmeans::gpu::bilateral::run_bilateral;
use crate::nlmeans::kernels::nlm_bilateral;
use crate::nlmeans::prefilter::{bilateral_radius, inv_two_sigma_sq};
use crate::nlmeans::tests::reference::bilateral::{BilateralShape, host_bilateral};
use crate::nlmeans::tests::reference::{NLM_PARITY_SIZES, noisy_ring};
use crate::nlmeans::{BLOCK_X, BLOCK_Y};
use crate::testing::test_gpu_client;
use crate::tune::gpu::bind;
use crate::tune::tests::fixtures::upload;

/// The radii the parity cases run, each bucket's edges and a radius inside each of several more.
const PARITY_RADII: [u32; 7] = [1, 2, 3, 6, 7, 10, 22];

/// The radii the host reference cases run.
const REFERENCE_RADII: [u32; 3] = [1, 6, 10];

/// The channel counts every case runs, luma and chroma.
const CHANNEL_COUNTS: [u32; 2] = [1, 2];

/// The slots of each test ring.
const RING_FRAMES: u32 = 3;

/// The ring slot every case filters.
const FRAME: u32 = 1;

/// The range sigma of every case, which keeps the weights of the ring's noise well clear of 0 and 1.
const SIGMA_R: f32 = 0.1;

/// The seed of every test ring.
const RING_SEED: u64 = 0xB11A_7E4A;

/// The value every output starts at, so a pixel the kernel skips or a slot it should leave shows.
const UNWRITTEN: f32 = -7.0;

/// The largest relative gap each lane may show against CubeCL at radius 1.
///
/// RADV fully unrolls the 3x3 loop and reorders the centre tap ahead of CubeCL's `weighted_sum +=
/// neighbour * weight` accumulation, while rust-gpu's `NoContraction` `ffma` keeps loop order.
/// Observed max relative error is 2.74e-7, so 2^-19 gives over 6x headroom. Radii 2..=22 stay
/// bit-exact.
const UNROLLED_R1_BOUNDS: [FieldBound; 2] = [
    FieldBound::relative(1.0 / (1_u32 << 19) as f32),
    FieldBound::relative(1.0 / (1_u32 << 19) as f32),
];

/// The largest relative gap each lane may show against the host filter.
///
/// The GPU `exp` and `1.0 / weight_sum` reciprocal round differently from host `f32::exp` and
/// exact division. Observed max relative error is 4.98e-7, so 2^-18 gives over 7x headroom.
const HOST_LANE_BOUNDS: [FieldBound; 2] = [
    FieldBound::relative(1.0 / (1_u32 << 18) as f32),
    FieldBound::relative(1.0 / (1_u32 << 18) as f32),
];

/// One bilateral case, the frame size, channel count and radius.
#[derive(Debug, Clone, Copy)]
struct BilateralCase {
    /// The frame size and channel count.
    geometry: NlmGeometry,
    /// The neighbours either side of each pixel on both axes.
    radius: u32,
}

impl BilateralCase {
    /// The spatial sigma whose radius is this case's, half the radius.
    fn sigma_s(&self) -> f32 {
        let sigma_s = self.radius as f32 / 2.0;
        assert_eq!(bilateral_radius(sigma_s), self.radius, "{self:?}");

        sigma_s
    }

    /// The launch the host reference mirrors, with the terms the CubeCL host passes.
    fn shape(&self) -> BilateralShape {
        let sigma_s = self.sigma_s();

        BilateralShape {
            geometry: self.geometry,
            frame: FRAME,
            radius: self.radius,
            inv_two_sigma_s_sq: inv_two_sigma_sq(sigma_s),
            inv_two_sigma_r_sq: inv_two_sigma_sq(SIGMA_R),
        }
    }

    fn label(&self) -> String {
        let geometry = self.geometry;
        let size = format!("{}x{}", geometry.width, geometry.height);

        format!("bilateral {size} c{} r{}", geometry.channels, self.radius)
    }
}

/// A ring of [RING_FRAMES] noisy frames for `geometry`.
fn test_ring(geometry: NlmGeometry) -> Vec<f32> {
    noisy_ring(
        geometry.width,
        geometry.height,
        geometry.channels,
        RING_FRAMES,
        RING_SEED,
    )
}

/// The whole output ring of one rust-gpu launch, every word starting at [UNWRITTEN].
fn rust_gpu_bilateral(gpu: &GpuClient, ring: &[f32], case: BilateralCase) -> Result<Vec<f32>, GpuError> {
    let unwritten = vec![UNWRITTEN; ring.len()];
    let input = gpu.upload(ring)?;
    let output = gpu.upload(&unwritten)?;
    let sigma_s = case.sigma_s();

    run_bilateral(gpu, case.geometry, &input, &output, FRAME, sigma_s, SIGMA_R)?;

    gpu.read(&output)
}

/// The whole output ring of one CubeCL launch, every word starting at [UNWRITTEN].
fn cubecl_bilateral(client: &Client, ring: &[f32], case: BilateralCase) -> Vec<f32> {
    let geometry = case.geometry;
    let shape = case.shape();
    let channels = geometry.channels as usize;
    let vectors = ring.len() / channels;
    let unwritten = vec![UNWRITTEN; ring.len()];
    let input = upload(client, ring);
    let output = upload(client, &unwritten);
    let input_arg = bind(&input, vectors);
    let output_arg = bind(&output, vectors);
    let cubes_x = geometry.width.div_ceil(BLOCK_X);
    let cubes_y = geometry.height.div_ceil(BLOCK_Y);

    unsafe {
        nlm_bilateral::launch_unchecked(
            client,
            CubeCount::new_2d(cubes_x, cubes_y),
            CubeDim::new_2d(BLOCK_X, BLOCK_Y),
            channels,
            input_arg,
            output_arg,
            FRAME,
            shape.inv_two_sigma_s_sq,
            shape.inv_two_sigma_r_sq,
            geometry.width,
            geometry.height,
            geometry.channels,
            case.radius,
            BLOCK_X,
            BLOCK_Y,
        );
    }

    read_cubecl(client, output)
}

/// The words of [FRAME] in a ring of `geometry` frames.
fn frame_words(geometry: NlmGeometry) -> std::ops::Range<usize> {
    let words = geometry.frame_words() as usize;
    let start = FRAME as usize * words;

    start..start + words
}

/// Radius 1 uses [UNROLLED_R1_BOUNDS] for the unrolled `weighted_sum` Fma site, while every
/// larger radius matches CubeCL bit for bit on Vulkan.
#[test]
fn parity_covers_every_bilateral_bucket() {
    let client = cubecl_client();
    let gpu = test_gpu_client();

    for (width, height) in NLM_PARITY_SIZES {
        for channels in CHANNEL_COUNTS {
            let geometry = NlmGeometry {
                width,
                height,
                channels,
            };
            let ring = test_ring(geometry);

            for radius in PARITY_RADII {
                let case = BilateralCase { geometry, radius };
                let label = case.label();
                let expected = cubecl_bilateral(&client, &ring, case);
                let got = rust_gpu_bilateral(&gpu, &ring, case).expect("run the rust-gpu bilateral");

                if radius == 1 {
                    let bounds = &UNROLLED_R1_BOUNDS[..channels as usize];
                    assert_fma_field_parity(gpu.api(), &label, &expected, &got, bounds);
                } else {
                    assert_field_parity(gpu.api(), &label, &expected, &got, channels);
                }
            }
        }
    }
}

#[test]
fn bilateral_matches_host_reference() {
    let gpu = test_gpu_client();

    for &(width, height) in &NLM_PARITY_SIZES[1..] {
        for channels in CHANNEL_COUNTS {
            let geometry = NlmGeometry {
                width,
                height,
                channels,
            };
            let ring = test_ring(geometry);
            let slot = frame_words(geometry);

            for radius in REFERENCE_RADII {
                let case = BilateralCase { geometry, radius };
                let label = case.label();
                let expected = host_bilateral(&ring, case.shape());
                let got = rust_gpu_bilateral(&gpu, &ring, case).expect("run the rust-gpu bilateral");

                let bounds = &HOST_LANE_BOUNDS[..channels as usize];
                let got_slot = &got[slot.clone()];
                assert_fma_field_parity(gpu.api(), &label, &expected, got_slot, bounds);

                let other_slots: Vec<f32> = got
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| !slot.contains(index))
                    .map(|(_, value)| *value)
                    .collect();
                let unwritten = vec![UNWRITTEN; other_slots.len()];
                let other_label = format!("{label} other slots");
                assert_same_bits(&other_label, &unwritten, &other_slots);
            }
        }
    }
}

#[test]
fn bilateral_rejects_radius_past_22() {
    let gpu = test_gpu_client();
    let geometry = NlmGeometry {
        width: 96,
        height: 64,
        channels: 1,
    };
    let ring = test_ring(geometry);
    let input = gpu.upload(&ring).expect("upload the ring");
    let ring_bytes = ring.len() as u64 * WORD_BYTES;
    let output = gpu.alloc(ring_bytes).expect("allocate the output");

    let sigma_s = 11.5;
    assert_eq!(bilateral_radius(sigma_s), 23);

    let result = run_bilateral(&gpu, geometry, &input, &output, FRAME, sigma_s, SIGMA_R);
    let rejected = matches!(
        result,
        Err(GpuError::MissingVariant {
            name: "nlm_bilateral",
            ..
        })
    );
    assert!(rejected, "{result:?}");
}

#[test]
fn bilateral_rejects_a_slot_past_the_ring() {
    let gpu = test_gpu_client();
    let geometry = NlmGeometry {
        width: 96,
        height: 64,
        channels: 2,
    };
    let ring = test_ring(geometry);
    let input = gpu.upload(&ring).expect("upload the ring");
    let output = gpu.upload(&ring).expect("upload the output");

    let result = run_bilateral(&gpu, geometry, &input, &output, RING_FRAMES, 3.0, SIGMA_R);
    let rejected = matches!(
        result,
        Err(GpuError::LaunchMismatch {
            what: "frame slots",
            ..
        })
    );
    assert!(rejected, "{result:?}");
}
