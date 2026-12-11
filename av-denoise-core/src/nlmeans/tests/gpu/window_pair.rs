use cubecl::prelude::*;

use crate::engine::align::StorageAlign;
use crate::gpu::parity::{
    FieldBound,
    assert_fma_field_parity,
    assert_sum_parity,
    cubecl_client,
    read_cubecl,
};
use crate::gpu::{GpuApi, GpuClient, GpuError, WORD_BYTES};
use crate::nlmeans::gpu::window::{WindowLaunch, WindowRadii, aligned_slot_words};
use crate::nlmeans::gpu::{AccumBuffers, ConfidenceViews, NlmGeometry};
use crate::nlmeans::tests::reference::window::{HostAccum, HostConfidence, HostWindowPair, host_window_pair};
use crate::nlmeans::tests::reference::{NLM_PARITY_SIZES, noisy_ring};
use crate::noise::{DERIVED_H2_INV_NORM, DERIVED_NOISE_OFFSET, DERIVED_WORDS};
use crate::testing::test_gpu_client;
use crate::tune::sites::{AccumOutputs, ConfidenceBinding, WindowCandidate, WindowPass, WindowSite};
use crate::tune::tests::fixtures::upload;
use crate::tune::{SiteCandidate, VariantSite};

/// Frame slots of a single-pair test ring.
const SINGLE_PAIR_FRAMES: u32 = 4;

/// Frame slots of a two-pair (T = 2) test ring.
const TWO_PAIR_FRAMES: u32 = 5;

/// The centre ring slot for single-pair tests.
const FRAME_T: u32 = 2;

/// The forward neighbour slot for single-pair tests.
const FRAME_FWD: u32 = 3;

/// The backward neighbour slot for single-pair tests.
const FRAME_BWD: u32 = 1;

/// The strength every test pair window weighs with.
const H2_INV_NORM: f32 = 0.8;

/// The noise floor offset every test pair window subtracts.
const NOISE_OFFSET: f32 = 0.06;

/// The step between values in derived words a pair window must not read.
const UNREAD_WORD_STEP: f32 = -1.0e4;

/// The seed of every input ring.
const INPUT_SEED: u64 = 0x5eed;

/// The seed of every reference ring.
const REFERENCE_SEED: u64 = 0xbeef;

/// The motion block step used when confidence is enabled.
const CONF_STEP: u32 = 8;

/// The base preset's patch and search radii.
const BASE_RADII: WindowRadii = window_radii(4, 2);

const fn window_radii(patch_radius: u32, search_radius: u32) -> WindowRadii {
    WindowRadii {
        patch_radius,
        search_radius,
    }
}

/// One pair window launch both backends run.
#[derive(Debug, Clone, Copy)]
struct PairCase {
    /// The size and channels of each frame.
    geometry: NlmGeometry,
    /// Whether distances read a separate reference ring.
    reference: bool,
    /// Whether motion confidence scales the forward and backward weights.
    confidence: bool,
    /// The patch and search radii.
    radii: WindowRadii,
}

impl PairCase {
    fn new(width: u32, height: u32, channels: u32) -> PairCase {
        let geometry = NlmGeometry {
            width,
            height,
            channels,
        };

        PairCase {
            geometry,
            reference: false,
            confidence: false,
            radii: BASE_RADII,
        }
    }

    /// The case at `patch_radius` and `search_radius`.
    fn with_radii(mut self, patch_radius: u32, search_radius: u32) -> PairCase {
        self.radii = window_radii(patch_radius, search_radius);
        self
    }
}

/// Confidence grid values for a forward and backward neighbour pair.
struct PairConfidenceData {
    /// The forward neighbour's confidence words, one per motion block.
    forward: Vec<f32>,
    /// The backward neighbour's confidence words, one per motion block.
    backward: Vec<f32>,
    /// The pixels between neighbouring motion blocks.
    step: u32,
    /// The motion blocks across the frame.
    blocks_x: u32,
    /// The motion blocks down the frame.
    blocks_y: u32,
}

impl PairConfidenceData {
    /// Deterministic non-uniform confidence values in 0.25 to 1.0 for one frame geometry.
    fn varied(geometry: NlmGeometry, step: u32, salt: u32) -> PairConfidenceData {
        let blocks_x = geometry.width.div_ceil(step).max(1);
        let blocks_y = geometry.height.div_ceil(step).max(1);
        let count = (blocks_x * blocks_y) as usize;

        let forward: Vec<f32> = (0..count)
            .map(|index| {
                let phase = ((index as u32 + salt * 3) % 13) as f32;
                0.25 + phase * (0.75 / 12.0)
            })
            .collect();
        let backward: Vec<f32> = (0..count)
            .map(|index| {
                let phase = ((index as u32 * 5 + salt * 7 + 2) % 11) as f32;
                0.3 + phase * (0.7 / 10.0)
            })
            .collect();

        PairConfidenceData {
            forward,
            backward,
            step,
            blocks_x,
            blocks_y,
        }
    }

    /// Packs forward and backward slots into one host buffer padded to `slot_words` per slot.
    fn pack_slots(&self, slot_words: usize) -> Vec<f32> {
        let mut packed = vec![-100.0_f32; slot_words * 2];
        let count = self.forward.len();
        packed[..count].copy_from_slice(&self.forward);
        packed[slot_words..slot_words + count].copy_from_slice(&self.backward);

        packed
    }

    fn as_host(&self) -> HostConfidence<'_> {
        HostConfidence {
            forward: &self.forward,
            backward: &self.backward,
            step: self.step,
            blocks_x: self.blocks_x,
            blocks_y: self.blocks_y,
        }
    }
}

/// The host words one pair window reads, and the sums it adds into.
struct PairInputs {
    /// The ring of weighed pixels.
    input: Vec<f32>,
    /// The ring of distances, when the case has one.
    reference: Option<Vec<f32>>,
    /// The derived words holding strength and noise offset.
    noise: Vec<f32>,
    /// The confidence grids for forward and backward neighbours, when enabled.
    confidence: Option<PairConfidenceData>,
    /// The sums before the launch.
    start: HostAccum,
}

impl PairInputs {
    fn with_varied_start(case: &PairCase, frames: u32) -> PairInputs {
        let geometry = case.geometry;
        let input = noisy_ring(
            geometry.width,
            geometry.height,
            geometry.channels,
            frames,
            INPUT_SEED,
        );
        let mut reference = None;
        if case.reference {
            let ring = noisy_ring(
                geometry.width,
                geometry.height,
                geometry.channels,
                frames,
                REFERENCE_SEED,
            );
            reference = Some(ring);
        }

        let mut confidence = None;
        if case.confidence {
            let data = PairConfidenceData::varied(geometry, CONF_STEP, 0);
            confidence = Some(data);
        }

        PairInputs {
            input,
            reference,
            noise: derived_words(),
            confidence,
            start: varied_accum(geometry),
        }
    }
}

/// Derived words holding [H2_INV_NORM] and [NOISE_OFFSET] in their slots.
fn derived_words() -> Vec<f32> {
    let mut words: Vec<f32> = (1..=DERIVED_WORDS)
        .map(|word| UNREAD_WORD_STEP * word as f32)
        .collect();
    words[DERIVED_H2_INV_NORM as usize] = H2_INV_NORM;
    words[DERIVED_NOISE_OFFSET as usize] = NOISE_OFFSET;

    words
}

/// Sums that differ from word to word, with maxima either side of a typical weight.
fn varied_accum(geometry: NlmGeometry) -> HostAccum {
    let pixels = geometry.pixels() as usize;
    let words = geometry.frame_words() as usize;
    let pattern = |index: usize, step: f32| (index % 7) as f32 * step;

    HostAccum {
        accum: (0..words).map(|index| pattern(index, 0.25)).collect(),
        weight_sum: (0..pixels).map(|index| pattern(index, 0.5)).collect(),
        max_weight: (0..pixels).map(|index| pattern(index, 0.125)).collect(),
    }
}

fn run_rust_gpu_pair(
    client: &GpuClient,
    case: &PairCase,
    candidate: WindowCandidate,
    inputs: &PairInputs,
    frame_t: u32,
    frames: (u32, u32),
) -> Result<HostAccum, GpuError> {
    let input = client.upload(&inputs.input)?;
    let reference = match &inputs.reference {
        Some(words) => Some(client.upload(words)?),
        None => None,
    };
    let noise = client.upload(&inputs.noise)?;
    let accum = AccumBuffers {
        accum: client.upload(&inputs.start.accum)?,
        weight_sum: client.upload(&inputs.start.weight_sum)?,
        max_weight: client.upload(&inputs.start.max_weight)?,
    };

    let alignment = client.properties().storage_offset_alignment;
    let conf_buffer = match &inputs.confidence {
        Some(data) => {
            let slot_words = aligned_slot_words(data.forward.len() as u32, alignment) as usize;
            let packed = data.pack_slots(slot_words);
            let uploaded = client.upload(&packed)?;
            Some((uploaded, slot_words))
        },
        None => None,
    };

    let views = match (&inputs.confidence, &conf_buffer) {
        (Some(data), Some((buffer, slot_words))) => {
            let block_bytes = data.forward.len() as u64 * WORD_BYTES;
            let second_offset = *slot_words as u64 * WORD_BYTES;
            let forward = buffer.range(0, block_bytes);
            let backward = buffer.range(second_offset, block_bytes);
            Some(ConfidenceViews {
                forward,
                backward,
                step: data.step,
                blocks_x: data.blocks_x,
                blocks_y: data.blocks_y,
            })
        },
        _ => None,
    };

    let launch = WindowLaunch {
        candidate,
        geometry: case.geometry,
        radii: case.radii,
        input: &input,
        reference: reference.as_ref(),
        noise: &noise,
        frame_t,
        h2_field: DERIVED_H2_INV_NORM,
    };
    launch.pair(client, frames, views, &accum)?;

    Ok(HostAccum {
        accum: client.read(&accum.accum)?,
        weight_sum: client.read(&accum.weight_sum)?,
        max_weight: client.read(&accum.max_weight)?,
    })
}

fn cubecl_confidence(client: &Client, data: Option<&PairConfidenceData>) -> ConfidenceBinding {
    let Some(data) = data else {
        let placeholder = client.empty(size_of::<f32>());
        return ConfidenceBinding {
            enabled: false,
            forward: placeholder.clone(),
            backward: placeholder,
            len: 1,
            step: 1,
            blocks_x: 1,
            blocks_y: 1,
        };
    };

    let align = StorageAlign::from_client(client);
    let slot_words = align.pad_elems::<f32>(data.forward.len());
    let packed = data.pack_slots(slot_words);
    let buffer = upload(client, &packed);
    let second_offset = (slot_words * size_of::<f32>()) as u64;
    let forward = buffer.clone().offset_start(0);
    let backward = buffer.offset_start(second_offset);

    ConfidenceBinding {
        enabled: true,
        forward,
        backward,
        len: data.forward.len(),
        step: data.step,
        blocks_x: data.blocks_x,
        blocks_y: data.blocks_y,
    }
}

fn run_cubecl_pair(
    client: &Client,
    case: &PairCase,
    candidate: WindowCandidate,
    inputs: &PairInputs,
    frame_t: u32,
    frames: (u32, u32),
) -> HostAccum {
    let geometry = case.geometry;
    let pixels = geometry.pixels() as usize;
    let outputs = AccumOutputs {
        accum: upload(client, &inputs.start.accum),
        weight_sum: upload(client, &inputs.start.weight_sum),
        max_weight: upload(client, &inputs.start.max_weight),
        accum_len: inputs.start.accum.len(),
        pixels,
    };
    let confidence = cubecl_confidence(client, inputs.confidence.as_ref());
    let (frame_fwd, frame_bwd) = frames;
    let pass = WindowPass::Pair {
        frame_fwd,
        frame_bwd,
        confidence,
    };
    let reference = inputs.reference.as_ref().map(|words| upload(client, words));

    let site = WindowSite {
        client: client.clone(),
        pass,
        input: upload(client, &inputs.input),
        reference,
        ring_len: inputs.input.len(),
        outputs: outputs.clone(),
        frame_t,
        noise: upload(client, &inputs.noise),
        h2_field: DERIVED_H2_INV_NORM,
        width: geometry.width,
        height: geometry.height,
        channels: geometry.channels,
        patch_radius: case.radii.patch_radius,
        search_radius: case.radii.search_radius,
    };
    site.launch(candidate, &outputs);

    HostAccum {
        accum: read_cubecl(client, outputs.accum),
        weight_sum: read_cubecl(client, outputs.weight_sum),
        max_weight: read_cubecl(client, outputs.max_weight),
    }
}

fn case_label(case: &PairCase, candidate: WindowCandidate) -> String {
    let geometry = case.geometry;
    let size = format!("{}x{} c{}", geometry.width, geometry.height, geometry.channels);
    let radii = format!("p{} s{}", case.radii.patch_radius, case.radii.search_radius);
    let flags = format!("ref {} conf {}", case.reference, case.confidence);

    format!("{} {size} {radii} {flags}", candidate.name())
}

/// Compares every buffer of two runs bit for bit on Vulkan.
fn assert_same_sums(api: GpuApi, label: &str, expected: &HostAccum, got: &HostAccum) {
    let accum_label = format!("{label} accum");
    assert_sum_parity(api, &accum_label, &expected.accum, &got.accum);
    let weight_label = format!("{label} weight sum");
    assert_sum_parity(api, &weight_label, &expected.weight_sum, &got.weight_sum);
    let max_label = format!("{label} max weight");
    assert_sum_parity(api, &max_label, &expected.max_weight, &got.max_weight);
}

fn assert_matches_cubecl(cubecl: &Client, gpu: &GpuClient, case: &PairCase, candidate: WindowCandidate) {
    let inputs = PairInputs::with_varied_start(case, SINGLE_PAIR_FRAMES);
    let label = case_label(case, candidate);
    let frames = (FRAME_FWD, FRAME_BWD);

    let expected = run_cubecl_pair(cubecl, case, candidate, &inputs, FRAME_T, frames);
    let ran = run_rust_gpu_pair(gpu, case, candidate, &inputs, FRAME_T, frames);
    let got = ran.unwrap_or_else(|error| panic!("{label}: {error}"));

    assert_same_sums(gpu.api(), &label, &expected, &got);
}

#[test]
fn pair_window_matches_cubecl_for_every_candidate() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();

    for (width, height) in NLM_PARITY_SIZES {
        for channels in [1, 2] {
            for reference in [false, true] {
                for confidence in [false, true] {
                    let mut case = PairCase::new(width, height, channels);
                    case.reference = reference;
                    case.confidence = confidence;

                    for &candidate in WindowCandidate::ALL {
                        assert_matches_cubecl(&cubecl, &gpu, &case, candidate);
                    }
                }
            }
        }
    }
}

#[test]
fn parity_covers_every_window_bucket_pair() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let small_radii = [(4, 2), (4, 4), (5, 1), (6, 4), (8, 4)];

    for (patch_radius, search_radius) in small_radii {
        for (width, height) in [(96, 64), (7, 5)] {
            let direct = PairCase::new(width, height, 1).with_radii(patch_radius, search_radius);
            assert_matches_cubecl(&cubecl, &gpu, &direct, WindowCandidate::Block32x8);

            let mut separable = PairCase::new(width, height, 2).with_radii(patch_radius, search_radius);
            separable.reference = true;
            separable.confidence = true;
            assert_matches_cubecl(&cubecl, &gpu, &separable, WindowCandidate::Separable32x8);
        }
    }

    // CubeCL unrolls search^2 offsets, so p8r16 compares against CubeCL at (8, 5) (reach 13) and
    // checks (3, 8) and (8, 8) against the host reference.
    let p8r16_cubecl = PairCase::new(7, 5, 1).with_radii(8, 5);
    assert_matches_cubecl(&cubecl, &gpu, &p8r16_cubecl, WindowCandidate::Block32x8);

    let api = gpu.api();
    for (patch_radius, search_radius) in [(3, 8), (8, 8)] {
        let direct = PairCase::new(7, 5, 1).with_radii(patch_radius, search_radius);
        let direct_inputs = PairInputs::with_varied_start(&direct, SINGLE_PAIR_FRAMES);
        let direct_expected = host_pair(&direct, &direct_inputs);
        let direct_label = case_label(&direct, WindowCandidate::Block32x8);
        let direct_ran = run_rust_gpu_pair(
            &gpu,
            &direct,
            WindowCandidate::Block32x8,
            &direct_inputs,
            FRAME_T,
            (FRAME_FWD, FRAME_BWD),
        );
        let direct_got = direct_ran.unwrap_or_else(|error| panic!("{direct_label}: {error}"));
        assert_within_host_bound(api, &direct_label, &direct_expected, &direct_got, 1);

        let mut chroma = PairCase::new(7, 5, 2).with_radii(patch_radius, search_radius);
        chroma.reference = true;
        chroma.confidence = true;
        let chroma_inputs = PairInputs::with_varied_start(&chroma, SINGLE_PAIR_FRAMES);
        let chroma_expected = host_pair(&chroma, &chroma_inputs);
        let chroma_label = case_label(&chroma, WindowCandidate::Block32x16);
        let chroma_ran = run_rust_gpu_pair(
            &gpu,
            &chroma,
            WindowCandidate::Block32x16,
            &chroma_inputs,
            FRAME_T,
            (FRAME_FWD, FRAME_BWD),
        );
        let chroma_got = chroma_ran.unwrap_or_else(|error| panic!("{chroma_label}: {error}"));
        assert_within_host_bound(api, &chroma_label, &chroma_expected, &chroma_got, 2);
    }
}

#[test]
fn pair_windows_accumulate_across_dispatches() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let pairs = [(3_u32, 1_u32), (4_u32, 0_u32)];

    for channels in [1, 2] {
        for confidence in [false, true] {
            let mut case = PairCase::new(96, 64, channels);
            case.confidence = confidence;
            let inputs = PairInputs::with_varied_start(&case, TWO_PAIR_FRAMES);
            let label = format!("two_pairs c{channels} conf {confidence}");

            let expected = run_cubecl_two_pairs(&cubecl, &case, &inputs, &pairs);
            let ran = run_rust_gpu_two_pairs(&gpu, &case, &inputs, &pairs);
            let got = ran.unwrap_or_else(|error| panic!("{label}: {error}"));

            assert_same_sums(gpu.api(), &label, &expected, &got);
        }
    }
}

fn run_cubecl_two_pairs(
    client: &Client,
    case: &PairCase,
    inputs: &PairInputs,
    pairs: &[(u32, u32)],
) -> HostAccum {
    let geometry = case.geometry;
    let pixels = geometry.pixels() as usize;
    let outputs = AccumOutputs {
        accum: upload(client, &inputs.start.accum),
        weight_sum: upload(client, &inputs.start.weight_sum),
        max_weight: upload(client, &inputs.start.max_weight),
        accum_len: inputs.start.accum.len(),
        pixels,
    };
    let input_handle = upload(client, &inputs.input);
    let noise_handle = upload(client, &inputs.noise);

    for (pair_index, &(frame_fwd, frame_bwd)) in pairs.iter().enumerate() {
        let conf_data = case
            .confidence
            .then(|| PairConfidenceData::varied(geometry, CONF_STEP, pair_index as u32));
        let confidence = cubecl_confidence(client, conf_data.as_ref());
        let pass = WindowPass::Pair {
            frame_fwd,
            frame_bwd,
            confidence,
        };
        let site = WindowSite {
            client: client.clone(),
            pass,
            input: input_handle.clone(),
            reference: None,
            ring_len: inputs.input.len(),
            outputs: outputs.clone(),
            frame_t: FRAME_T,
            noise: noise_handle.clone(),
            h2_field: DERIVED_H2_INV_NORM,
            width: geometry.width,
            height: geometry.height,
            channels: geometry.channels,
            patch_radius: case.radii.patch_radius,
            search_radius: case.radii.search_radius,
        };
        site.launch(WindowCandidate::Block32x8, &outputs);
    }

    HostAccum {
        accum: read_cubecl(client, outputs.accum),
        weight_sum: read_cubecl(client, outputs.weight_sum),
        max_weight: read_cubecl(client, outputs.max_weight),
    }
}

fn run_rust_gpu_two_pairs(
    client: &GpuClient,
    case: &PairCase,
    inputs: &PairInputs,
    pairs: &[(u32, u32)],
) -> Result<HostAccum, GpuError> {
    let input = client.upload(&inputs.input)?;
    let noise = client.upload(&inputs.noise)?;
    let accum = AccumBuffers {
        accum: client.upload(&inputs.start.accum)?,
        weight_sum: client.upload(&inputs.start.weight_sum)?,
        max_weight: client.upload(&inputs.start.max_weight)?,
    };
    let alignment = client.properties().storage_offset_alignment;
    let launch = WindowLaunch {
        candidate: WindowCandidate::Block32x8,
        geometry: case.geometry,
        radii: case.radii,
        input: &input,
        reference: None,
        noise: &noise,
        frame_t: FRAME_T,
        h2_field: DERIVED_H2_INV_NORM,
    };

    for (pair_index, &frames) in pairs.iter().enumerate() {
        let conf_data = case
            .confidence
            .then(|| PairConfidenceData::varied(case.geometry, CONF_STEP, pair_index as u32));
        let conf_buffer = match &conf_data {
            Some(data) => {
                let slot_words = aligned_slot_words(data.forward.len() as u32, alignment) as usize;
                let packed = data.pack_slots(slot_words);
                let uploaded = client.upload(&packed)?;
                Some((uploaded, slot_words))
            },
            None => None,
        };
        let views = match (&conf_data, &conf_buffer) {
            (Some(data), Some((buffer, slot_words))) => {
                let block_bytes = data.forward.len() as u64 * WORD_BYTES;
                let second_offset = *slot_words as u64 * WORD_BYTES;
                Some(ConfidenceViews {
                    forward: buffer.range(0, block_bytes),
                    backward: buffer.range(second_offset, block_bytes),
                    step: data.step,
                    blocks_x: data.blocks_x,
                    blocks_y: data.blocks_y,
                })
            },
            _ => None,
        };

        launch.pair(client, frames, views, &accum)?;
    }

    Ok(HostAccum {
        accum: client.read(&accum.accum)?,
        weight_sum: client.read(&accum.weight_sum)?,
        max_weight: client.read(&accum.max_weight)?,
    })
}

#[test]
fn misaligned_confidence_view_is_rejected() {
    let gpu = test_gpu_client();
    let alignment = gpu.properties().storage_offset_alignment;
    assert!(
        alignment >= WORD_BYTES,
        "expected storage alignment at least 4 bytes, got {alignment}"
    );

    let mut case = PairCase::new(32, 16, 1);
    case.confidence = true;
    let inputs = PairInputs::with_varied_start(&case, SINGLE_PAIR_FRAMES);
    let input = gpu.upload(&inputs.input).expect("input upload");
    let noise = gpu.upload(&inputs.noise).expect("noise upload");
    let accum = AccumBuffers::alloc(&gpu, case.geometry).expect("accum alloc");

    let data = inputs.confidence.as_ref().expect("confidence data");
    let blocks = data.forward.len();
    let buffer_words = blocks * 2 + 64;
    let conf_buffer = gpu.upload(&vec![1.0_f32; buffer_words]).expect("conf upload");
    let block_bytes = blocks as u64 * WORD_BYTES;
    let bad_offset = alignment - 1;
    let views = ConfidenceViews {
        forward: conf_buffer.range(0, block_bytes),
        backward: conf_buffer.range(bad_offset, block_bytes),
        step: data.step,
        blocks_x: data.blocks_x,
        blocks_y: data.blocks_y,
    };

    let launch = WindowLaunch {
        candidate: WindowCandidate::Block32x8,
        geometry: case.geometry,
        radii: case.radii,
        input: &input,
        reference: None,
        noise: &noise,
        frame_t: FRAME_T,
        h2_field: DERIVED_H2_INV_NORM,
    };
    let result = launch.pair(&gpu, (FRAME_FWD, FRAME_BWD), Some(views), &accum);

    assert!(
        matches!(
            result,
            Err(GpuError::BindingAlignment {
                offset,
                alignment: reported,
            }) if offset == bad_offset && reported == alignment
        ),
        "expected BindingAlignment at offset {bad_offset}, got {result:?}"
    );
}

#[test]
fn aligned_slot_words_pads_to_alignment_boundary() {
    for alignment in [4_u64, 16, 32, 64, 256] {
        assert_eq!(aligned_slot_words(0, alignment), 0);

        for words in [1_u32, 3, 7, 8, 9, 64, 65, 137, 24_660] {
            let padded = aligned_slot_words(words, alignment);
            assert!(padded >= words, "padded {padded} < {words} at align {alignment}");
            let bytes = u64::from(padded) * WORD_BYTES;
            assert_eq!(
                bytes % alignment,
                0,
                "misaligned at align {alignment} for {words}"
            );
            let step_words = alignment.div_ceil(WORD_BYTES).max(1) as u32;
            assert!(padded - words < step_words, "over-padded {padded} for {words}");
        }
    }
}

/// The relative gap the host's `exp` may leave in each accum lane.
const HOST_ACCUM_BOUND: FieldBound = FieldBound::relative(1.0 / (1 << 17) as f32);

/// The relative gap the host's `exp` may leave in each weight sum.
const HOST_WEIGHT_SUM_BOUND: FieldBound = FieldBound::relative(1.0 / (1 << 17) as f32);

/// The relative gap the host's `exp` may leave in each largest weight.
const HOST_MAX_WEIGHT_BOUND: FieldBound = FieldBound::relative(1.0 / (1 << 17) as f32);

#[test]
fn pair_window_matches_host_reference() {
    let gpu = test_gpu_client();
    let api = gpu.api();
    let direct = [WindowCandidate::Block32x8, WindowCandidate::Block32x16];
    let radii = [(4, 2), (2, 1), (2, 5), (3, 6), (4, 8)];

    for (width, height) in [(96, 64), (7, 5)] {
        for (patch_radius, search_radius) in radii {
            for channels in [1, 2] {
                for reference in [false, true] {
                    for confidence in [false, true] {
                        let mut case =
                            PairCase::new(width, height, channels).with_radii(patch_radius, search_radius);
                        case.reference = reference;
                        case.confidence = confidence;
                        let inputs = PairInputs::with_varied_start(&case, SINGLE_PAIR_FRAMES);
                        let expected = host_pair(&case, &inputs);

                        for candidate in direct {
                            let label = case_label(&case, candidate);
                            let ran = run_rust_gpu_pair(
                                &gpu,
                                &case,
                                candidate,
                                &inputs,
                                FRAME_T,
                                (FRAME_FWD, FRAME_BWD),
                            );
                            let got = ran.unwrap_or_else(|error| panic!("{label}: {error}"));
                            assert_within_host_bound(api, &label, &expected, &got, channels);
                        }
                    }
                }
            }
        }
    }
}

fn host_pair(case: &PairCase, inputs: &PairInputs) -> HostAccum {
    let confidence = inputs.confidence.as_ref().map(PairConfidenceData::as_host);
    let window = HostWindowPair {
        input: &inputs.input,
        reference: inputs.reference.as_deref(),
        geometry: case.geometry,
        patch_radius: case.radii.patch_radius,
        search_radius: case.radii.search_radius,
        frame_t: FRAME_T,
        frame_fwd: FRAME_FWD,
        frame_bwd: FRAME_BWD,
        h2_inv_norm: H2_INV_NORM,
        noise_offset: NOISE_OFFSET,
        confidence,
    };

    host_window_pair(&window, &inputs.start)
}

/// Checks each output buffer against the host reference's `exp` bound.
fn assert_within_host_bound(api: GpuApi, label: &str, expected: &HostAccum, got: &HostAccum, channels: u32) {
    let accum_bounds = vec![HOST_ACCUM_BOUND; channels as usize];
    let accum_label = format!("{label} host accum");
    assert_fma_field_parity(api, &accum_label, &expected.accum, &got.accum, &accum_bounds);

    let weight_bounds = [HOST_WEIGHT_SUM_BOUND];
    let weight_label = format!("{label} host weight sum");
    assert_fma_field_parity(
        api,
        &weight_label,
        &expected.weight_sum,
        &got.weight_sum,
        &weight_bounds,
    );

    let max_bounds = [HOST_MAX_WEIGHT_BOUND];
    let max_label = format!("{label} host max weight");
    assert_fma_field_parity(
        api,
        &max_label,
        &expected.max_weight,
        &got.max_weight,
        &max_bounds,
    );
}
