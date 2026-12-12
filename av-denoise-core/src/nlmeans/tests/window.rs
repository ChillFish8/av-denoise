use crate::gpu::parity::{FieldBound, assert_fma_field_parity, assert_sum_parity};
use crate::gpu::{GpuApi, GpuClient, GpuError, WORD_BYTES};
use crate::nlmeans::buckets::WindowBucket;
use crate::nlmeans::pixel::run_finish;
use crate::nlmeans::tests::reference::noisy_ring;
use crate::nlmeans::tests::reference::window::{HostAccum, HostWindow, host_window_single};
use crate::nlmeans::window::{
    WindowKind,
    WindowLaunch,
    WindowRadii,
    WindowWriteMode,
    aligned_slot_words,
    window_entry,
};
use crate::nlmeans::{AccumBuffers, ConfidenceViews, NlmGeometry};
use crate::noise::{DERIVED_H2_INV_NORM, DERIVED_NOISE_OFFSET, DERIVED_PILOT_H2_INV_NORM, DERIVED_WORDS};
use crate::testing::test_gpu_client;
use crate::tune::sites::{WindowCandidate, estimate_planes};
use crate::tune::{Fidelity, PlaneDiff, SiteCandidate, diff_plane};

/// Frame slots of each test ring.
const RING_FRAMES: u32 = 2;

/// The ring slot each window weighs, past slot 0 so the slot offset is exercised.
const FRAME_T: u32 = 1;

/// The strength every test window weighs with.
const H2_INV_NORM: f32 = 0.8;

/// The step between the values the derived words hold where a window must not read.
const UNREAD_WORD_STEP: f32 = -1.0e4;

/// The seed of every input ring.
const INPUT_SEED: u64 = 0x5eed;

/// The seed of every reference ring.
const REFERENCE_SEED: u64 = 0xbeef;

/// The base preset's patch and search radii.
const BASE_RADII: WindowRadii = window_radii(4, 2);

/// Which noise floor table and strength word a single window reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OffsetTable {
    /// The main pass's table, with the strength in the main derived word.
    Spatial,
    /// The pilot's table, with the strength in the pilot's derived word.
    Pilot,
}

impl OffsetTable {
    fn h2_field(self) -> u32 {
        match self {
            OffsetTable::Spatial => DERIVED_H2_INV_NORM,
            OffsetTable::Pilot => DERIVED_PILOT_H2_INV_NORM,
        }
    }

    /// One offset per window offset, different for each table.
    fn offsets(self, search_radius: u32) -> Vec<f32> {
        let side = 2 * search_radius + 1;
        let step = match self {
            OffsetTable::Spatial => 0.05,
            OffsetTable::Pilot => 0.08,
        };

        (0..side * side).map(|index| step * (index % 5) as f32).collect()
    }
}

/// One single window launch both backends run.
#[derive(Debug, Clone, Copy)]
struct SingleCase {
    /// The size and channels of each frame.
    geometry: NlmGeometry,
    /// Whether distances read a separate reference ring.
    reference: bool,
    /// The offsets table and strength word.
    table: OffsetTable,
    /// The patch and search radii.
    radii: WindowRadii,
}

impl SingleCase {
    fn new(width: u32, height: u32, channels: u32) -> SingleCase {
        let geometry = NlmGeometry {
            width,
            height,
            channels,
        };

        SingleCase {
            geometry,
            reference: false,
            table: OffsetTable::Spatial,
            radii: BASE_RADII,
        }
    }

    /// The case at `patch_radius` and `search_radius`.
    fn with_radii(mut self, patch_radius: u32, search_radius: u32) -> SingleCase {
        self.radii = window_radii(patch_radius, search_radius);
        self
    }
}

/// The host words one single window reads, and the sums it adds into.
struct SingleInputs {
    /// The ring of weighed pixels.
    input: Vec<f32>,
    /// The ring of distances, when the case has one.
    reference: Option<Vec<f32>>,
    /// The derived words, the strength in the table's word.
    noise: Vec<f32>,
    /// The table's window offsets.
    offsets: Vec<f32>,
    /// The sums before the launch.
    start: HostAccum,
}

impl SingleInputs {
    /// The inputs of `case`, with sums that start from `start`.
    fn new(case: &SingleCase, start: HostAccum) -> SingleInputs {
        let input = case_ring(case, INPUT_SEED);
        let mut reference = None;
        if case.reference {
            let ring = case_ring(case, REFERENCE_SEED);
            reference = Some(ring);
        }

        let h2_field = case.table.h2_field();

        SingleInputs {
            input,
            reference,
            noise: derived_words(h2_field),
            offsets: case.table.offsets(case.radii.search_radius),
            start,
        }
    }

    /// The inputs of `case`, with sums that start from different values in every word.
    fn with_varied_start(case: &SingleCase) -> SingleInputs {
        let start = varied_accum(case.geometry);
        SingleInputs::new(case, start)
    }

    /// The inputs of `case`, with sums that start from zero.
    fn with_zero_start(case: &SingleCase) -> SingleInputs {
        let start = zero_accum(case.geometry);
        SingleInputs::new(case, start)
    }
}

fn case_ring(case: &SingleCase, seed: u64) -> Vec<f32> {
    let geometry = case.geometry;
    noisy_ring(
        geometry.width,
        geometry.height,
        geometry.channels,
        RING_FRAMES,
        seed,
    )
}

/// Derived words holding [H2_INV_NORM] in word `h2_field`.
///
/// Every other word holds its own large negative value, so a window reading the wrong word gives
/// infinite weights.
fn derived_words(h2_field: u32) -> Vec<f32> {
    let mut words: Vec<f32> = (1..=DERIVED_WORDS)
        .map(|word| UNREAD_WORD_STEP * word as f32)
        .collect();
    words[h2_field as usize] = H2_INV_NORM;

    words
}

fn zero_accum(geometry: NlmGeometry) -> HostAccum {
    let pixels = geometry.pixels() as usize;
    let words = geometry.frame_words() as usize;

    HostAccum {
        accum: vec![0.0; words],
        weight_sum: vec![0.0; pixels],
        max_weight: vec![0.0; pixels],
    }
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

fn run_rust_gpu(
    client: &GpuClient,
    case: &SingleCase,
    candidate: WindowCandidate,
    inputs: &SingleInputs,
) -> Result<HostAccum, GpuError> {
    let input = client.upload(&inputs.input)?;
    let reference = match &inputs.reference {
        Some(words) => Some(client.upload(words)?),
        None => None,
    };
    let noise = client.upload(&inputs.noise)?;
    let offsets = client.upload(&inputs.offsets)?;
    let accum = AccumBuffers {
        accum: client.upload(&inputs.start.accum)?,
        weight_sum: client.upload(&inputs.start.weight_sum)?,
        max_weight: client.upload(&inputs.start.max_weight)?,
    };

    let launch = WindowLaunch {
        candidate,
        geometry: case.geometry,
        radii: case.radii,
        input: &input,
        reference: reference.as_ref(),
        noise: &noise,
        frame_t: FRAME_T,
        h2_field: case.table.h2_field(),
    };
    launch.single(client, &offsets, &accum)?;

    Ok(HostAccum {
        accum: client.read(&accum.accum)?,
        weight_sum: client.read(&accum.weight_sum)?,
        max_weight: client.read(&accum.max_weight)?,
    })
}

fn case_label(case: &SingleCase, candidate: WindowCandidate) -> String {
    let geometry = case.geometry;
    let size = format!("{}x{} c{}", geometry.width, geometry.height, geometry.channels);
    let radii = format!("p{} s{}", case.radii.patch_radius, case.radii.search_radius);
    let kind = format!("ref {} {:?}", case.reference, case.table);

    format!("{} {size} {radii} {kind}", candidate.name())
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

/// The relative gap the host's `exp` may leave in each accum lane. The largest seen is 8.8e-7.
const HOST_ACCUM_BOUND: FieldBound = FieldBound::relative(1.0 / (1 << 18) as f32);

/// The relative gap the host's `exp` may leave in each weight sum. The largest seen is 8.6e-7.
const HOST_WEIGHT_SUM_BOUND: FieldBound = FieldBound::relative(1.0 / (1 << 18) as f32);

/// The relative gap the host's `exp` may leave in each largest weight. The largest seen is 1.1e-6.
const HOST_MAX_WEIGHT_BOUND: FieldBound = FieldBound::relative(1.0 / (1 << 17) as f32);

#[test]
fn single_window_matches_host_reference() {
    let gpu = test_gpu_client();
    let api = gpu.api();
    let direct = [WindowCandidate::Block32x8, WindowCandidate::Block32x16];

    for (width, height) in [(96, 64), (7, 5)] {
        for (patch_radius, search_radius) in [(4, 2), (2, 1)] {
            for channels in [1, 2] {
                for reference in [false, true] {
                    let mut case =
                        SingleCase::new(width, height, channels).with_radii(patch_radius, search_radius);
                    case.reference = reference;
                    let inputs = SingleInputs::with_varied_start(&case);
                    let expected = host_single(&case, &inputs);

                    for candidate in direct {
                        let label = case_label(&case, candidate);
                        let ran = run_rust_gpu(&gpu, &case, candidate, &inputs);
                        let got = ran.unwrap_or_else(|error| panic!("{label}: {error}"));
                        assert_within_host_bound(api, &label, &expected, &got, channels);
                    }
                }
            }
        }
    }
}

fn host_single(case: &SingleCase, inputs: &SingleInputs) -> HostAccum {
    let window = HostWindow {
        input: &inputs.input,
        reference: inputs.reference.as_deref(),
        geometry: case.geometry,
        patch_radius: case.radii.patch_radius,
        search_radius: case.radii.search_radius,
        frame_t: FRAME_T,
        h2_inv_norm: H2_INV_NORM,
        offsets: &inputs.offsets,
    };

    host_window_single(&window, &inputs.start)
}

/// Compares each buffer within its host bound, one bound per channel lane of `accum`.
fn assert_within_host_bound(api: GpuApi, label: &str, expected: &HostAccum, got: &HostAccum, channels: u32) {
    let lane_bounds = vec![HOST_ACCUM_BOUND; channels as usize];
    let accum_label = format!("{label} accum");
    assert_fma_field_parity(api, &accum_label, &expected.accum, &got.accum, &lane_bounds);

    let weight_label = format!("{label} weight sum");
    let weight_bounds = [HOST_WEIGHT_SUM_BOUND];
    assert_fma_field_parity(
        api,
        &weight_label,
        &expected.weight_sum,
        &got.weight_sum,
        &weight_bounds,
    );

    let max_label = format!("{label} max weight");
    let max_bounds = [HOST_MAX_WEIGHT_BOUND];
    assert_fma_field_parity(
        api,
        &max_label,
        &expected.max_weight,
        &got.max_weight,
        &max_bounds,
    );
}

#[test]
fn separable_window_candidates_pass_rounding_fidelity() {
    let gpu = test_gpu_client();
    let separable: Vec<WindowCandidate> = WindowCandidate::ALL
        .iter()
        .copied()
        .filter(|candidate| candidate.separable())
        .collect();

    for (width, height) in [(641, 359), (96, 64)] {
        for channels in [1, 2] {
            for reference in [false, true] {
                let mut case = SingleCase::new(width, height, channels);
                case.reference = reference;
                let inputs = SingleInputs::with_zero_start(&case);
                let baseline = run_or_panic(&gpu, &case, WindowCandidate::Block32x8, &inputs);

                for &candidate in &separable {
                    let label = case_label(&case, candidate);
                    let got = run_or_panic(&gpu, &case, candidate, &inputs);
                    assert_rounding_fidelity(&label, &baseline, &got, candidate, channels);
                }
            }
        }
    }
}

/// The radii at the far corner of each bucket, so every entry runs its largest trip counts.
const BUCKET_EDGES: [WindowRadii; 5] = [
    window_radii(4, 2),
    window_radii(4, 4),
    window_radii(6, 4),
    window_radii(8, 4),
    window_radii(8, 8),
];

const fn window_radii(patch_radius: u32, search_radius: u32) -> WindowRadii {
    WindowRadii {
        patch_radius,
        search_radius,
    }
}

/// The direct and separable shapes whose sums add in the same order as the baseline's.
const SAME_ORDER_SHAPES: [(WindowCandidate, WindowCandidate); 3] = [
    (WindowCandidate::Block32x16, WindowCandidate::Block32x8),
    (WindowCandidate::Separable32x16, WindowCandidate::Separable32x8),
    (WindowCandidate::Separable16x16, WindowCandidate::Separable32x8),
];

fn run_or_panic(
    gpu: &GpuClient,
    case: &SingleCase,
    candidate: WindowCandidate,
    inputs: &SingleInputs,
) -> HostAccum {
    let label = case_label(case, candidate);
    let ran = run_rust_gpu(gpu, case, candidate, inputs);

    ran.unwrap_or_else(|error| panic!("{label}: {error}"))
}

/// Fails unless `candidate` passes its rounding fidelity against `baseline`.
fn assert_rounding_fidelity(
    label: &str,
    baseline: &HostAccum,
    got: &HostAccum,
    candidate: WindowCandidate,
    channels: u32,
) {
    let baseline_planes = accum_planes(baseline, channels);
    let got_planes = accum_planes(got, channels);
    let diffs: Vec<PlaneDiff> = baseline_planes
        .iter()
        .zip(&got_planes)
        .map(|(expected, actual)| diff_plane(expected, actual))
        .collect();

    let fidelity = candidate.fidelity();
    let verdict = fidelity.judge(&diffs);
    assert!(
        matches!(fidelity, Fidelity::Rounding { .. }),
        "{label}: {fidelity:?}"
    );
    assert!(verdict.passed(), "{label}: {verdict:?}");
}

/// Runs every entry at its bucket's edge radii.
///
/// The direct baseline matches the host. Each other shape matches the baseline of its own sum order
/// bit for bit, and the separable baseline passes its rounding fidelity against the direct one.
#[test]
fn every_window_entry_runs_its_bucket_edge() {
    let gpu = test_gpu_client();
    let api = gpu.api();

    for edge in BUCKET_EDGES {
        for (width, height) in [(96, 64), (7, 5)] {
            for channels in [1, 2] {
                for reference in [false, true] {
                    let mut case = SingleCase::new(width, height, channels);
                    case.radii = edge;
                    case.reference = reference;
                    let inputs = SingleInputs::with_zero_start(&case);

                    let direct = run_or_panic(&gpu, &case, WindowCandidate::Block32x8, &inputs);
                    let separable = run_or_panic(&gpu, &case, WindowCandidate::Separable32x8, &inputs);
                    let expected = host_single(&case, &inputs);
                    let direct_label = case_label(&case, WindowCandidate::Block32x8);
                    assert_within_host_bound(api, &direct_label, &expected, &direct, channels);

                    let separable_label = case_label(&case, WindowCandidate::Separable32x8);
                    let separable_candidate = WindowCandidate::Separable32x8;
                    assert_rounding_fidelity(
                        &separable_label,
                        &direct,
                        &separable,
                        separable_candidate,
                        channels,
                    );

                    for (candidate, baseline) in SAME_ORDER_SHAPES {
                        let got = run_or_panic(&gpu, &case, candidate, &inputs);
                        let label = case_label(&case, candidate);
                        let expected = match baseline {
                            WindowCandidate::Block32x8 => &direct,
                            _ => &separable,
                        };

                        assert_same_sums(api, &label, expected, &got);
                    }
                }
            }
        }
    }
}

/// The normalised estimate planes of `sums`, one per channel and one for the largest weight.
fn accum_planes(sums: &HostAccum, channels: u32) -> Vec<Vec<f32>> {
    estimate_planes(&sums.accum, &sums.weight_sum, &sums.max_weight, channels)
}

/// A wrong strength word gives infinite weights.
#[test]
fn single_window_reads_its_strength_from_the_derived_word() {
    let gpu = test_gpu_client();

    for reference in [false, true] {
        let mut case = SingleCase::new(70, 45, 1);
        case.reference = reference;
        let inputs = SingleInputs::with_zero_start(&case);
        let ran = run_rust_gpu(&gpu, &case, WindowCandidate::Block32x8, &inputs);
        let sums = ran.expect("the window runs");

        let all_in_range = sums
            .max_weight
            .iter()
            .all(|weight| weight.is_finite() && (0.0..=1.0).contains(weight));
        let has_signal = sums.max_weight.iter().any(|&weight| weight > 0.0);
        assert!(all_in_range, "ref {reference}: a weight left 0..=1");
        assert!(has_signal, "ref {reference}: every weight is zero");
    }
}

#[test]
fn the_pilot_strength_word_gives_the_main_pass_weights() {
    let gpu = test_gpu_client();

    for reference in [false, true] {
        let mut main = SingleCase::new(70, 45, 2);
        main.reference = reference;
        let main_inputs = SingleInputs::with_zero_start(&main);
        let mut pilot_inputs = SingleInputs::with_zero_start(&main);
        pilot_inputs.noise = derived_words(DERIVED_PILOT_H2_INV_NORM);
        let mut pilot = main;
        pilot.table = OffsetTable::Pilot;

        let main_ran = run_rust_gpu(&gpu, &main, WindowCandidate::Block32x8, &main_inputs);
        let pilot_ran = run_rust_gpu(&gpu, &pilot, WindowCandidate::Block32x8, &pilot_inputs);
        let main_sums = main_ran.expect("the main window runs");
        let pilot_sums = pilot_ran.expect("the pilot window runs");

        assert_eq!(main_sums, pilot_sums, "ref {reference}");
    }
}

/// Runs a launch of `case` that must fail before any dispatch.
fn single_error(case: &SingleCase, frame_t: u32) -> GpuError {
    let gpu = test_gpu_client();
    let inputs = SingleInputs::with_zero_start(case);
    let input = gpu.upload(&inputs.input).expect("the ring uploads");
    let noise = gpu.upload(&inputs.noise).expect("the derived words upload");
    let offsets = gpu.upload(&inputs.offsets).expect("the offsets upload");
    let accum = AccumBuffers::alloc(&gpu, case.geometry).expect("the sums allocate");

    let launch = WindowLaunch {
        candidate: WindowCandidate::Block32x8,
        geometry: case.geometry,
        radii: case.radii,
        input: &input,
        reference: None,
        noise: &noise,
        frame_t,
        h2_field: DERIVED_H2_INV_NORM,
    };
    let result = launch.single(&gpu, &offsets, &accum);

    result.expect_err("the launch fails")
}

#[test]
fn single_window_rejects_radii_outside_every_bucket() {
    let case = SingleCase::new(32, 8, 1).with_radii(9, 0);

    let error = single_error(&case, FRAME_T);

    assert!(matches!(error, GpuError::MissingVariant { .. }), "{error:?}");
}

#[test]
fn single_window_rejects_a_slot_past_the_ring() {
    let case = SingleCase::new(32, 8, 2);

    let error = single_error(&case, RING_FRAMES);

    assert!(matches!(error, GpuError::LaunchMismatch { .. }), "{error:?}");
}

#[test]
fn single_window_entries_run_on_their_candidate_block() {
    for kind in [WindowKind::Single, WindowKind::SingleRef] {
        for channels in [1, 2] {
            for &candidate in WindowCandidate::ALL {
                for &bucket in WindowBucket::ALL {
                    let entry = window_entry(kind, channels, candidate, bucket);
                    let (block_x, block_y) = candidate.block();
                    let bindings = match kind {
                        WindowKind::Single => 6,
                        WindowKind::SingleRef | WindowKind::Pair => 7,
                        WindowKind::PairRef => 8,
                    };

                    assert_eq!(entry.workgroup, [block_x, block_y, 1], "{}", entry.name);
                    assert!(entry.binds_densely(bindings), "{}", entry.name);
                    assert_eq!(entry.spec_ids, &[0, 1, 2, 3], "{}", entry.name);
                    assert_eq!(entry.push_bytes, 20, "{}", entry.name);
                }
            }
        }
    }
}

#[test]
fn single_window_overwrite_ignores_dirty_accumulators() {
    let gpu = test_gpu_client();
    let api = gpu.api();

    for (width, height) in [(96, 64), (7, 5)] {
        for channels in [1, 2] {
            for reference in [false, true] {
                let mut case = SingleCase::new(width, height, channels);
                case.reference = reference;
                let zero_inputs = SingleInputs::with_zero_start(&case);
                let expected = run_or_panic(&gpu, &case, WindowCandidate::Block32x8, &zero_inputs);

                let dirty_inputs = SingleInputs::with_varied_start(&case);
                let input = gpu.upload(&dirty_inputs.input).expect("upload input");
                let ref_buf = dirty_inputs
                    .reference
                    .as_ref()
                    .map(|words| gpu.upload(words).expect("upload reference"));
                let noise = gpu.upload(&dirty_inputs.noise).expect("upload noise");
                let offsets = gpu.upload(&dirty_inputs.offsets).expect("upload offsets");
                let accum = AccumBuffers {
                    accum: gpu.upload(&dirty_inputs.start.accum).expect("upload accum"),
                    weight_sum: gpu
                        .upload(&dirty_inputs.start.weight_sum)
                        .expect("upload weight_sum"),
                    max_weight: gpu
                        .upload(&dirty_inputs.start.max_weight)
                        .expect("upload max_weight"),
                };

                let launch = WindowLaunch {
                    candidate: WindowCandidate::Block32x8,
                    geometry: case.geometry,
                    radii: case.radii,
                    input: &input,
                    reference: ref_buf.as_ref(),
                    noise: &noise,
                    frame_t: FRAME_T,
                    h2_field: case.table.h2_field(),
                };
                launch
                    .single_mode(&gpu, &offsets, &accum, WindowWriteMode::Overwrite)
                    .expect("single overwrite");

                let got = HostAccum {
                    accum: gpu.read(&accum.accum).expect("read accum"),
                    weight_sum: gpu.read(&accum.weight_sum).expect("read weight_sum"),
                    max_weight: gpu.read(&accum.max_weight).expect("read max_weight"),
                };
                let label = format!("overwrite {width}x{height} c{channels} ref={reference}");
                assert_same_sums(api, &label, &expected, &got);
            }
        }
    }
}

#[test]
fn single_window_finish_matches_unfused_pilot_on_odd_sizes() {
    let gpu = test_gpu_client();
    let api = gpu.api();
    let wref = 1.0_f32;

    for (width, height) in [(96, 64), (7, 5)] {
        for channels in [1, 2] {
            let mut case = SingleCase::new(width, height, channels);
            case.table = OffsetTable::Pilot;
            let inputs = SingleInputs::with_zero_start(&case);

            let input = gpu.upload(&inputs.input).expect("upload input");
            let noise = gpu.upload(&inputs.noise).expect("upload noise");
            let offsets = gpu.upload(&inputs.offsets).expect("upload offsets");
            let accum = AccumBuffers {
                accum: gpu.upload(&inputs.start.accum).expect("upload accum"),
                weight_sum: gpu.upload(&inputs.start.weight_sum).expect("upload weight_sum"),
                max_weight: gpu.upload(&inputs.start.max_weight).expect("upload max_weight"),
            };

            let launch = WindowLaunch {
                candidate: WindowCandidate::Block32x8,
                geometry: case.geometry,
                radii: case.radii,
                input: &input,
                reference: None,
                noise: &noise,
                frame_t: FRAME_T,
                h2_field: case.table.h2_field(),
            };
            launch.single(&gpu, &offsets, &accum).expect("unfused single");

            let ring_words = (case.geometry.frame_words() * u64::from(RING_FRAMES)) as usize;
            let ring_bytes = ring_words as u64 * WORD_BYTES;
            let unfused_ring = gpu.alloc(ring_bytes).expect("alloc unfused ring");
            run_finish(
                &gpu,
                case.geometry,
                &input,
                &unfused_ring,
                &accum,
                FRAME_T,
                FRAME_T,
                wref,
            )
            .expect("unfused finish");

            let fused_ring = gpu.alloc(ring_bytes).expect("alloc fused ring");
            launch
                .single_finish(&gpu, &offsets, &fused_ring, FRAME_T, wref)
                .expect("fused finish");

            let unfused_all: Vec<f32> = gpu.read(&unfused_ring).expect("read unfused ring");
            let fused_all: Vec<f32> = gpu.read(&fused_ring).expect("read fused ring");
            let frame_words = case.geometry.frame_words() as usize;
            let start = FRAME_T as usize * frame_words;
            let end = start + frame_words;
            let label = format!("single_finish {width}x{height} c{channels}");
            assert_sum_parity(api, &label, &unfused_all[start..end], &fused_all[start..end]);
        }
    }
}

/// Regression test for `nlmeans-hq --tune auto` rejecting `nlm_window/32x8_separable` on pair
/// passes when motion confidence is negative (occluded blocks in `[-1, 1]`).
#[test]
fn pair_window_separable_matches_baseline_with_signed_motion_confidence() {
    let gpu = test_gpu_client();
    let alignment = gpu.properties().storage_offset_alignment;
    let hq_h2_inv_norm = 60.0_f32;
    let hq_noise_offset = 0.06_f32;
    let conf_step = 4_u32;

    for (width, height, channels) in [(1920_u32, 1080_u32, 1_u32), (960, 540, 2)] {
        let geometry = NlmGeometry {
            width,
            height,
            channels,
        };
        let ring = noisy_ring(width, height, channels, 3, INPUT_SEED);
        let input = gpu.upload(&ring).expect("upload input");

        let mut derived = vec![0.0_f32; DERIVED_WORDS as usize];
        derived[DERIVED_H2_INV_NORM as usize] = hq_h2_inv_norm;
        derived[DERIVED_NOISE_OFFSET as usize] = hq_noise_offset;
        let noise = gpu.upload(&derived).expect("upload noise");

        let blocks_x = width.div_ceil(conf_step);
        let blocks_y = height.div_ceil(conf_step);
        let blocks = (blocks_x * blocks_y) as usize;
        let slot_words = aligned_slot_words(blocks as u32, alignment) as usize;
        let mut packed_conf = vec![0.0_f32; slot_words * 2];
        for index in 0..blocks {
            // Mix positive and negative confidences (as `pass_gather_lags` emits in [-1, 1]),
            // including opposite-sign pairs whose weights would cancel if negative confidence were
            // not clamped to zero.
            let forward = if index % 3 == 0 { 0.85_f32 } else { -0.90_f32 };
            let backward = if index % 3 == 0 { -0.85_f32 } else { 0.80_f32 };
            packed_conf[index] = forward;
            packed_conf[slot_words + index] = backward;
        }
        let conf_buf = gpu.upload(&packed_conf).expect("upload confidence");
        let block_bytes = blocks as u64 * WORD_BYTES;
        let bwd_offset = slot_words as u64 * WORD_BYTES;

        for write_mode in [WindowWriteMode::Overwrite, WindowWriteMode::Accumulate] {
            let start = zero_accum(geometry);
            let run_candidate = |candidate: WindowCandidate| -> HostAccum {
                let accum = AccumBuffers {
                    accum: gpu.upload(&start.accum).expect("upload accum"),
                    weight_sum: gpu.upload(&start.weight_sum).expect("upload weight_sum"),
                    max_weight: gpu.upload(&start.max_weight).expect("upload max_weight"),
                };
                let views = ConfidenceViews {
                    forward: conf_buf.range(0, block_bytes),
                    backward: conf_buf.range(bwd_offset, block_bytes),
                    step: conf_step,
                    blocks_x,
                    blocks_y,
                };
                let launch = WindowLaunch {
                    candidate,
                    geometry,
                    radii: BASE_RADII,
                    input: &input,
                    reference: None,
                    noise: &noise,
                    frame_t: 1,
                    h2_field: DERIVED_H2_INV_NORM,
                };
                launch
                    .pair_mode(&gpu, (2, 0), Some(views), &accum, write_mode)
                    .expect("pair launch");

                HostAccum {
                    accum: gpu.read(&accum.accum).expect("read accum"),
                    weight_sum: gpu.read(&accum.weight_sum).expect("read weight_sum"),
                    max_weight: gpu.read(&accum.max_weight).expect("read max_weight"),
                }
            };

            let baseline = run_candidate(WindowCandidate::Block32x8);
            let separable = run_candidate(WindowCandidate::Separable32x8);

            let label = format!("pair signed-conf {width}x{height} c{channels} {write_mode:?}");
            let has_negative_weight = baseline.weight_sum.iter().any(|&weight| weight < 0.0);
            assert!(
                !has_negative_weight,
                "{label}: baseline produced negative weight_sum from signed motion confidence"
            );
            assert_rounding_fidelity(
                &label,
                &baseline,
                &separable,
                WindowCandidate::Separable32x8,
                channels,
            );
        }
    }
}
