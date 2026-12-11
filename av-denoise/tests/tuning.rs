#![cfg(feature = "vulkan")]

use av_denoise::tune::{
    BudgetRequest,
    SearchMode,
    TuneOutcome,
    TuneRequest,
    TuneResult,
    TuneStore,
    default_store_dir,
    is_tuned,
    selected_device,
    tune_planes,
};
use av_denoise::{
    Algorithm,
    CACHE_ENV,
    ChannelIntent,
    ChromaSiting,
    DenoisingMode,
    Depth,
    FrameLayout,
    Nl4dOptions,
    PlanarDenoiser,
    PlaneOptions,
    Planes,
    Subsampling,
    TuningMode,
    push_needs_retry,
};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;
/// The most passes short tunes spend retrying partial keys, about 1.5x a cold nl4d compile (357 s) over
/// the 90 s compile ceiling.
const MAX_RETRY_PASSES: usize = 6;

fn layout() -> FrameLayout {
    FrameLayout {
        width: WIDTH,
        height: HEIGHT,
        subsampling: Subsampling::Yuv420,
        depth: Depth::Eight,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

/// `count` frames of a ramp plus per-frame hashed grain.
fn frames(count: usize) -> Vec<Planes> {
    let layout = layout();
    let luma_pixels = layout.luma_pixels() as u32;
    let chroma_pixels = layout.chroma_pixels() as u32;

    (0..count as u32)
        .map(|frame| {
            let luma: Vec<u8> = (0..luma_pixels)
                .map(|index| {
                    let ramp = (index % WIDTH) * 2;
                    let grain = index.wrapping_mul(2_654_435_761).wrapping_add(frame * 131) >> 27;
                    let value = 30 + ramp + grain;
                    value.min(255) as u8
                })
                .collect();
            let chroma: Vec<u8> = (0..chroma_pixels)
                .map(|index| {
                    let grain = index.wrapping_mul(40_503).wrapping_add(frame * 7) >> 28;
                    (118 + grain) as u8
                })
                .collect();

            Planes {
                y: luma,
                u: chroma.clone(),
                v: chroma,
            }
        })
        .collect()
}

fn options(algorithm: Algorithm, tuning: TuningMode, deterministic: bool) -> PlaneOptions {
    PlaneOptions {
        accelerators: vec![av_denoise::testing::test_accelerator()],
        device: av_denoise::testing::test_device(),
        intent: ChannelIntent::LumaChroma,
        mode: DenoisingMode::Temporal { radius: 1 },
        algorithm,
        luma_strength: None,
        chroma_strength: None,
        luma_lambda_ht: None,
        chroma_lambda_ht: None,
        luma_sigma_scale: None,
        chroma_sigma_scale: None,
        luma_lambda_ht_scale: None,
        chroma_lambda_ht_scale: None,
        tuning,
        deterministic,
    }
}

fn denoise(plane_options: &PlaneOptions, clip: &[Planes]) -> Vec<Planes> {
    let frame_layout = layout();
    let mut planar = PlanarDenoiser::create(plane_options, frame_layout).expect("the denoiser builds");
    denoise_with(&mut planar, clip)
}

fn denoise_with(planar: &mut PlanarDenoiser, clip: &[Planes]) -> Vec<Planes> {
    let mut outputs = Vec::new();

    for frame in clip {
        let pushed = planar.push(frame);
        let needs_retry = push_needs_retry(pushed).expect("the push succeeds");
        if needs_retry {
            let received = planar.recv().expect("the receive succeeds");
            outputs.extend(received);
            planar.push(frame).expect("the retried push succeeds");
        }
    }

    planar
        .flush(|frame| outputs.push(frame))
        .expect("the flush succeeds");
    outputs
}

fn planes_equal(left: &[Planes], right: &[Planes]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left_frame, right_frame)| {
            left_frame.y == right_frame.y && left_frame.u == right_frame.u && left_frame.v == right_frame.v
        })
}

/// Keys with a ranking or a failure, partial rankings included.
fn ranked_count(result: &TuneResult) -> usize {
    result.sites.len() + result.failed.len()
}

/// Keys that need no more tuning.
fn settled_count(result: &TuneResult) -> usize {
    let full = result.sites.values().filter(|ranking| !ranking.partial).count();
    full + result.failed.len()
}

#[test]
fn short_tunes_store_results_until_a_later_run_loads_them() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var(CACHE_ENV, cache.path()) };

    let algorithm = Algorithm::Nl4d(Nl4dOptions::default());
    let plane_options = options(algorithm, TuningMode::Auto, false);
    let frame_layout = layout();
    let clip = frames(13);
    let budget = BudgetRequest::Seconds(90.0);
    let request = TuneRequest {
        force: false,
        mode: SearchMode::Families,
    };

    let first = tune_planes(&plane_options, frame_layout, &clip, budget, &request);
    assert_eq!(first.outcome, TuneOutcome::Tuned, "{first:?}");
    assert!(first.saved);

    let device = selected_device(&plane_options.accelerators, &plane_options.device).expect("a device");
    let store_dir = default_store_dir().expect("caching is on");
    let store = TuneStore::at(store_dir);
    let stored = store.load(&device.identity);
    let mut ranked = ranked_count(&stored);
    let mut settled = settled_count(&stored);
    assert!(ranked > 0);

    // A short budget can leave keys, or partial rankings, that later runs tune before the result is
    // complete.
    let mut later = tune_planes(&plane_options, frame_layout, &clip, budget, &request);
    let mut passes = 2;
    while later.outcome == TuneOutcome::Tuned {
        assert!(later.saved, "pass {passes} saved nothing");

        let stored = store.load(&device.identity);
        let now_ranked = ranked_count(&stored);
        let now_settled = settled_count(&stored);
        let complete = is_tuned(&plane_options, frame_layout);
        let grew = now_settled > settled || now_ranked > ranked;
        let ranked_any = later.tuned_keys + later.partial_keys > 0;
        assert!(
            grew || ranked_any || complete,
            "pass {passes} ranked nothing and left {settled} settled keys untouched: {later:?}"
        );
        // Every key is ranked once, and partial keys share a few retry passes.
        assert!(
            passes <= now_ranked + MAX_RETRY_PASSES + 1,
            "{passes} passes for {now_ranked} keys"
        );

        ranked = now_ranked;
        settled = now_settled;
        later = tune_planes(&plane_options, frame_layout, &clip, budget, &request);
        passes += 1;
    }

    assert_eq!(
        later.outcome,
        TuneOutcome::AlreadyTuned,
        "{later:?} after {passes} passes"
    );
    assert!(is_tuned(&plane_options, frame_layout));
    println!("short tunes finished after {passes} passes for {ranked} keys");
}

#[test]
fn deterministic_output_equals_baseline_output() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var(CACHE_ENV, cache.path()) };

    let algorithm = Algorithm::Nl4d(Nl4dOptions::default());
    let frame_layout = layout();
    let clip = frames(13);
    let tuned_options = options(algorithm, TuningMode::Auto, false);
    let request = TuneRequest {
        force: false,
        mode: SearchMode::Families,
    };
    let report = tune_planes(&tuned_options, frame_layout, &clip, BudgetRequest::Full, &request);
    assert_eq!(report.outcome, TuneOutcome::Tuned, "{report:?}");

    let deterministic_options = options(algorithm, TuningMode::Cached, true);
    let baseline_options = options(algorithm, TuningMode::Off, false);
    let deterministic = denoise(&deterministic_options, &clip);
    let baseline = denoise(&baseline_options, &clip);

    assert_eq!(deterministic.len(), clip.len());
    assert!(planes_equal(&deterministic, &baseline));
}

#[test]
fn tuning_off_output_is_unchanged_by_a_stored_result() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var(CACHE_ENV, cache.path()) };

    let frame_layout = layout();
    let clip = frames(13);
    let tuned_options = options(Algorithm::default(), TuningMode::Auto, false);
    let request = TuneRequest {
        force: false,
        mode: SearchMode::Families,
    };
    tune_planes(&tuned_options, frame_layout, &clip, BudgetRequest::Full, &request);
    assert!(is_tuned(&tuned_options, frame_layout));

    let cached_options = options(Algorithm::default(), TuningMode::Cached, false);
    let off_options = options(Algorithm::default(), TuningMode::Off, false);
    let cached = denoise(&cached_options, &clip);
    let off = denoise(&off_options, &clip);

    // NLMeans has only bit-identical candidates, so a tuned plan cannot change its output.
    assert_eq!(cached.len(), clip.len());
    assert!(planes_equal(&cached, &off));
}

#[test]
fn a_tuned_planar_denoiser_matches_a_fresh_cached_one() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var(CACHE_ENV, cache.path()) };

    let algorithm = Algorithm::Nl4d(Nl4dOptions::default());
    let frame_layout = layout();
    let clip = frames(13);
    let tuned_options = options(algorithm, TuningMode::Auto, false);
    let budget = BudgetRequest::Seconds(30.0);
    let request = TuneRequest {
        force: false,
        mode: SearchMode::Families,
    };

    let mut planar = PlanarDenoiser::create(&tuned_options, frame_layout).expect("the denoiser builds");
    let report = planar
        .tune(&clip, budget, &request)
        .expect("the denoiser rebuilds");
    let tuned = denoise_with(&mut planar, &clip);

    let cached_options = options(algorithm, TuningMode::Cached, false);
    let cached = denoise(&cached_options, &clip);

    assert_eq!(report.outcome, TuneOutcome::Tuned, "{report:?}");
    assert_eq!(tuned.len(), clip.len());
    assert!(planes_equal(&tuned, &cached));
}

#[test]
fn a_rebuilt_planar_denoiser_reads_the_result_it_just_tuned() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var(CACHE_ENV, cache.path()) };

    let plane_options = options(Algorithm::default(), TuningMode::Auto, true);
    let frame_layout = layout();
    let clip = frames(12);
    let request = TuneRequest {
        force: false,
        mode: SearchMode::Families,
    };

    let mut planar = PlanarDenoiser::create(&plane_options, frame_layout).expect("the denoiser builds");
    let first = planar
        .tune(&clip, BudgetRequest::Full, &request)
        .expect("the denoiser rebuilds");
    let again = planar
        .tune(&clip, BudgetRequest::Full, &request)
        .expect("the denoiser rebuilds");

    let device = selected_device(&plane_options.accelerators, &plane_options.device).expect("a device");
    let store_dir = default_store_dir().expect("caching is on");
    let store = TuneStore::at(store_dir);
    let stored = store.load(&device.identity);

    assert_eq!(first.outcome, TuneOutcome::Tuned, "{first:?}");
    assert!(first.saved);
    assert!(ranked_count(&stored) > 0);
    assert_eq!(again.outcome, TuneOutcome::AlreadyTuned, "{again:?}");
    assert!(is_tuned(&plane_options, frame_layout));
}
