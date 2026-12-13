use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use super::engine::{nl4d_outputs_with, noisy_frames};
use crate::Nl4dOptions;
use crate::error::Error;
use crate::gpu::GpuError;
use crate::nlmeans::ChannelMode;
use crate::tune::driver::profiles::{
    ProfileComparison,
    ProfilePhase,
    ProfileRunner,
    execute_profile_comparison,
};
use crate::tune::{EngineKernels, PROFILE_BLOCK_FRAMES, PROFILE_MIN_BLOCKS, PipelineProfile, SearchMode};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;

fn outputs_under(profile: PipelineProfile, channels: ChannelMode, frames: &[Vec<Vec<f32>>]) -> Vec<Vec<f32>> {
    let kernels = EngineKernels {
        profile,
        ..EngineKernels::default()
    };
    let options = Nl4dOptions::default();

    nl4d_outputs_with(options, channels, WIDTH, HEIGHT, frames, kernels)
}

fn constant_frames(planes: usize, count: usize) -> Vec<Vec<Vec<f32>>> {
    let plane = vec![0.5f32; (WIDTH * HEIGHT) as usize];
    let frame = vec![plane; planes];

    vec![frame; count]
}

#[test]
fn the_split_search_profile_matches_the_baseline_bit_for_bit() {
    let modes = [(ChannelMode::Luma, 1usize), (ChannelMode::Chroma, 2)];

    for (channels, planes) in modes {
        let noisy = noisy_frames(WIDTH, HEIGHT, planes, 8);
        let flat = constant_frames(planes, 8);

        for (content, frames) in [("noisy", &noisy), ("flat", &flat)] {
            let want = outputs_under(PipelineProfile::Baseline, channels, frames);
            let got = outputs_under(PipelineProfile::SplitSearch, channels, frames);

            assert!(!want.is_empty(), "{channels:?} {content} emits frames");
            assert_eq!(got, want, "{channels:?} {content}");
        }
    }
}

#[test]
fn profile_names_round_trip_with_the_new_profiles() {
    for profile in PipelineProfile::ALL {
        let name = profile.name();
        let parsed = PipelineProfile::from_name(name);

        assert_eq!(parsed, Some(profile), "{name}");
    }

    assert!(PipelineProfile::ALL.contains(&PipelineProfile::SplitSearch));
    assert_eq!(PipelineProfile::from_name("packed_atomics"), None);
}

struct LiveSet {
    profile: PipelineProfile,
    live: Arc<AtomicUsize>,
}

impl Drop for LiveSet {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::SeqCst);
    }
}

struct MockRunner {
    max_live: usize,
    live: Arc<AtomicUsize>,
    peak_live: usize,
    baseline: Option<LiveSet>,
    active_profile: Option<PipelineProfile>,
    live_before_build: Vec<usize>,
    sync_calls: usize,
    baseline_timed: usize,
    sequential_timed: Vec<PipelineProfile>,
    concurrent_timed: Vec<PipelineProfile>,
    unbuildable: Option<PipelineProfile>,
    frame_millis: Box<dyn Fn(PipelineProfile) -> u64>,
}

impl MockRunner {
    fn new(max_live: usize, frame_millis: impl Fn(PipelineProfile) -> u64 + 'static) -> Self {
        let live = Arc::new(AtomicUsize::new(1));
        let baseline = LiveSet {
            profile: PipelineProfile::Baseline,
            live: Arc::clone(&live),
        };

        Self {
            max_live,
            live,
            peak_live: 1,
            baseline: Some(baseline),
            active_profile: None,
            live_before_build: Vec::new(),
            sync_calls: 0,
            baseline_timed: 0,
            sequential_timed: Vec::new(),
            concurrent_timed: Vec::new(),
            unbuildable: None,
            frame_millis: Box::new(frame_millis),
        }
    }

    fn allocate_set(&mut self, profile: PipelineProfile) -> Result<LiveSet, Error> {
        let current = self.live.load(Ordering::SeqCst);
        if current >= self.max_live {
            let oom = GpuError::OutOfMemory {
                bytes: 512 * 1024 * 1024,
            };
            return Err(Error::from(oom));
        }

        let after = self.live.fetch_add(1, Ordering::SeqCst) + 1;
        if after > self.peak_live {
            self.peak_live = after;
        }

        Ok(LiveSet {
            profile,
            live: Arc::clone(&self.live),
        })
    }

    fn block_times(&self, profile: PipelineProfile) -> Vec<Duration> {
        let millis = (self.frame_millis)(profile);
        let frame_time = Duration::from_millis(millis);
        let frames = PROFILE_MIN_BLOCKS * PROFILE_BLOCK_FRAMES;

        vec![frame_time; frames]
    }
}

impl ProfileRunner for MockRunner {
    type Set = LiveSet;

    fn sync(&mut self) -> Result<(), Error> {
        self.sync_calls += 1;
        Ok(())
    }

    fn build_alternative(&mut self, profile: PipelineProfile) -> Result<Self::Set, Error> {
        let current = self.live.load(Ordering::SeqCst);
        self.live_before_build.push(current);

        if self.unbuildable == Some(profile) && self.baseline.is_none() {
            return Err(Error::InvalidOptions("profile unsupported".to_string()));
        }

        self.allocate_set(profile)
    }

    fn compare_concurrent(
        &mut self,
        alternative: &mut Self::Set,
    ) -> Result<ProfileComparison, anyhow::Error> {
        assert!(
            self.baseline.is_some(),
            "baseline must be alive in concurrent mode"
        );
        self.concurrent_timed.push(alternative.profile);

        Ok(ProfileComparison {
            baseline_times: self.block_times(PipelineProfile::Baseline),
            alternative_times: self.block_times(alternative.profile),
            significant: Vec::new(),
            finished: true,
        })
    }

    fn time_baseline(&mut self) -> Result<Vec<Duration>, anyhow::Error> {
        assert!(self.baseline.is_some(), "baseline must be alive when timed");
        self.baseline_timed += 1;

        Ok(self.block_times(PipelineProfile::Baseline))
    }

    fn release_baseline(&mut self) -> Result<(), Error> {
        self.baseline = None;
        self.sync_calls += 1;
        Ok(())
    }

    fn time_alternative(&mut self, alternative: &mut Self::Set) -> Result<ProfileComparison, anyhow::Error> {
        assert!(
            self.baseline.is_none(),
            "baseline must be released in sequential mode"
        );
        assert_eq!(
            self.live.load(Ordering::SeqCst),
            1,
            "only one set may be alive during sequential timing"
        );
        self.sequential_timed.push(alternative.profile);

        Ok(ProfileComparison {
            baseline_times: Vec::new(),
            alternative_times: self.block_times(alternative.profile),
            significant: Vec::new(),
            finished: true,
        })
    }

    fn rebuild_active(&mut self, profile: Option<PipelineProfile>) -> Result<(), Error> {
        let target = profile.unwrap_or(PipelineProfile::Baseline);
        let rebuilt = self.allocate_set(target)?;
        self.baseline = Some(rebuilt);
        self.active_profile = profile;
        Ok(())
    }
}

#[test]
fn concurrent_profile_comparison_drops_each_alternative_before_building_the_next() {
    let alternatives = [PipelineProfile::SplitSearch, PipelineProfile::F32Search];
    let mut runner = MockRunner::new(2, |profile| match profile {
        PipelineProfile::Baseline => 100,
        PipelineProfile::SplitSearch => 80,
        PipelineProfile::F32Search => 60,
    });

    let phase = execute_profile_comparison(&mut runner, &alternatives, SearchMode::Exhaustive)
        .expect("profile comparison succeeds");

    assert_eq!(
        runner.peak_live, 2,
        "never holds a previous best alongside a new trial"
    );
    assert_eq!(
        runner.live_before_build,
        vec![1, 1],
        "each trial starts with only baseline alive"
    );
    assert_eq!(runner.concurrent_timed, alternatives);
    assert!(runner.sequential_timed.is_empty());
    assert_eq!(runner.active_profile, Some(PipelineProfile::F32Search));
    assert_eq!(runner.live.load(Ordering::SeqCst), 1);
    assert!(runner.sync_calls >= 2);
    assert!(matches!(phase, ProfilePhase::Compared { .. }));
}

#[test]
fn sequential_fallback_on_out_of_memory_keeps_at_most_one_set_alive() {
    let alternatives = [PipelineProfile::SplitSearch, PipelineProfile::F32Search];
    let mut runner = MockRunner::new(1, |profile| match profile {
        PipelineProfile::Baseline => 100,
        PipelineProfile::SplitSearch => 95,
        PipelineProfile::F32Search => 60,
    });

    let phase = execute_profile_comparison(&mut runner, &alternatives, SearchMode::Exhaustive)
        .expect("sequential fallback succeeds");

    assert_eq!(runner.peak_live, 1, "peak live sets never exceeds 1");
    assert_eq!(runner.baseline_timed, 1, "baseline is timed once before release");
    assert!(runner.concurrent_timed.is_empty());
    assert_eq!(runner.sequential_timed, alternatives);
    assert_eq!(runner.active_profile, Some(PipelineProfile::F32Search));
    assert_eq!(runner.live.load(Ordering::SeqCst), 1);

    let ProfilePhase::Compared { records, .. } = phase else {
        panic!("expected Compared phase, got {phase:?}");
    };
    assert_eq!(records.len(), 3);
    assert_eq!(records[0].profile, PipelineProfile::Baseline);
    assert_eq!(records[0].median_frame_ns, 100_000_000);
    assert_eq!(records[1].profile, PipelineProfile::SplitSearch);
    assert_eq!(records[1].median_frame_ns, 95_000_000);
    assert_eq!(records[2].profile, PipelineProfile::F32Search);
    assert_eq!(records[2].median_frame_ns, 60_000_000);
}

#[test]
fn sequential_fallback_restores_baseline_when_no_alternative_wins() {
    let alternatives = [PipelineProfile::SplitSearch, PipelineProfile::F32Search];
    let mut runner = MockRunner::new(1, |profile| match profile {
        PipelineProfile::Baseline => 100,
        PipelineProfile::SplitSearch => 110,
        PipelineProfile::F32Search => 120,
    });

    let phase = execute_profile_comparison(&mut runner, &alternatives, SearchMode::Families)
        .expect("sequential fallback restores baseline");

    assert_eq!(runner.peak_live, 1);
    assert_eq!(runner.baseline_timed, 1);
    assert_eq!(runner.sequential_timed, [PipelineProfile::SplitSearch]);
    assert_eq!(runner.active_profile, None);
    assert_eq!(runner.live.load(Ordering::SeqCst), 1);
    assert!(matches!(phase, ProfilePhase::Compared { .. }));
}

#[test]
fn sequential_fallback_keeps_baseline_times_when_first_alternative_is_unbuilt() {
    let alternatives = [PipelineProfile::SplitSearch, PipelineProfile::F32Search];
    let mut runner = MockRunner::new(1, |profile| match profile {
        PipelineProfile::Baseline => 100,
        PipelineProfile::SplitSearch => 80,
        PipelineProfile::F32Search => 60,
    });
    runner.unbuildable = Some(PipelineProfile::SplitSearch);

    let phase = execute_profile_comparison(&mut runner, &alternatives, SearchMode::Families)
        .expect("sequential fallback continues after unbuilt alternative");

    assert_eq!(runner.peak_live, 1);
    assert_eq!(runner.sequential_timed, [PipelineProfile::F32Search]);
    assert_eq!(runner.active_profile, Some(PipelineProfile::F32Search));

    let ProfilePhase::Compared { records, .. } = phase else {
        panic!("expected Compared phase, got {phase:?}");
    };
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].profile, PipelineProfile::Baseline);
    assert_eq!(records[0].median_frame_ns, 100_000_000);
    assert_eq!(records[1].profile, PipelineProfile::F32Search);
    assert_eq!(records[1].median_frame_ns, 60_000_000);
}
