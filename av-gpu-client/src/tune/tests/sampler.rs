use std::time::Duration;

use crate::tune::sampler::adapt_launches;
use crate::tune::{
    DecideLimits,
    MAX_LAUNCHES_PER_SAMPLE,
    MIN_CANDIDATE_TIME,
    MIN_SAMPLES,
    SAMPLE_TARGET,
    SampleTiming,
    Sampler,
    sample_until_settled,
};

struct AdaptiveBatchSampler {
    per_launch_ns: Vec<u64>,
    candidate_launches: Vec<u32>,
    elapsed: Duration,
}

impl AdaptiveBatchSampler {
    fn new(per_launch_ns: Vec<u64>, initial_launches: u32) -> Self {
        let count = per_launch_ns.len();
        Self {
            per_launch_ns,
            candidate_launches: vec![initial_launches; count],
            elapsed: Duration::ZERO,
        }
    }
}

impl Sampler for AdaptiveBatchSampler {
    fn sample(&mut self, index: usize) -> Result<SampleTiming, anyhow::Error> {
        let launches = self.candidate_launches[index];
        let total = Duration::from_nanos(self.per_launch_ns[index] * u64::from(launches));
        self.elapsed += total;
        self.candidate_launches[index] = adapt_launches(launches, total);

        Ok(SampleTiming { total, launches })
    }

    fn elapsed(&self) -> Duration {
        self.elapsed
    }
}

#[test]
fn adapt_launches_scales_up_for_much_faster_candidate() {
    let scaled = adapt_launches(14, Duration::from_micros(100));
    assert_eq!(
        scaled, 280,
        "20x faster sample should scale launches up to target 2ms"
    );

    let clamped = adapt_launches(1000, Duration::from_micros(10));
    assert_eq!(
        clamped, MAX_LAUNCHES_PER_SAMPLE,
        "extremely fast sample must clamp at MAX_LAUNCHES_PER_SAMPLE"
    );
}

#[test]
fn adapt_launches_scales_down_for_much_slower_candidate() {
    let scaled = adapt_launches(20, Duration::from_millis(10));
    assert_eq!(
        scaled, 4,
        "5x slower sample should scale launches down to target 2ms"
    );

    let floor = adapt_launches(1, Duration::from_millis(10));
    assert_eq!(floor, 1, "single-launch sample must stay at 1");
}

#[test]
fn adapt_launches_preserves_batch_within_target_band() {
    assert_eq!(
        adapt_launches(14, SAMPLE_TARGET),
        14,
        "exact target duration should not change launches"
    );
    assert_eq!(
        adapt_launches(14, Duration::from_micros(1_500)),
        14,
        "duration above half target should not change launches"
    );
    assert_eq!(
        adapt_launches(14, Duration::from_micros(3_000)),
        14,
        "duration below double target should not change launches"
    );
}

#[test]
fn adaptive_batching_settles_twenty_x_faster_candidate_within_hard_cap() {
    // Baseline takes 200 us/launch (initial launches = 10 -> 2ms/sample); candidate takes 10 us/launch (20x faster).
    let mut sampler = AdaptiveBatchSampler::new(vec![200_000, 10_000], 10);
    let limits = DecideLimits::default();

    let timing = sample_until_settled(&mut sampler, &[0, 1], 0, &limits)
        .expect("20x faster candidate must settle well within HARD_SITE_CAP");

    assert!(!timing.capped, "leader should separate without hitting site_cap");
    assert!(
        sampler.elapsed() < Duration::from_secs(2),
        "adaptive batching should settle in under 2s, took {:?}",
        sampler.elapsed()
    );

    for stats in &timing.timed {
        assert!(stats.samples.count() >= MIN_SAMPLES);
        assert!(stats.samples.spent() >= MIN_CANDIDATE_TIME);
    }
}
