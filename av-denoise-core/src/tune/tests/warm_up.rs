use std::collections::BTreeMap;
use std::time::Duration;

use crate::tune::{
    CandidateRecord,
    CensusEntry,
    CompileProgress,
    FidelityClass,
    KeyValue,
    SiteKey,
    SiteRanking,
    TuneResult,
    WARM_MAX,
    WARM_MIN,
    WarmUpState,
    WarmUpTracker,
    pending_keys,
    profile_wins,
    tuning_order,
};

fn value(site: &'static str, per_frame_ms: u64) -> KeyValue {
    let key = SiteKey::builder(site, 1920, 1080).build();

    KeyValue {
        key,
        per_frame: Duration::from_millis(per_frame_ms),
        candidates: 4,
    }
}

#[test]
fn tuning_order_ranks_the_most_valuable_sites_first() {
    let values = vec![value("cheap", 5), value("costly", 30), value("middle", 15)];
    let order = tuning_order(values, Duration::from_millis(50), false);
    let sites: Vec<&str> = order.iter().map(|entry| entry.key.site()).collect();

    assert_eq!(sites, vec!["costly", "middle", "cheap"]);
}

#[test]
fn significant_only_drops_sites_under_two_percent_of_frame_time() {
    let all_values = vec![value("major", 80), value("tiny", 1)];
    let significant_values = all_values.clone();
    let frame_time = Duration::from_millis(100);

    let significant = tuning_order(significant_values, frame_time, true);
    let all = tuning_order(all_values, frame_time, false);

    assert_eq!(significant.len(), 1);
    assert_eq!(significant[0].key.site(), "major");
    assert_eq!(all.len(), 2);
}

fn feed(tracker: &mut WarmUpTracker, frames: &[u64], frame_spacing: Duration) -> WarmUpState {
    let mut elapsed = Duration::ZERO;
    let mut state = WarmUpState::Warming;

    for &frame_ms in frames {
        elapsed += frame_spacing;
        state = tracker.push(Duration::from_millis(frame_ms), elapsed);
        if !matches!(state, WarmUpState::Warming) {
            break;
        }
    }

    state
}

#[test]
fn warm_up_settles_once_five_frames_hold_steady_past_warm_min() {
    let mut tracker = WarmUpTracker::new();
    let frames = [40, 40, 41, 40, 40, 40];
    let state = feed(&mut tracker, &frames, WARM_MIN / 4);

    assert_eq!(state, WarmUpState::Stable(Duration::from_millis(40)));
}

#[test]
fn warm_up_keeps_going_before_warm_min() {
    let mut tracker = WarmUpTracker::new();
    let frames = [40, 40, 40, 40, 40];
    let state = feed(&mut tracker, &frames, Duration::from_millis(50));

    assert_eq!(state, WarmUpState::Warming);
}

#[test]
fn warm_up_keeps_going_while_frames_spread_over_tolerance() {
    let mut tracker = WarmUpTracker::new();
    let frames = [40, 50, 40, 50, 40, 50];
    let state = feed(&mut tracker, &frames, WARM_MIN / 2);

    assert_eq!(state, WarmUpState::Warming);
}

#[test]
fn warm_up_caps_at_warm_max() {
    let mut tracker = WarmUpTracker::new();
    let frames = [40, 80, 40, 80, 40, 80];
    let state = feed(&mut tracker, &frames, WARM_MAX / 2);

    assert!(matches!(state, WarmUpState::Capped(_)));
}

#[test]
fn a_profile_wins_only_past_the_margin() {
    let baseline = Duration::from_millis(100);
    let close = Duration::from_millis(98);
    let clear = Duration::from_millis(95);

    assert!(!profile_wins(baseline, close));
    assert!(profile_wins(baseline, clear));
}

fn ranking(partial: bool) -> SiteRanking {
    SiteRanking {
        candidates: vec![CandidateRecord {
            name: "baseline".to_string(),
            fidelity: FidelityClass::Exact,
            baseline: true,
            median_ns: 1_000,
            samples: 20,
        }],
        partial,
        progress: CompileProgress::default(),
        identity: String::new(),
        search: None,
    }
}

#[test]
fn pending_keys_puts_unranked_before_partial_and_skips_settled() {
    let settled = SiteKey::builder("settled", 1920, 1080).build();
    let partial = SiteKey::builder("partial", 1920, 1080).build();
    let unranked = SiteKey::builder("unranked", 1920, 1080).build();

    let mut census = BTreeMap::new();
    census.insert(
        settled.clone(),
        CensusEntry {
            total: Duration::from_millis(50),
            launches: 1,
            candidates: 3,
        },
    );
    census.insert(
        partial.clone(),
        CensusEntry {
            total: Duration::from_millis(40),
            launches: 1,
            candidates: 3,
        },
    );
    census.insert(
        unranked.clone(),
        CensusEntry {
            total: Duration::from_millis(10),
            launches: 1,
            candidates: 3,
        },
    );

    let mut known = TuneResult::default();
    known.sites.insert(settled, ranking(false));
    known.sites.insert(partial, ranking(true));

    let order = pending_keys(&census, &known);
    let sites: Vec<&str> = order.iter().map(|entry| entry.key.site()).collect();

    assert_eq!(sites, vec!["unranked", "partial"]);
}
