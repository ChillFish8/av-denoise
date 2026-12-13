use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::tune::{
    DecideLimits,
    SampleTiming,
    Sampler,
    TuneLedger,
    TuneProgressCallback,
    TuneProgressEvent,
    prescreen,
    sample_until_settled,
};

#[test]
fn record_log_buffers_lines_in_order_and_drain_clears_them() {
    let ledger = TuneLedger::new(false);
    ledger.record_log("first line".to_string());
    ledger.record_log("second line".to_string());

    let drained = ledger.drain_logs();
    assert_eq!(drained, vec!["first line", "second line"]);
    assert!(ledger.drain_logs().is_empty());
}

#[test]
fn flush_logs_at_info_drains_buffered_lines() {
    let ledger = TuneLedger::new(false);
    ledger.record_log("site A tuned".to_string());
    ledger.record_log("site B failed".to_string());

    ledger.flush_logs_at_info();
    assert!(ledger.drain_logs().is_empty());

    ledger.flush_logs_at_info();
    assert!(ledger.drain_logs().is_empty());
}

#[test]
fn progress_callback_receives_events_in_order_until_cleared() {
    let ledger = TuneLedger::new(false);
    let recorded: Arc<Mutex<Vec<TuneProgressEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&recorded);
    let callback: TuneProgressCallback = Arc::new(move |event| {
        sink.lock().unwrap().push(event);
    });

    ledger.set_progress(Some(callback));
    ledger.notify_progress(TuneProgressEvent::WarmUp);
    ledger.notify_progress(TuneProgressEvent::Census);
    ledger.notify_progress(TuneProgressEvent::TuneStart {
        total_candidates: 4,
        total_sites: 2,
    });
    ledger.notify_progress(TuneProgressEvent::SiteStart {
        site: "nlm_window".to_string(),
        site_index: 0,
        total_sites: 2,
        candidates: 2,
    });
    ledger.notify_progress(TuneProgressEvent::CandidateDone);
    ledger.notify_progress(TuneProgressEvent::ProfileStart {
        profile: "split_search".to_string(),
        index: 0,
        total: 1,
    });
    ledger.notify_progress(TuneProgressEvent::Finished);

    ledger.set_progress(None);
    ledger.notify_progress(TuneProgressEvent::CandidateDone);

    let events = recorded.lock().unwrap().clone();
    assert_eq!(
        events,
        vec![
            TuneProgressEvent::WarmUp,
            TuneProgressEvent::Census,
            TuneProgressEvent::TuneStart {
                total_candidates: 4,
                total_sites: 2,
            },
            TuneProgressEvent::SiteStart {
                site: "nlm_window".to_string(),
                site_index: 0,
                total_sites: 2,
                candidates: 2,
            },
            TuneProgressEvent::CandidateDone,
            TuneProgressEvent::ProfileStart {
                profile: "split_search".to_string(),
                index: 0,
                total: 1,
            },
            TuneProgressEvent::Finished,
        ]
    );
}

struct TrackingSampler {
    per_candidate: Vec<Duration>,
    elapsed: Duration,
    done: Vec<usize>,
}

impl Sampler for TrackingSampler {
    fn sample(&mut self, index: usize) -> Result<SampleTiming, anyhow::Error> {
        let total = self.per_candidate[index];
        self.elapsed += total;
        Ok(SampleTiming { total, launches: 1 })
    }

    fn elapsed(&self) -> Duration {
        self.elapsed
    }

    fn on_candidate_done(&mut self, index: usize) {
        self.done.push(index);
    }
}

#[test]
fn prescreen_and_sampling_notify_every_candidate_once() {
    let mut sampler = TrackingSampler {
        per_candidate: vec![
            Duration::from_millis(2),
            Duration::from_millis(1),
            Duration::from_millis(20),
        ],
        elapsed: Duration::ZERO,
        done: Vec::new(),
    };
    let limits = DecideLimits {
        min_samples: 4,
        min_time: Duration::from_millis(1),
        site_cap: Duration::from_secs(1),
        hard_cap: Duration::from_secs(5),
        prescreen_samples: 2,
        prescreen_margin: 0.5,
        race: true,
    };

    let survivors = prescreen(&mut sampler, &[0, 1, 2], 0, &limits).expect("prescreen succeeds");
    assert_eq!(survivors, vec![0, 1]);
    assert_eq!(sampler.done, vec![2]);

    sample_until_settled(&mut sampler, &survivors, 0, &limits).expect("sampling settles");
    let mut all_done = sampler.done.clone();
    all_done.sort_unstable();
    assert_eq!(all_done, vec![0, 1, 2]);
}
