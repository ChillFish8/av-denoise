use std::time::Duration;

use crate::engine::gpu_timing::GpuDeviceTimer;
use crate::tune::{GpuTuneLedger, TunePhase};

#[test]
fn one_frame_in_every_n_is_sampled() {
    let mut timer = GpuDeviceTimer::default();
    timer.set_every(4);

    let mut sampled = Vec::new();
    for _ in 0..9 {
        timer.begin_frame();
        let is_sampling = timer.is_sampling();
        sampled.push(is_sampling);
    }

    let expected = [true, false, false, false, true, false, false, false, true];
    assert_eq!(sampled, expected);
}

#[test]
fn a_timer_left_at_zero_samples_nothing() {
    let mut timer = GpuDeviceTimer::default();

    timer.begin_frame();

    assert!(!timer.is_sampling());
}

#[test]
fn every_span_of_a_sampled_frame_adds_up() {
    let mut timer = GpuDeviceTimer::default();
    timer.set_every(1);

    let first_length = Duration::from_millis(3);
    let second_length = Duration::from_millis(2);
    let third_length = Duration::from_millis(4);

    timer.begin_frame();
    timer.record(first_length);
    timer.record(second_length);

    timer.begin_frame();
    timer.record(third_length);

    let (total, frames) = timer.settle();
    assert_eq!(total, Duration::from_millis(9));
    assert_eq!(frames, 2);
}

#[test]
fn a_device_without_timestamps_samples_nothing() {
    let mut timer = GpuDeviceTimer::default();
    timer.set_every(1);
    timer.set_has_timestamps(false);

    timer.begin_frame();

    assert!(!timer.is_sampling());

    timer.record(Duration::from_millis(5));
    let (total, frames) = timer.settle();
    assert_eq!(total, Duration::ZERO);
    assert_eq!(frames, 0);
}

#[test]
fn stopping_sampling_lasts_until_the_next_frame() {
    let mut timer = GpuDeviceTimer::default();
    timer.set_every(1);

    timer.begin_frame();
    timer.stop_sampling();
    let stopped = timer.is_sampling();

    timer.begin_frame();
    let resumed = timer.is_sampling();

    assert!(!stopped);
    assert!(resumed);
}

#[test]
fn a_ledger_out_of_idle_stops_sampling_within_a_frame() {
    let ledger = GpuTuneLedger::new(false);
    let mut timer = GpuDeviceTimer::default();
    timer.set_every(1);
    timer.set_ledger(Some(ledger.clone()));

    timer.begin_frame();
    let idle = timer.is_sampling();

    ledger.set_phase(TunePhase::Census);
    let census = timer.is_sampling();

    ledger.set_phase(TunePhase::Tune);
    let tune = timer.is_sampling();

    ledger.set_phase(TunePhase::Idle);
    let back_to_idle = timer.is_sampling();

    assert!(idle);
    assert!(!census);
    assert!(!tune);
    assert!(back_to_idle);
}
