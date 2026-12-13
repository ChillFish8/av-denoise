use crate::backend::placement::{DevicePlacement, SharedDevice};
use crate::testing::{test_accelerator, test_device};

#[test]
fn own_placement_reuses_client_and_tracks_handouts() {
    let accelerator = test_accelerator();
    let device = test_device();
    let placement = DevicePlacement::own();

    assert!(placement.opened().is_none());
    assert_eq!(placement.handed_out(), 0);

    let first = placement.open(accelerator, device).expect("first open succeeds");
    let second = placement.open(accelerator, device).expect("second open succeeds");

    assert!(placement.opened().is_some());
    assert_eq!(placement.handed_out(), 2);
    assert_eq!(first.api(), second.api());
    assert_eq!(first.properties().name, second.properties().name);
}

#[test]
fn with_client_placement_hands_back_provided_client() {
    let accelerator = test_accelerator();
    let device = test_device();
    let owner = DevicePlacement::own();
    let client = owner.open(accelerator, device).expect("client opens");
    let expected_api = client.api();
    let expected_name = client.properties().name.clone();

    let placement = DevicePlacement::with_client(client);
    assert!(placement.opened().is_some());
    assert_eq!(placement.handed_out(), 0);

    let provided = placement.provided_client().expect("provided client exists");
    let opened = placement
        .open(accelerator, device)
        .expect("open reuses provided client");

    assert_eq!(placement.handed_out(), 2);
    assert_eq!(provided.api(), expected_api);
    assert_eq!(provided.properties().name, expected_name);
    assert_eq!(opened.api(), expected_api);
    assert_eq!(opened.properties().name, expected_name);
}

#[test]
fn shared_device_shares_client_across_placements_and_lanes() {
    let accelerator = test_accelerator();
    let device = test_device();
    let shared = SharedDevice::new(2);

    let lane_zero = DevicePlacement::shared_lane(shared.clone(), 0);
    let lane_one = DevicePlacement::shared_lane(shared.clone(), 1);
    let client_zero = lane_zero.open(accelerator, device).expect("lane 0 opens");
    let client_one = lane_one.open(accelerator, device).expect("lane 1 opens");

    assert_eq!(client_zero.api(), client_one.api());
    assert_eq!(client_zero.queue_count(), client_one.queue_count());
    assert_eq!(client_zero.properties().name, client_one.properties().name);

    let or_own_zero = DevicePlacement::shared_lane_or_own(shared.clone(), 0);
    let or_own_one = DevicePlacement::shared_lane_or_own(shared, 1);
    let fallback_zero = or_own_zero.open(accelerator, device).expect("worker 0 opens");
    let fallback_one = or_own_one.open(accelerator, device).expect("worker 1 opens");

    assert_eq!(fallback_zero.api(), client_zero.api());
    assert_eq!(fallback_one.api(), client_zero.api());
    assert!(or_own_zero.opened().is_none());

    let needs_own = client_zero.queue_count() < 2;
    assert_eq!(or_own_one.opened().is_some(), needs_own);
}
