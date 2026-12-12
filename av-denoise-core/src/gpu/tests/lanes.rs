use std::thread;

use super::kernels::{dispatch_copy_words, hashed_words};
use crate::gpu::{GpuClient, OpenOptions};
use crate::testing::test_gpu_client_with;

/// Round trips per thread, enough for each lane to flush many submissions.
const ROUNDS: usize = 40;

fn lane_client(queues: u32) -> GpuClient {
    let options = OpenOptions {
        requested_queues: queues,
        ..OpenOptions::default()
    };
    test_gpu_client_with(options)
}

/// Uploads, copies on the compute queue and reads back, checking every round.
fn round_trips(client: &GpuClient, seed: usize) {
    for round in 0..ROUNDS {
        let count = 4096 + 977 * ((seed + round) % 7);
        let words: Vec<u32> = hashed_words(count)
            .iter()
            .map(|word| word ^ seed as u32)
            .collect();
        let source = client.upload(&words).unwrap();
        let middle = client.alloc(source.bytes()).unwrap();
        let target = client.alloc(source.bytes()).unwrap();

        dispatch_copy_words(client, &source, &middle, 8).unwrap();
        dispatch_copy_words(client, &middle, &target, 8).unwrap();
        let read = client.read::<u32>(&target).unwrap();

        assert_eq!(read, words, "seed {seed} round {round}");
    }
}

#[test]
fn two_lanes_run_concurrently_without_hazards() {
    let client = lane_client(2);
    let lanes = client.queue_count();
    assert!((1..=2).contains(&lanes), "{lanes} lanes");

    let first = client.for_worker(0);
    let second = client.for_worker(1);
    let left = thread::spawn(move || round_trips(&first, 1));
    let right = thread::spawn(move || round_trips(&second, 2));

    left.join().unwrap();
    right.join().unwrap();
}

#[test]
fn workers_wrap_around_the_lanes() {
    let client = lane_client(2);
    let lanes = client.queue_count();

    let wrapped = client.for_worker(lanes);
    round_trips(&wrapped, 3);
    round_trips(&client.for_worker(0), 4);
}

#[test]
fn a_buffer_belongs_to_its_lane() {
    let client = lane_client(2);
    if client.queue_count() < 2 {
        return;
    }

    let first = client.for_worker(0);
    let second = client.for_worker(1);
    let words = hashed_words(256);
    let buffer = first.upload(&words).unwrap();

    assert!(
        second.read::<u32>(&buffer).is_err(),
        "another lane read the buffer"
    );
    assert_eq!(first.read::<u32>(&buffer).unwrap(), words);
}

#[test]
fn one_requested_queue_is_one_lane() {
    let client = lane_client(1);
    assert_eq!(client.queue_count(), 1);

    let same = client.for_worker(5);
    round_trips(&same, 5);
}
