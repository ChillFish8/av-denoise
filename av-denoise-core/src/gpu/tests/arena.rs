use crate::gpu::arena::{BufferPair, FrameArena};
use crate::testing::test_gpu_client;

#[test]
fn reset_reuses_the_same_allocations() {
    let client = test_gpu_client();
    let mut arena = FrameArena::new(&client);
    let sizes = [256, 1024, 256];

    let mut first_ids = Vec::new();
    for bytes in sizes {
        let buffer = arena.take(bytes).unwrap();
        first_ids.push(buffer.id());
    }
    arena.reset();

    let mut second_ids = Vec::new();
    for bytes in sizes {
        let buffer = arena.take(bytes).unwrap();
        second_ids.push(buffer.id());
    }

    assert_eq!(second_ids, first_ids);
}

#[test]
fn reuse_order_holds_across_frames() {
    let client = test_gpu_client();
    let mut arena = FrameArena::new(&client);

    let first = arena.take(256).unwrap();
    let second = arena.take(256).unwrap();
    let first_id = first.id();
    drop((first, second));
    arena.reset();

    let frame_two = arena.take(256).unwrap();
    let frame_two_id = frame_two.id();
    drop(frame_two);
    arena.reset();

    let frame_three = arena.take(256).unwrap();

    assert_eq!(frame_two_id, first_id);
    assert_eq!(frame_three.id(), first_id);
}

#[test]
fn new_size_after_reset_allocates_fresh() {
    let client = test_gpu_client();
    let mut arena = FrameArena::new(&client);

    let first = arena.take(256).unwrap();
    let first_id = first.id();
    drop(first);
    arena.reset();
    let second = arena.take(512).unwrap();

    assert_ne!(second.id(), first_id);
    assert_eq!(second.bytes(), 512);
}

#[test]
fn held_buffer_is_not_reused_after_reset() {
    let client = test_gpu_client();
    let mut arena = FrameArena::new(&client);

    let held = arena.take(256).unwrap();
    arena.reset();
    let next = arena.take(256).unwrap();

    assert_ne!(next.id(), held.id());
}

#[test]
fn reused_buffer_keeps_its_contents_usable() {
    let client = test_gpu_client();
    let mut arena = FrameArena::new(&client);
    let words: Vec<u32> = (0..64).collect();
    let source = client.upload(&words).unwrap();

    let first = arena.take(source.bytes()).unwrap();
    drop(first);
    arena.reset();
    let reused = arena.take(source.bytes()).unwrap();
    client.copy(&source, &reused).unwrap();
    let read = client.read::<u32>(&reused).unwrap();

    assert_eq!(read, words);
}

#[test]
fn swap_exchanges_front_and_back() {
    let client = test_gpu_client();
    let mut pair = BufferPair::new(&client, 1024).unwrap();
    let front_id = pair.front().id();
    let back_id = pair.back().id();

    pair.swap();

    assert_ne!(front_id, back_id);
    assert_eq!(pair.front().id(), back_id);
    assert_eq!(pair.back().id(), front_id);
    assert_eq!(pair.front().bytes(), 1024);
}
