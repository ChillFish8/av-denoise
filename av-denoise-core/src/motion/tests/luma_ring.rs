use crate::engine::align::StorageAlign;
use crate::motion::Subsampling;
use crate::motion::gpu::luma_ring::GpuLumaMotionRing;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::testing::test_gpu_client;

const RADIUS: u32 = 2;
const FRAME: u32 = 3;
const SLOTS: u32 = 2 * RADIUS + 1;
const READING_SLOTS: u32 = 4;

fn ring() -> GpuLumaMotionRing {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let chroma = fine_motion_ctx(64, 48, 0, align);
    let subsampling = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };

    let ring = GpuLumaMotionRing::new(&client, &chroma, RADIUS, subsampling, READING_SLOTS);
    ring.expect("luma motion ring allocates")
}

#[test]
fn a_written_frame_reads_back() {
    let ring = ring();
    ring.window_slot(FRAME);

    assert!(ring.read_window(FRAME).is_some());
}

#[test]
fn a_frame_sharing_the_slot_reads_nothing() {
    let ring = ring();
    ring.window_slot(FRAME);

    assert!(ring.read_window(FRAME + SLOTS).is_none());
}

#[test]
fn clear_empties_every_slot() {
    let ring = ring();
    ring.window_slot(FRAME);
    ring.clear();

    assert!(ring.read_window(FRAME).is_none());
}

#[test]
fn a_reading_reads_back_only_for_its_frame() {
    let ring = ring();
    ring.reading_slot(FRAME);
    let own = ring.read_reading(FRAME);
    let sharing = ring.read_reading(FRAME + READING_SLOTS);

    assert!(own.is_some());
    assert!(sharing.is_none());
}

#[test]
fn clear_empties_the_reading_slots() {
    let ring = ring();
    ring.reading_slot(FRAME);
    ring.clear();

    assert!(ring.read_reading(FRAME).is_none());
}
